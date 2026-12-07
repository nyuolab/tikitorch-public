"""TropicalMLP and MorphMLP feedforward architectures."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from tikitorch import HardwareCostProfile
from tikitorch.backend import FpgaAccelerable
from tikitorch.functional import tropical_leaky_relu, tropical_relu
from tikitorch.nn import (
    TropicalBatchShift,
    TropicalDilationModule,
    TropicalDropout,
    TropicalLinearModule,
)
from ._common import (
    _accumulate_projection_cost,
    _default_compute_loss,
    _make_head,
    _validate_task_type,
)

__all__ = ["TropicalMLP", "MorphMLP"]


class TropicalMLP(FpgaAccelerable, nn.Module):
    """MLP using tropical linear layers + max nonlinearity.

    Args:
        d_model: hidden dimension (default 512)
        n_layers: number of hidden layers (default 4)
        dropout: dropout rate (default 0.1)
        temperature: softmin temperature tau (default 1.0)
        use_softmin: use differentiable softmin (default True for training)
        tau_min: minimum tau for annealing (default 0.01)
        input_dim: input dimension (default 784)
        num_classes: output classes (default 10)
        task_type: "classification" (default)
    """

    def __init__(self, *, d_model: int = 512, n_layers: int = 4,
                 dropout: float = 0.1, temperature: float = 1.0,
                 use_softmin: bool = True, tau_min: float = 0.01,
                 input_dim: int = 784, num_classes: int = 10,
                 task_type: str = "classification"):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.temperature = temperature
        self.use_softmin = use_softmin
        self.tau_min = tau_min

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.task_type = _validate_task_type(task_type)

        # Build tropical layers
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        in_dim = self.input_dim
        for _ in range(n_layers):
            self.layers.append(
                TropicalLinearModule(
                    in_dim, self.d_model,
                    use_softmin=self.use_softmin,
                    tau=self.temperature,
                )
            )
            self.dropouts.append(TropicalDropout(dropout) if dropout > 0 else nn.Identity())
            in_dim = self.d_model

        # Standard linear output head (for fair perplexity comparison)
        self.head = _make_head("tropical", self.d_model, self.num_classes)

        # Track which layers use min vs max for alternating nonlinearity
        self._use_max = [i % 2 == 1 for i in range(n_layers)]

    def _tropical_activation(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Tropical activation: alternating min/max between layers.

        Even layers -> already computed min (from tropical linear).
        Odd layers -> apply element-wise max(x, 0) as nonlinearity.
        This alternation avoids collapsing everything to a single min path.
        """
        if self._use_max[layer_idx]:
            return tropical_relu(x)
        else:
            # Even layers: leaky tropical activation with a POWER-OF-2 slope
            # (max(x, x>>3) = slope 0.125), so it is multiplier-free. Previously
            # this was `x * 0.1`, a non-power-of-2 float multiply (closure hole H1).
            return tropical_leaky_relu(x, shift=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)

        for i, (layer, drop) in enumerate(zip(self.layers, self.dropouts)):
            x = layer(x)
            x = self._tropical_activation(x, i)
            x = drop(x)

        return self.head(x)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_temperature(self, tau: float):
        """Update temperature across all tropical layers (for annealing schedule)."""
        self.temperature = max(tau, self.tau_min)
        for layer in self.layers:
            layer.set_tau(self.temperature)

    def set_tau(self, tau: float) -> None:
        """Set an exact soft/hard temperature; ``0`` selects hard operators.

        ``set_temperature`` retains the training-time ``tau_min`` floor. This
        method is the deployment/auditing hook and therefore must not clamp zero.
        """
        if tau < 0:
            raise ValueError("tau must be non-negative")
        self.temperature = float(tau)
        self.use_softmin = tau > 0
        for layer in self.layers:
            layer.set_tau(float(tau))
        if hasattr(self.head, "set_tau"):
            self.head.set_tau(float(tau))

    def switch_to_hard_min(self):
        """At eval time, switch all layers to hard min (no multiplications)."""
        for layer in self.layers:
            layer.use_softmin = False

    def switch_to_soft_min(self):
        """Switch back to soft min for training."""
        for layer in self.layers:
            layer.use_softmin = True

    def get_gradient_sparsity(self) -> dict:
        """Report per-layer gradient sparsity (fraction of zero gradients).

        This is THE key diagnostic for tropical networks: gradients should be
        highly sparse because only argmin indices receive non-zero gradient.
        """
        sparsity = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                total = param.grad.numel()
                zeros = (param.grad == 0).sum().item()
                sparsity[name] = zeros / total if total > 0 else 0.0
        return sparsity

    def get_gradient_sparsity_summary(self) -> dict:
        """Aggregate gradient sparsity stats for logging."""
        per_layer = self.get_gradient_sparsity()
        if not per_layer:
            return {"grad_sparsity/tropical_mean": 0.0}

        values = list(per_layer.values())
        return {
            "grad_sparsity/tropical_mean": sum(values) / len(values),
            "grad_sparsity/tropical_max": max(values),
            "grad_sparsity/tropical_min": min(values),
        }

    def hardware_cost(self, batch_size: int = 1, seq_len: int = 1) -> HardwareCostProfile:
        """Estimate the hard/export cost of this model's actual module types.

        Forward: each tropical linear does additions + comparisons (argmin).
        Backward: sparse gradient routing (additions only, no multiplies).
        A dense opt-in head contributes multiplications; the default tropical
        head does not.
        """
        n_samples = batch_size * seq_len
        profile = HardwareCostProfile()
        for layer in self.layers:
            _accumulate_projection_cost(profile, layer, n_samples)
        _accumulate_projection_cost(profile, self.head, n_samples)

        param_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        activation_bytes = n_samples * self.d_model * len(self.layers) * 4  # float32
        profile.memory_reads_bytes = param_bytes + activation_bytes
        profile.memory_writes_bytes = activation_bytes
        profile.dsp_blocks_required = (
            math.ceil(profile.multiplications / max(n_samples * 16, 1))
            if profile.multiplications else 0
        )
        profile.lut_estimate = profile.comparisons // 4
        profile.bram_kb = param_bytes // 1024
        return profile

    get_hardware_cost_profile = hardware_cost


class MorphMLP(FpgaAccelerable, nn.Module):
    """MLP with alternating dilation (max-plus) and erosion (min-plus) layers.

    The alternation of max and min IS the nonlinearity — no separate
    activation function needed.  This produces tropical rational maps,
    which are universal approximators.

    Architecture:
        input -> [dilation -> batch_shift -> erosion -> batch_shift] x N -> linear head

    Args:
        d_model: hidden dimension (default 128)
        n_layers: number of tropical layers (default 4, should be even)
        dropout: dropout rate (default 0.0)
        use_soft: soft relaxation for training (default True)
        tau: temperature for soft max/min (default 1.0)
        input_dim: input dimension (default 784)
        num_classes: output dimension (default 10)
        task_type: "classification" (default)
    """

    def __init__(self, *, d_model: int = 128, n_layers: int = 4,
                 dropout: float = 0.0, use_soft: bool = True, tau: float = 1.0,
                 input_dim: int = 784, num_classes: int = 10,
                 task_type: str = "classification"):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.task_type = _validate_task_type(task_type)

        # Build alternating dilation/erosion layers
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        in_dim = self.input_dim
        for i in range(n_layers):
            if i % 2 == 0:
                # Dilation (max-plus)
                self.layers.append(
                    TropicalDilationModule(
                        in_dim, self.d_model,
                        use_softmax=use_soft, tau=tau,
                    )
                )
            else:
                # Erosion (min-plus)
                self.layers.append(
                    TropicalLinearModule(
                        in_dim, self.d_model,
                        use_softmin=use_soft, tau=tau,
                    )
                )
            self.norms.append(TropicalBatchShift())
            self.dropouts.append(TropicalDropout(dropout) if dropout > 0 else nn.Identity())
            in_dim = self.d_model

        # Standard linear output head
        self.head = _make_head("tropical", self.d_model, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)

        for layer, norm, drop in zip(self.layers, self.norms, self.dropouts):
            x = layer(x)
            x = norm(x)
            x = drop(x)

        if self.task_type == "regression":
            return self.head(x)
        return self.head(x)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_tau(self, tau: float) -> None:
        """Anneal every morphological layer; ``0`` selects hard operators."""
        if tau < 0:
            raise ValueError("tau must be non-negative")
        for layer in self.layers:
            layer.set_tau(float(tau))
        if hasattr(self.head, "set_tau"):
            self.head.set_tau(float(tau))

    def hardware_cost(self, batch_size: int = 1, seq_len: int = 1) -> HardwareCostProfile:
        """Morphological MLP: zero multiplications in tropical layers."""
        n_samples = batch_size * seq_len
        total_additions = 0
        total_comparisons = 0

        in_dim = self.input_dim
        for layer in self.layers:
            out_dim = layer.out_features
            # Each output: in_dim additions (W + x) + (in_dim - 1) comparisons (max/min)
            total_additions += n_samples * out_dim * in_dim
            total_comparisons += n_samples * out_dim * (in_dim - 1)
            in_dim = out_dim

        profile = HardwareCostProfile(
            additions=total_additions,
            comparisons=total_comparisons,
            backward_additions=total_additions,
        )
        _accumulate_projection_cost(profile, self.head, n_samples)
        profile.dsp_blocks_required = (
            math.ceil(profile.multiplications / max(n_samples * 16, 1))
            if profile.multiplications else 0
        )
        profile.lut_estimate = profile.comparisons // 4
        return profile

    get_hardware_cost_profile = hardware_cost
