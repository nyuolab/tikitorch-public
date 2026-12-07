"""MorphSSM and TropicalSequenceModel sequence architectures."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from tikitorch import HardwareCostProfile
from tikitorch.backend import FpgaAccelerable
from tikitorch.nn import (
    MorphSSMLayer,
    TropicalDropout,
    TropicalLinearModule,
    _make_norm,
)
from ._common import (
    _accumulate_morph_conv_cost,
    _accumulate_projection_cost,
    _default_compute_loss,
    _is_power_of_two_scalar,
    _make_head,
    _make_input_proj,
    _validate_task_type,
)

__all__ = ["TropicalSequenceModel", "MorphSSM"]


class TropicalSequenceModel(FpgaAccelerable, nn.Module):
    """Tropical model for sequence tasks (sMNIST, sCIFAR).

    Processes sequences via tropical recurrence:
        h_t = min(W_h + h_{t-1}, W_x + x_t)
    where + is standard addition (tropical multiplication).

    Args:
        d_model: hidden/recurrence dimension (default 256)
        n_layers: number of stacked tropical recurrence layers (default 2)
        dropout: dropout rate (default 0.1)
        temperature: softmin tau (default 1.0)
        use_softmin: differentiable relaxation (default True)
        tau_min: minimum tau for annealing (default 0.01)
        input_dim: per-timestep input dim (default 1)
        seq_len: sequence length (default 784)
        num_classes: output classes (default 10)
        task_type: "classification" (default)
    """

    def __init__(self, *, d_model: int = 256, n_layers: int = 2,
                 dropout: float = 0.1, temperature: float = 1.0,
                 use_softmin: bool = True, tau_min: float = 0.01,
                 input_dim: int = 1, seq_len: int = 784,
                 num_classes: int = 10, task_type: str = "classification"):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.n_layers = n_layers
        self.temperature = temperature
        self.use_softmin = use_softmin
        self.tau_min = tau_min

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.task_type = _validate_task_type(task_type)

        # Closed tropical input projection (N-D capable).
        self.input_proj = _make_input_proj("tropical", self.input_dim, self.d_model)

        # Tropical recurrence layers
        # Each layer has W_h (hidden-to-hidden) and W_x (input-to-hidden)
        self.W_h = nn.ModuleList()
        self.W_x = nn.ModuleList()
        self.layer_drops = nn.ModuleList()
        for _ in range(self.n_layers):
            self.W_h.append(
                TropicalLinearModule(
                    self.d_model, self.d_model,
                    use_softmin=self.use_softmin,
                    tau=self.temperature,
                )
            )
            self.W_x.append(
                TropicalLinearModule(
                    self.d_model, self.d_model,
                    use_softmin=self.use_softmin,
                    tau=self.temperature,
                )
            )
            self.layer_drops.append(TropicalDropout(dropout) if dropout > 0 else nn.Identity())

        # Output head
        self.head = _make_head("tropical", self.d_model, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()

        # x: (batch, seq_len) or (batch, seq_len, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (batch, seq_len, 1)

        batch, seq_len, _ = x.shape

        # Project input
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # Process through tropical recurrence layers
        for layer_idx in range(self.n_layers):
            h = torch.zeros(batch, self.d_model, device=x.device, dtype=x.dtype)
            outputs = []
            for t in range(seq_len):
                x_t = x[:, t, :]  # (batch, d_model)
                h_from_h = self.W_h[layer_idx](h)   # tropical: min(W_h + h)
                h_from_x = self.W_x[layer_idx](x_t)  # tropical: min(W_x + x_t)
                # Tropical addition (min) of the two paths
                h = torch.min(h_from_h, h_from_x)
                outputs.append(h)

            x = torch.stack(outputs, dim=1)  # (batch, seq_len, d_model)
            x = self.layer_drops[layer_idx](x)

        # Use final hidden state for classification
        final_h = x[:, -1, :]  # (batch, d_model)
        return self.head(final_h)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_temperature(self, tau: float):
        """Update temperature across all tropical layers."""
        self.temperature = max(tau, self.tau_min)
        for wh, wx in zip(self.W_h, self.W_x):
            wh.set_tau(self.temperature)
            wx.set_tau(self.temperature)

    def set_tau(self, tau: float) -> None:
        """Set an exact soft/hard temperature; ``0`` selects hard operators."""
        if tau < 0:
            raise ValueError("tau must be non-negative")
        self.temperature = float(tau)
        self.use_softmin = tau > 0
        for wh, wx in zip(self.W_h, self.W_x):
            wh.set_tau(float(tau))
            wx.set_tau(float(tau))
        if hasattr(self.head, "set_tau"):
            self.head.set_tau(float(tau))

    def get_gradient_sparsity(self) -> dict:
        """Report per-layer gradient sparsity."""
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

    def hardware_cost(self, batch_size: int = 1, seq_len=None) -> HardwareCostProfile:
        """Estimate hard/export cost, including the configured input and head."""
        if seq_len is None:
            seq_len = self.seq_len

        n_samples = batch_size
        n_tokens = n_samples * seq_len
        profile = HardwareCostProfile()
        _accumulate_projection_cost(profile, self.input_proj, n_tokens)

        # Tropical recurrence: additions + comparisons per timestep per layer
        trop_additions = 0
        trop_comparisons = 0
        for _ in range(self.n_layers):
            # W_h and W_x each: d_model * d_model additions, d_model*(d_model-1) comparisons
            per_step = 2 * self.d_model * self.d_model  # additions
            per_step_cmp = 2 * self.d_model * (self.d_model - 1) + self.d_model  # comparisons + element min
            trop_additions += n_samples * seq_len * per_step
            trop_comparisons += n_samples * seq_len * per_step_cmp

        profile.additions += trop_additions
        profile.comparisons += trop_comparisons
        profile.backward_additions += trop_additions
        _accumulate_projection_cost(profile, self.head, n_samples)

        param_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        profile.memory_reads_bytes = param_bytes
        profile.memory_writes_bytes = n_tokens * self.d_model * 4 * self.n_layers
        profile.dsp_blocks_required = (
            math.ceil(profile.multiplications / max(n_tokens * 16, 1))
            if profile.multiplications else 0
        )
        profile.lut_estimate = profile.comparisons // 4
        profile.bram_kb = param_bytes // 1024
        return profile

    get_hardware_cost_profile = hardware_cost


class MorphSSM(FpgaAccelerable, nn.Module):
    """Sequence model using morphological convolutions.

    Alternating dilation (max-plus) and erosion (min-plus) depthwise
    convolutions for sequence mixing.  Dilated kernels provide exponentially
    growing receptive fields (WaveNet-style).

    Args:
        d_model: model dimension (default 256)
        n_layers: number of layers (default 8)
        kernel_size: morphological kernel size (default 7)
        dropout: dropout rate (default 0.1)
        use_soft: soft relaxation for training (default True)
        tau: temperature for soft max/min (default 1.0)
        tropical_proj: legacy bool projection selector (True=tropical,
            False=linear). Omit for the closure-first tropical default.
        out_proj_type: explicit channel projection selector: "tropical"
            (default), "linear", or "identity". It must agree with
            ``tropical_proj`` when both are supplied.
        norm_type: "tropical" (default), "layernorm", or another documented norm
        group_size: morph-conv channel grouping (default 1)
        max_dilation: cap on the exponential per-layer dilation (default 2048)
        multi_scale: use MultiScaleMorphConv1d per layer (default False)
        kernel_sizes (tuple[int, ...]): kernel sizes when multi_scale
            (default (3, 7, 15))
        residual_scaling: scale each transformed residual branch by
            1/sqrt(n_layers) (default False).
            NOTE: 1/sqrt(n_layers) is a non-power-of-2 data-path multiply, so
            residual_scaling=True is NOT closure-preserving; leave False (or use a
            power-of-2 scale) for the multiplier-free configuration.
        gradient_checkpointing: checkpoint layers during training (default False)
        task_type: "classification" | "lm" | "regression" (default "classification")
        vocab_size: vocabulary size when task_type == "lm" (default 32000)
        input_dim: input feature dim otherwise (default 1)
        num_classes: output classes / regression output dim otherwise (default 10)
    """

    def __init__(self, *, d_model: int = 256, n_layers: int = 8,
                 kernel_size: int = 7, dropout: float = 0.1,
                 use_soft: bool = True, tau: float = 1.0,
                 tropical_proj: bool | None = None,
                 out_proj_type: str | None = None,
                 norm_type: str = "tropical",
                 group_size: int = 1, max_dilation: int = 2048,
                 multi_scale: bool = False, kernel_sizes=(3, 7, 15),
                 residual_scaling: bool = False,
                 gradient_checkpointing: bool = False,
                 head_type: str = "tropical", input_type: str = "tropical",
                 task_type: str = "classification",
                 vocab_size: int = 32000, input_dim: int = 1,
                 num_classes: int = 10):
        super().__init__()
        kernel_sizes = tuple(kernel_sizes)
        residual_scale = 1.0 / (n_layers ** 0.5) if residual_scaling else 1.0

        self.task_type = _validate_task_type(task_type)
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_checkpoint = gradient_checkpointing

        # Input embedding + output head (closed by default: nn.Embedding is a pure
        # gather, the input projection / head are tropical; set *_type="linear"
        # for the standard DSP-boundary versions).
        if self.task_type == "lm":
            self.embed = nn.Embedding(vocab_size, d_model)
            self.output_head = _make_head(head_type, d_model, vocab_size)
        else:
            self.embed = _make_input_proj(input_type, input_dim, d_model)
            self.output_head = _make_head(head_type, d_model, num_classes)

        # Build layers with alternating dilation/erosion and exponential dilation
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            mode = "dilation" if i % 2 == 0 else "erosion"
            # Exponentially growing dilation, capped at max_dilation
            layer_dilation = min(2 ** i, max_dilation)
            self.layers.append(
                MorphSSMLayer(
                    d_model, kernel_size, dilation=layer_dilation,
                    mode=mode, dropout=dropout, use_soft=use_soft, tau=tau,
                    tropical_proj=tropical_proj, out_proj_type=out_proj_type,
                    norm_type=norm_type,
                    group_size=group_size, residual_scale=residual_scale,
                    multi_scale=multi_scale, kernel_sizes=kernel_sizes,
                )
            )

        self.ln_final = _make_norm(norm_type, d_model)
        self.dropout = TropicalDropout(dropout) if dropout > 0 else nn.Identity()

        # GPT-2 style residual scaling: scale out_proj weights by
        # 1/sqrt(2*n_layers) at init to prevent the residual branch from
        # overwhelming the skip connection in deep models.  This eliminates
        # the "ignition delay" where the model spends 500-1000 steps at
        # random chance before learning begins.
        for layer in self.layers:
            if hasattr(layer.out_proj, "weight"):
                nn.init.normal_(
                    layer.out_proj.weight, std=0.02 / math.sqrt(2 * n_layers)
                )

    def set_tau(self, tau: float) -> None:
        """Anneal the soft-to-hard tropical temperature across the whole model.

        Walks every sub-module: calls ``set_tau`` where defined and otherwise sets
        the ``tau`` attribute and ``use_soft = tau > 0`` (``tau==0`` selects the
        hard operator path). Without this the morph convs / projections
        stay at their construction temperature through training (soft-anneal freeze).
        """
        for m in self.modules():
            if m is self:
                continue
            if hasattr(m, "set_tau") and callable(m.set_tau):
                m.set_tau(tau)
            elif hasattr(m, "tau"):
                m.tau = tau
            if hasattr(m, "use_soft"):
                m.use_soft = tau > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task_type == "lm":
            return self._forward_lm(x)
        elif self.task_type == "regression":
            return self._forward_regression(x)
        else:
            return self._forward_classification(x)

    def _run_layers(self, h: torch.Tensor) -> torch.Tensor:
        """Run through all MorphSSM layers, with optional gradient checkpointing."""
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            for layer in self.layers:
                h = checkpoint(layer, h, use_reentrant=False)
        else:
            for layer in self.layers:
                h = layer(h)
        return h

    def _forward_lm(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len) -> (batch, seq_len, vocab_size)"""
        h = self.embed(x)
        h = self.dropout(h)
        h = self._run_layers(h)
        h = self.ln_final(h)
        return self.output_head(h)

    def _forward_regression(self, x: torch.Tensor) -> torch.Tensor:
        """Per-timestep regression: (batch, seq_len, input_dim) -> (batch, seq_len, output_dim).

        Used for next-step prediction (generation). Unlike classification,
        does NOT mean-pool over the sequence — produces per-timestep outputs.
        """
        if x.dim() == 2:
            if not x.is_floating_point():
                x = x.float()
            x = x.unsqueeze(-1)
        if x.shape[-1] != self.embed.in_features:
            B = x.shape[0]
            x = x.reshape(B, -1, self.embed.in_features)
        h = self.embed(x)
        h = self.dropout(h)
        h = self._run_layers(h)
        h = self.ln_final(h)
        return self.output_head(h)  # (B, T, output_dim) — no mean pooling

    def _forward_classification(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len, input_dim) or (batch, features) -> (batch, num_classes)"""
        if x.dim() == 2:
            if not x.is_floating_point():
                x = x.float()
            x = x.unsqueeze(-1)
        if x.shape[-1] != self.embed.in_features:
            B = x.shape[0]
            x = x.reshape(B, -1, self.embed.in_features)
        h = self.embed(x)
        h = self.dropout(h)
        h = self._run_layers(h)
        h = self.ln_final(h)
        h = h.mean(dim=1)
        return self.output_head(h)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """CE for lm/classification, MSE for regression (no GenerationLoss)."""
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def hardware_cost(self, batch_size: int = 1, seq_len: int = 1) -> HardwareCostProfile:
        """Return an operation-count estimate for a MorphSSM configuration.

        The estimator classifies hard morphological convolution as comparisons
        and additions and dense linear projection as multiply-bearing. It is not a
        synthesis report and does not predict routed DSP utilization.
        """
        profile = HardwareCostProfile()

        n_tokens = batch_size * seq_len
        for layer in self.layers:
            _accumulate_morph_conv_cost(profile, layer.morph_conv, n_tokens)
            _accumulate_projection_cost(profile, layer.out_proj, n_tokens)
            residual_items = n_tokens * self.d_model
            profile.additions += residual_items
            profile.backward_additions += residual_items
            if (
                layer.residual_scale != 1.0
                and not _is_power_of_two_scalar(layer.residual_scale)
            ):
                # A non-dyadic residual coefficient is a real data-path multiply.
                # Exact powers of two are implemented as shifts and stay out of
                # the multiplication/DSP count, matching the executed-path audit.
                profile.multiplications += residual_items
                profile.backward_multiplications += residual_items

        _accumulate_projection_cost(profile, self.embed, n_tokens)
        head_items = n_tokens if self.task_type in ("lm", "regression") else batch_size
        _accumulate_projection_cost(profile, self.output_head, head_items)

        profile.dsp_blocks_required = (
            math.ceil(profile.multiplications / max(n_tokens * 16, 1))
            if profile.multiplications else 0
        )

        # LUT estimate: 6 LUTs per 32-bit comparison, additions use carry chain (~free)
        profile.lut_estimate = profile.comparisons * 6 + profile.additions // 8

        # BRAM: weight storage (4 bytes/param, BRAM18 = 2304 bytes)
        total_params = sum(p.numel() for p in self.parameters())
        profile.bram_kb = total_params * 4 // 1024

        # Throughput at 250 MHz: pipeline depth = kernel_size clock cycles per output
        first_conv = self.layers[0].morph_conv if self.layers else None
        pipeline_depth = (
            max(first_conv.kernel_sizes)
            if first_conv is not None and hasattr(first_conv, "kernel_sizes")
            else first_conv.kernel_size if first_conv is not None else 7
        )
        profile.estimated_clock_mhz = 250
        profile.estimated_throughput_samples_sec = 250e6 / pipeline_depth

        return profile

    get_hardware_cost_profile = hardware_cost
