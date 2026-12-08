"""TropicalTransformer and Mixture of Tropical Experts (MoTE) models."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tikitorch import HardwareCostProfile
from tikitorch.backend import FpgaAccelerable
from tikitorch.nn import (
    MorphSSMLayer,
    MoTEBlock,
    TropicalDropout,
    TropicalTransformerBlock,
    _make_norm,
)
from ._common import (
    _accumulate_morph_conv_cost,
    _accumulate_projection_cost,
    _default_compute_loss,
    _make_head,
    _make_input_proj,
    _validate_task_type,
    classification_loss,
)

__all__ = ["TropicalTransformer", "MoTEModel", "MoTE"]


class TropicalTransformer(FpgaAccelerable, nn.Module):
    """Transformer whose attention and FFN cores use tropical operators.

    Attention supports max-plus or distance scoring with hard value routing, and
    the FFN uses TropicalDilation -> TropicalLinear (a tropical rational map).
    The hardened core is comparison/addition-oriented, but soft ``tau>0`` paths,
    dropout, normalization, pooling, the loss, and optimizer remain part of the
    executed recipe. Use :mod:`tikitorch.audit` before making a closure claim;
    hardware resource claims require a configuration-matched build report.

    Args:
        d_model: model dimension (default 256)
        n_heads: number of attention heads (default 4)
        n_layers: number of transformer blocks (default 6)
        d_ff (int | None): FFN inner dim; if None -> d_model * 4 (default None)
        dropout: dropout rate (default 0.1)
        tau: temperature for soft attention, projections, and FFNs; 0.0 is hard
            tropical (default 0.0)
        use_shift_attn: use TropicalShiftAttention (no Q/K/V projections)
        max_seq_len: max sequence length for shift-attention tables (default 1024)
        score_variant: "dot_product" (default), "l_inf", "l1", "hilbert", or
            "hilbert_asym"
        shift_mode: "free" (default) or "rope_relative"
        task_type: "classification" (default) or "lm"
        vocab_size: vocabulary size when task_type == "lm" (default 32000)
        input_dim: input feature dim otherwise (default 1)
        num_classes: output classes otherwise (default 10)
    """

    def __init__(self, *, d_model: int = 256, n_heads: int = 4, n_layers: int = 6,
                 d_ff=None, dropout: float = 0.1, tau: float = 0.0,
                 use_shift_attn: bool = False, max_seq_len: int = 1024,
                 score_variant: str = "dot_product", shift_mode: str = "free",
                 norm_type: str = "tropical",
                 head_type: str = "tropical", input_type: str = "tropical",
                 task_type: str = "classification",
                 vocab_size: int = 32000, input_dim: int = 1,
                 num_classes: int = 10,
                 use_flash: bool = False):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4

        self.task_type = _validate_task_type(task_type)
        self.d_model = d_model
        self.num_classes = num_classes

        # Input embedding + head (closed by default; nn.Embedding is a gather).
        if self.task_type == "lm":
            self.embed = nn.Embedding(vocab_size, d_model)
            self.output_head = _make_head(head_type, d_model, vocab_size)
        else:
            self.embed = _make_input_proj(input_type, input_dim, d_model)
            self.output_head = _make_head(head_type, d_model, num_classes)

        # Tropical transformer blocks
        self.blocks = nn.ModuleList([
            TropicalTransformerBlock(
                d_model, n_heads, d_ff, dropout, tau=tau,
                use_shift_attn=use_shift_attn,
                max_seq_len=max_seq_len,
                score_variant=score_variant,
                shift_mode=shift_mode,
                norm_type=norm_type,
                use_flash=use_flash,
            )
            for _ in range(n_layers)
        ])
        self.ln_final = _make_norm(norm_type, d_model)

    def set_tau(self, tau: float) -> None:
        """Anneal soft <-> hard for attention, projections, and FFNs."""
        for block in self.blocks:
            block.set_tau(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task_type == "classification":
            return self._forward_classification(x)
        else:
            return self._forward_lm(x)

    def _forward_classification(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for block in self.blocks:
            h = block(h, causal_mask=False)
        h = self.ln_final(h)
        h = h.mean(dim=1)  # global average pooling
        return self.output_head(h)

    def _forward_lm(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for block in self.blocks:
            h = block(h, causal_mask=True)
        h = self.ln_final(h)
        return self.output_head(h)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MoTEModel(FpgaAccelerable, nn.Module):
    """Mixture of Tropical Experts model.

    Architecture:
        embed -> [shared_pre MorphSSM layers] -> MoTEBlock -> [shared_post layers] -> head

    Shared layers handle sequence mixing (temporal context via morphological
    convolutions). The MoTE block handles channel mixing (capacity /
    specialization via expert routing). Experts are pointwise (token-level)
    while temporal context is shared.

    Args:
        d_model: model dimension (default 128)
        n_experts: number of experts (default 8)
        expert_type: "transformer" (default) or "morph"
        expert_layers: layers per expert (default 1)
        d_ff (int | None): expert FFN inner dim; if None -> d_model * 4
            (default None)
        n_heads: attention heads in transformer experts (default 4)
        router_dim: routing projection dim (default 32)
        n_shared_pre: shared pre-layers (default 4)
        n_shared_post: shared post-layers (default 2)
        kernel_size: morph-conv kernel size (default 7)
        use_soft: soft relaxation for training (default True)
        tau: temperature for soft max/min (default 1.0)
        dropout: dropout rate (default 0.1)
        max_dilation: cap on the exponential per-layer dilation (default 2048)
        capacity_factor: per-expert token capacity factor (default 1.5)
        use_shift_attn: use TropicalShiftAttention in transformer experts
        score_variant: "dot_product" (default) or "l_inf"
        out_proj_type: shared-layer projection: "tropical" (default), "linear", "identity"
        max_seq_len: max sequence length for shift-attention tables (default 1024)
        aux_loss_weight: weight on the load-balancing aux loss (default 0.01)
        task_type: "classification" | "lm" | "regression" (default "classification")
        vocab_size: vocabulary size when task_type == "lm" (default 32000)
        input_dim: input feature dim otherwise (default 1)
        num_classes: output classes / regression output dim otherwise (default 10)
    """

    def __init__(self, *, d_model: int = 128, n_experts: int = 8,
                 expert_type: str = "transformer", expert_layers: int = 1,
                 d_ff=None, n_heads: int = 4, router_dim: int = 32,
                 n_shared_pre: int = 4, n_shared_post: int = 2,
                 kernel_size: int = 7, use_soft: bool = True, tau: float = 1.0,
                 dropout: float = 0.1, max_dilation: int = 2048,
                 capacity_factor: float = 1.5, use_shift_attn: bool = False,
                 score_variant: str = "dot_product", out_proj_type: str = "tropical",
                 max_seq_len: int = 1024, aux_loss_weight: float = 0.01,
                 head_type: str = "tropical", input_type: str = "tropical",
                 task_type: str = "classification",
                 vocab_size: int = 32000, input_dim: int = 1,
                 num_classes: int = 10,
                 use_flash: bool = False):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4

        self.aux_loss_weight = aux_loss_weight
        self.task_type = _validate_task_type(task_type)
        self.d_model = d_model
        self.num_classes = num_classes

        # Input embedding + head (closed by default; nn.Embedding is a gather).
        if self.task_type == "lm":
            self.embed = nn.Embedding(vocab_size, d_model)
            self.output_head = _make_head(head_type, d_model, vocab_size)
        else:
            self.embed = _make_input_proj(input_type, input_dim, d_model)
            self.output_head = _make_head(head_type, d_model, num_classes)

        # Shared pre-layers (sequence mixing)
        self.pre_layers = nn.ModuleList()
        for i in range(n_shared_pre):
            mode = "dilation" if i % 2 == 0 else "erosion"
            layer_dilation = min(2 ** i, max_dilation)
            self.pre_layers.append(
                MorphSSMLayer(
                    d_model, kernel_size, dilation=layer_dilation,
                    mode=mode, dropout=dropout, use_soft=use_soft, tau=tau,
                    out_proj_type=out_proj_type,
                )
            )

        # MoTE block (channel mixing via experts)
        self.mote_block = MoTEBlock(
            d_model=d_model,
            n_experts=n_experts,
            expert_type=expert_type,
            expert_layers=expert_layers,
            d_ff=d_ff,
            n_heads=n_heads,
            kernel_size=kernel_size,
            dropout=dropout,
            d_router=router_dim,
            use_soft=use_soft,
            tau=tau,
            capacity_factor=capacity_factor,
            use_shift_attn=use_shift_attn,
            max_seq_len=max_seq_len,
            score_variant=score_variant,
        )

        # Shared post-layers (sequence mixing)
        self.post_layers = nn.ModuleList()
        for i in range(n_shared_post):
            mode = "dilation" if (n_shared_pre + i) % 2 == 0 else "erosion"
            layer_dilation = min(2 ** (n_shared_pre + i), max_dilation)
            self.post_layers.append(
                MorphSSMLayer(
                    d_model, kernel_size, dilation=layer_dilation,
                    mode=mode, dropout=dropout, use_soft=use_soft, tau=tau,
                    out_proj_type=out_proj_type,
                )
            )

        # Closed final norm; the pre/post MorphSSMLayers and the MoTEBlock's
        # transformer/morph experts already default to TropicalLayerNorm (N1).
        self.ln_final = _make_norm("tropical", d_model)
        self.dropout = TropicalDropout(dropout) if dropout > 0 else nn.Identity()

        # GPT-2 style init scaling for deep residual paths
        n_total_layers = n_shared_pre + n_shared_post
        if n_total_layers > 0:
            for layer_list in [self.pre_layers, self.post_layers]:
                for layer in layer_list:
                    if hasattr(layer.out_proj, 'weight'):
                        nn.init.normal_(layer.out_proj.weight, std=0.02 / math.sqrt(2 * n_total_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task_type == "classification":
            return self._forward_classification(x)
        elif self.task_type == "lm":
            return self._forward_lm(x)
        else:
            return self._forward_regression(x)

    def _forward_core(self, h: torch.Tensor):
        """Shared forward through pre-layers, MoTE, post-layers."""
        h = self.dropout(h)

        for layer in self.pre_layers:
            h = layer(h)

        h, aux_loss = self.mote_block(h)

        for layer in self.post_layers:
            h = layer(h)

        h = self.ln_final(h)
        return h, aux_loss

    def _forward_classification(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            if not x.is_floating_point():
                x = x.float()
            x = x.unsqueeze(-1)
        if x.shape[-1] != self.embed.in_features:
            B = x.shape[0]
            x = x.reshape(B, -1, self.embed.in_features)
        h = self.embed(x)
        h, self._last_aux_loss = self._forward_core(h)
        h = h.mean(dim=1)
        return self.output_head(h)

    def _forward_lm(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h, self._last_aux_loss = self._forward_core(h)
        return self.output_head(h)

    def _forward_regression(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            if not x.is_floating_point():
                x = x.float()
            x = x.unsqueeze(-1)
        h = self.embed(x)
        h, self._last_aux_loss = self._forward_core(h)
        return self.output_head(h)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Task loss + auxiliary load-balancing loss (no GenerationLoss)."""
        logits = self.forward(x)
        aux_loss = getattr(self, "_last_aux_loss",
                           torch.zeros((), device=next(self.parameters()).device))

        if self.task_type in ("classification", "lm"):
            if logits.dim() == 3:
                logits = logits.reshape(-1, logits.size(-1))
                y = y.reshape(-1)
            task_loss = classification_loss(logits, y, getattr(self, "loss_type", "cross_entropy"))
        elif self.task_type == "regression":
            if logits.shape == y.shape:
                task_loss = F.mse_loss(logits, y.float())
            else:
                task_loss = F.mse_loss(logits.squeeze(-1), y.float())
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")

        return task_loss + self.aux_loss_weight * aux_loss

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_tau(self, tau: float) -> None:
        """Anneal every soft tropical submodule; ``0`` selects hard operators."""
        if tau < 0:
            raise ValueError("tau must be non-negative")
        for module in self.modules():
            if module is self:
                continue
            setter = getattr(module, "set_tau", None)
            if callable(setter):
                setter(float(tau))
            elif hasattr(module, "tau"):
                module.tau = float(tau)
            if hasattr(module, "use_soft"):
                module.use_soft = tau > 0

    def get_expert_utilization(self) -> dict:
        """Expert-utilization stats for logging — UNIMPLEMENTED, returns ``{}``.

        Tracking per-expert routing load needs forward hooks on the router/experts,
        which are not wired up; this returns an empty dict so callers must treat it as
        "no stats available" rather than expecting populated counts.
        """
        return {}

    def hardware_cost(self, batch_size: int = 1, seq_len: int = 1) -> HardwareCostProfile:
        """MoTE hardware cost: router + (1/n_experts) * per-expert cost."""
        profile = HardwareCostProfile()
        n_tokens = batch_size * seq_len
        n_experts = self.mote_block.n_experts

        # Router cost: d_model * d_router additions + comparisons
        router = self.mote_block.router
        profile.additions += n_tokens * router.d_model * router.d_router
        profile.comparisons += n_tokens * router.d_router * (router.d_model - 1)
        # Hash: d_router additions + 1 modulo per token
        profile.additions += n_tokens * router.d_router

        # Shared pre/post layers (same as MorphSSM)
        for layer_list in [self.pre_layers, self.post_layers]:
            for layer in layer_list:
                _accumulate_morph_conv_cost(profile, layer.morph_conv, n_tokens)
                _accumulate_projection_cost(profile, layer.out_proj, n_tokens)

        # Expert cost: only 1/n_experts tokens per expert (sparse)
        tokens_per_expert = max(
            1, int(self.mote_block.capacity_factor * n_tokens / n_experts)
        )
        # Each expert processes its routed tokens. Count projection modules by
        # their real type rather than assuming every head/projection is dense.
        for expert_layers in self.mote_block.experts:
            for layer in expert_layers:
                if isinstance(layer, TropicalTransformerBlock):
                    for projection_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                        projection = getattr(layer.attn, projection_name, None)
                        if projection is not None:
                            _accumulate_projection_cost(
                                profile, projection, tokens_per_expert
                            )
                    _accumulate_projection_cost(
                        profile, layer.ffn_up, tokens_per_expert
                    )
                    _accumulate_projection_cost(
                        profile, layer.ffn_down, tokens_per_expert
                    )
                elif isinstance(layer, MorphSSMLayer):
                    _accumulate_morph_conv_cost(
                        profile, layer.morph_conv, tokens_per_expert
                    )
                    _accumulate_projection_cost(
                        profile, layer.out_proj, tokens_per_expert
                    )

        # Embedding + output head
        _accumulate_projection_cost(profile, self.embed, n_tokens)
        head_items = n_tokens if self.task_type in ("lm", "regression") else batch_size
        _accumulate_projection_cost(profile, self.output_head, head_items)
        profile.dsp_blocks_required = (
            math.ceil(profile.multiplications / max(n_tokens * 16, 1))
            if profile.multiplications else 0
        )
        profile.lut_estimate = profile.comparisons // 4

        return profile

    get_hardware_cost_profile = hardware_cost


MoTE = MoTEModel
