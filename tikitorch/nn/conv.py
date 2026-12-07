"""Morphological 1D/2D convolutions, pooling, and MorphSSM layers."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tikitorch.functional import (
    _validate_temperature,
    depthwise_morph_conv1d,
    tropical_adaptive_max_pool2d,
    tropical_conv2d,
    tropical_global_max_pool,
    tropical_leaky_relu,
    tropical_max_pool2d,
    tropical_softmax,
    tropical_softmin,
)
from .activations import TropicalDropout
from .linear import TropicalDilationModule
from .norm import TropicalLayerNorm2d, _make_norm

__all__ = [
    "DepthwiseMorphConv1d", "MorphConv1d", "MultiScaleMorphConv1d",
    "MorphSSMLayer", "TropicalConv2d", "TropicalMaxPool2d",
    "TropicalMinPool2d", "TropicalAdaptiveMaxPool2d",
    "TropicalGlobalMaxPool", "MorphConvBlock", "MorphOpenClose2d",
]


class DepthwiseMorphConv1d(nn.Module):
    """Morphological 1D convolution with configurable channel grouping.

    Dilation: y[c,t] = max_k(h[c,k] + x[c, t - k*dilation])
    Erosion:  y[c,t] = min_k(h[c,k] + x[c, t - k*dilation])

    With group_size > 1, the max/min operates across groups of channels,
    enabling cross-channel feature interaction while staying in the tropical
    semiring (still only comparisons + additions).

    group_size=1: pure depthwise (original behavior)
    group_size=G: max/min over G channels × K kernel positions per output
    group_size=channels: full (non-depthwise) morphological conv

    Causal (left-padded): output at time t depends only on t and earlier.
    Hardware cost: K×G comparisons + K×G additions per output element.
    Zero multiplications.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int = 1,
                 mode: str = "dilation", use_soft: bool = True, tau: float = 1.0,
                 group_size: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.mode = mode
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = bool(use_soft and self.tau > 0)
        self.group_size = group_size

        if group_size < 1:
            raise ValueError(f"group_size must be positive, got {group_size}")

        if group_size == 1:
            # Pure depthwise: one kernel per channel
            self.weight = nn.Parameter(torch.empty(channels, kernel_size))
        else:
            # Grouped: one kernel per group, applied to group_size channels
            if channels % group_size != 0:
                raise ValueError(
                    f"channels ({channels}) must be divisible by group_size "
                    f"({group_size})"
                )
            n_groups = channels // group_size
            # Weight shape: (n_groups, group_size * kernel_size)
            # The max/min operates over group_size * kernel_size positions
            self.weight = nn.Parameter(torch.empty(n_groups, group_size * kernel_size))

        self.bias = nn.Parameter(torch.zeros(channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.weight, -0.1, 0.1)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = self.tau > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_soft:
            return depthwise_morph_conv1d(
                x,
                self.weight,
                self.bias,
                dilation=self.dilation,
                mode=self.mode,
                group_size=self.group_size,
            )
        B, C, L = x.shape
        K = self.kernel_size
        d = self.dilation
        pad = (K - 1) * d

        x_pad = F.pad(x, (pad, 0))

        # Gather dilated windows — vectorized index gather (no Python loop)
        # Build index tensor: for each output position t and kernel position k,
        # the input position is t + (K-1-k)*d in the padded tensor
        indices = torch.arange(L, device=x.device).unsqueeze(1) + \
                  torch.arange(K - 1, -1, -1, device=x.device).unsqueeze(0) * d  # (L, K)
        windows = x_pad[:, :, indices]  # (B, C, L, K) via advanced indexing

        if self.group_size == 1:
            # Pure depthwise (original fast path)
            combined = windows + self.weight.unsqueeze(0).unsqueeze(2)  # (B, C, L, K)

            if self.mode == "dilation":
                if self.use_soft:
                    y = tropical_softmax(combined, tau=self.tau, dim=-1)
                else:
                    y = combined.max(dim=-1).values
            else:
                if self.use_soft:
                    y = tropical_softmin(combined, tau=self.tau, dim=-1)
                else:
                    y = combined.min(dim=-1).values
        else:
            # Grouped: reshape channels into groups, then max/min across group × kernel
            G = self.group_size
            n_groups = C // G

            # Reshape: (B, C, L, K) -> (B, n_groups, G, L, K) -> (B, n_groups, L, G*K)
            windows_grouped = windows.reshape(B, n_groups, G, L, K)
            windows_grouped = windows_grouped.permute(0, 1, 3, 2, 4)  # (B, n_groups, L, G, K)
            windows_grouped = windows_grouped.reshape(B, n_groups, L, G * K)

            # Add structuring element: weight is (n_groups, G*K)
            combined = windows_grouped + self.weight.unsqueeze(0).unsqueeze(2)

            if self.mode == "dilation":
                if self.use_soft:
                    y = tropical_softmax(combined, tau=self.tau, dim=-1)
                else:
                    y = combined.max(dim=-1).values
            else:
                if self.use_soft:
                    y = tropical_softmin(combined, tau=self.tau, dim=-1)
                else:
                    y = combined.min(dim=-1).values

            # y shape: (B, n_groups, L) — need to expand back to (B, C, L)
            # Each group produces 1 output per position; replicate to G channels
            y = y.unsqueeze(2).expand(-1, -1, G, -1).reshape(B, C, L)

        return y + self.bias.unsqueeze(0).unsqueeze(-1)

    @torch.no_grad()
    def forward_with_routing(self, x: torch.Tensor):
        """Forward returning the FROZEN routing for a PC cascade sweep.

        Hard (``use_soft=False`` / tau==0): ``(y, idx)`` with ``idx`` (B, C, L) the
        winning kernel slot j* per output — slot j reads input position t − j·d, so
        the adjoint is a pure scatter to (t − j*·d) and to weight[c, j*] (zero
        multiplies; error to left-pad positions is dropped, matching ``F.pad``'s
        backward). Soft (tau>0): ``(y, p)`` with ``p`` (B, C, L, K) the softmax/
        softmin routing weights — the exact Jacobian of the tau-relaxed op (small:
        K per output, unlike the d×d projection). Depthwise (``group_size==1``)
        only. Matches ``forward`` bit-exactly.
        """
        if self.group_size != 1:
            raise NotImplementedError(
                "forward_with_routing currently supports depthwise group_size=1 only"
            )
        B, C, L = x.shape
        K, d = self.kernel_size, self.dilation
        x_pad = F.pad(x, ((K - 1) * d, 0))
        indices = torch.arange(L, device=x.device).unsqueeze(1) + \
                  torch.arange(K - 1, -1, -1, device=x.device).unsqueeze(0) * d
        windows = x_pad[:, :, indices]                        # (B, C, L, K)
        combined = windows + self.weight.unsqueeze(0).unsqueeze(2)
        soft = self.use_soft and self.tau > 0
        if self.mode == "dilation":
            if soft:
                y = tropical_softmax(combined, tau=self.tau, dim=-1)
                route = torch.softmax(combined / self.tau, dim=-1)
            else:
                y, route = combined.max(dim=-1)
        else:
            if soft:
                y = tropical_softmin(combined, tau=self.tau, dim=-1)
                route = torch.softmax(-combined / self.tau, dim=-1)
            else:
                y, route = combined.min(dim=-1)
        return y + self.bias.unsqueeze(0).unsqueeze(-1), route

    def step(self, x_t: torch.Tensor, buffer: torch.Tensor):
        """Process single timestep incrementally.

        Args:
            x_t: (B, C) -- single timestep input
            buffer: (B, C, buf_len) -- sliding window buffer, buf_len = (K-1)*dilation + 1
        Returns:
            y_t: (B, C) -- single timestep output
            buffer: (B, C, buf_len) -- updated buffer
        """
        # Shift buffer left by 1, insert x_t at the end
        buffer = torch.cat([buffer[:, :, 1:], x_t.unsqueeze(-1)], dim=-1)

        # Extract the K dilated positions from buffer
        # The buffer holds the last (K-1)*d + 1 values
        # Dilated positions: buffer[:, :, -1], buffer[:, :, -1-d], buffer[:, :, -1-2d], ...
        K = self.kernel_size
        d = self.dilation

        if self.group_size == 1:
            # Pure depthwise path
            positions = []
            for k in range(K):
                idx = buffer.shape[-1] - 1 - k * d
                positions.append(buffer[:, :, idx])  # (B, C)
            windows = torch.stack(positions, dim=-1)  # (B, C, K)
            combined = windows + self.weight.unsqueeze(0)  # (B, C, K)

            if self.mode == "dilation":
                if self.use_soft:
                    y_t = tropical_softmax(combined, tau=self.tau, dim=-1)
                else:
                    y_t = combined.max(dim=-1).values
            else:
                if self.use_soft:
                    y_t = tropical_softmin(combined, tau=self.tau, dim=-1)
                else:
                    y_t = combined.min(dim=-1).values
        else:
            # For grouped: follow the same logic as full forward but for single step
            G = self.group_size
            C = self.channels
            n_groups = C // G
            B = x_t.shape[0]

            positions = []
            for k in range(K):
                idx = buffer.shape[-1] - 1 - k * d
                positions.append(buffer[:, :, idx])
            windows = torch.stack(positions, dim=-1)  # (B, C, K)

            windows_grouped = windows.reshape(B, n_groups, G, K)
            windows_grouped = windows_grouped.reshape(B, n_groups, G * K)
            combined = windows_grouped + self.weight.unsqueeze(0)

            if self.mode == "dilation":
                if self.use_soft:
                    y_t = tropical_softmax(combined, tau=self.tau, dim=-1)
                else:
                    y_t = combined.max(dim=-1).values
            else:
                if self.use_soft:
                    y_t = tropical_softmin(combined, tau=self.tau, dim=-1)
                else:
                    y_t = combined.min(dim=-1).values

            y_t = y_t.unsqueeze(2).expand(-1, -1, G).reshape(B, C)

        y_t = y_t + self.bias
        return y_t, buffer

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, kernel_size={self.kernel_size}, "
            f"dilation={self.dilation}, mode={self.mode}, "
            f"use_soft={self.use_soft}, tau={self.tau}, group_size={self.group_size}"
        )


class MultiScaleMorphConv1d(nn.Module):
    """Multi-scale morphological convolution: parallel morph convs at different kernel sizes.

    Runs K=3, K=7, K=15 (or configurable) in parallel, then combines via
    tropical max (dilation mode) or tropical min (erosion mode).
    Still only comparisons + additions — preserves algebraic closure.

    The multi-scale design captures both fine and coarse temporal features
    per layer, improving effective receptive field without more depth.
    """

    def __init__(self, channels: int, kernel_sizes=(3, 7, 15),
                 dilation: int = 1, mode: str = "dilation",
                 use_soft: bool = True, tau: float = 1.0):
        super().__init__()
        self.channels = channels
        self.kernel_sizes = kernel_sizes
        self.mode = mode
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = bool(use_soft and self.tau > 0)
        # One morph conv per scale
        self.convs = nn.ModuleList([
            DepthwiseMorphConv1d(channels, k, dilation=dilation,
                                 mode=mode, use_soft=self.use_soft, tau=self.tau)
            for k in kernel_sizes
        ])

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = self.tau > 0
        for conv in self.convs:
            conv.set_tau(self.tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, L) -> (B, C, L). Combine scales via tropical max/min."""
        if not self.use_soft:
            # Memory-efficient path: running max/min, never stores all scales at once
            result = self.convs[0](x)
            for conv in self.convs[1:]:
                out = conv(x)
                if self.mode == "dilation":
                    result = torch.max(result, out)
                else:
                    result = torch.min(result, out)
            return result
        else:
            # Soft path needs all scales for logsumexp
            outputs = [conv(x) for conv in self.convs]
            stacked = torch.stack(outputs, dim=-1)  # (B, C, L, n_scales)
            if self.mode == "dilation":
                return tropical_softmax(stacked, tau=self.tau, dim=-1)
            else:
                return tropical_softmin(stacked, tau=self.tau, dim=-1)


class MorphSSMLayer(nn.Module):
    """Single morphological SSM layer.

    Sequence mixing via depthwise morphological convolution (dilation or
    erosion, alternating by layer index). Channel mixing uses the configured
    tropical, dense-linear, or identity projection.

    The morphological operation itself provides nonlinearity (max/min are
    nonlinear), so no explicit activation is needed.

    Architecture (sandwich norm residual):
        x -> LayerNorm -> morph_conv -> dropout -> linear_proj -> + residual -> LayerNorm

    The post-residual LayerNorm is critical: without it, activations grow
    unboundedly during training because tropical_softmax/softmin outputs
    accumulate through residual connections without any normalizing
    mechanism (unlike attention softmax which self-normalizes).  This
    causes the model to collapse to random-chance accuracy over ~3-5K
    steps.
    """

    def __init__(self, d_model: int, kernel_size: int = 7, dilation: int = 1,
                 mode: str = "dilation", dropout: float = 0.1,
                 use_soft: bool = True, tau: float = 1.0,
                 tropical_proj: bool | None = None, norm_type: str = "tropical",
                 group_size: int = 1, residual_scale: float = 1.0,
                 multi_scale: bool = False, kernel_sizes=(3, 7, 15),
                 out_proj_type=None):
        super().__init__()
        self.residual_scale = residual_scale
        self.norm = _make_norm(norm_type, d_model)
        if multi_scale:
            self.morph_conv = MultiScaleMorphConv1d(
                d_model, kernel_sizes=kernel_sizes, dilation=dilation,
                mode=mode, use_soft=use_soft, tau=tau,
            )
        else:
            self.morph_conv = DepthwiseMorphConv1d(
                d_model, kernel_size, dilation=dilation,
                mode=mode, use_soft=use_soft, tau=tau, group_size=group_size,
            )
        self.dropout = TropicalDropout(dropout) if dropout > 0 else nn.Identity()
        # out_proj_type:
        #   "tropical" - TropicalDilationModule (max-plus + bias; closure-preserving, DEFAULT)
        #   "linear"   - nn.Linear (NOT closure-preserving; opt-in ablation only — closure hole H5)
        #   "identity" - no projection (closure-rigorous; relies on subsequent
        #                blocks' FFN/expert layers to do channel mixing)
        # Default is now the multiplier-free path (was "linear" — every MorphSSM/
        # MoTE block silently multiplied D^2 MACs/token, the H5 closure hole).
        if tropical_proj is not None and not isinstance(tropical_proj, bool):
            raise ValueError(
                f"tropical_proj must be a bool or None, got {tropical_proj!r}"
            )
        if out_proj_type is None:
            # ``None`` preserves the closure-first default.  An explicitly supplied
            # legacy bool retains its documented meaning: False=dense, True=tropical.
            out_proj_type = (
                "tropical" if tropical_proj is None or tropical_proj else "linear"
            )
        elif out_proj_type not in ("tropical", "linear", "identity"):
            raise ValueError(
                "out_proj_type must be 'tropical', 'linear', or 'identity', "
                f"got {out_proj_type!r}"
            )
        elif tropical_proj is not None:
            legacy_type = "tropical" if tropical_proj else "linear"
            if out_proj_type != legacy_type:
                raise ValueError(
                    "tropical_proj and out_proj_type select conflicting projections: "
                    f"{legacy_type!r} versus {out_proj_type!r}"
                )
        if out_proj_type == "tropical":
            # Intra-package reference.
            self.out_proj = TropicalDilationModule(d_model, d_model, use_softmax=False, tau=tau)
        elif out_proj_type == "identity":
            self.out_proj = nn.Identity()
        elif out_proj_type == "linear":
            self.out_proj = nn.Linear(d_model, d_model)
        else:  # guarded above; retain a fail-closed check if construction changes
            raise ValueError(f"unsupported out_proj_type {out_proj_type!r}")
        self.out_proj_type = out_proj_type
        self.post_norm = _make_norm(norm_type, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        residual = x
        x = self.norm(x)

        # Transpose for conv: (B, L, D) -> (B, D, L)
        x = x.transpose(1, 2)
        x = self.morph_conv(x)
        x = x.transpose(1, 2)  # back to (B, L, D)

        x = self.dropout(x)
        if self.out_proj_type == "tropical":
            B, L, D = x.shape
            x = self.out_proj(x.reshape(B * L, D)).reshape(B, L, D)
        else:  # nn.Linear or nn.Identity both accept (B, L, D) directly
            x = self.out_proj(x)

        # residual_scale == 1.0 -> no multiply (closure: skip the constant scale).
        if self.residual_scale == 1.0:
            return self.post_norm(residual + x)
        return self.post_norm(residual + x * self.residual_scale)

    def step(self, x_t: torch.Tensor, buffer: torch.Tensor):
        """Single-timestep inference with residual and norms.

        Args:
            x_t: (B, D) -- single timestep
            buffer: (B, D, buf_len) -- conv buffer
        Returns:
            y_t: (B, D), updated buffer
        """
        residual = x_t
        # Norm across d_model (works for single timestep)
        h = self.norm(x_t.unsqueeze(1)).squeeze(1)  # (B, 1, D) -> norm -> (B, D)

        # Morph conv step
        h, buffer = self.morph_conv.step(h, buffer)

        h = self.dropout(h)

        # Output projection (both branches were identical; collapsed).
        h = self.out_proj(h)

        # Post-norm with residual. residual_scale == 1.0 -> no multiply (closure),
        # matching forward(); only scale when explicitly != 1.0.
        if self.residual_scale != 1.0:
            h = h * self.residual_scale
        out = self.post_norm((residual + h).unsqueeze(1)).squeeze(1)
        return out, buffer


class TropicalConv2d(nn.Module):
    """Morphological 2D convolution — the multiplier-free analogue of ``nn.Conv2d``.

    A learned structuring element is ADDED to each input patch and reduced by a
    single max (``mode="dilation"``) or min (``mode="erosion"``). Channel-mixing
    (full, not just depthwise): each output channel reduces over all
    ``Cin x Kh x Kw`` taps. Zero multiplies (see
    :class:`~tikitorch.functional.TropicalConv2dFn`).

    Args mirror ``nn.Conv2d``: ``in_channels, out_channels, kernel_size, stride,
    padding, dilation, bias``. Padding is zero-valued (standard, trainable).
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size,
                 stride: int = 1, padding: int = 0, dilation: int = 1,
                 mode: str = "dilation", bias: bool = True,
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if mode not in ("dilation", "erosion"):
            raise ValueError(
                f"mode must be 'dilation' or 'erosion', got {mode!r}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.mode = mode
        # Soft (logsumexp) reduction over taps for a dense-gradient warmup; anneal
        # tau -> 0 (set_tau) to recover the hard, multiplier-free morphological op
        # (Maslov dequantization), exactly like the rest of the library.
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = bool(use_soft and self.tau > 0)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.weight, -0.5, 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = self.tau > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_soft and self.tau > 0:
            B, Cin, H, W = x.shape
            Kh, Kw = self.kernel_size
            s, p, d = self.stride, self.padding, self.dilation
            Hout = (H + 2 * p - d * (Kh - 1) - 1) // s + 1
            Wout = (W + 2 * p - d * (Kw - 1) - 1) // s + 1
            patches = torch.nn.functional.unfold(x, (Kh, Kw), dilation=d, padding=p, stride=s)
            wflat = self.weight.reshape(self.out_channels, -1)
            combined = patches.unsqueeze(1) + wflat.unsqueeze(0).unsqueeze(-1)  # (B,Cout,P,L)
            if self.mode == "dilation":
                y = tropical_softmax(combined, tau=self.tau, dim=2)
            else:
                y = tropical_softmin(combined, tau=self.tau, dim=2)
            y = y.reshape(B, self.out_channels, Hout, Wout)
        else:
            y = tropical_conv2d(x, self.weight, self.stride, self.padding,
                                self.dilation, self.mode)
        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

    def extra_repr(self) -> str:
        return (f"{self.in_channels}, {self.out_channels}, "
                f"kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding}, mode={self.mode}, tau={self.tau}")


class TropicalMaxPool2d(nn.Module):
    """Max pooling — the canonical tropical (max-plus) pooling. Pure compare."""

    def __init__(self, kernel_size, stride=None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_max_pool2d(x, self.kernel_size, self.stride, self.padding)


class TropicalMinPool2d(nn.Module):
    """Min pooling (min-plus dual): -max_pool2d(-x). Negation + compare."""

    def __init__(self, kernel_size, stride=None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -tropical_max_pool2d(-x, self.kernel_size, self.stride, self.padding)


class TropicalAdaptiveMaxPool2d(nn.Module):
    """Adaptive max pooling to a fixed output size. Pure compare."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_adaptive_max_pool2d(x, self.output_size)


class TropicalGlobalMaxPool(nn.Module):
    """Global max pool over (H, W) -> (B, C). The CNN -> head reduction.

    Replaces a global-average-pool divide with a pure max (multiplier-free, and
    usually the better tropical inductive bias).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_global_max_pool(x)


class MorphConvBlock(nn.Module):
    """Morphological CNN unit: conv -> tropical norm -> activation -> pool.

    conv (``TropicalConv2d``) -> ``TropicalLayerNorm2d`` -> ``tropical_leaky_relu``
    -> optional ``TropicalMaxPool2d``. Audit the configured hard path and physical
    build before making a closure or DSP-utilization claim.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 mode: str = "dilation", pool: bool = True, leak_shift: int = 3,
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        pad = kernel_size // 2
        self.conv = TropicalConv2d(in_channels, out_channels, kernel_size,
                                   padding=pad, mode=mode, use_soft=use_soft, tau=tau)
        self.norm = TropicalLayerNorm2d(out_channels)
        self.leak_shift = leak_shift
        self.pool = TropicalMaxPool2d(2) if pool else None

    def set_tau(self, tau: float) -> None:
        self.conv.set_tau(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = tropical_leaky_relu(x, self.leak_shift)
        if self.pool is not None:
            x = self.pool(x)
        return x


class MorphOpenClose2d(nn.Module):
    """Morphological opening / closing: a composition of erosion and dilation convs.

    ``opening``  = dilation(erosion(x))  (removes small bright features)
    ``closing``  = erosion(dilation(x))  (fills small dark gaps)

    Two channel-preserving :class:`TropicalConv2d` with the same kernel size,
    multiplier-free. Classic morphology made trainable.
    """

    def __init__(self, channels: int, kernel_size: int = 3, op: str = "opening",
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        if op not in ("opening", "closing"):
            raise ValueError(f"op must be 'opening' or 'closing', got {op!r}")
        self.op = op
        pad = kernel_size // 2
        first, second = (("erosion", "dilation") if op == "opening"
                         else ("dilation", "erosion"))
        self.conv1 = TropicalConv2d(channels, channels, kernel_size, padding=pad,
                                    mode=first, use_soft=use_soft, tau=tau)
        self.conv2 = TropicalConv2d(channels, channels, kernel_size, padding=pad,
                                    mode=second, use_soft=use_soft, tau=tau)

    def set_tau(self, tau: float) -> None:
        self.conv1.set_tau(tau)
        self.conv2.set_tau(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))

MorphConv1d = DepthwiseMorphConv1d
