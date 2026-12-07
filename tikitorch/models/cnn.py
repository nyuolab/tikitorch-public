"""Morphological 2D CNN architecture."""
from __future__ import annotations

import torch
import torch.nn as nn

from tikitorch.backend import FpgaAccelerable
from tikitorch.nn import (
    MorphConvBlock,
    TropicalAdaptiveMaxPool2d,
    TropicalGlobalMaxPool,
)
from ._common import _default_compute_loss, _make_head, _validate_task_type

__all__ = ["TropicalCNN"]


class TropicalCNN(FpgaAccelerable, nn.Module):
    """A morphological CNN with max-pooling and a configurable output head.

    With ``head_type="tropical"`` its main hard operators have compare/add/shift
    formulations; ``head_type="linear"`` is an ordinary dense boundary. The
    structural auditor can reject registered dense modules, but it does not prove
    the whole forward, backward, optimizer, or synthesized resource use. Audit the
    exact recipe and bind physical wording to its build reports.

    Args:
        in_channels: input image channels (1 for MNIST, 3 for CIFAR).
        num_classes: number of output classes.
        channels (tuple[int, ...]): width of each conv stage (one
            ``MorphConvBlock`` per entry).
        kernel_size: square kernel size for every conv.
        mode: base semiring of the first conv block; with ``alternate=True`` the
            blocks alternate ``dilation``/``erosion`` (opening/closing structure,
            which is markedly more expressive than an all-dilation stack).
        alternate: alternate dilation/erosion across blocks (default True).
        pool_grid: spatial size the final feature map is adaptive-max-pooled to
            before the head. ``g>1`` keeps coarse spatial layout (important for
            digits/objects) by flattening a ``g x g`` grid; ``g=1`` is a pure
            global max-pool (location-invariant). Default 4.
        head_type: ``"tropical"`` (default, a compositional dilation-erosion
            projection) or
            ``"linear"`` (standard ``nn.Linear`` head, the declared DSP boundary).
        task_type: ``"classification"`` only.
    """

    def __init__(self, *, in_channels: int = 1, num_classes: int = 10,
                 channels=(16, 32, 64), kernel_size: int = 3, mode: str = "dilation",
                 alternate: bool = True, pool_grid: int = 4,
                 head_type: str = "tropical", task_type: str = "classification",
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        if task_type != "classification":
            raise ValueError("TropicalCNN supports task_type='classification' only")
        if head_type not in ("tropical", "linear"):
            raise ValueError(
                f"head_type must be 'tropical' or 'linear', got {head_type!r}"
            )
        self.task_type = _validate_task_type(task_type)
        self.num_classes = num_classes
        self.head_type = head_type
        self.pool_grid = pool_grid

        blocks = []
        c_in = in_channels
        other = "erosion" if mode == "dilation" else "dilation"
        for i, c_out in enumerate(channels):
            block_mode = mode if (not alternate or i % 2 == 0) else other
            blocks.append(MorphConvBlock(c_in, c_out, kernel_size, mode=block_mode,
                                         pool=True, use_soft=use_soft, tau=tau))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        if pool_grid > 1:
            self.spatial_pool = TropicalAdaptiveMaxPool2d((pool_grid, pool_grid))
            head_in = c_in * pool_grid * pool_grid
        else:
            self.spatial_pool = TropicalGlobalMaxPool()
            head_in = c_in
        # Closed top-k tropical head by default (best closed head in the sweep);
        # "linear" is the declared DSP boundary.
        self.head = _make_head(head_type, head_in, num_classes)

    def set_tau(self, tau: float) -> None:
        """Anneal every conv block's (and the head's) soft temperature -> hard at 0."""
        for block in self.blocks:
            block.set_tau(tau)
        if hasattr(self.head, "set_tau"):
            self.head.set_tau(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()
        if x.dim() == 3:                       # (B, H, W) -> (B, 1, H, W)
            x = x.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = self.spatial_pool(x)               # (B, C, g, g) or (B, C) if g==1
        if x.dim() == 4:
            x = x.flatten(1)                   # (B, C*g*g) — keeps coarse layout
        return self.head(x)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _default_compute_loss(self, x, y)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
