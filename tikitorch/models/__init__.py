"""tikitorch.models — ready-to-use tropical architectures.

Architectures are organized into focused submodules (:mod:`mlp`, :mod:`morphssm`,
:mod:`transformer`, :mod:`cnn`, and :mod:`forward_forward`) and re-exported here.
"""
from __future__ import annotations

from ._common import (
    _accumulate_morph_conv_cost,
    _accumulate_projection_cost,
    _default_compute_loss,
    _is_power_of_two_scalar,
    _make_head,
    _make_input_proj,
    _validate_task_type,
    classification_loss,
)
from .cnn import TropicalCNN
from .forward_forward import DyadicForwardForward, TropicalForwardForward
from .mlp import MorphMLP, TropicalMLP
from .morphssm import MorphSSM, TropicalSequenceModel
from .transformer import MoTE, MoTEModel, TropicalTransformer

__all__ = [
    "TropicalMLP",
    "TropicalSequenceModel",
    "MorphSSM",
    "MorphMLP",
    "TropicalCNN",
    "TropicalTransformer",
    "MoTEModel",
    "MoTE",
    "TropicalForwardForward",
    "DyadicForwardForward",
    "classification_loss",
]
