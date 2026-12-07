"""Shared helpers for model construction, hardware cost estimation, and losses."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tikitorch import HardwareCostProfile
from tikitorch.functional import tropical_cross_entropy, tropical_perceptron_loss
from tikitorch.nn import (
    CompositionalTropicalProjection,
    TropicalDilationModule,
    TropicalLinearModule,
    TropicalQuantizedEmbed,
    TropicalTopKModule,
)

def _make_head(head_type: str, in_dim: int, out_dim: int, topk_k: int = 8):
    """Build a classification/LM output head.

    ``"tropical"`` is a :class:`TropicalTopKModule`, a top-k max-plus
    aggregation. ``"linear"`` is a standard ``nn.Linear`` head and therefore an
    ordinary dense boundary. This choice alone does not close a full recipe.
    """
    if head_type == "tropical":
        return TropicalTopKModule(in_dim, out_dim, k=min(topk_k, in_dim))
    if head_type == "linear":
        return nn.Linear(in_dim, out_dim)
    raise ValueError(f"head_type must be 'tropical' or 'linear', got {head_type!r}")


def _make_input_proj(input_type: str, in_dim: int, out_dim: int):
    """Build an input projection (continuous-feature -> d_model).

    ``"tropical"`` is :class:`TropicalQuantizedEmbed` --
    quantize each continuous feature and gather a learned per-bin vector. This is
    the *expressive* closed input: a tropical add-only projection of a scalar is
    rank-degenerate (can shift but not scale), which stalls training, whereas the
    quantize+gather embedding avoids that scalar-rank limitation. Assumes inputs
    in [0, 1] (normalize first). ``"linear"`` is the ``nn.Linear`` boundary. (LM
    models embed tokens with ``nn.Embedding``.)
    """
    if input_type == "tropical":
        return TropicalQuantizedEmbed(in_dim, out_dim, n_bins=32, lo=0.0, hi=1.0)
    if input_type == "linear":
        return nn.Linear(in_dim, out_dim)
    raise ValueError(f"input_type must be 'tropical' or 'linear', got {input_type!r}")


def _accumulate_projection_cost(
    profile: HardwareCostProfile, module: nn.Module, n_items: int
) -> None:
    """Accumulate a projection's cost from the module that will actually run.

    These estimates describe the hard/export implementation.  In particular,
    tropical projections are compare/add networks, quantized embeddings are
    table lookups, and only an ordinary ``nn.Linear`` contributes DSP-bearing
    multiplications.  Keeping this dispatch in one place prevents a tropical
    default head from being accidentally costed as a dense head.
    """
    n_items = int(n_items)
    if isinstance(module, nn.Identity):
        return
    if isinstance(module, nn.Embedding):
        profile.table_lookups += n_items
        profile.backward_table_lookups += n_items
        return
    if isinstance(module, TropicalQuantizedEmbed):
        lookups = n_items * module.in_features
        additions = n_items * module.out_features * max(module.in_features - 1, 0)
        profile.table_lookups += lookups
        profile.backward_table_lookups += lookups
        profile.additions += additions
        profile.backward_additions += additions
        return

    if isinstance(module, TropicalTopKModule):
        combinations = n_items * module.out_features * module.in_features
        reductions = n_items * module.out_features * max(module.k - 1, 0)
        bias_adds = n_items * module.out_features
        comparisons = n_items * module.out_features * max(module.in_features - 1, 0)
        profile.additions += combinations + reductions + bias_adds
        profile.comparisons += comparisons
        profile.backward_additions += combinations + reductions
        return

    if isinstance(module, (TropicalDilationModule, TropicalLinearModule)):
        combinations = n_items * module.out_features * module.in_features
        bias_adds = n_items * module.out_features
        comparisons = n_items * module.out_features * max(module.in_features - 1, 0)
        profile.additions += combinations + bias_adds
        profile.comparisons += comparisons
        profile.backward_additions += combinations
        return

    if isinstance(module, CompositionalTropicalProjection):
        first = n_items * module.d_intermediate * module.in_features
        second = n_items * module.out_features * module.d_intermediate
        bias_adds = n_items * (module.d_intermediate + module.out_features)
        comparisons = n_items * (
            module.d_intermediate * max(module.in_features - 1, 0)
            + module.out_features * max(module.d_intermediate - 1, 0)
        )
        profile.additions += first + second + bias_adds
        profile.comparisons += comparisons
        profile.backward_additions += first + second
        return

    if isinstance(module, nn.Linear):
        macs = n_items * module.in_features * module.out_features
        # DyadicLinear is an nn.Linear subclass whose exported weights are shifts.
        if getattr(module, "_zero_dsp_layer", False):
            profile.additions += macs
            profile.backward_additions += macs
            # The input adjoint is shift/add, but an ordinary autograd weight
            # gradient is an outer product of two arbitrary tensors. Only a
            # specialized sign/local update can remove this training boundary.
            profile.backward_multiplications += macs
        else:
            profile.multiplications += macs
            profile.additions += macs
            profile.backward_multiplications += macs
            profile.backward_additions += macs
        return

    raise TypeError(
        f"no hardware-cost rule for projection module {type(module).__name__}"
    )


def _accumulate_morph_conv_cost(
    profile: HardwareCostProfile, conv: nn.Module, n_items: int
) -> None:
    """Accumulate hard morphological convolution compare/add counts."""
    if hasattr(conv, "convs"):
        for scale in conv.convs:
            _accumulate_morph_conv_cost(profile, scale, n_items)
        profile.comparisons += n_items * conv.channels * max(len(conv.convs) - 1, 0)
        return
    taps = conv.kernel_size * getattr(conv, "group_size", 1)
    outputs = n_items * conv.channels
    profile.additions += outputs * taps
    profile.comparisons += outputs * max(taps - 1, 0)


def _is_power_of_two_scalar(value: float) -> bool:
    """Return whether a finite nonzero scalar is exactly a signed power of two."""
    try:
        mantissa, _ = math.frexp(abs(float(value)))
    except (TypeError, ValueError):
        return False
    return math.isfinite(float(value)) and mantissa == 0.5


_VALID_TASK_TYPES = ("classification", "lm", "regression")


def _validate_task_type(task_type):
    """Validate the ``task_type`` keyword shared by every model.

    Fails fast with a clear message at construction instead of a cryptic error
    deep in a later ``compute_loss``/forward. (Not every model supports all three
    — e.g. ``TropicalCNN`` is classification-only — but every supported value is
    one of these; an unsupported-but-valid value still errors where it's used.)
    """
    if task_type not in _VALID_TASK_TYPES:
        raise ValueError(
            f"task_type must be one of {_VALID_TASK_TYPES}, got {task_type!r}"
        )
    return task_type


def classification_loss(logits: torch.Tensor, y: torch.Tensor,
                        loss_type: str = "cross_entropy") -> torch.Tensor:
    """Dispatch a classification/LM loss by ``loss_type``.

    Selects how the gradient that conditions training is produced, trading
    accuracy against hardware closure:

      * ``"cross_entropy"`` — ``F.cross_entropy`` (real softmax; uses multiplies).
        The float reference ceiling.
      * ``"perceptron"`` — :func:`~tikitorch.functional.tropical_perceptron_loss`,
        the 2-hot gradient used by a documented F2 kernel path.
      * ``"tropical_ce"`` — :func:`~tikitorch.functional.tropical_cross_entropy`
        with a host-side exact softmax. Historical F2 experiments paired this
        conditioning rule with a zero-DSP kernel; that build-specific evidence
        does not certify this Python loss or an arbitrary training recipe.
      * ``"tropical_ce_lut"`` — the same with ``shift_softmax``; this is a
        lookup/shift-oriented conditioning path, not by itself a whole-loop or
        physical closure claim.
    """
    if loss_type == "cross_entropy":
        return F.cross_entropy(logits, y)
    if loss_type == "perceptron":
        return tropical_perceptron_loss(logits, y)
    if loss_type == "tropical_ce":
        return tropical_cross_entropy(logits, y, softmax="exact")
    if loss_type == "tropical_ce_lut":
        # normalize="shift" is the on-chip power-of-2 normalization; the default
        # "exact" uses a host reciprocal, contradicting this label's whole-loop
        # multiplier-free promise. Safe ONLY because TropicalCrossEntropyFn
        # scatters sum(p) (not 1.0) at the target — an unbalanced gradient with
        # sum(p) < 1 collapses sign-trained models (see functional.py and
        # tests/test_functional.py::test_lut_shift_ce_grad_rows_sum_to_zero).
        return tropical_cross_entropy(logits, y, softmax="lut", normalize="shift")
    raise ValueError(
        f"Unknown loss_type {loss_type!r}; expected one of "
        "'cross_entropy', 'perceptron', 'tropical_ce', 'tropical_ce_lut'."
    )


def _default_compute_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Classification/LM loss (dispatched by ``model.loss_type``), MSE for regression.

    The shared default loss body. Used by every model that does
    not override ``compute_loss`` with extra terms. The classification/LM loss is
    selected by ``model.loss_type`` (default ``"cross_entropy"``); set it to
    ``"perceptron"`` for the silicon baseline or ``"tropical_ce"`` /
    ``"tropical_ce_lut"`` for the closure-faithful recovery (see
    :func:`classification_loss`).
    """
    logits = model.forward(x)
    if model.task_type in ("classification", "lm"):
        if logits.dim() == 3:
            logits = logits.reshape(-1, logits.size(-1))
            y = y.reshape(-1)
        return classification_loss(logits, y, getattr(model, "loss_type", "cross_entropy"))
    else:  # regression
        if logits.shape == y.shape:
            return F.mse_loss(logits, y.float())
        return F.mse_loss(logits.squeeze(-1), y.float())
