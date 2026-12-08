"""tikitorch.nn — tropical-semiring neural-network layers (a la ``torch.nn``).

Layers are organized into focused submodules (:mod:`linear`, :mod:`conv`,
:mod:`attention`, :mod:`norm`, :mod:`activations`, :mod:`sequence`, and
:mod:`predictive_coding`) and re-exported here for PyTorch-idiomatic imports.
"""
from __future__ import annotations

from ._dispatch import (
    _MAXPLUS_CHUNK_ELEMS,
    _chunked_linear,
    _dispatch_tropical_op,
    _tropical_dispatch_device,
    _uses_reference_tropical_op,
)
from .activations import (
    TropicalCrossEntropyLoss,
    TropicalDropout,
    TropicalHardtanh,
    TropicalLeakyReLU,
    TropicalPerceptronLoss,
    TropicalReLU,
    TropicalScale,
)
from .attention import (
    FlashTropicalAttention,
    MoTEBlock,
    TropicalAttention,
    TropicalRouter,
    TropicalShiftAttention,
    TropicalTransformerBlock,
    _AGG_VARIANTS,
    _SCORE_VARIANTS,
    _tropical_aggregate,
    _tropical_score,
)
from .conv import (
    DepthwiseMorphConv1d,
    MorphConv1d,
    MorphConvBlock,
    MorphOpenClose2d,
    MorphSSMLayer,
    MultiScaleMorphConv1d,
    TropicalAdaptiveMaxPool2d,
    TropicalConv2d,
    TropicalGlobalMaxPool,
    TropicalMaxPool2d,
    TropicalMinPool2d,
)
from .linear import (
    AdderLinear,
    CompositionalTropicalProjection,
    DilationErosionPerceptron,
    DyadicLinear,
    DyadicTropicalProjection,
    MaxPlusMin,
    TropicalDilation,
    TropicalDilationModule,
    TropicalLinear,
    TropicalLinearModule,
    TropicalProjection,
    TropicalSoftMax,
    TropicalSoftMin,
    TropicalTopK,
    TropicalTopKModule,
    dyadic_quantize,
)
from .norm import (
    BatchShift,
    TropicalBatchShift,
    TropicalLayerNorm,
    TropicalLayerNorm2d,
    TropicalRMSNorm,
    _make_norm,
    _pow2_normalize,
)
from .predictive_coding import (
    DyadicPCNet,
    SparseCodingPC,
    TropicalPCLayer,
    TropicalPCNet,
)
from .sequence import (
    TropicalQuantizedEmbed,
    TropicalRNN,
    TropicalRNNCell,
)

__all__ = [
    "TropicalPCLayer", "TropicalPCNet", "DyadicPCNet", "SparseCodingPC",
    "TropicalSoftMin", "TropicalSoftMax",
    "TropicalLinearModule", "TropicalLinear",
    "TropicalDilationModule", "TropicalDilation",
    "CompositionalTropicalProjection", "TropicalProjection",
    "TropicalTopKModule", "TropicalTopK",
    "TropicalReLU", "TropicalLeakyReLU", "TropicalHardtanh", "TropicalDropout",
    "TropicalCrossEntropyLoss", "TropicalPerceptronLoss",
    "TropicalBatchShift", "BatchShift",
    "DepthwiseMorphConv1d", "MorphConv1d", "MultiScaleMorphConv1d",
    "MorphSSMLayer", "TropicalAttention", "FlashTropicalAttention", "TropicalShiftAttention",
    "TropicalTransformerBlock", "TropicalRouter", "MoTEBlock",
    "TropicalConv2d", "TropicalMaxPool2d", "TropicalMinPool2d",
    "TropicalAdaptiveMaxPool2d", "TropicalGlobalMaxPool",
    "TropicalLayerNorm", "TropicalRMSNorm", "TropicalLayerNorm2d",
    "MorphConvBlock", "TropicalQuantizedEmbed",
    "TropicalScale", "MaxPlusMin", "DilationErosionPerceptron",
    "MorphOpenClose2d", "AdderLinear",
    "dyadic_quantize", "DyadicLinear", "DyadicTropicalProjection",
    "TropicalRNNCell", "TropicalRNN",
]
