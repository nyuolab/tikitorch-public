"""Sign-, shift-, counter-, and adaptive optimizer variants for tropical models.

An optimizer name does not close a training recipe: audit the exact constructor
options with the actual model, loss, reverse rule, and inputs.
"""
from __future__ import annotations

from .adaptive import (
    CountAgreementSGD,
    ExponentEMAAdam,
    FrexpMagnitudeSGD,
    PerLayerStepSGD,
    TropicalAdam,
    TropicalLion,
)
from .fixed_point import fixed_point_ef_step
from .sign import (
    EFTropicalSGD,
    PureTropicalSGD,
    SignSGD,
    TropicalSGD,
    _arshift,
    _pow2_table,
)

__all__ = [
    "SignSGD",
    "TropicalSGD",
    "PureTropicalSGD",
    "TropicalLion",
    "TropicalAdam",
    "FrexpMagnitudeSGD",
    "CountAgreementSGD",
    "ExponentEMAAdam",
    "PerLayerStepSGD",
    "EFTropicalSGD",
    "fixed_point_ef_step",
]
