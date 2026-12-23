"""Optimization methods available through Circuitropy.apply()."""

from .eo_do import (
    DEPTH_ORIENTED,
    ENERGY_ORIENTED,
    apply_depth_oriented,
    apply_energy_oriented,
)
from .majority import MAJORITY, apply_majority

__all__ = [
    "DEPTH_ORIENTED",
    "ENERGY_ORIENTED",
    "MAJORITY",
    "apply_depth_oriented",
    "apply_energy_oriented",
    "apply_majority",
]
