"""Dispatch optimization methods for Circuitropy overview circuits."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from .entropy_state import clear_saved_entropy
from .generate_overview import _state_overview
from .optimization_methods import (
    DEPTH_ORIENTED,
    ENERGY_ORIENTED,
    MAJORITY,
    apply_depth_oriented,
    apply_energy_oriented,
    apply_majority,
)
from .optimization_methods.eo_do_rs_bridge import RustBinaryUnavailable, run_transform
from .update_entropy import _energy_by_gate, _simulate_per_gate

Overview = dict[str, Any]
Transformation = Callable[[Overview], Overview]

_ENV_BACKEND = "CIRCUITROPY_EODO_BACKEND"


def _normalize_method(method: object) -> str:
    """Return a registry key from a public constant or string-like enum value."""

    if isinstance(method, str):
        normalized = method
    else:
        value = getattr(method, "value", None)
        if not isinstance(value, str):
            raise ValueError(
                "method must be a registered string constant, such as DEPTH_ORIENTED"
            )
        normalized = value
    return normalized.strip().lower()


def _majority(
    overview: Overview,
    *,
    max_inputs: int = 3,
    xor: bool = True,
    objective: str = "energy",
    gpu: bool | None = None,
) -> Overview:
    """Majority recognition with energies measured by the simulator."""
    return apply_majority(
        overview,
        max_inputs=max_inputs,
        xor=xor,
        objective=objective,
        energies=lambda augmented: _energy_by_gate(_simulate_per_gate(augmented, gpu)),
    )


METHOD_REGISTRY: dict[str, Transformation] = {
    DEPTH_ORIENTED: apply_depth_oriented,
    ENERGY_ORIENTED: apply_energy_oriented,
    MAJORITY: _majority,
}

# The options of the methods that take any.
_METHOD_OPTIONS: dict[str, frozenset[str]] = {
    MAJORITY: frozenset({"max_inputs", "xor", "objective", "gpu"}),
}


def _check_option_names(method_key: str, options: dict[str, Any]) -> None:
    unknown = options.keys() - _METHOD_OPTIONS.get(method_key, frozenset())
    if unknown:
        raise TypeError(
            f"Method {method_key!r} does not accept the option(s): {', '.join(sorted(unknown))}"
        )


def _resolve_backend() -> str:
    raw = os.environ.get(_ENV_BACKEND, "auto").strip().lower()
    if raw not in {"auto", "rust", "python"}:
        raise ValueError(
            f"{_ENV_BACKEND} must be one of 'auto', 'rust', 'python' (got {raw!r})"
        )
    return raw


def _transform_overview(method_key: str, overview: Overview) -> Overview:
    """Run the requested EO/DO transformation via Rust when possible."""

    backend = _resolve_backend()

    if backend in {"auto", "rust"}:
        try:
            return run_transform(overview, method_key)
        except RustBinaryUnavailable as exc:
            if backend == "rust":
                raise RuntimeError(
                    f"{_ENV_BACKEND}=rust but Rust binary is unavailable: {exc}"
                ) from exc
            warnings.warn(
                f"eo_do_rs binary not available, falling back to Python implementation: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    # The Python implementation rewires the overview it is given.
    return METHOD_REGISTRY[method_key](deepcopy(overview))


def apply(self, method: object, **options: Any):
    """Rewire this circuit with a registered optimization method and return it.

    ``method`` is ``DEPTH_ORIENTED``, ``ENERGY_ORIENTED`` or ``MAJORITY``. Only
    the last one takes options: ``max_inputs`` (3, 5 or 7), ``xor``,
    ``objective`` (``"energy"`` or ``"gates"``) and ``gpu``, as in
    ``update_entropy``. Any previously computed entropy is discarded. Use
    ``circuit.copy().apply(...)`` to keep the original.
    """

    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before apply()."
        )

    method_key = _normalize_method(method)
    if method_key not in METHOD_REGISTRY:
        available = ", ".join(sorted(METHOD_REGISTRY))
        raise ValueError(
            f"Unknown apply method {method!r}. Available methods: {available}"
        )

    _check_option_names(method_key, options)

    if method_key == MAJORITY:
        transformed = _majority(_state_overview(self), **options)
    else:
        transformed = _transform_overview(method_key, _state_overview(self))

    self.file_name = str(transformed["file_name"])
    self.pi = list(transformed["pis"])
    self.po = list(transformed["pos"])
    self.node = list(transformed["nodes"])
    self.entropy = None
    clear_saved_entropy(self)
    return self


__all__ = [
    "DEPTH_ORIENTED",
    "ENERGY_ORIENTED",
    "MAJORITY",
    "METHOD_REGISTRY",
    "apply",
]
