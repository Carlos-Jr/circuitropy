"""Typed views of the Circuitropy circuit structures.

The runtime representation remains plain ``dict``/``list`` (JSON-shaped), so
these ``TypedDict`` definitions add static checking without changing behavior.
"""

from __future__ import annotations

from typing import Any, TypedDict


class FanoutEntryDict(TypedDict):
    """One output function computed by a node."""

    input: list[int]
    invert: list[int]
    op: str


class NodeDict(TypedDict):
    """A gate in the overview DAG."""

    id: int
    fanin: list[list[int]]
    fanout: list[FanoutEntryDict]
    level: int
    suport: list[int]


class OverviewDict(TypedDict):
    """Bare circuit overview (legacy schema version 1)."""

    file_name: str
    pis: list[int]
    pos: list[int]
    nodes: list[NodeDict]


class CircuitDocument(OverviewDict, total=False):
    """Versioned circuit document (schema version 2).

    Flat envelope: the overview keys stay at the top level so external
    consumers (e.g. the bundled Rust simulators) keep working unchanged.
    """

    schema: str
    schema_version: int
    network_type: str
    metadata: dict[str, Any]


__all__ = [
    "CircuitDocument",
    "FanoutEntryDict",
    "NodeDict",
    "OverviewDict",
]
