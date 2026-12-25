"""Versioned JSON schema for Circuitropy circuit documents.

Version history
---------------
0 (pre-fanout)
    Bare overview whose nodes carry a single top-level ``op`` and encode
    inversion in the second element of each ``fanin`` pair
    (``[source_id, invert]``). Predates multi-output ``fanout`` entries.
1 (legacy)
    Bare overview ``{file_name, pis, pos, nodes}`` with no envelope; nodes
    have ``fanout`` lists and ``fanin`` pairs of ``[source_id, output_index]``.
2 (current)
    Adds ``schema``, ``schema_version``, ``network_type`` and ``metadata`` at
    the top level. The overview keys stay flat so the bundled Rust binaries
    (which ignore unknown JSON keys) keep reading the same files.

The validation implemented here mirrors the structural checks performed by the
Rust simulator (unique IDs, reference resolution, fanout output indexes, operand
counts, level monotonicity and support coverage) so problems can be caught in
Python before a simulation is launched.
"""

from __future__ import annotations

import json
import os
from typing import Any, cast

from .types import CircuitDocument, OverviewDict

SCHEMA_NAME = "circuitropy.circuit"
SCHEMA_VERSION = 2
DEFAULT_NETWORK_TYPE = "generic-combinational"

WIRE_OP = "-"
SUPPORTED_OPS = frozenset({"&", "|", "^", "M", WIRE_OP})
MAX_GATE_ARITY = 28

_OVERVIEW_KEYS = ("file_name", "pis", "pos", "nodes")
_NODE_KEYS = ("id", "fanin", "fanout", "level", "suport")


class SchemaError(ValueError):
    """Raised when a circuit document fails schema validation.

    ``errors`` holds every individual problem found, so callers can report
    all of them at once instead of fixing one issue per run.
    """

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(
            "Circuit document failed schema validation:\n"
            + "\n".join(f"  - {error}" for error in errors)
        )


def _is_int(value: object) -> bool:
    """True for an integer. JSON ``true`` is not one, though ``bool`` is in Python."""
    return isinstance(value, int) and not isinstance(value, bool)


def _non_ints(values: Any) -> list[Any]:
    """The items of ``values`` that are not integers."""
    return [value for value in values if not _is_int(value)]


def _plainly_typed(node: Any) -> bool:
    """Quick test that passes every well-typed node, so large circuits stay fast.

    A False answer is not an error: the node then gets a value-by-value check.
    """
    numbers = [node["id"], node["level"], *node["suport"]]
    for ref in node["fanin"]:
        if type(ref) is not list:
            return False
        numbers += ref
    for entry in node["fanout"]:
        if type(entry) is not dict or type(entry.get("op")) is not str:
            return False
        inputs, inverts = entry.get("input"), entry.get("invert")
        if type(inputs) is not list or type(inverts) is not list:
            return False
        numbers += inputs
        numbers += inverts
    return set(map(type, numbers)) == {int}


def detect_version(document: dict[str, Any]) -> int:
    """Return the schema version of a document (legacy documents are 0 or 1)."""

    if "schema" not in document and "schema_version" not in document:
        nodes = document.get("nodes")
        if isinstance(nodes, list) and any(
            isinstance(node, dict) and "op" in node and "fanout" not in node
            for node in nodes
        ):
            return 0
        return 1
    version = document.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise SchemaError([f"schema_version must be an integer (got {version!r})"])
    return version


def make_document(
    overview: OverviewDict,
    *,
    network_type: str = DEFAULT_NETWORK_TYPE,
    metadata: dict[str, Any] | None = None,
) -> CircuitDocument:
    """Wrap a bare overview in the current (version 2) envelope."""

    document: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "network_type": network_type,
        "metadata": dict(metadata) if metadata else {},
    }
    for key in _OVERVIEW_KEYS:
        document[key] = overview[key]  # type: ignore[literal-required]
    return cast(CircuitDocument, document)


def upgrade_document(document: dict[str, Any]) -> CircuitDocument:
    """Upgrade any known schema version to the current one.

    Version 0 nodes are first converted to ``fanout`` lists, and legacy
    (version 0 and 1) documents are then wrapped in the version 2 envelope.
    Already-current documents are returned as a shallow copy. Unknown newer
    versions raise :class:`SchemaError`.
    """

    version = detect_version(document)
    if version == 0:
        document = _upgrade_v0_overview(document)
        version = 1
    if version == 1:
        errors = _validate_overview_shape(document)
        if errors:
            raise SchemaError(errors)
        return make_document(cast(OverviewDict, document))
    if version == SCHEMA_VERSION:
        name = document.get("schema")
        if name != SCHEMA_NAME:
            raise SchemaError(
                [f"schema must be {SCHEMA_NAME!r} (got {name!r})"]
            )
        upgraded = dict(document)
        upgraded.setdefault("network_type", DEFAULT_NETWORK_TYPE)
        upgraded.setdefault("metadata", {})
        return cast(CircuitDocument, upgraded)
    raise SchemaError(
        [
            f"Unsupported schema_version {version}. "
            f"This library understands versions 0..{SCHEMA_VERSION}."
        ]
    )


def extract_overview(document: dict[str, Any]) -> OverviewDict:
    """Return the bare overview stored in a (possibly enveloped) document."""

    upgraded = upgrade_document(document)
    overview = {key: upgraded[key] for key in _OVERVIEW_KEYS}  # type: ignore[literal-required]
    return cast(OverviewDict, overview)


def load_document(path: str | os.PathLike[str]) -> CircuitDocument:
    """Read a JSON file, upgrade it to the current schema and validate it."""

    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise SchemaError(["Top-level JSON value must be an object"])
    document = upgrade_document(raw)
    validate_document(dict(document))
    return document


def validate_document(document: dict[str, Any]) -> None:
    """Validate a circuit document, raising :class:`SchemaError` on problems."""

    errors = collect_errors(document)
    if errors:
        raise SchemaError(errors)


def collect_errors(document: dict[str, Any]) -> list[str]:
    """Return every schema problem found in a document (empty list if valid).

    Accepts both legacy (bare overview) and current (enveloped) documents.
    """

    if not isinstance(document, dict):
        return ["Top-level JSON value must be an object"]
    errors: list[str] = []
    version = None
    try:
        version = detect_version(document)
    except SchemaError as exc:
        errors.extend(exc.errors)

    if version == 0:
        try:
            document = _upgrade_v0_overview(document)
        except SchemaError as exc:
            return errors + exc.errors

    if version == SCHEMA_VERSION:
        if document.get("schema") != SCHEMA_NAME:
            errors.append(
                f"schema must be {SCHEMA_NAME!r} (got {document.get('schema')!r})"
            )
        network_type = document.get("network_type", DEFAULT_NETWORK_TYPE)
        if not isinstance(network_type, str):
            errors.append("network_type must be a string")
        metadata = document.get("metadata", {})
        if not isinstance(metadata, dict):
            errors.append("metadata must be an object")
    elif version not in (0, 1, None):
        errors.append(
            f"Unsupported schema_version {version}. "
            f"This library understands versions 0..{SCHEMA_VERSION}."
        )

    errors.extend(_validate_overview_shape(document))
    if errors:
        return errors
    # The checks below hash and compare these values, so their types come first.
    errors.extend(_validate_overview_types(cast(OverviewDict, document)))
    if errors:
        return errors
    errors.extend(_validate_overview_semantics(cast(OverviewDict, document)))
    return errors


def _upgrade_v0_overview(document: dict[str, Any]) -> dict[str, Any]:
    """Convert pre-fanout (version 0) nodes to the fanout representation.

    Version 0 nodes look like ``{"id", "op", "fanin": [[source, invert], ...],
    "level", "suport"}``. The conversion deduplicates sources into
    ``fanin: [[source, 0], ...]`` and moves op/inversions into a single
    ``fanout`` entry, matching what the Verilog importer produces.
    """

    upgraded = dict(document)
    nodes = []
    if not isinstance(document.get("nodes", []), list):
        return upgraded  # The shape check reports it.
    for position, node in enumerate(document.get("nodes", [])):
        if not isinstance(node, dict) or "fanout" in node or "op" not in node:
            nodes.append(node)
            continue
        fanin = node.get("fanin", [])
        if not isinstance(fanin, list) or not all(
            isinstance(ref, (list, tuple))
            and len(ref) == 2
            and _is_int(ref[0])
            and isinstance(ref[1], int)  # true/false have always been accepted here
            for ref in fanin
        ):
            raise SchemaError(
                [f"nodes[{position}]: fanin must be a list of [source_id, invert] integer pairs"]
            )
        fanin_refs: list[list[int]] = []
        ref_to_index: dict[int, int] = {}
        inputs: list[int] = []
        inverts: list[int] = []
        for source_id, invert in fanin:
            index = ref_to_index.get(source_id)
            if index is None:
                index = len(fanin_refs)
                ref_to_index[source_id] = index
                fanin_refs.append([source_id, 0])
            inputs.append(index)
            inverts.append(int(invert))
        converted = {
            key: value for key, value in node.items() if key not in ("op", "fanin")
        }
        converted["fanin"] = fanin_refs
        converted["fanout"] = [
            {"input": inputs, "invert": inverts, "op": node["op"]}
        ]
        nodes.append(converted)
    upgraded["nodes"] = nodes
    return upgraded


def _validate_overview_shape(document: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in _OVERVIEW_KEYS:
        if key not in document:
            errors.append(f"Missing required key {key!r}")
    if errors:
        return errors

    if not isinstance(document["file_name"], str):
        errors.append("file_name must be a string")
    for key in ("pis", "pos"):
        value = document[key]
        if not isinstance(value, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        ):
            errors.append(f"{key} must be a list of integers")
    nodes = document["nodes"]
    if not isinstance(nodes, list):
        errors.append("nodes must be a list")
        return errors

    for position, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append(f"nodes[{position}] must be an object")
            continue
        for key in _NODE_KEYS:
            if key not in node:
                errors.append(f"nodes[{position}] is missing required key {key!r}")
        for key in ("fanin", "fanout", "suport"):
            if key in node and not isinstance(node[key], list):
                errors.append(f"nodes[{position}]: {key} must be a list")
    return errors


def _validate_overview_types(overview: OverviewDict) -> list[str]:
    """Wrong value types inside nodes of an otherwise well-shaped overview.

    Wrong containers (a fanin that is not a pair, an entry that is not an
    object) are left to the semantic checks, which cope with them.
    """
    errors: list[str] = []

    def report(position: int, message: str, value: object) -> None:
        errors.append(f"nodes[{position}]: {message} (got {value!r})")

    for position, node in enumerate(overview["nodes"]):
        if _plainly_typed(node):
            continue
        if not _is_int(node["id"]):
            report(position, "id must be an integer", node["id"])
        if not _is_int(node["level"]):
            report(position, "level must be an integer >= 1", node["level"])
        for value in _non_ints(node["suport"]):
            report(position, "suport entries must be integers", value)
        for ref in node["fanin"]:
            if isinstance(ref, (list, tuple)) and len(ref) == 2 and _non_ints(ref):
                report(position, "fanin entries must hold integers", ref)
        for entry in node["fanout"]:
            if not isinstance(entry, dict):
                continue
            if not isinstance(entry.get("op"), str):
                report(position, "unsupported op", entry.get("op"))
            inputs, inverts = entry.get("input"), entry.get("invert")
            if isinstance(inputs, list):
                for value in _non_ints(inputs):
                    report(position, "input indexes must be integers", value)
            if isinstance(inverts, list):
                for value in _non_ints(inverts):
                    report(position, "invert flags must be 0 or 1", value)
    return errors


def _validate_overview_semantics(overview: OverviewDict) -> list[str]:
    errors: list[str] = []
    pis = overview["pis"]
    pos = overview["pos"]
    nodes = overview["nodes"]

    pi_set = set(pis)
    if len(pi_set) != len(pis):
        errors.append("pis contains duplicated IDs")

    node_ids: set[int] = set()
    fanout_counts: dict[int, int] = {}
    node_levels: dict[int, int] = {}
    supports: dict[int, set[int]] = {pi: {pi} for pi in pi_set}
    for position, node in enumerate(nodes):
        node_id = node["id"]
        label = f"nodes[{position}] (id={node_id})"
        if node_id in node_ids:
            errors.append(f"{label}: duplicated node ID")
        node_ids.add(node_id)
        if node_id in pi_set:
            errors.append(f"{label}: node ID collides with a primary input ID")
        fanout_counts[node_id] = len(node["fanout"])
        node_levels[node_id] = node["level"]
        supports[node_id] = set(node["suport"])

    known_ids = pi_set | node_ids

    for position, node in enumerate(nodes):
        node_id = node["id"]
        label = f"nodes[{position}] (id={node_id})"
        fanin = node["fanin"]
        level = node["level"]
        support = supports[node_id]

        if not isinstance(level, int) or level < 1:
            errors.append(f"{label}: level must be an integer >= 1 (got {level!r})")

        for ref_index, ref in enumerate(fanin):
            if not isinstance(ref, (list, tuple)) or len(ref) != 2:
                errors.append(
                    f"{label}: fanin[{ref_index}] must be a [source_id, output_index] pair"
                )
                continue
            source_id, output_index = ref
            if source_id not in known_ids:
                errors.append(
                    f"{label}: fanin[{ref_index}] references unknown signal {source_id}"
                )
                continue
            if source_id in pi_set:
                if output_index != 0:
                    errors.append(
                        f"{label}: fanin[{ref_index}] uses output {output_index} "
                        "of a primary input (primary inputs only expose output 0)"
                    )
            else:
                available = fanout_counts.get(source_id, 0)
                if not 0 <= output_index < available:
                    errors.append(
                        f"{label}: fanin[{ref_index}] uses output {output_index} "
                        f"of node {source_id}, which has {available} output(s)"
                    )
                source_level = node_levels.get(source_id)
                if (
                    isinstance(level, int)
                    and source_level is not None
                    and level <= source_level
                ):
                    errors.append(
                        f"{label}: level {level} is not greater than the level "
                        f"{source_level} of its fanin node {source_id}"
                    )
            missing = supports[source_id] - support
            if missing:
                errors.append(
                    f"{label}: suport does not contain {sorted(missing)}, which "
                    f"fanin[{ref_index}] depends on"
                )

        if not node["fanout"]:
            errors.append(f"{label}: fanout must have at least one output")
        for field, entries in (("fanin", node["fanin"]), ("fanout", node["fanout"])):
            if len(entries) > MAX_GATE_ARITY:
                errors.append(f"{label}: {field} exceeds the maximum gate arity {MAX_GATE_ARITY}")
        for fanout_index, entry in enumerate(node["fanout"]):
            entry_label = f"{label}: fanout[{fanout_index}]"
            if not isinstance(entry, dict):
                errors.append(f"{entry_label} must be an object")
                continue
            op = entry.get("op")
            inputs = entry.get("input")
            inverts = entry.get("invert")
            if op not in SUPPORTED_OPS:
                errors.append(
                    f"{entry_label}: unsupported op {op!r} "
                    f"(supported: {', '.join(sorted(SUPPORTED_OPS))})"
                )
            if not isinstance(inputs, list) or not isinstance(inverts, list):
                errors.append(f"{entry_label}: input and invert must be lists")
                continue
            if len(inputs) != len(inverts):
                errors.append(
                    f"{entry_label}: input ({len(inputs)}) and invert "
                    f"({len(inverts)}) must have the same length"
                )
            if not inputs:
                errors.append(f"{entry_label}: must have at least one input")
            elif op == WIRE_OP and len(inputs) != 1:
                errors.append(f"{entry_label}: a wire takes exactly one input")
            elif op == "M" and len(inputs) % 2 == 0:
                errors.append(f"{entry_label}: a majority takes an odd number of inputs")
            if any(flag not in (0, 1) for flag in inverts):
                errors.append(f"{entry_label}: invert flags must be 0 or 1")
            for input_index in inputs:
                if not isinstance(input_index, int) or not 0 <= input_index < len(fanin):
                    errors.append(
                        f"{entry_label}: input index {input_index!r} is out of "
                        f"range for a fanin of size {len(fanin)}"
                    )

        if len(support) != len(node["suport"]):
            errors.append(f"{label}: suport contains duplicated IDs")
        for support_id in node["suport"]:
            if support_id not in pi_set:
                errors.append(
                    f"{label}: suport entry {support_id} is not a primary input ID"
                )

    for po_index, po in enumerate(pos):
        if po not in known_ids:
            errors.append(f"pos[{po_index}] references unknown signal {po}")

    return errors


__all__ = [
    "DEFAULT_NETWORK_TYPE",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "SUPPORTED_OPS",
    "SchemaError",
    "collect_errors",
    "detect_version",
    "extract_overview",
    "load_document",
    "make_document",
    "upgrade_document",
    "validate_document",
]
