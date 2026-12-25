"""JSON (de)serialization of Circuitropy circuits with schema versioning."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any

from . import schema
from .entropy_state import clear_saved_entropy
from .generate_overview import _state_overview
from .types import CircuitDocument


def to_json(
    self,
    output_path: str | os.PathLike[str] | None = None,
    *,
    network_type: str = schema.DEFAULT_NETWORK_TYPE,
    metadata: dict[str, Any] | None = None,
) -> CircuitDocument:
    """Return the circuit as a versioned document, optionally writing it to disk."""

    document = schema.make_document(
        _state_overview(self),
        network_type=network_type,
        metadata=metadata,
    )
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2)
    return deepcopy(document)


def write_json(self, output_path: str | os.PathLike[str]) -> None:
    """Write the circuit as a versioned JSON document: ``to_json`` with the defaults."""

    to_json(self, output_path)


def from_json(cls, source: str | os.PathLike[str] | dict[str, Any]):
    """Build a Circuitropy object from a JSON file path or an in-memory document.

    Accepts both legacy (bare overview) and current (enveloped) documents;
    legacy input is upgraded transparently. The document is validated before
    the object state is populated.
    """

    if isinstance(source, dict):
        document = schema.upgrade_document(source)
        schema.validate_document(dict(document))
    else:
        document = schema.load_document(source)

    instance = cls()
    instance.file_name = str(document["file_name"])
    instance.pi = list(document["pis"])
    instance.po = list(document["pos"])
    instance.node = deepcopy(document["nodes"])
    instance.entropy = None
    clear_saved_entropy(instance)
    return instance


def validate_schema(self, *, raise_on_error: bool = True) -> list[str]:
    """Validate the current circuit state against the schema.

    Returns the list of problems found (empty when valid). With
    ``raise_on_error=True`` (default), raises :class:`~circuitropy.schema.SchemaError`
    instead of returning a non-empty list.
    """

    errors = schema.collect_errors(dict(_state_overview(self)))
    if errors and raise_on_error:
        raise schema.SchemaError(errors)
    return errors


def upgrade_schema(document: dict[str, Any]) -> CircuitDocument:
    """Upgrade a circuit document of any known schema version to the current one."""

    return schema.upgrade_document(document)


__all__ = ["from_json", "to_json", "upgrade_schema", "validate_schema", "write_json"]
