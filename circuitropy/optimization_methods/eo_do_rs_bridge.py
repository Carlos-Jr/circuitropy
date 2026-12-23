"""Bridge that runs the Rust binary eo_do_rs and returns the transformed overview.

The binary reads a JSON overview from stdin, applies the EO/DO transformation and
writes the resulting overview to stdout.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .._platform import binary_path, build_hint

Overview = dict[str, Any]

_ENV_BIN = "CIRCUITROPY_EODO_BIN"


class RustBinaryUnavailable(RuntimeError):
    """Raised when the compiled eo_do_rs binary cannot be located."""


def locate_binary() -> Path:
    """Path of the ``eo_do_rs`` binary, honoring ``CIRCUITROPY_EODO_BIN``."""

    override = os.environ.get(_ENV_BIN)
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise RustBinaryUnavailable(
            f"{_ENV_BIN}={override!r} does not point to an executable file"
        )

    candidate = binary_path("eo_do_rs", "eo_do_rs", profiles=("release", "debug"))
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate

    raise RustBinaryUnavailable(
        f"eo_do_rs binary not found. {build_hint('eo_do_rs')}\n"
        f"Or set {_ENV_BIN}=/path/to/eo_do_rs."
    )


def run_transform(overview: Overview, method: str) -> Overview:
    """Call the Rust binary and return the transformed overview as a Python dict."""

    completed = subprocess.run(
        [str(locate_binary()), "-", "--method", method],
        input=json.dumps(overview),
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"eo_do_rs failed (exit {completed.returncode}): {completed.stderr.strip()}"
        )
    return json.loads(completed.stdout)


__all__ = [
    "RustBinaryUnavailable",
    "locate_binary",
    "run_transform",
]
