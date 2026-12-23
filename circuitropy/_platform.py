"""Differences between operating systems and between installations."""

import sys
from collections.abc import Sequence
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent

_GETTING_STARTED = (
    "https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/getting-started.md"
)


def executable_name(name: str) -> str:
    """File name Cargo gives the binary ``name`` on this system."""
    return f"{name}.exe" if sys.platform == "win32" else name


def binary_path(
    name: str,
    crate: str,
    profiles: Sequence[str] = ("release",),
    package: Path = _PACKAGE,
) -> Path:
    """Where the binary ``name`` of the Rust crate ``crate`` is expected.

    A build in the source tree wins over the copy shipped in the wheel, so that
    a developer's rebuild is never shadowed by an installed one. When neither
    exists, the answer is the source tree path, which is where a build puts it.
    """
    built = [package / crate / "target" / profile / executable_name(name) for profile in profiles]
    for candidate in (*built, package / "bin" / executable_name(name)):
        if candidate.is_file():
            return candidate
    return built[0]


def build_hint(crate: str, package: Path = _PACKAGE) -> str:
    """How to get the binary of ``crate``, for "not found" messages."""
    if (package / crate / "Cargo.toml").is_file():
        return f"Build it with: cd circuitropy/{crate} && cargo build --release"
    # An installed package has no crate directory to run cargo in.
    return (
        "This installation has no Rust sources: build from a clone of the repository, "
        f"see {_GETTING_STARTED}"
    )
