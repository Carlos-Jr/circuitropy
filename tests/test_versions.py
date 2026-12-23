"""Every file that states the version states the same one."""

import re
from pathlib import Path

import pytest

import circuitropy

ROOT = Path(__file__).resolve().parents[1]
CRATES = {"iron_circuit_sim": "circuit_sim", "eo_do_rs": "eo_do_rs"}


def _find(path: str, pattern: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE)
    assert match, f"{path}: no version found"
    return match.group(1)


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("CITATION.cff", r"^version: (\S+)$"),
        ("circuitropy/iron_circuit_sim/README.md", r'"pong":true,"version":"([^"]+)"'),
        *(
            (f"circuitropy/{crate}/Cargo.toml", r'^\[package\][^\[]*?^version = "([^"]+)"')
            for crate in CRATES
        ),
        *(
            (f"circuitropy/{crate}/Cargo.lock", rf'^name = "{name}"\nversion = "([^"]+)"')
            for crate, name in CRATES.items()
        ),
    ],
)
def test_version_matches_the_package(path: str, pattern: str) -> None:
    assert _find(path, pattern) == circuitropy.__version__


def test_changelog_and_citation_agree_on_the_release() -> None:
    date = _find("CITATION.cff", r"^date-released: (\S+)$")
    heading = rf"^## \[{re.escape(circuitropy.__version__)}\] - (\S+)$"
    assert _find("CHANGELOG.md", heading) == date
