"""Binary names follow the operating system, and both installations are found."""

from pathlib import Path

import pytest

from circuitropy._platform import binary_path, build_hint, executable_name


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("win32", "circuit_sim.exe"), ("linux", "circuit_sim"), ("darwin", "circuit_sim")],
)
def test_executable_name(monkeypatch: pytest.MonkeyPatch, platform: str, expected: str) -> None:
    monkeypatch.setattr("sys.platform", platform)
    assert executable_name("circuit_sim") == expected


def _touch(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_source_build_wins_over_packaged_binary(tmp_path: Path) -> None:
    name = executable_name("circuit_sim")
    built = _touch(tmp_path, "crate", "target", "release", name)
    _touch(tmp_path, "bin", name)
    assert binary_path("circuit_sim", "crate", package=tmp_path) == built


def test_packaged_binary_is_used_without_a_source_build(tmp_path: Path) -> None:
    packaged = _touch(tmp_path, "bin", executable_name("circuit_sim"))
    assert binary_path("circuit_sim", "crate", package=tmp_path) == packaged


def test_missing_binary_reports_the_source_tree_path(tmp_path: Path) -> None:
    expected = tmp_path / "crate" / "target" / "release" / executable_name("circuit_sim")
    assert binary_path("circuit_sim", "crate", package=tmp_path) == expected


def test_profiles_are_tried_in_order_before_the_packaged_binary(tmp_path: Path) -> None:
    name = executable_name("eo_do_rs")
    debug = _touch(tmp_path, "crate", "target", "debug", name)
    _touch(tmp_path, "bin", name)
    found = binary_path("eo_do_rs", "crate", profiles=("release", "debug"), package=tmp_path)
    assert found == debug


def test_build_hint_runs_cargo_only_where_the_crate_exists(tmp_path: Path) -> None:
    assert "getting-started.md" in build_hint("crate", package=tmp_path)
    assert "cargo build" not in build_hint("crate", package=tmp_path)
    _touch(tmp_path, "crate", "Cargo.toml")
    assert "cd circuitropy/crate && cargo build --release" in build_hint("crate", package=tmp_path)
