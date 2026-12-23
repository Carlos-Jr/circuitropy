"""Binary names follow the operating system."""

import pytest

from circuitropy._platform import executable_name


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("win32", "circuit_sim.exe"), ("linux", "circuit_sim"), ("darwin", "circuit_sim")],
)
def test_executable_name(monkeypatch: pytest.MonkeyPatch, platform: str, expected: str) -> None:
    monkeypatch.setattr("sys.platform", platform)
    assert executable_name("circuit_sim") == expected
