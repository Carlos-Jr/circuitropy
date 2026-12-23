import os
import subprocess

import pytest

from circuitropy.iron_server import _BINARY


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--output-dir",
        action="store",
        default=None,
        help="Directory to save output images. Defaults to a temporary directory.",
    )


@pytest.fixture
def output_dir(request: pytest.FixtureRequest, tmp_path):
    custom = request.config.getoption("--output-dir")
    if custom:
        from pathlib import Path
        d = Path(custom)
        d.mkdir(parents=True, exist_ok=True)
        return d
    return tmp_path


@pytest.fixture(scope="session")
def gpu_adapter() -> None:
    """Skip unless the simulator has an adapter for ``gpu=True``.

    A software rasterizer counts: its results must be the same. With
    ``CIRCUIT_SIM_REQUIRE_GPU`` set, a missing adapter fails instead.
    """
    if not adapters() and not os.environ.get("CIRCUIT_SIM_REQUIRE_GPU"):
        pytest.skip("no video adapter, not even a software one")


def adapters() -> list[str]:
    """Adapter lines ``circuit_sim`` would choose from, ``CIRCUIT_SIM_GPU_DEVICE`` applied."""
    if not _BINARY.exists():
        return []
    listing = subprocess.run(
        [str(_BINARY), "devices"], capture_output=True, text=True, encoding="utf-8", check=False
    ).stdout
    wanted = os.environ.get("CIRCUIT_SIM_GPU_DEVICE", "").lower()
    return [
        line.strip()
        for line in listing.splitlines()
        if line.lstrip().startswith("[") and wanted in line.split(" [")[0].lower()
    ]
