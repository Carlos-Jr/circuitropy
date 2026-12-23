"""The simulation gives the same result wherever it runs."""

import math

import pytest

from circuitropy import Circuitropy
from circuitropy.iron_server import _BINARY, IronSimError, shared_server
from circuitropy.passes import OptimizationContext, Pipeline

pytestmark = pytest.mark.skipif(
    not _BINARY.exists(),
    reason=f"circuit_sim binary not found at {_BINARY}",
)


@pytest.fixture
def half_adder() -> Circuitropy:
    return Circuitropy("tests/fixtures/half_adder.v")


@pytest.fixture
def requested_modes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Simulation modes sent to the server, in order."""
    server = shared_server()
    modes: list[str] = []
    simulate = server.simulate

    def spy(overview, mode="auto", **kwargs):
        modes.append(mode)
        # Machines without a video card run these tests too.
        return simulate(overview, mode="cpu" if mode == "gpu" else mode, **kwargs)

    monkeypatch.setattr(server, "simulate", spy)
    return modes


@pytest.mark.parametrize(("gpu", "mode"), [(None, "auto"), (True, "gpu"), (False, "cpu")])
def test_gpu_argument_reaches_the_simulator(
    half_adder: Circuitropy, requested_modes: list[str], gpu: bool | None, mode: str
) -> None:
    half_adder.update_entropy(gpu=gpu)
    half_adder.gate_energies(gpu=gpu)
    half_adder.entropy_by_level(gpu=gpu)
    Pipeline(["eo"]).run(half_adder, OptimizationContext(compute_entropy=True, gpu=gpu))
    assert requested_modes == [mode] * 5


def test_the_gpu_is_chosen_automatically_by_default(
    half_adder: Circuitropy, requested_modes: list[str]
) -> None:
    half_adder.update_entropy()
    half_adder.gate_energies()
    assert requested_modes == ["auto", "auto"]


@pytest.mark.parametrize("chunks", [None, 1, 3])
@pytest.mark.parametrize("server", [True, False])
def test_every_path_gives_the_same_entropy(
    half_adder: Circuitropy,
    monkeypatch: pytest.MonkeyPatch,
    chunks: int | None,
    server: bool,
) -> None:
    expected = half_adder.update_entropy(gpu=False)
    if not server:
        monkeypatch.setenv("CIRCUITROPY_NO_SERVER", "1")

    assert half_adder.update_entropy(chunks=chunks) == expected
    assert half_adder.update_entropy(chunks=chunks, gpu=False) == expected
    try:
        on_gpu = half_adder.update_entropy(chunks=chunks, gpu=True)
    except IronSimError:
        pytest.skip("no usable video card")
    assert on_gpu == expected


def test_saved_partials_do_not_depend_on_where_they_were_computed(
    half_adder: Circuitropy,
) -> None:
    gate = half_adder.node[0]["id"]
    half_adder.update_entropy(chunks=2, save_entropy=True, gpu=False)
    expected = half_adder.energy_in(gate)
    try:
        half_adder.update_entropy(chunks=2, save_entropy=True, gpu=True)
    except IronSimError:
        pytest.skip("no usable video card")
    assert half_adder.energy_in(gate) == expected


def test_requiring_a_missing_gpu_is_an_error_but_auto_is_not(
    half_adder: Circuitropy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIRCUITROPY_NO_SERVER", "1")
    monkeypatch.setenv("CIRCUIT_SIM_GPU_DEVICE", "no such adapter")

    assert math.isclose(half_adder.update_entropy(chunks=2), 3.7548875021634682)
    with pytest.raises(IronSimError):
        half_adder.update_entropy(chunks=2, gpu=True)


def test_wide_gates_need_an_explicit_choice() -> None:
    n = 26
    wide = Circuitropy()
    wide.pi = list(range(n))
    wide.po = [n]
    wide.node = [
        {
            "id": n,
            "fanin": [[pi, 0] for pi in range(n)],
            "fanout": [{"input": list(range(n)), "invert": [0] * n, "op": "&"}],
            "level": 1,
            "suport": list(range(n)),
        }
    ]
    with pytest.raises(ValueError, match="gpu=True"):
        wide.update_entropy(chunks=None)
