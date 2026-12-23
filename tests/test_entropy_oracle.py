"""The exact entropy, checked against a brute force written in plain Python."""

import math
import random

import pytest
from reference_sim import energies, random_overview

from circuitropy import Circuitropy
from circuitropy.iron_server import _BINARY, IronIncremental, shared_server

pytestmark = pytest.mark.skipif(
    not _BINARY.exists(),
    reason=f"circuit_sim binary not found at {_BINARY}",
)


def _circuits(count: int) -> list[dict]:
    rng = random.Random(20260101)
    return [random_overview(rng) for _ in range(count)]


CIRCUITS = _circuits(60)


@pytest.fixture(scope="module")
def expected() -> list[dict[int, float]]:
    return [energies(overview) for overview in CIRCUITS]


def _close(got: float, want: float) -> bool:
    return math.isclose(got, want, rel_tol=0, abs_tol=1e-9)


def _check_energies(got: dict, want: dict, case: int) -> None:
    assert got.keys() == want.keys(), f"circuit {case}"
    wrong = {gate: (got[gate], want[gate]) for gate in want if not _close(got[gate], want[gate])}
    assert not wrong, f"circuit {case} (got, expected): {wrong}\n{CIRCUITS[case]}"


def test_the_reference_knows_an_and_gate() -> None:
    node = {
        "id": 2,
        "fanin": [[0, 0], [1, 0]],
        "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
        "level": 1,
        "suport": [0, 1],
    }
    overview = {"file_name": "and", "pis": [0, 1], "pos": [2], "nodes": [node]}
    assert _close(energies(overview)[2], 1.188721875540867)


def test_the_random_circuits_cover_the_interesting_cases() -> None:
    nodes = [node for overview in CIRCUITS for node in overview["nodes"]]
    assert {fo["op"] for node in nodes for fo in node["fanout"]} == set("&|^M-")
    assert any(len(node["fanout"]) == 3 for node in nodes)
    assert any(len(node["fanin"]) > len({tuple(ref) for ref in node["fanin"]}) for node in nodes)
    assert any(len(overview["pis"]) > 6 for overview in CIRCUITS)  # more than one word
    assert any(
        _repeats_a_literal(node, fo) for node in nodes for fo in node["fanout"] if fo["op"] == "M"
    )


def _repeats_a_literal(node: dict, fo: dict) -> bool:
    """Whether one fanout output lists a signal twice with the same polarity."""
    literals = [
        (tuple(node["fanin"][i]), inv) for i, inv in zip(fo["input"], fo["invert"], strict=True)
    ]
    return len(literals) > len(set(literals))


# Literals are letters, one signal each, and ``~`` negates.
MAJORITIES = [
    ("a b c", 2.0),
    ("a b c d e", 4.0),
    ("a a b", 0.0),
    ("a a a b c", 0.0),
    ("a ~a b", 0.0),
    ("a a b c d", 3.0),
]


def _majority(literals: str) -> dict:
    """One majority gate over as many primary inputs as it names."""
    names = [literal.lstrip("~") for literal in literals.split()]
    signals = list(dict.fromkeys(names))
    pis = list(range(len(signals)))
    fanout = {
        "input": [signals.index(name) for name in names],
        "invert": [int(literal.startswith("~")) for literal in literals.split()],
        "op": "M",
    }
    node = {
        "id": len(pis),
        "fanin": [[pi, 0] for pi in pis],
        "fanout": [fanout],
        "level": 1,
        "suport": pis,
    }
    return {"file_name": "majority.v", "pis": pis, "pos": [len(pis)], "nodes": [node]}


def _check_majority(literals: str, bits: float, mode: str) -> None:
    overview = _majority(literals)
    response = shared_server().simulate(overview, mode=mode, per_gate=True)
    assert _close(response["total_entropy"], bits)
    assert _close(energies(overview)[len(overview["pis"])], bits)


@pytest.mark.parametrize(("literals", "bits"), MAJORITIES)
def test_majority_energies_by_hand(literals: str, bits: float) -> None:
    _check_majority(literals, bits, "cpu")


@pytest.mark.parametrize(("literals", "bits"), MAJORITIES)
def test_majority_energies_by_hand_on_the_gpu(
    gpu_adapter: None, literals: str, bits: float
) -> None:
    _check_majority(literals, bits, "gpu")


@pytest.mark.parametrize("mode", ["auto", "cpu", "full", "chunk"])
def test_every_server_mode(mode: str, expected: list) -> None:
    for case, overview in enumerate(CIRCUITS):
        response = shared_server().simulate(overview, mode=mode, per_gate=True)
        _check_energies({n["gate"]: n["energy"] for n in response["nodes"]}, expected[case], case)
        assert _close(response["total_entropy"], math.fsum(expected[case].values())), case


def test_the_circuit_api(expected: list) -> None:
    for case, overview in enumerate(CIRCUITS):
        circuit = Circuitropy.from_json(overview)
        total = math.fsum(expected[case].values())
        assert _close(circuit.update_entropy(), total), case
        assert _close(circuit.update_entropy(gpu=False), total), case
        _check_energies(circuit.gate_energies(), expected[case], case)


def test_chunks_in_separate_processes(expected: list) -> None:
    for case in range(6):
        circuit = Circuitropy.from_json(CIRCUITS[case])
        chunks = min(3, 1 << len(circuit.pi))
        total = circuit.update_entropy(chunks=chunks, save_entropy=True)
        assert _close(total, math.fsum(expected[case].values())), case
        gate = circuit.node[-1]["id"]
        assert _close(circuit.energy_in(gate), expected[case][gate]), case


def test_incremental_session_loaded_from_an_overview(expected: list) -> None:
    for case in range(20):
        with IronIncremental.from_overview(CIRCUITS[case]) as session:
            _check_energies(session.energies(), expected[case], case)
            assert _close(session.total_entropy(), math.fsum(expected[case].values())), case


def test_incremental_session_built_gate_by_gate(expected: list) -> None:
    with IronIncremental() as session:
        for case in range(20):
            overview = CIRCUITS[case]
            session.init(overview["pis"])
            for node in overview["nodes"]:
                session.add_gate(node["id"], node["fanin"], node["fanout"])
            _check_energies(session.energies(), expected[case], case)
            assert _close(session.total_entropy(), math.fsum(expected[case].values())), case


def test_on_the_gpu(gpu_adapter: None, expected: list) -> None:
    for case, overview in enumerate(CIRCUITS):
        response = shared_server().simulate(overview, mode="gpu", per_gate=True)
        assert response["backend"] == "gpu"
        _check_energies({n["gate"]: n["energy"] for n in response["nodes"]}, expected[case], case)
