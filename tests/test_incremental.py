"""The incremental entropy oracle and the server client under it."""

import doctest
import math
import sys
from pathlib import Path

import pytest

from circuitropy import Circuitropy, iron_server
from circuitropy.iron_server import _BINARY, IronIncremental, IronSimError, IronSimServer

pytestmark = pytest.mark.skipif(
    not _BINARY.exists(),
    reason=f"circuit_sim binary not found at {_BINARY}",
)

# Energy of a two-input AND or OR over independent uniform bits: 2 - H(1/4).
AND_ENERGY = 1.188721875540867


def _close(got: float, want: float) -> bool:
    return math.isclose(got, want, rel_tol=0, abs_tol=1e-12)


@pytest.fixture
def session():
    """Gate 10 = 1 & 2 feeding gate 11 = 10 ^ 3."""
    with IronIncremental(pis=[1, 2, 3]) as inc:
        inc.add_gate(10, [1, 2], [("&", [0, 1])])
        inc.add_gate(11, [10, 3], [("^", [0, 1])])
        yield inc


def test_the_documented_example() -> None:
    results = doctest.testmod(iron_server)
    assert (results.failed, results.attempted) == (0, 3)


def test_energies_add_up_to_the_total(session: IronIncremental) -> None:
    # XOR of P(1)=1/4 and a free bit: H(in) = H(1/4) + 1, H(out) = 1.
    xor_energy = 2.0 - AND_ENERGY
    assert session.energies().keys() == {10, 11}
    assert _close(session.energy(10), AND_ENERGY)
    assert _close(session.energy(11), xor_energy)
    assert _close(session.total_entropy(), AND_ENERGY + xor_energy)
    assert session.check()


def test_replace_recomputes_the_readers_and_remove_drops_the_gate(
    session: IronIncremental,
) -> None:
    # An inverted wire erases one of the two inputs; the XOR then erases one of two.
    report = session.replace_gate(10, [1, 2], [("-", [0], [1])])
    assert report["recomputed"] == 2
    assert _close(session.energy(10), 0.0)
    assert _close(session.energy(11), 1.0)

    session.remove_gate(11)
    assert session.energies().keys() == {10}
    assert _close(session.total_entropy(), 0.0)
    assert session.check()


def test_the_overview_simulates_to_the_same_entropy(session: IronIncremental) -> None:
    session.set_pos([11])
    overview = session.overview("exported.v")

    circuit = Circuitropy.from_json(overview)
    assert (circuit.file_name, circuit.pi, circuit.po) == ("exported.v", [1, 2, 3], [11])
    assert [node["level"] for node in circuit.node] == [1, 2]
    assert _close(circuit.update_entropy(), session.total_entropy())


def test_a_session_started_from_a_circuit_leaves_it_alone() -> None:
    circuit = Circuitropy("tests/fixtures/half_adder.v")
    total = circuit.update_entropy()
    gates = [dict(node) for node in circuit.node]

    with IronIncremental.from_overview(circuit.to_json()) as inc:
        assert _close(inc.total_entropy(), total)
    with circuit.incremental() as inc:
        inc.set_pos([])
        inc.remove_gate(circuit.node[-1]["id"])
        assert inc.total_entropy() < total
    assert circuit.node == gates


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda inc: inc.add_gate(10, [1], [("-", [0])]), "10"),
        (lambda inc: inc.add_gate(12, [99], [("-", [0])]), "unknown id 99"),
        (lambda inc: inc.add_gate(12, [1], [("NAND", [0])]), "unknown op"),
        (lambda inc: inc.replace_gate(10, [11, 2], [("&", [0, 1])]), "cycle"),
        (lambda inc: inc.remove_gate(10), "still feeds"),
        (lambda inc: inc.energy(99), "gate 99 not found"),
        (lambda inc: inc.set_pos([99]), "99"),
    ],
)
def test_a_rejected_edit_leaves_the_session_usable(
    session: IronIncremental, edit, message: str
) -> None:
    before = session.energies()
    with pytest.raises(IronSimError, match=message):
        edit(session)
    assert session.energies() == before
    assert session.check()


def test_an_output_cannot_be_removed(session: IronIncremental) -> None:
    session.set_pos([11])
    with pytest.raises(IronSimError, match="is a PO"):
        session.remove_gate(11)


def test_too_many_inputs_are_refused() -> None:
    with pytest.raises(IronSimError, match="24"):
        IronIncremental(pis=list(range(25)))


def test_closing_ends_the_session() -> None:
    with IronIncremental(pis=[1]) as inc:
        inc.add_gate(2, [1], [("-", [0])])
    with pytest.raises(IronSimError, match="no incremental session"):
        inc.total_entropy()
    inc.close()
    inc.close()  # closing twice is harmless


def test_the_server_restarts_after_its_process_died() -> None:
    with IronSimServer() as server:
        assert server.request({"cmd": "ping"})["pong"]
        server._proc.kill()
        server._proc.wait()
        assert server.request({"cmd": "ping"})["pong"]


def test_a_session_lost_with_its_process_is_reported(session: IronIncremental) -> None:
    session._srv._proc.kill()
    session._srv._proc.wait()
    with pytest.raises(IronSimError, match="no incremental session"):
        session.total_entropy()


def test_a_program_that_exits_at_once_is_reported() -> None:
    # Python run as `python serve` fails to find the script and quits.
    with IronSimServer(binary=sys.executable) as server, pytest.raises(IronSimError):
        server.request({"cmd": "ping"})


def test_a_missing_binary_is_named(tmp_path: Path) -> None:
    missing = tmp_path / "circuit_sim_missing"
    server = IronSimServer(binary=missing)
    with pytest.raises(FileNotFoundError, match="circuit_sim_missing"):
        server.request({"cmd": "ping"})
