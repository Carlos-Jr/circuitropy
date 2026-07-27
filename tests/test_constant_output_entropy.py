"""A constant driver erases nothing, in every execution mode.

`assign po = 1'b0` has no inputs, but the circuit schema has no constant op, so
the parser lowers it to `anchor & ~anchor` over an arbitrary existing signal.
The simulator used to take that anchor at face value and charge the gate
`H(anchor) - H(0) = 1` bit, so every constant primary output inflated the total
entropy by exactly one bit. The fix keeps a fanin out of the input joint when no
output reads it, which is what makes these gates free.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from circuitropy import Circuitropy
from circuitropy.update_entropy import _BINARY

pytestmark = pytest.mark.skipif(
    not _BINARY.exists(),
    reason=f"circuit_sim binary not found at {_BINARY}",
)

CONST_NETLIST = """
module LogicModule (
    pi0, pi1,
    po0, po1, po2
);
    input  pi0, pi1;
    output po0, po1, po2;
    wire   n1;

    assign n1  = pi0 & pi1;
    assign po0 = n1;
    assign po1 = 1'b0;
    assign po2 = 1'b1;

endmodule
"""

# The AND gate is the only gate that erases anything: H(pi0, pi1) - H(pi0 & pi1)
# = 2 - H(3/4, 1/4). The wire to po0 and both constants contribute 0.
AND_ENERGY = 2.0 - (-0.75 * math.log2(0.75) - 0.25 * math.log2(0.25))


@pytest.fixture
def const_circuit(tmp_path: Path) -> Circuitropy:
    netlist = tmp_path / "const_out.v"
    netlist.write_text(CONST_NETLIST)
    return Circuitropy(str(netlist))


def test_constant_outputs_are_lowered_to_a_pinned_gate(const_circuit: Circuitropy) -> None:
    # Guards the premise of the whole module: both constants really do reach the
    # simulator as `anchor op ~anchor` over a fabricated fanin.
    by_id = {node["id"]: node for node in const_circuit.node}
    zero, one = by_id[4], by_id[5]

    assert zero["fanin"] == [[0, 0]]
    assert zero["fanout"] == [{"input": [0, 0], "invert": [0, 1], "op": "&"}]
    assert one["fanin"] == [[0, 0]]
    assert one["fanout"] == [{"input": [0, 0], "invert": [0, 1], "op": "|"}]


def test_full_and_chunk_modes_ignore_constant_outputs(const_circuit: Circuitropy) -> None:
    # Before the fix both modes returned AND_ENERGY + 2.0 — one spurious bit per
    # constant output.
    assert const_circuit.update_entropy(chunks=None) == pytest.approx(AND_ENERGY)
    assert const_circuit.update_entropy(chunks=2) == pytest.approx(AND_ENERGY)


def test_constant_gates_report_zero_energy(const_circuit: Circuitropy) -> None:
    energies = const_circuit.gate_energies(detailed=True)

    assert energies[4]["energy"] == pytest.approx(0.0)
    assert energies[5]["energy"] == pytest.approx(0.0)
    # Nothing is read, so there is no input distribution left to erase.
    assert energies[4]["n_inputs"] == 0
    assert energies[4]["input_entropy"] == pytest.approx(0.0)
    assert energies[5]["n_inputs"] == 0
    assert energies[5]["input_entropy"] == pytest.approx(0.0)
    # The real gate is untouched.
    assert energies[2]["energy"] == pytest.approx(AND_ENERGY)


def test_saved_partials_agree_with_the_simulation(
    const_circuit: Circuitropy, tmp_path: Path
) -> None:
    total = const_circuit.update_entropy(
        chunks=4, parallel_chunks=2, save_entropy=True, entropy_dir=tmp_path
    )

    assert total == pytest.approx(AND_ENERGY, abs=1e-6)
    assert const_circuit.energy_in(4) == pytest.approx(0.0)
    assert const_circuit.energy_in(5) == pytest.approx(0.0)
    assert const_circuit.energy_in(2) == pytest.approx(AND_ENERGY)


def test_incremental_session_agrees_with_the_simulation(const_circuit: Circuitropy) -> None:
    with const_circuit.incremental() as session:
        assert session.total_entropy() == pytest.approx(AND_ENERGY)
        assert session.energies()[4] == pytest.approx(0.0)
        assert session.energies()[5] == pytest.approx(0.0)


def test_a_gate_that_cancels_its_own_operand_is_free() -> None:
    # Same accounting for the other ways an operand never reaches the output:
    # XOR(x, x) and the fanin no output lists.
    tb = Circuitropy()
    tb.file_name = "cancelling.v"
    tb.pi = [0, 1]
    tb.po = [2, 3]
    tb.node = [
        {
            "id": 2,
            "fanin": [[0, 0], [0, 0]],
            "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "^"}],
            "level": 1,
            "suport": [0],
        },
        {
            # Two fanins, but the only output reads the first one.
            "id": 3,
            "fanin": [[0, 0], [1, 0]],
            "fanout": [{"input": [0], "invert": [0], "op": "-"}],
            "level": 1,
            "suport": [0, 1],
        },
    ]

    assert tb.update_entropy(chunks=None) == pytest.approx(0.0)
    energies = tb.gate_energies()
    assert energies[2] == pytest.approx(0.0)
    assert energies[3] == pytest.approx(0.0)
