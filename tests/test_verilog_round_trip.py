"""Writing and reading Verilog keeps what the circuit computes."""

import itertools
import random
import re
from pathlib import Path

import pytest
from reference_sim import random_overview, truth_tables

from circuitropy import Circuitropy
from circuitropy.iron_server import _BINARY

# AND, OR and inversions, constants on either side, wires out of
# order and escaped names, one of them a keyword.
NETLIST = r"""
// a comment
module everything (a, \b.0 , \module , y0, y1, y2, y3, y4, y5);
    input wire a, \b.0 , \module ;
    output y0, y1, y2, y3, y4, y5;
    wire n$1, n2; /* and a
                     block comment */
    assign n2 = ~(n$1) | ~\module ;
    assign n$1 = a & ~\b.0 ;
    assign y0 = n2;
    assign y1 = (a) | ((\b.0 ));
    assign y2 = ~~a & 1'b1;
    assign y3 = 1'b0 | ~\module ;
    assign y4 = 1'b0;
    assign y5 = 1'b1 | a;
endmodule
"""


def _expected() -> list[tuple[int, ...]]:
    rows = []
    for vector in range(8):
        a, b, m = (vector >> bit & 1 for bit in range(3))
        n1 = a & (1 - b)
        rows.append(((1 - n1) | (1 - m), a | b, a, 1 - m, 0, 1))
    return rows


def test_import_export_import_keeps_the_truth_tables(tmp_path: Path) -> None:
    source = tmp_path / "3 operators.v"
    source.write_text(NETLIST, encoding="utf-8")
    first = Circuitropy(str(source))
    assert truth_tables(first.to_json()) == _expected()

    exported = tmp_path / "exported.v"
    first.write_verilog(str(exported))
    second = Circuitropy(str(exported))

    assert truth_tables(second.to_json()) == _expected()


def _evaluate(verilog: str, inputs: dict[str, int]) -> list[int]:
    """Run the assignments of a written netlist, in the order they appear."""
    values = dict(inputs)
    for name, expr in re.findall(r"assign (\w+) = ([^;]+);", verilog):
        values[name] = eval(expr, {"__builtins__": {}}, values) & 1
    return [values[f"po{i}"] for i in range(len(values)) if f"po{i}" in values]


def test_every_operator_is_written_correctly(tmp_path: Path) -> None:
    """The written text is evaluated here, and then imported back."""
    fanout = [
        {"input": [0, 1, 2], "invert": [0, 1, 0], "op": "&"},
        {"input": [0, 1, 2], "invert": [0, 0, 1], "op": "|"},
        {"input": [0, 1, 2], "invert": [1, 0, 0], "op": "^"},
        {"input": [0, 1, 2], "invert": [0, 0, 1], "op": "M"},
        {"input": [0, 1, 2, 3, 4], "invert": [0, 0, 0, 0, 1], "op": "M"},
        {"input": [1], "invert": [1], "op": "-"},
    ]
    nodes = [
        {
            "id": 5,
            "fanin": [[pi, 0] for pi in range(5)],
            "fanout": fanout,
            "level": 1,
            "suport": [0, 1, 2, 3, 4],
        },
        {
            "id": 6,
            "fanin": [[5, output] for output in range(len(fanout))],
            "fanout": [{"input": [0, 1, 2, 3, 4, 5], "invert": [0] * 6, "op": "^"}],
            "level": 2,
            "suport": [0, 1, 2, 3, 4],
        },
    ]
    # Outputs are output 0 of a node, so a wire exposes each of the others.
    for output in range(len(fanout)):
        nodes.append(
            {
                "id": 7 + output,
                "fanin": [[5, output]],
                "fanout": [{"input": [0], "invert": [0], "op": "-"}],
                "level": 2,
                "suport": [0, 1, 2, 3, 4],
            }
        )
    document = {
        "file_name": "module.json",
        "pis": list(range(5)),
        "pos": [6, *range(7, 7 + len(fanout))],
        "nodes": nodes,
    }
    circuit = Circuitropy.from_json(document)
    output = tmp_path / "all.v"

    circuit.write_verilog(str(output))

    text = output.read_text(encoding="utf-8")
    assert text.startswith("module m_module (")  # a keyword cannot name a module
    tables = truth_tables(document)
    for vector, bits in enumerate(itertools.product((0, 1), repeat=5)):
        inputs = {f"pi{i}": bit for i, bit in enumerate(reversed(bits))}
        assert _evaluate(text, inputs) == list(tables[vector])
    assert truth_tables(Circuitropy(str(output)).to_json()) == tables


def _random_circuit(seed: int, single_output: bool) -> dict:
    """``random_overview`` with 2 to 5 operands per gate and optionally one output."""
    rng = random.Random(seed)
    document = random_overview(rng, max_pis=6)
    for node in document["nodes"]:
        for entry in node["fanout"]:
            if entry["op"] in "&|^":
                size = rng.randint(2, 5)
                entry["input"] = [rng.randrange(len(node["fanin"])) for _ in range(size)]
                entry["invert"] = [rng.randint(0, 1) for _ in range(size)]
        if single_output:
            del node["fanout"][1:]
    if single_output:
        for node in document["nodes"]:
            node["fanin"] = [[source, 0] for source, _ in node["fanin"]]
    return document


def _round_trip(document: dict, tmp_path: Path) -> Circuitropy:
    path = tmp_path / "random.v"
    Circuitropy.from_json(document).write_verilog(str(path))
    return Circuitropy(str(path))


def test_random_circuits_keep_their_truth_tables(tmp_path: Path) -> None:
    for seed in range(100):
        document = _random_circuit(seed, single_output=False)
        read = _round_trip(document, tmp_path)
        assert truth_tables(read.to_json()) == truth_tables(document), seed


@pytest.mark.skipif(not _BINARY.exists(), reason=f"circuit_sim binary not found at {_BINARY}")
def test_random_circuits_keep_their_entropy(tmp_path: Path) -> None:
    # Single outputs only: the writer splits a node with more, changing its energy.
    for seed in range(30):
        document = _random_circuit(seed, single_output=True)
        written = Circuitropy.from_json(document).update_entropy(gpu=False)
        read = _round_trip(document, tmp_path).update_entropy(gpu=False)
        assert read == pytest.approx(written, abs=1e-9), seed


@pytest.mark.parametrize(
    ("file_name", "module"),
    [("9 lives.v", "m_9_lives"), ("", "generated_module"), ("...", "__")],
)
def test_module_names_are_valid_identifiers(tmp_path: Path, file_name: str, module: str) -> None:
    circuit = Circuitropy("tests/fixtures/half_adder.v")
    circuit.file_name = file_name
    output = tmp_path / "named.v"
    circuit.write_verilog(str(output))
    assert output.read_text(encoding="utf-8").startswith(f"module {module} (")


@pytest.mark.parametrize(
    "header",
    [
        "(a, b, y); input a, b; output y;",
        "(input a, input b, output y);",
        "(input a, b, output y);",
        "(output y, input a, b);",
        "(input wire a,\n    input wire b,\n    output wire y\n);",
        "(input[0:0] a, b, output y);",
        "#(parameter N = 1) (input a, b, output y);",
    ],
)
def test_port_declarations_in_the_header_or_in_the_body(tmp_path: Path, header: str) -> None:
    path = tmp_path / "ports.v"
    path.write_text(f"module ports {header}\nassign y = a & ~b;\nendmodule\n", encoding="utf-8")

    circuit = Circuitropy(str(path))

    assert (len(circuit.pi), len(circuit.po), len(circuit.node)) == (2, 1, 1)
    assert truth_tables(circuit.to_json()) == [(0,), (1,), (0,), (0,)]


def test_escaped_names_in_a_header_may_hold_punctuation(tmp_path: Path) -> None:
    path = tmp_path / "ports.v"
    path.write_text(
        "module m(input \\a(0) , \\output[1] , output \\y) );\n"
        "assign \\y) = \\a(0) & \\output[1] ;\nendmodule\n",
        encoding="utf-8",
    )
    circuit = Circuitropy(str(path))
    assert truth_tables(circuit.to_json()) == [(0,), (0,), (0,), (1,)]
