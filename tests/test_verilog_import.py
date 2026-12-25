"""Import of Verilog netlists and the AIGER route through ABC."""

import itertools
import random
import shutil
import subprocess
from pathlib import Path

import pytest
from reference_sim import truth_tables

from circuitropy import Circuitropy, abc_available, run_abc
from circuitropy.abc_integration import locate_abc
from circuitropy.cli import main as cli_main
from circuitropy.verilog_utils import extract_gate_from_expr


def _import(tmp_path: Path, body: str) -> Circuitropy:
    netlist = tmp_path / "netlist.v"
    netlist.write_text(f"module netlist(a, b, y);\n{body}\nendmodule\n", encoding="utf-8")
    return Circuitropy(str(netlist))


def _gate(expr: str) -> tuple[str, str]:
    """``(op, literals)``, the literals written as ``a ~b c``."""
    op, literals = extract_gate_from_expr(expr, ["a", "b", "c", "d", "e", "f", "g"], "y")
    return op, " ".join("~" * inv + name for name, inv in literals)


@pytest.mark.parametrize(
    ("expr", "gate"),
    [
        ("a & b & c", ("&", "a b c")),
        ("(a & b) & (c & ~d)", ("&", "a b c ~d")),
        ("a | (b | c)", ("|", "a b c")),
        ("a ^ b ^ ~c", ("^", "a b ~c")),
        ("a ^ a", ("^", "a a")),
        # XNOR, NAND and NOR.
        ("a ~^ b", ("^", "~a b")),
        ("a ^~ b", ("^", "~a b")),
        ("~(a ^ b)", ("^", "~a b")),
        ("a ~^ b ~^ c", ("^", "a b c")),
        ("c ^ ~(a ^ b)", ("^", "c ~a b")),
        ("~(a & b)", ("|", "~a ~b")),
        ("~(a | b | c)", ("&", "~a ~b ~c")),
        ("~(~a & (b & c))", ("|", "a ~b ~c")),
        # Constants.
        ("a & b & 1'b1", ("&", "a b")),
        ("a & b & 1'b0", ("&", "a ~a")),
        ("a | 1'b1 | b", ("|", "a ~a")),
        ("1'b1 ^ a ^ b", ("^", "~a b")),
        ("a ^ 1'b1", ("-", "~a")),
        ("(a & b) | (c & 1'b0)", ("&", "a b")),
        # Read by their function.
        ("(a & b) | (c & (a ^ b))", ("M", "a b c")),
        ("(a & b) | (c & (a | b))", ("M", "a b c")),
        ("(~a & b) | (c & (~a ^ b))", ("M", "~a b c")),
        ("(a & ~b) | (~a & b)", ("^", "a b")),
        ("(a & b) | (~a & ~b)", ("^", "~a b")),
        ("a & (~a | b)", ("&", "a b")),
        ("a | (~a & b)", ("|", "a b")),
        ("a & (a | b)", ("-", "a")),
        ("(a & b) | (a & ~b)", ("-", "a")),
        ("(a ^ b) & (a ~^ b)", ("&", "a ~a")),
        # Majorities as sums of products.
        ("( a & b ) | ( a & ~c ) | ( b & ~c )", ("M", "a b ~c")),
        ("c&~a | b&c | ~a&b", ("M", "c ~a b")),
        ("(a | b) & (a | c) & (b | c)", ("M", "a b c")),
        ("~((a & b) | (a & c) | (b & c))", ("M", "~a ~b ~c")),
        ("(a & a) | (a & b) | (a & b)", ("M", "a a b")),
    ],
)
def test_an_expression_is_read_as_the_gate_it_computes(expr: str, gate: tuple) -> None:
    assert _gate(expr) == gate


@pytest.mark.parametrize(
    "operands",
    ["a ~b c", "a b ~c d ~e", "a ~b c d e ~f g", "a a b c d", "a b c b a"],
)
def test_a_majority_in_any_order(operands: str) -> None:
    literals = operands.split()
    rng = random.Random(operands)
    products = [list(p) for p in itertools.combinations(literals, len(literals) // 2 + 1)]
    for product in products:
        rng.shuffle(product)
    rng.shuffle(products)

    op, read = _gate(" | ".join(f"( {' & '.join(product)} )" for product in products))

    assert op == "M"
    assert sorted(read.split()) == sorted(literals)
    first_seen = [literal for product in products for literal in product]
    assert list(dict.fromkeys(read.split())) == list(dict.fromkeys(first_seen))


def test_a_long_chain_does_not_recurse() -> None:
    names = [f"x{i}" for i in range(5000)]
    for expr in (" ^ ".join(names), "(" * 4999 + names[0] + "".join(f" & {n})" for n in names[1:])):
        _, literals = extract_gate_from_expr(expr, set(names), "y")
        assert [name for name, _ in literals] == names


def test_a_full_adder_in_one_assign_per_output(tmp_path: Path) -> None:
    circuit = _import(
        tmp_path,
        "input a, b, cin; output s, co;\n"
        "assign s = a ^ b ^ cin;\nassign co = (a & b) | (cin & (a ^ b));",
    )
    assert [node["fanout"][0]["op"] for node in circuit.node] == ["^", "M"]
    sums = [sum(vector >> bit & 1 for bit in range(3)) for vector in range(8)]
    assert truth_tables(circuit.to_json()) == [(n & 1, n >> 1) for n in sums]


@pytest.mark.skipif(not abc_available(), reason="ABC not installed")
def test_majority_and_xor_go_through_abc(tmp_path: Path) -> None:
    circuit = _import(
        tmp_path,
        "input a, b, c, d, e; output x, m3, m5;\n"
        "assign x = a ^ ~b ^ c;\n"
        "assign m3 = (a & b) | (a & ~c) | (b & ~c);\n"
        "assign m5 = "
        + " | ".join(
            f"({' & '.join(p)})" for p in itertools.combinations(["a", "b", "c", "~d", "e"], 3)
        )
        + ";",
    )
    assert [node["fanout"][0]["op"] for node in circuit.node] == ["^", "M", "M"]

    optimized = run_abc(circuit, "balance")

    assert truth_tables(optimized.to_json()) == truth_tables(circuit.to_json())


def test_gates_may_be_declared_in_any_order(tmp_path: Path) -> None:
    circuit = _import(
        tmp_path,
        "input a, b; output y; wire n;\nassign y = n | ~a;\nassign n = a & b;",
    )
    y, n = circuit.node
    assert (y["level"], n["level"]) == (2, 1)
    assert (y["suport"], n["suport"]) == ([0, 1], [0, 1])
    assert circuit.validate_schema() == []


def test_supports_only_list_the_inputs_a_gate_depends_on(tmp_path: Path) -> None:
    circuit = _import(tmp_path, "input a, b; output y; wire n;\nassign n = ~b;\nassign y = n;")
    assert [node["suport"] for node in circuit.node] == [[1], [1]]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("input a, b; output y; wire n; assign y = n & a; assign n = y | b;", "loop"),
        ("input a, b; output y; assign y = a; assign y = b;", "assigned more than once"),
        ("input a, b; output y; assign a = b; assign y = b;", "both a primary input"),
        ("input a, b; output y; wire n; assign y = n & a;", "'n'"),
        ("input a, b; output y;", "no driver"),
    ],
)
def test_broken_netlists_are_rejected(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _import(tmp_path, body)


def test_a_circuit_named_after_a_keyword_can_be_read_back(tmp_path: Path) -> None:
    circuit = Circuitropy("tests/fixtures/half_adder.v")
    circuit.file_name = "input.v"
    exported = tmp_path / "exported.v"
    circuit.write_verilog(str(exported))
    assert len(Circuitropy(str(exported)).pi) == len(circuit.pi)


def test_ascii_aiger_is_measured_without_abc(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIRCUITROPY_ABC_BIN", "/nonexistent/abc")
    assert cli_main(["analyze", "tests/fixtures/half_adder.aag", "--no-gpu"]) == 0
    assert "entropy: 2.877444 bits" in capsys.readouterr().out


def test_independent_verilog_modules_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "multimodule.v"
    path.write_text(
        "module one(input a,b, output y); assign y = a & b; endmodule\n"
        "module two(input c,d, output z); assign z = c ^ d; endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="one flat Verilog module"):
        Circuitropy(str(path))


@pytest.mark.skipif(not abc_available(), reason="ABC not installed")
def test_binary_aiger_is_read_through_abc(tmp_path: Path) -> None:
    folder = tmp_path / "with space"
    folder.mkdir()
    shutil.copyfile("tests/fixtures/half_adder.v", tmp_path / "half_adder.v")
    subprocess.run(
        [
            str(locate_abc()),
            "-c",
            "read_verilog half_adder.v; strash; write_aiger half_adder.aig",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    netlist = (tmp_path / "half_adder.aig").rename(folder / "input.aig")

    circuit = run_abc(netlist, "balance; resyn2")
    assert circuit.file_name == "input.aig"
    assert (len(circuit.pi), len(circuit.po)) == (2, 2)
    args = ["optimize", str(netlist), "--backend", "abc", "--script", "balance"]
    assert cli_main(args) == 0
