"""Import of Verilog netlists and the AIGER route through ABC."""

import shutil
import subprocess
from pathlib import Path

import pytest

from circuitropy import Circuitropy, abc_available, run_abc
from circuitropy.abc_integration import locate_abc
from circuitropy.cli import main as cli_main


def _import(tmp_path: Path, body: str) -> Circuitropy:
    netlist = tmp_path / "netlist.v"
    netlist.write_text(f"module netlist(a, b, y);\n{body}\nendmodule\n", encoding="utf-8")
    return Circuitropy(str(netlist))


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


def test_ascii_aiger_is_refused_with_an_explanation(capsys: pytest.CaptureFixture) -> None:
    assert cli_main(["analyze", "tests/fixtures/half_adder.aag"]) == 1
    assert "aigtoaig" in capsys.readouterr().err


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
