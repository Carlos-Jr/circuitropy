"""The ``circuitropy`` command, run in process."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from reference_sim import truth_tables

from circuitropy import DEPTH_ORIENTED, ENERGY_ORIENTED, Circuitropy, iron_server
from circuitropy.cli import main

pytestmark = pytest.mark.skipif(
    not iron_server._BINARY.exists(),
    reason=f"circuit_sim binary not found at {iron_server._BINARY}",
)

FIXTURES = Path(__file__).parent / "fixtures"
HALF_ADDER = str(FIXTURES / "half_adder.v")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# y = a & b erases 2 - H(1/4) bits; n & a after it erases 1.5 - H(1/4).
ONE_GATE = "assign y = a & b;"
TWO_GATES = "wire n;\nassign n = a & b;\nassign y = n & a;"


def _netlist(path: Path, body: str = ONE_GATE) -> Path:
    text = f"module t(a, b, y);\ninput a, b;\noutput y;\n{body}\nendmodule\n"
    path.write_text(text, encoding="utf-8")
    return path


def _tables(circuit: Circuitropy) -> list[tuple[int, ...]]:
    return truth_tables(circuit.to_json())


def _load(path: Path) -> Circuitropy:
    return Circuitropy.from_json(path) if path.suffix == ".json" else Circuitropy(str(path))


def _row(output: str, first_word: str) -> list[str]:
    return next(line.split() for line in output.splitlines() if line.startswith(first_word))


# -- compare -----------------------------------------------------------------


def test_compare_reports_metrics_and_relative_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    before = _netlist(tmp_path / "before.v")
    after = _netlist(tmp_path / "after.v", TWO_GATES)

    assert main(["compare", str(before), str(after)]) == 0

    out = capsys.readouterr().out
    assert _row(out, "before.v") == ["before.v", "1", "1", "2", "1", "1.1887"]
    assert _row(out, "after.v") == ["after.v", "2", "2", "2", "1", "1.8774"]
    assert "nodes: +100.00%   depth: +100.00%   entropy: +57.94%" in out


def test_compare_without_entropy(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    before = _netlist(tmp_path / "before.v", TWO_GATES)
    after = _netlist(tmp_path / "after.v")

    assert main(["compare", str(before), str(after), "--no-entropy"]) == 0

    out = capsys.readouterr().out
    assert "entropy" not in out
    assert "nodes: -50.00%   depth: -50.00%" in out


def test_compare_against_an_empty_circuit_has_no_percentage(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    empty = tmp_path / "empty.json"
    document = {"file_name": "e", "pis": [0], "pos": [0], "nodes": []}
    empty.write_text(json.dumps(document), encoding="utf-8")

    assert main(["compare", str(empty), HALF_ADDER, "--no-entropy"]) == 0
    assert "nodes: n/a   depth: n/a" in capsys.readouterr().out


# -- optimize ----------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".json", ".v"])
@pytest.mark.parametrize(("flag", "method"), [("eo", ENERGY_ORIENTED), ("do", DEPTH_ORIENTED)])
def test_optimize_keeps_the_function_and_reaches_the_expected_entropy(
    tmp_path: Path, capsys: pytest.CaptureFixture, suffix: str, flag: str, method: str
) -> None:
    # Several signals with more than one reader, on different levels.
    body = (
        "wire n1, n2, n3, n4;\nassign n1 = a & b;\nassign n2 = a | n1;\n"
        "assign n3 = b & ~n1;\nassign n4 = n2 | n3;\nassign y = n4 & a;"
    )
    source = str(_netlist(tmp_path / "shared.v", body))
    original = Circuitropy(source)
    expected = original.copy().apply(method)
    output = tmp_path / f"optimized{suffix}"

    assert main(["optimize", source, "--method", flag, "--entropy", "-o", str(output)]) == 0

    out = capsys.readouterr().out
    assert _row(out, "original")[3] == f"{original.update_entropy():.4f}"
    assert _row(out, method)[3] == f"{expected.update_entropy():.4f}"
    written = _load(output)
    assert _tables(written) == _tables(original)
    if suffix == ".json":
        # Verilog has no multi-output gates, so only JSON keeps the entropy.
        assert written.update_entropy() == expected.entropy


def test_optimize_with_a_pipeline_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    pipeline = tmp_path / "pipeline.json"
    config = {"passes": ["do", "validate_schema", "eo"], "compute_entropy": True}
    pipeline.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "out.json"
    args = ["optimize", HALF_ADDER, "--pipeline", str(pipeline), "--no-gpu", "-o", str(output)]

    assert main(args) == 0

    out = capsys.readouterr().out
    steps = [line.split()[0] for line in out.splitlines()[2:6]]
    assert steps == ["original", "depth_oriented", "validate_schema", "energy_oriented"]
    assert _row(out, "original")[3] == "3.7549"
    assert _tables(_load(output)) == _tables(Circuitropy(HALF_ADDER))


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ('{"passes": ["no_such_pass"]}', "Unknown pass"),
        ('{"passes": [3]}', "single-key mapping"),
        ('["eo"]', "must be a mapping"),
        ("{broken", "error:"),
    ],
)
def test_optimize_rejects_a_bad_pipeline_file(
    tmp_path: Path, capsys: pytest.CaptureFixture, config: str, message: str
) -> None:
    pipeline = tmp_path / "pipeline.json"
    pipeline.write_text(config, encoding="utf-8")

    assert main(["optimize", HALF_ADDER, "--pipeline", str(pipeline)]) == 1
    assert message in capsys.readouterr().err


def test_an_unknown_output_extension_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert main(["optimize", HALF_ADDER, "-o", str(tmp_path / "out.blif")]) == 1
    assert "Unsupported output extension" in capsys.readouterr().err
    assert not (tmp_path / "out.blif").exists()


# -- batch -------------------------------------------------------------------


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_batch_reports_every_netlist_despite_a_broken_one(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    netlists = tmp_path / "netlists"
    (netlists / "sub").mkdir(parents=True)
    _netlist(netlists / "a.v")
    _netlist(netlists / "broken.v", "assign y = a + b;")
    _netlist(netlists / "sub" / "c.sv", TWO_GATES)
    report = tmp_path / "reports" / "out.csv"

    assert main(["batch", str(netlists), "-o", str(report)]) == 2

    errors = [line for line in capsys.readouterr().err.splitlines() if line.startswith("ERROR")]
    assert len(errors) == 1 and "broken.v\tload\tValueError" in errors[0]
    rows = _rows(report)
    nested = os.path.join("sub", "c.sv")
    assert [(row["file"], row["method"]) for row in rows] == [
        (name, method) for name in ("a.v", nested) for method in ("original", "eo", "do")
    ]
    assert (rows[0]["size"], rows[0]["depth"]) == ("1", "1")
    assert (rows[3]["size"], rows[3]["depth"]) == ("2", "2")
    assert float(rows[0]["energy"]) == pytest.approx(1.188721875540867, abs=1e-12, rel=0)
    assert float(rows[3]["energy"]) == pytest.approx(1.8774437510817341, abs=1e-12, rel=0)
    assert all(row["image_path"] == "" for row in rows)


@pytest.mark.parametrize(
    ("flags", "methods"),
    [
        (["--original-only"], ["original"]),
        (["--energy-oriented"], ["original", "eo"]),
        (["--depth-oriented"], ["original", "do"]),
    ],
)
def test_batch_method_selection(tmp_path: Path, flags: list[str], methods: list[str]) -> None:
    _netlist(tmp_path / "a.v")
    report = tmp_path / "out.csv"

    assert main(["batch", str(tmp_path), "-o", str(report), *flags]) == 0
    assert [row["method"] for row in _rows(report)] == methods


def test_batch_draws_the_images(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    _netlist(tmp_path / "a.v")
    report = tmp_path / "out.csv"
    args = ["batch", str(tmp_path), "-o", str(report), "--original-only"]

    assert main([*args, "--images-dir", str(tmp_path / "img")]) == 0

    image = Path(_rows(report)[0]["image_path"])
    assert image.name == "a_original.png"
    assert image.read_bytes().startswith(PNG_MAGIC)


def test_batch_without_netlists(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    report = tmp_path / "out.csv"
    assert main(["batch", str(tmp_path), "-o", str(report)]) == 0
    assert "No Verilog files found." in capsys.readouterr().out
    assert not report.exists()


@pytest.mark.parametrize(
    ("directory", "flags", "message"),
    [
        ("missing", [], "Directory not found"),
        (".", ["--chunks", "0"], "positive"),
        (".", ["--parallel-chunks", "-1"], "positive"),
    ],
)
def test_batch_bad_arguments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    directory: str,
    flags: list[str],
    message: str,
) -> None:
    args = ["batch", str(tmp_path / directory), "-o", str(tmp_path / "out.csv"), *flags]
    assert main(args) == 1
    assert message in capsys.readouterr().err


# -- visualize ---------------------------------------------------------------


@pytest.mark.parametrize("metric", ["dag", "energy"])
def test_visualize_writes_a_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str
) -> None:
    pytest.importorskip("matplotlib")
    # Drawing to a file must work where there is no window system, nor a sane Tk.
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    monkeypatch.chdir(tmp_path)  # the default name is relative to the working directory

    assert main(["visualize", HALF_ADDER, "--metric", metric]) == 0

    image = tmp_path / f"half_adder_{metric}.png"
    assert image.read_bytes().startswith(PNG_MAGIC)


def test_visualize_rejects_a_reversed_level_window(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    pytest.importorskip("matplotlib")
    args = ["visualize", HALF_ADDER, "-o", str(tmp_path / "a.png"), "--level-window", "3", "1"]
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


# -- doctor ------------------------------------------------------------------


def test_doctor_fails_without_the_simulator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(iron_server, "_BINARY", tmp_path / "circuit_sim_missing")

    assert main(["doctor"]) == 1

    out = capsys.readouterr().out
    assert "circuit_sim binary: not found" in out
    assert "1 problem(s) found." in out


def test_doctor_survives_an_output_that_cannot_encode_its_marks() -> None:
    # What a redirected or piped stdout looks like on Windows.
    result = subprocess.run(
        [sys.executable, "-m", "circuitropy.cli", "doctor"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("cp1252", "replace")
    assert b"No problems found." in result.stdout


# -- errors ------------------------------------------------------------------


@pytest.mark.parametrize("command", ["analyze", "optimize", "visualize", "compare"])
def test_a_missing_input_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture, command: str
) -> None:
    missing = str(tmp_path / "nowhere.v")
    inputs = [missing, missing] if command == "compare" else [missing]

    assert main([command, *inputs]) == 1

    err = capsys.readouterr().err
    assert err.startswith("error: Input file not found")
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad.v", b"module t(a, y); input a; output y; assign y = a ^ ; endmodule"),
        ("binary.v", b"\xff\xfe\x00garbage"),
        ("empty.v", b""),
        ("bad.json", b"{not json"),
        ("list.json", b"[1, 2]"),
        ("short.json", b'{"file_name": "t"}'),
        ("future.json", b'{"schema": "circuitropy.circuit", "schema_version": 99}'),
    ],
)
def test_a_malformed_input_is_reported_without_a_traceback(
    tmp_path: Path, name: str, content: bytes
) -> None:
    path = tmp_path / name
    path.write_bytes(content)

    result = subprocess.run(
        [sys.executable, "-m", "circuitropy.cli", "analyze", str(path)],
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr.startswith(b"error: ")
    assert b"Traceback" not in result.stderr
