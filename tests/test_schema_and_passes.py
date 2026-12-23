"""Tests for JSON schema versioning, the pass pipeline and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from circuitropy import (
    Circuitropy,
    Pipeline,
    SchemaError,
    schema,
)
from circuitropy.cli import main as cli_main
from circuitropy.passes import OptimizationContext

HALF_ADDER = "tests/fixtures/half_adder.v"


def test_to_json_writes_versioned_document(tmp_path: Path) -> None:
    circuit = Circuitropy(HALF_ADDER)
    output = tmp_path / "circuit.json"
    document = circuit.to_json(output, metadata={"source": "test"})

    assert document["schema"] == schema.SCHEMA_NAME
    assert document["schema_version"] == schema.SCHEMA_VERSION
    assert document["metadata"] == {"source": "test"}

    on_disk = json.loads(output.read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == schema.SCHEMA_VERSION
    assert on_disk["nodes"] == circuit.node


def test_from_json_round_trip(tmp_path: Path) -> None:
    circuit = Circuitropy(HALF_ADDER)
    output = tmp_path / "circuit.json"
    circuit.to_json(output)

    loaded = Circuitropy.from_json(output)
    assert loaded.pi == circuit.pi
    assert loaded.po == circuit.po
    assert loaded.node == circuit.node


def test_from_json_upgrades_legacy_v1_document() -> None:
    circuit = Circuitropy(HALF_ADDER)
    legacy = {
        "file_name": circuit.file_name,
        "pis": circuit.pi,
        "pos": circuit.po,
        "nodes": circuit.node,
    }
    loaded = Circuitropy.from_json(legacy)
    assert loaded.node == circuit.node

    upgraded = Circuitropy.upgrade_schema(legacy)
    assert upgraded["schema_version"] == schema.SCHEMA_VERSION


def test_from_json_upgrades_pre_fanout_v0_document() -> None:
    v0 = {
        "file_name": "v0.v",
        "pis": [0, 1],
        "pos": [2],
        "nodes": [
            {"id": 2, "op": "&", "fanin": [[0, 0], [1, 1]], "level": 1, "suport": [0, 1]}
        ],
    }
    assert schema.detect_version(v0) == 0

    loaded = Circuitropy.from_json(v0)
    assert loaded.node == [
        {
            "id": 2,
            "fanin": [[0, 0], [1, 0]],
            "fanout": [{"input": [0, 1], "invert": [0, 1], "op": "&"}],
            "level": 1,
            "suport": [0, 1],
        }
    ]


def test_validation_reports_broken_references() -> None:
    circuit = Circuitropy(HALF_ADDER)
    circuit.node[0]["fanin"][0][0] = 999

    errors = circuit.validate_schema(raise_on_error=False)
    assert any("unknown signal 999" in error for error in errors)
    with pytest.raises(SchemaError):
        circuit.validate_schema()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"suport": [0]}, "suport does not contain [1]"),
        ({"suport": [0, 1, 1]}, "suport contains duplicated IDs"),
        ({"suport": None}, "suport must be a list"),
        ({"fanout": [{"input": [], "invert": [], "op": "&"}]}, "at least one input"),
        ({"fanout": [{"input": [0, 1], "invert": [0, 0], "op": "-"}]}, "exactly one input"),
        ({"fanout": [{"input": [0, 1], "invert": [0, 0], "op": "M"}]}, "odd number"),
        ({"fanout": [{"input": [0, 1], "invert": [0, 2], "op": "&"}]}, "must be 0 or 1"),
    ],
)
def test_validation_catches_what_the_simulator_rejects(change: dict, message: str) -> None:
    node = {
        "id": 2,
        "fanin": [[0, 0], [1, 0]],
        "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
        "level": 1,
        "suport": [0, 1],
    }
    document = {"file_name": "t", "pis": [0, 1], "pos": [2], "nodes": [node]}
    assert schema.collect_errors(document) == []

    node.update(change)
    errors = schema.collect_errors(document)
    assert any(message in error for error in errors), errors


def test_pipeline_runs_registered_passes() -> None:
    circuit = Circuitropy(HALF_ADDER)
    pipeline = Pipeline(["eo", "validate_schema"])
    report = pipeline.run(circuit, OptimizationContext())

    steps = [result.pass_name for result in report.results]
    assert steps == ["original", "energy_oriented", "validate_schema"]
    assert report.final_circuit.node
    # the original object is untouched (passes work on copies)
    assert len(circuit.node) == report.results[0].size


def test_pipeline_from_config_with_options() -> None:
    config = {
        "passes": ["do"],
        "seed": 7,
        "compute_entropy": False,
        "entropy_chunks": 4,
        "gpu": False,
    }
    pipeline, context = Pipeline.from_config(config)
    assert context.seed == 7
    assert context.entropy_chunks == 4
    assert context.gpu is False
    assert [p.name for p in pipeline.passes] == ["depth_oriented"]


def test_cli_analyze_and_doctor(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out_json = tmp_path / "ha.json"
    assert cli_main(["analyze", HALF_ADDER, "--no-entropy", "-o", str(out_json)]) == 0
    captured = capsys.readouterr().out
    assert "nodes:   5" in captured
    assert json.loads(out_json.read_text())["schema_version"] == schema.SCHEMA_VERSION

    assert cli_main(["doctor"]) == 0


def test_cli_optimize_writes_circuit(tmp_path: Path) -> None:
    out = tmp_path / "opt.json"
    assert cli_main(["optimize", HALF_ADDER, "--method", "eo", "-o", str(out)]) == 0
    optimized = Circuitropy.from_json(out)
    assert optimized.node
