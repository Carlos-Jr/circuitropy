import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from circuitropy import Circuitropy
from circuitropy.update_entropy import _BINARY

pytestmark = pytest.mark.skipif(
    not _BINARY.exists(),
    reason=f"circuit_sim binary not found at {_BINARY}",
)


def _build_and_tb() -> Circuitropy:
    tb = Circuitropy()
    tb.file_name = "and_gate.v"
    tb.pi = [0, 1]
    tb.po = [2]
    tb.node = [
        {
            "id": 2,
            "fanin": [[0, 0], [1, 0]],
            "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
            "level": 1,
            "suport": [0, 1],
        }
    ]
    return tb


def _entropy(counts: list[int]) -> float:
    total = sum(counts)
    return -sum((count / total) * math.log2(count / total) for count in counts if count)


def test_energy_in_requires_saved_partials() -> None:
    tb = _build_and_tb()

    with pytest.raises(RuntimeError, match="save_entropy=True"):
        tb.energy_in(2)


def test_energy_in_after_saved_entropy_matches_local_contribution(tmp_path: Path) -> None:
    tb = _build_and_tb()
    expected = 2.0 - _entropy([3, 1])

    total = tb.update_entropy(
        chunks=4,
        parallel_chunks=2,
        save_entropy=True,
        entropy_dir=tmp_path,
    )
    energy = tb.energy_in(2)
    details = tb.energy_in(2, detailed=True)

    assert total == pytest.approx(expected, abs=1e-6)
    assert energy == pytest.approx(expected, abs=1e-6)
    assert details["energy"] == pytest.approx(expected, abs=1e-6)
    assert details["input_entropy"] == pytest.approx(2.0, abs=1e-6)
    assert details["output_entropy"] == pytest.approx(_entropy([3, 1]), abs=1e-6)
    assert details["chunks"] == 4
    assert len(details["partials"]) == 4
    assert all(Path(path).exists() for path in details["partials"])


def test_energy_in_rejects_unknown_gate_after_saved_entropy(tmp_path: Path) -> None:
    tb = _build_and_tb()
    tb.update_entropy(chunks=2, parallel_chunks=2, save_entropy=True, entropy_dir=tmp_path)

    with pytest.raises(ValueError, match="999"):
        tb.energy_in(999)


def test_parallel_runs_keep_isolated_partials_and_validate_identity(tmp_path: Path) -> None:
    and_gate = _build_and_tb()
    xor_gate = and_gate.copy()
    xor_gate.node[0]["fanout"][0]["op"] = "^"

    def save(circuit: Circuitropy) -> float:
        return circuit.update_entropy(chunks=3, save_entropy=True, entropy_dir=tmp_path, gpu=False)

    with ThreadPoolExecutor(max_workers=2) as executor:
        and_total, xor_total = executor.map(save, (and_gate, xor_gate))
    original = and_gate.energy_in(2, detailed=True)
    other = xor_gate.energy_in(2, detailed=True)
    assert original["energy"] == and_total
    assert other["energy"] == xor_total == 1.0
    assert original["directory"] != other["directory"]
    assert Path(original["directory"], "manifest.json").is_file()
    for src, dst in zip(other["partials"], original["partials"], strict=True):
        shutil.copyfile(src, dst)
    with pytest.raises(RuntimeError, match="original simulation"):
        and_gate.energy_in(2)


def test_mutation_invalidates_saved_energy_and_json_isolates_state() -> None:
    circuit = _build_and_tb()
    original = circuit.update_entropy(chunks=3, save_entropy=True, gpu=False)
    document = circuit.to_json()
    clone = Circuitropy.from_json(document)
    clone.node[0]["fanout"][0]["op"] = "^"
    assert document["nodes"][0]["fanout"][0]["op"] == "&"
    document["nodes"][0]["fanout"][0]["op"] = "|"
    assert circuit.node[0]["fanout"][0]["op"] == "&"
    assert circuit.energy_in(2) == original
    circuit.node[0]["fanout"][0]["op"] = "^"
    assert circuit.gate_energies(gpu=False)[2] == 1.0
    with pytest.raises(RuntimeError, match="circuit changed"):
        circuit.energy_in(2)


def test_gate_ids_cannot_be_truncated() -> None:
    circuit = _build_and_tb()
    circuit.update_entropy(chunks=2, save_entropy=True, gpu=False)
    with pytest.raises(ValueError, match="gate_id must be an integer"):
        circuit.energy_in(2.9)
    with circuit.incremental() as session:
        with pytest.raises(ValueError, match="gate_id must be an integer"):
            session.remove_gate(2.9)
        assert session.energy(2) == circuit.energy_in(2)
