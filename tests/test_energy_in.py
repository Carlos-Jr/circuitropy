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
