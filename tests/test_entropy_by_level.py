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


def _entropy(counts: list[int]) -> float:
    total = sum(counts)
    return -sum((count / total) * math.log2(count / total) for count in counts if count)


def _build_three_level_tb() -> Circuitropy:
    """3 PIs; level 1: AND(0,1); level 2: XOR(and, 2); level 3: wire."""
    tb = Circuitropy()
    tb.file_name = "three_levels.v"
    tb.pi = [0, 1, 2]
    tb.po = [5]
    tb.node = [
        {
            "id": 3,
            "fanin": [[0, 0], [1, 0]],
            "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
            "level": 1,
            "suport": [0, 1],
        },
        {
            "id": 4,
            "fanin": [[3, 0], [2, 0]],
            "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "^"}],
            "level": 2,
            "suport": [0, 1, 2],
        },
        {
            "id": 5,
            "fanin": [[4, 0]],
            "fanout": [{"input": [0], "invert": [0], "op": "-"}],
            "level": 3,
            "suport": [0, 1, 2],
        },
    ]
    return tb


# Exact per-gate losses over uniform inputs:
#   AND(0,1):        2 - H([3,1])      ≈ 1.1887
#   XOR(and, PI2):   H([3,3,1,1]) - 1  ≈ 0.8113
#   wire:            0
_E_AND = 2.0 - _entropy([3, 1])
_E_XOR = _entropy([3, 3, 1, 1]) - 1.0


def test_entropy_by_level_groups_exact_energies() -> None:
    tb = _build_three_level_tb()

    stats = tb.entropy_by_level()

    assert list(stats) == [1, 2, 3]
    assert stats[1]["energy"] == pytest.approx(_E_AND, abs=1e-9)
    assert stats[2]["energy"] == pytest.approx(_E_XOR, abs=1e-9)
    assert stats[3]["energy"] == pytest.approx(0.0, abs=1e-9)
    for level, gate_id in ((1, 3), (2, 4), (3, 5)):
        assert stats[level]["gates"] == 1
        assert stats[level]["mean"] == pytest.approx(stats[level]["energy"], abs=1e-12)
        assert stats[level]["max"] == pytest.approx(stats[level]["energy"], abs=1e-12)
        assert stats[level]["max_gate"] == gate_id
    # gate_energies() also refreshes the total.
    assert tb.entropy == pytest.approx(_E_AND + _E_XOR, abs=1e-9)


def test_entropy_by_level_accepts_precomputed_energies() -> None:
    tb = _build_three_level_tb()

    plain = tb.entropy_by_level(energies={3: 1.0, 4: 2.0, 5: 3.0})
    assert plain[1]["energy"] == pytest.approx(1.0)
    assert plain[2]["energy"] == pytest.approx(2.0)
    assert plain[3]["energy"] == pytest.approx(3.0)

    detailed = tb.entropy_by_level(
        energies={3: {"energy": 1.0}, 4: {"energy": 2.0}, 5: {"energy": 3.0}}
    )
    assert detailed == plain

    with pytest.raises(ValueError, match="No energy for gate 5"):
        tb.entropy_by_level(energies={3: 1.0, 4: 2.0})


def test_entropy_by_level_as_arrays_matches_dict_form() -> None:
    tb = _build_three_level_tb()
    energies = tb.gate_energies()

    stats = tb.entropy_by_level(energies=energies)
    arrays = tb.entropy_by_level(energies=energies, as_arrays=True)

    assert set(arrays) == {"levels", "energy", "gates", "mean", "max", "max_gate"}
    assert arrays["levels"] == [1, 2, 3]
    for index, level in enumerate(arrays["levels"]):
        for key in ("energy", "gates", "mean", "max", "max_gate"):
            assert arrays[key][index] == stats[level][key]

    # Parallel plain lists, ready to stack across circuits and to serialize.
    lengths = {len(column) for column in arrays.values()}
    assert lengths == {3}
    import json

    json.dumps(arrays)


def test_entropy_by_level_requires_nodes() -> None:
    tb = Circuitropy()
    tb.node = []

    with pytest.raises(ValueError, match="generate_overview"):
        tb.entropy_by_level()


def test_plot_entropy_by_level_writes_image_and_returns_stats(output_dir) -> None:
    pytest.importorskip("matplotlib")
    tb = _build_three_level_tb()
    output_path = output_dir / "entropy_by_level.png"

    stats = tb.plot_entropy_by_level(str(output_path), cumulative=True)

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert stats[1]["energy"] == pytest.approx(_E_AND, abs=1e-9)
    assert stats[2]["energy"] == pytest.approx(_E_XOR, abs=1e-9)


def test_plot_entropy_by_level_variants_and_window(output_dir) -> None:
    pytest.importorskip("matplotlib")
    tb = _build_three_level_tb()
    energies = tb.gate_energies()

    line_path = output_dir / "entropy_line_mean.svg"
    stats = tb.plot_entropy_by_level(
        str(line_path),
        kind="line",
        agg="mean",
        annotate_gates=False,
        level_window=[1, 2],
        energies=energies,
    )
    assert line_path.exists()
    # The window restricts only the view; returned stats cover all levels.
    assert list(stats) == [1, 2, 3]


def test_plot_entropy_by_level_rejects_bad_arguments(output_dir) -> None:
    pytest.importorskip("matplotlib")
    tb = _build_three_level_tb()
    energies = {3: 1.0, 4: 2.0, 5: 3.0}
    path = str(output_dir / "unused.png")

    with pytest.raises(ValueError, match="kind"):
        tb.plot_entropy_by_level(path, kind="pie", energies=energies)
    with pytest.raises(ValueError, match="agg"):
        tb.plot_entropy_by_level(path, agg="median", energies=energies)
    with pytest.raises(ValueError, match="cumulative"):
        tb.plot_entropy_by_level(path, agg="mean", cumulative=True, energies=energies)
    with pytest.raises(ValueError, match="level window"):
        tb.plot_entropy_by_level(path, level_window=[7, 9], energies=energies)
