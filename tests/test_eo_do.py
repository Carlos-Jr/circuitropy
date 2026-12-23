"""The Rust and Python EO/DO implementations produce the same circuits."""

import random

import pytest

from circuitropy import DEPTH_ORIENTED, ENERGY_ORIENTED, Circuitropy
from circuitropy.optimization_methods.eo_do_rs_bridge import (
    RustBinaryUnavailable,
    locate_binary,
)


def _random_circuit(rng: random.Random) -> Circuitropy:
    n_pis = rng.randint(2, 6)
    circuit = Circuitropy()
    circuit.file_name = "random.v"
    circuit.pi = list(range(n_pis))
    levels = dict.fromkeys(circuit.pi, 0)
    supports = {pi: {pi} for pi in circuit.pi}
    for gate in range(n_pis, n_pis + rng.randint(5, 30)):
        sources = rng.sample(range(max(0, gate - 12), gate), 2)
        levels[gate] = 1 + max(levels[source] for source in sources)
        supports[gate] = supports[sources[0]] | supports[sources[1]]
        circuit.node.append(
            {
                "id": gate,
                "fanin": [[source, 0] for source in sources],
                "fanout": [
                    {
                        "input": [0, 1],
                        "invert": [rng.randint(0, 1), rng.randint(0, 1)],
                        "op": rng.choice("&|^"),
                    }
                ],
                "level": levels[gate],
                "suport": sorted(supports[gate]),
            }
        )
    circuit.po = [circuit.node[-1]["id"]]
    return circuit


@pytest.mark.parametrize("method", [DEPTH_ORIENTED, ENERGY_ORIENTED])
def test_rust_and_python_backends_agree(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    try:
        locate_binary()
    except RustBinaryUnavailable:
        pytest.skip("eo_do_rs binary not built")

    for seed in range(25):
        circuit = _random_circuit(random.Random(seed))
        original = circuit.to_json()

        monkeypatch.setenv("CIRCUITROPY_EODO_BACKEND", "rust")
        in_rust = circuit.copy().apply(method)
        monkeypatch.setenv("CIRCUITROPY_EODO_BACKEND", "python")
        in_python = circuit.copy().apply(method)

        assert in_rust.to_json() == in_python.to_json(), f"seed {seed}"
        assert in_rust.validate_schema() == []
        if method == DEPTH_ORIENTED:
            depth = max(node["level"] for node in circuit.node)
            assert max(node["level"] for node in in_rust.node) == depth
        assert circuit.to_json() == original
