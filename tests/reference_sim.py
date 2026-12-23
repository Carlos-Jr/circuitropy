"""Brute-force entropy in plain Python, to check the Rust simulator against.

Nothing here comes from the package: every input vector is simulated one at a
time and the distributions are counted directly.
"""

import itertools
import math
import random
from collections import Counter


def gate_value(op: str, bits: list[int]) -> int:
    if op == "&":
        return int(all(bits))
    if op == "|":
        return int(any(bits))
    if op == "^":
        return sum(bits) % 2
    if op == "M":
        return int(2 * sum(bits) > len(bits))
    assert op == "-" and len(bits) == 1
    return bits[0]


def _outputs(node: dict, read: dict) -> tuple[int, ...]:
    """Values of a node's outputs when its fanin signals hold ``read``."""
    fanin = [read[tuple(ref)] for ref in node["fanin"]]
    return tuple(
        gate_value(fo["op"], [fanin[i] ^ inv for i, inv in zip(fo["input"], fo["invert"], strict=True)])
        for fo in node["fanout"]
    )


def signal_values(overview: dict) -> list[dict]:
    """For every input vector, the value of every ``(id, output)`` signal."""
    pis = overview["pis"]
    nodes = sorted(overview["nodes"], key=lambda node: node["level"])
    rows = []
    for vector in range(1 << len(pis)):
        values = {(pi, 0): vector >> bit & 1 for bit, pi in enumerate(pis)}
        for node in nodes:
            for output, value in enumerate(_outputs(node, values)):
                values[node["id"], output] = value
        rows.append(values)
    return rows


def truth_tables(overview: dict) -> list[tuple[int, ...]]:
    """The primary outputs for every input vector."""
    return [tuple(row[po, 0] for po in overview["pos"]) for row in signal_values(overview)]


def _signals_read(node: dict) -> list[tuple[int, int]]:
    """Fanin signals that can change some output of the node.

    A signal that never matters, as ``x`` in ``x & ~x``, is not taken in by the
    gate, so it is not part of the information the gate erases.
    """
    signals = list(dict.fromkeys(tuple(ref) for ref in node["fanin"]))
    read = set()
    for bits in itertools.product((0, 1), repeat=len(signals)):
        base = dict(zip(signals, bits, strict=True))
        for signal in signals:
            flipped = {**base, signal: 1 - base[signal]}
            if _outputs(node, base) != _outputs(node, flipped):
                read.add(signal)
    return [signal for signal in signals if signal in read]


def _entropy(samples: list) -> float:
    total = len(samples)
    return -math.fsum(n / total * math.log2(n / total) for n in Counter(samples).values())


def energies(overview: dict) -> dict[int, float]:
    """``H(inputs) - H(outputs)`` of every gate, in bits."""
    rows = signal_values(overview)
    result = {}
    for node in overview["nodes"]:
        read = _signals_read(node)
        h_in = _entropy([tuple(row[signal] for signal in read) for row in rows])
        h_out = _entropy(
            [tuple(row[node["id"], k] for k in range(len(node["fanout"]))) for row in rows]
        )
        result[node["id"]] = h_in - h_out
    return result


def random_overview(rng: random.Random, max_pis: int = 9, max_gates: int = 12) -> dict:
    """A small circuit with every operator, inversions and multi-output nodes.

    Fanins may repeat and operands may cancel out. A majority never lists one
    signal twice with the same polarity: the simulator documents that it may
    then count an operand that cannot change the result.
    """
    pis = list(range(rng.randint(1, max_pis)))
    level = dict.fromkeys(pis, 0)
    support = {pi: {pi} for pi in pis}
    signals = [(pi, 0) for pi in pis]
    nodes = []
    for gate in range(len(pis), len(pis) + rng.randint(1, max_gates)):
        fanin = [rng.choice(signals[-8:]) for _ in range(rng.randint(1, 4))]
        first = {signal: i for i, signal in reversed(list(enumerate(fanin)))}
        literals = [(i, inv) for i in first.values() for inv in (0, 1)]
        fanout = []
        for _ in range(rng.choice([1, 1, 2, 3])):
            op = rng.choice("&|^M-")
            if op == "M":
                size = rng.choice([s for s in (1, 3, 5) if s <= len(literals)])
                chosen = rng.sample(literals, size)
            else:
                size = 1 if op == "-" else rng.randint(1, 4)
                chosen = [(rng.randrange(len(fanin)), rng.randint(0, 1)) for _ in range(size)]
            fanout.append(
                {"input": [i for i, _ in chosen], "invert": [v for _, v in chosen], "op": op}
            )
        level[gate] = 1 + max(level[source] for source, _ in fanin)
        support[gate] = set().union(*(support[source] for source, _ in fanin))
        nodes.append(
            {
                "id": gate,
                "fanin": [list(signal) for signal in fanin],
                "fanout": fanout,
                "level": level[gate],
                "suport": sorted(support[gate]),
            }
        )
        signals += [(gate, k) for k in range(len(fanout))]
    return {"file_name": "random.v", "pis": pis, "pos": [nodes[-1]["id"]], "nodes": nodes}
