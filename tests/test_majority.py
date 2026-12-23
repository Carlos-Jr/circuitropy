"""Majority and XOR recognition, checked against the brute force of ``reference_sim``."""

import copy
import itertools
import json
import math
import random
from pathlib import Path

import pytest
from reference_sim import energies, gate_value, random_overview, signal_values, truth_tables

from circuitropy import (
    DEPTH_ORIENTED,
    ENERGY_ORIENTED,
    MAJORITY,
    Circuitropy,
    Pipeline,
    abc_available,
    apply_methods,
    get_pass,
    iron_server,
    run_abc,
)
from circuitropy.cli import main
from circuitropy.optimization_methods.majority import _find_candidates, apply_majority

needs_simulator = pytest.mark.skipif(
    not iron_server._BINARY.exists(),
    reason=f"circuit_sim binary not found at {iron_server._BINARY}",
)


class Netlist:
    """An overview built gate by gate. A literal is a signal id, ``~id`` inverted."""

    def __init__(self, n_pis: int, first_id: int | None = None, step: int = 1):
        self.pis = list(range(n_pis))
        self.nodes: list[dict] = []
        self.level = dict.fromkeys(self.pis, 0)
        self.support = {pi: {pi} for pi in self.pis}
        self.next_id = n_pis if first_id is None else first_id
        self.step = step

    def gate(self, op: str, *literals: int) -> int:
        sources = [lit if lit >= 0 else ~lit for lit in literals]
        fanin = list(dict.fromkeys(sources))
        node_id, self.next_id = self.next_id, self.next_id + self.step
        self.level[node_id] = 1 + max(self.level[source] for source in sources)
        self.support[node_id] = set().union(*(self.support[source] for source in sources))
        self.nodes.append(
            {
                "id": node_id,
                "fanin": [[source, 0] for source in fanin],
                "fanout": [
                    {
                        "input": [fanin.index(source) for source in sources],
                        "invert": [int(lit < 0) for lit in literals],
                        "op": op,
                    }
                ],
                "level": self.level[node_id],
                "suport": sorted(self.support[node_id]),
            }
        )
        return node_id

    def overview(self, *pos: int) -> dict:
        return {"file_name": "t.v", "pis": self.pis, "pos": list(pos), "nodes": self.nodes}


def _circuit(overview: dict) -> Circuitropy:
    circuit = Circuitropy()
    circuit.file_name = overview["file_name"]
    circuit.pi = copy.deepcopy(overview["pis"])
    circuit.po = copy.deepcopy(overview["pos"])
    circuit.node = copy.deepcopy(overview["nodes"])
    return circuit


def _apply(overview: dict, **options) -> dict:
    return apply_majority(overview, energies=energies, **options)


def _ops(overview: dict) -> list[str]:
    return [node["fanout"][0]["op"] for node in overview["nodes"]]


def _entropy(overview: dict) -> float:
    return math.fsum(energies(overview).values())


def _depth(overview: dict) -> int:
    return max(node["level"] for node in overview["nodes"])


def _full_adder() -> dict:
    """Seven two-input gates, as ABC writes it."""
    net = Netlist(3)
    a, b, c = net.pis
    n1 = net.gate("&", a, b)
    n2 = net.gate("&", ~a, ~b)
    x = net.gate("&", ~n1, ~n2)
    n3 = net.gate("&", x, c)
    n4 = net.gate("&", ~x, ~c)
    s = net.gate("&", ~n3, ~n4)
    co = net.gate("|", n1, n3)
    return net.overview(s, co)


def test_full_adder_becomes_two_xors_and_a_majority() -> None:
    before = _full_adder()
    assert _entropy(before) == pytest.approx(6.2549, abs=1e-4)

    after = _apply(before)

    assert sorted(_ops(after)) == ["M", "^", "^"]
    assert _entropy(after) == pytest.approx(4.0, abs=1e-12)
    assert truth_tables(after) == truth_tables(before)


def test_full_adder_without_xor_is_left_alone() -> None:
    """The majority alone would cost the 1.5 bits the shared gates save."""
    before = _full_adder()

    assert _apply(before, xor=False) == before


def _majority_form(net: Netlist, form: str, a: int, b: int, c: int) -> int:
    if form == "factored":
        return net.gate("|", net.gate("&", a, b), net.gate("&", c, net.gate("|", a, b)))
    if form == "sop":
        return net.gate("|", net.gate("&", a, b), net.gate("&", a, c), net.gate("&", b, c))
    if form == "pos":
        return net.gate("&", net.gate("|", a, b), net.gate("|", a, c), net.gate("|", b, c))
    assert form == "inverted-output"
    return net.gate("&", ~net.gate("&", a, b), ~net.gate("&", a, c), ~net.gate("&", b, c))


@pytest.mark.parametrize("form", ["factored", "sop", "pos", "inverted-output"])
@pytest.mark.parametrize("pattern", range(8))
def test_every_form_of_majority_is_recognised(form: str, pattern: int) -> None:
    net = Netlist(3)
    literals = [~pi if pattern >> pi & 1 else pi for pi in net.pis]
    before = net.overview(_majority_form(net, form, *literals))

    after = _apply(before)

    assert _ops(after) == ["M"]
    assert after["nodes"][0]["level"] == 1
    assert truth_tables(after) == truth_tables(before)


@pytest.mark.parametrize("objective", ["energy", "gates"])
def test_majority_whose_products_are_needed_is_left_alone(objective: str) -> None:
    net = Netlist(3)
    a, b, c = net.pis
    products = [net.gate("&", x, y) for x, y in ((a, b), (a, c), (b, c))]
    before = net.overview(*products, net.gate("|", *products))

    assert _apply(before, objective=objective) == before


def _decomposed_majority(n: int) -> dict:
    """An ``n``-input majority made of two-input gates, one count at a time."""
    net = Netlist(n)
    need = n // 2 + 1
    at_least: dict[int, int] = {}
    for x in net.pis:
        for count in range(need, 0, -1):
            if count == 1:
                extra = x
            elif count - 1 in at_least:
                extra = net.gate("&", at_least[count - 1], x)
            else:
                continue
            at_least[count] = net.gate("|", at_least[count], extra) if count in at_least else extra
    # The last counts below ``need`` feed nothing: drop them.
    used = {at_least[need]}
    for node in reversed(net.nodes):
        if node["id"] in used:
            used.update(source for source, _ in node["fanin"])
    net.nodes = [node for node in net.nodes if node["id"] in used]
    return net.overview(at_least[need])


@pytest.mark.parametrize("n", [5, 7])
def test_wide_majorities_need_as_many_inputs(n: int) -> None:
    before = _decomposed_majority(n)

    after = _apply(before, max_inputs=n)
    narrow = _apply(before)

    assert _ops(after) == ["M"]
    assert len(after["nodes"][0]["fanin"]) == n
    assert truth_tables(after) == truth_tables(before)
    assert len(narrow["nodes"]) > 1
    assert all(len(node["fanout"][0]["input"]) <= 3 for node in narrow["nodes"])
    assert truth_tables(narrow) == truth_tables(before)


def _random_netlist(rng: random.Random, max_pis: int = 5, max_gates: int = 24) -> dict:
    """Two-input gates, rich in hidden majorities and XORs, with several outputs."""
    net = Netlist(rng.randint(3, max_pis), first_id=10, step=3)
    signals = list(net.pis)
    for _ in range(rng.randint(3, max_gates)):
        a, b, c = rng.sample(signals[-7:], 3)
        kind = rng.choice(("gate", "gate", "maj", "xor"))
        a, b, c = (x if rng.random() < 0.7 else ~x for x in (a, b, c))
        if kind == "gate":
            signals.append(net.gate(rng.choice("&&|^"), a, b))
        elif kind == "maj":
            either = net.gate("|", a, b)
            signals.append(net.gate("|", net.gate("&", a, b), net.gate("&", c, either)))
        else:
            left = net.gate("&", a, ~b)
            signals.append(net.gate("|", left, net.gate("&", ~a, b)))
    inner = signals[len(net.pis) :]
    return net.overview(*rng.sample(inner, min(len(inner), 2)), signals[-1])


def _check_rewrite(before: dict, after: dict) -> None:
    assert truth_tables(after) == truth_tables(before)
    kept = [(node["id"], k) for node in after["nodes"] for k in range(len(node["fanout"]))]
    for old, new in zip(signal_values(before), signal_values(after), strict=True):
        assert [new[signal] for signal in kept] == [old[signal] for signal in kept]
    assert len(after["nodes"]) <= len(before["nodes"])
    assert _depth(after) <= _depth(before)
    _circuit(after).validate_schema()


@pytest.mark.parametrize("max_inputs", [3, 5])
def test_random_circuits_keep_their_functions(max_inputs: int) -> None:
    """A second application gaining nothing holds for these seeds, not for every circuit."""
    rng = random.Random(max_inputs)
    rewritten = 0
    for case in range(60):
        before = _random_netlist(rng) if case % 3 else random_overview(rng, max_pis=6)
        original = copy.deepcopy(before)
        for objective in ("energy", "gates"):
            after = _apply(before, max_inputs=max_inputs, objective=objective)

            assert before == original, case
            _check_rewrite(before, after)
            if objective == "energy":
                assert _entropy(after) <= _entropy(before) + 1e-9, case
                again = _apply(after, max_inputs=max_inputs)
                assert _entropy(again) == pytest.approx(_entropy(after), abs=1e-9), case
                rewritten += after != before
    assert rewritten > 20


def test_result_does_not_share_lists_with_the_input() -> None:
    before = _full_adder()
    original = copy.deepcopy(before)
    for after in (_apply(before), _apply(before, xor=False)):
        for node in after["nodes"]:
            node["fanin"][0][0] = node["fanout"][0]["input"][0] = 99
            node["suport"].append(99)
        after["pis"].append(99)

    assert before == original


def _cone_table(nodes: dict, root: int, leaves: tuple) -> list[int] | None:
    """``root`` over free ``leaves``, or ``None`` if they do not cut it off."""
    rows = []
    for row in range(1 << len(leaves)):
        known = {leaf: row >> i & 1 for i, leaf in enumerate(leaves)}

        def value(signal: tuple, known: dict = known) -> int:
            if signal not in known:
                node = nodes[signal[0]]  # KeyError: a primary input that is no leaf.
                gate = node["fanout"][0]
                known[signal] = gate_value(
                    gate["op"],
                    [
                        value(tuple(node["fanin"][i])) ^ inv
                        for i, inv in zip(gate["input"], gate["invert"], strict=True)
                    ],
                )
            return known[signal]

        node = nodes[root]
        gate = node["fanout"][0]
        try:
            operands = [value(tuple(node["fanin"][i])) for i in gate["input"]]
        except KeyError:
            return None
        bits = [x ^ inv for x, inv in zip(operands, gate["invert"], strict=True)]
        rows.append(gate_value(gate["op"], bits))
    return rows


def _expected_gate(table: list[int], n: int) -> str | None:
    if n == 2:
        return "^" if table in ([0, 1, 1, 0], [1, 0, 0, 1]) else None
    if n not in (3, 5):
        return None
    for pattern in range(1 << n):
        rows = [
            gate_value("M", [(row >> i & 1) ^ (pattern >> i & 1) for i in range(n)])
            for row in range(1 << n)
        ]
        if rows == table:
            return "M"
    return None


@pytest.mark.parametrize("max_inputs, cases, gates", [(3, 25, 8), (5, 8, 5)])
def test_every_hidden_gate_is_found(max_inputs: int, cases: int, gates: int) -> None:
    """Candidates against trying every set of signals as leaves."""
    rng = random.Random(7)
    total = 0
    for _ in range(cases):
        overview = _random_netlist(rng, max_gates=gates)
        order = sorted(overview["nodes"], key=lambda node: node["level"])
        nodes = {node["id"]: node for node in order}
        found = _find_candidates(overview["pis"], order, max_inputs, True)
        signals = sorted([(pi, 0) for pi in overview["pis"]] + [(i, 0) for i in nodes])
        for root, node in nodes.items():
            cuts: list[set] = []
            expected = []
            for size in range(1, max_inputs + 1):
                for leaves in itertools.combinations([s for s in signals if s[0] != root], size):
                    table = _cone_table(nodes, root, leaves)
                    if table is None or any(cut < set(leaves) for cut in cuts):
                        continue
                    cuts.append(set(leaves))
                    op = _expected_gate(table, size)
                    gate = node["fanout"][0]
                    if op and (op, size) != (gate["op"], len(gate["input"])):
                        expected.append((leaves, op))
            assert [(leaves, op) for leaves, op, _ in found.get(root, [])] == expected
            total += len(expected)
    assert total > cases


def _with_choice(overview: dict, candidates: dict, choice: dict) -> dict:
    """The circuit in which every node uses its chosen gate, unused ones gone."""
    nodes = {node["id"]: node for node in overview["nodes"]}
    read = {source for node in nodes.values() for source, _ in node["fanin"]}
    for node_id, (leaves, op, inverts) in choice.items():
        gate = {"input": list(range(len(leaves))), "invert": list(inverts), "op": op}
        nodes[node_id] = {
            **nodes[node_id],
            "fanin": [list(leaf) for leaf in leaves],
            "fanout": [gate],
        }
    stack = [i for i in nodes if i not in read or i in overview["pos"]]
    needed = set()
    while stack:
        node_id = stack.pop()
        if node_id in nodes and node_id not in needed:
            needed.add(node_id)
            stack += [source for source, _ in nodes[node_id]["fanin"]]
    return {**overview, "nodes": [node for i, node in nodes.items() if i in needed]}


def test_selection_matches_exhaustive_search_on_small_circuits() -> None:
    """The search is local, so this is a property of these circuits, not a guarantee."""
    rng = random.Random(11)
    searched = 0
    for case in range(60):
        overview = _random_netlist(rng, max_pis=4, max_gates=5)
        order = sorted(overview["nodes"], key=lambda node: node["level"])
        candidates = _find_candidates(overview["pis"], order, 3, True)
        options = [[None, *found] for found in candidates.values()]
        if not options or math.prod(map(len, options)) > 128:
            continue
        searched += 1
        costs = []
        for picked in itertools.product(*options):
            choice = {i: gate for i, gate in zip(candidates, picked, strict=True) if gate}
            circuit = _with_choice(overview, candidates, choice)
            costs.append((_entropy(circuit), len(circuit["nodes"])))
        best = min(energy for energy, _ in costs)
        fewest = min(gates for energy, gates in costs if energy < best + 1e-9)

        after = _apply(overview)

        assert _entropy(after) == pytest.approx(best, abs=1e-9), case
        assert len(after["nodes"]) == fewest, case
        assert len(_apply(overview, objective="gates")["nodes"]) == min(g for _, g in costs), case
    assert searched > 30


def test_dangling_nodes_inner_outputs_and_id_gaps() -> None:
    net = Netlist(3, first_id=100, step=7)
    a, b, c = net.pis
    both = net.gate("&", a, b)
    maj = net.gate("|", both, net.gate("&", c, net.gate("|", a, b)))
    dangling = net.gate("&", ~a, c)
    top = net.gate("&", maj, c)
    before = net.overview(both, maj, a, top)
    before["nodes"].reverse()

    after = _apply(before)

    assert [node["id"] for node in after["nodes"]] == [top, dangling, maj, both]
    assert _ops(after) == ["&", "&", "M", "&"]
    assert [node["level"] for node in after["nodes"]] == [2, 1, 1, 1]
    assert after["pos"] == before["pos"]
    assert truth_tables(after) == truth_tables(before)


@needs_simulator
def test_multi_output_nodes_are_left_alone() -> None:
    fanned = _circuit(_full_adder()).apply(ENERGY_ORIENTED)
    multi = {node["id"]: copy.deepcopy(node) for node in fanned.node if len(node["fanout"]) > 1}
    assert multi
    before = fanned.to_json()

    after = fanned.apply(MAJORITY).to_json()

    fanned.validate_schema()
    assert truth_tables(after) == truth_tables(before)
    assert all(multi[node["id"]] == node for node in after["nodes"] if node["id"] in multi)


def test_very_deep_circuits_do_not_recurse() -> None:
    n = 20_000
    nodes = []
    last = 0
    for i in range(1, n + 1):
        nodes.append(
            {
                "id": n + i,
                "fanin": [[last, 0], [i, 0]],
                "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&|"[i % 2]}],
                "level": i,
                "suport": [0],
            }
        )
        last = n + i
    # A majority at the far end, so that there is something to select.
    a, b = last, 1
    for k, (op, x, y) in enumerate([("&", a, b), ("|", a, b)]):
        nodes.append(
            {
                "id": 3 * n + k,
                "fanin": [[x, 0], [y, 0]],
                "fanout": [{"input": [0, 1], "invert": [0, 0], "op": op}],
                "level": n + 1,
                "suport": [0],
            }
        )
    for k, (op, x, y) in enumerate([("&", 3 * n + 1, 2), ("|", 3 * n, 3 * n + 2)], start=2):
        nodes.append(
            {
                "id": 3 * n + k,
                "fanin": [[x, 0], [y, 0]],
                "fanout": [{"input": [0, 1], "invert": [0, 0], "op": op}],
                "level": n + k,
                "suport": [0],
            }
        )
    deep = {"file_name": "deep.v", "pis": list(range(n + 1)), "pos": [3 * n + 3], "nodes": nodes}

    after = apply_majority(deep, objective="gates")

    assert len(after["nodes"]) == n + 1
    assert after["nodes"][-1]["fanout"][0]["op"] == "M"
    assert after["nodes"][-1]["level"] == n + 1


def _no_simulation(*_args) -> dict:
    raise AssertionError("nothing had to be simulated")


def test_simulation_only_when_there_is_something_to_weigh() -> None:
    net = Netlist(2)
    plain = net.overview(net.gate("&", *net.pis))

    assert apply_majority(plain, energies=_no_simulation) == plain
    after = apply_majority(_full_adder(), objective="gates", energies=_no_simulation)
    assert len(after["nodes"]) == 3


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_inputs": 4}, "3, 5 or 7"),
        ({"max_inputs": 9}, "3, 5 or 7"),
        ({"max_inputs": 3.0}, "3, 5 or 7"),
        ({"max_inputs": True}, "3, 5 or 7"),
        ({"xor": 1}, "True or False"),
        ({"objective": "area"}, "'energy' or 'gates'"),
    ],
)
def test_bad_option_values_are_rejected(options: dict, message: str) -> None:
    circuit = _circuit(_full_adder())

    with pytest.raises(ValueError, match=message):
        circuit.apply(MAJORITY, **options)
    with pytest.raises(ValueError, match=message):
        get_pass("majority", **options)
    assert circuit.node == _full_adder()["nodes"]


@pytest.mark.parametrize("method", [ENERGY_ORIENTED, DEPTH_ORIENTED, MAJORITY])
def test_unknown_options_are_a_type_error(method: str) -> None:
    circuit = _circuit(_full_adder())

    with pytest.raises(TypeError, match=f"{method}.*effort"):
        circuit.apply(method, effort=2)
    if method != MAJORITY:
        with pytest.raises(TypeError, match=f"{method}.*max_inputs"):
            circuit.apply(method, max_inputs=3)
    assert circuit.node == _full_adder()["nodes"]


def test_unknown_method_lists_majority() -> None:
    with pytest.raises(ValueError, match="majority"):
        _circuit(_full_adder()).apply("area_oriented")


def test_apply_leaves_the_circuit_alone_when_the_simulation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(apply_methods, "_simulate_per_gate", _no_simulation)
    circuit = _circuit(_full_adder())
    circuit.entropy = 1.0

    with pytest.raises(AssertionError):
        circuit.apply(MAJORITY)
    assert (circuit.node, circuit.entropy) == (_full_adder()["nodes"], 1.0)

    assert circuit.apply(MAJORITY, objective="gates") is circuit
    assert len(circuit.node) == 3
    assert circuit.entropy is None


@needs_simulator
def test_apply_simulates_and_resets_the_entropy() -> None:
    circuit = _circuit(_full_adder())
    assert circuit.update_entropy(save_entropy=True) == pytest.approx(6.2549, abs=1e-4)

    assert circuit.apply(MAJORITY, gpu=False) is circuit

    assert circuit.entropy is None
    with pytest.raises(RuntimeError, match="saved partial files"):
        circuit.energy_in(circuit.node[0]["id"])
    assert circuit.update_entropy() == pytest.approx(4.0)


@needs_simulator
def test_pass_by_name_alias_and_config() -> None:
    circuit = _circuit(_decomposed_majority(5))
    nodes = copy.deepcopy(circuit.node)

    pipeline, context = Pipeline.from_config(
        {"passes": [{"majority": {"max_inputs": 5}}], "compute_entropy": True, "gpu": False}
    )
    report = pipeline.run(circuit, context)

    assert [row["step"] for row in report.rows()] == ["original", "majority"]
    assert len(report.final_circuit.node) == 1
    assert report.results[-1].entropy == pytest.approx(4.0)
    assert circuit.node == nodes
    for name in ("maj", "MAJORITY"):
        assert get_pass(name, objective="gates").name == "majority"


@needs_simulator
@pytest.mark.parametrize("method", ["majority", "maj"])
def test_cli_optimize(method: str, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    source = tmp_path / "adder.json"
    source.write_text(json.dumps(_full_adder()), encoding="utf-8")
    output = tmp_path / "out.json"

    assert main(["optimize", str(source), "--method", method, "-o", str(output)]) == 0

    assert "majority" in capsys.readouterr().out
    assert len(Circuitropy.from_json(output).node) == 3


@needs_simulator
@pytest.mark.skipif(not abc_available(), reason="ABC not installed")
def test_adder_comes_back_from_abc(tmp_path: Path) -> None:
    source = tmp_path / "adder.v"
    source.write_text(
        "module adder(a0, a1, a2, b0, b1, b2, c0, s0, s1, s2, c3);\n"
        "input a0, a1, a2, b0, b1, b2, c0; output s0, s1, s2, c3;\n"
        "wire c1, c2;\n"
        "assign s0 = a0 ^ b0 ^ c0;\n"
        "assign c1 = (a0 & b0) | (a0 & c0) | (b0 & c0);\n"
        "assign s1 = a1 ^ b1 ^ c1;\n"
        "assign c2 = (a1 & b1) | (a1 & c1) | (b1 & c1);\n"
        "assign s2 = a2 ^ b2 ^ c2;\n"
        "assign c3 = (a2 & b2) | (a2 & c2) | (b2 & c2);\n"
        "endmodule\n",
        encoding="utf-8",
    )
    adder = Circuitropy(str(source))
    mapped = run_abc(adder, "resyn2")
    original = adder.update_entropy()
    assert mapped.update_entropy() > original + 1

    restored = mapped.copy().apply(MAJORITY)

    assert truth_tables(restored.to_json()) == truth_tables(adder.to_json())
    assert restored.update_entropy() == pytest.approx(original, abs=1e-9)
