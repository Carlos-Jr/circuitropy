"""Recognition of majority and XOR gates hidden in networks of smaller gates.

Every single-output node is matched, over its cuts of up to ``max_inputs``
signals, against a majority with any inversions (and XOR/XNOR for two
signals); a local search then picks which of the gates found pay off. Outputs
and every signal that stays keep their functions, the number of gates and the
depth never grow, and with ``objective="energy"`` neither does the entropy.

The method is described in documentation/docs/guides/majority.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import cache, lru_cache, reduce
from itertools import groupby
from operator import and_, or_, xor
from typing import Any

MAJORITY = "majority"

MAX_INPUTS_CHOICES = (3, 5, 7)
OBJECTIVES = ("energy", "gates")

# Energies closer than this are the same: they differ only by rounding.
_TOLERANCE = 1e-9

Overview = dict[str, Any]
Node = dict[str, Any]
Energies = Callable[[Overview], Mapping[int, float]]
Signal = tuple[int, int]
# Leaves as ascending signal ranks, and the truth table over them.
Cut = tuple[tuple[int, ...], int]
# A gate that can stand for a node: the signals it reads, its op, its inversions.
Candidate = tuple[tuple[Signal, ...], str, tuple[int, ...]]
Cost = tuple[float, int]


def check_options(max_inputs: object, xor: object, objective: object) -> None:
    """Raise ``ValueError`` unless the options are ones the method accepts."""
    if type(max_inputs) is not int or max_inputs not in MAX_INPUTS_CHOICES:
        raise ValueError(f"max_inputs must be 3, 5 or 7 (got {max_inputs!r})")
    if not isinstance(xor, bool):
        raise ValueError(f"xor must be True or False (got {xor!r})")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be 'energy' or 'gates' (got {objective!r})")


def apply_majority(
    overview: Overview,
    *,
    max_inputs: int = 3,
    xor: bool = True,
    objective: str = "energy",
    energies: Energies | None = None,
) -> Overview:
    """Return a copy of ``overview`` with majority and XOR gates restored.

    ``energies`` maps an overview to the energy of each of its nodes; it is
    called once, and only for ``objective="energy"`` when some gate was found.
    """
    check_options(max_inputs, xor, objective)
    order = sorted(overview["nodes"], key=lambda node: node["level"])
    candidates = _find_candidates(overview["pis"], order, max_inputs, xor)
    if not candidates:
        return _copy_overview(overview, [_copy_node(node) for node in overview["nodes"]])

    if objective == "gates":
        weights = {node["id"]: [1.0] * (1 + len(candidates.get(node["id"], ()))) for node in order}
    elif energies is None:
        raise ValueError("objective='energy' needs a function that measures energies")
    else:
        weights = _measure(overview, order, candidates, energies)

    cover = _Cover(overview, order, candidates)
    original = dict.fromkeys(cover.options, 0)
    best = cover.search(weights, original)
    # Gates that only pay off together are out of reach of one change at a time,
    # so a second search starts from all of them.
    start = cover.search(
        {node: [0.0] * len(options) for node, options in cover.options.items()},
        {node: min(1, len(options) - 1) for node, options in cover.options.items()},
    )
    if objective == "energy":
        start = cover.search(weights, start)
    if _is_cheaper(cover.cost(weights, start), cover.cost(weights, best)):
        best = start
    return _rebuild(overview, order, candidates, cover.needed(best), best)


# ---------------------------------------------------------------- cuts


def _find_candidates(
    pis: list[int], order: list[Node], max_inputs: int, with_xor: bool
) -> dict[int, list[Candidate]]:
    """The gates each single-output node could be replaced with."""
    signals = sorted(
        [(pi, 0) for pi in pis]
        + [(node["id"], k) for node in order for k in range(len(node["fanout"]))]
    )
    rank = {signal: index for index, signal in enumerate(signals)}
    # A signal is its own trivial cut; inputs and multi-output nodes have no other.
    cuts: list[list[Cut]] = [[((index,), 0b10)] for index in range(len(signals))]
    found: dict[int, list[Candidate]] = {}

    for node in order:
        if len(node["fanout"]) != 1:
            continue
        gate = node["fanout"][0]
        source = {index: rank[tuple(node["fanin"][index])] for index in gate["input"]}
        reads = list(dict.fromkeys(source.values()))
        if not reads:
            continue
        matches = []
        for parts in _merge_cuts([cuts[read] for read in reads], max_inputs):
            leaves, table = _compose(gate, source, reads, parts)
            cuts[rank[node["id"], 0]].append((leaves, table))
            match = _gate_tables(len(leaves), with_xor).get(table)
            if match and (match[0], len(leaves)) != (gate["op"], len(gate["input"])):
                matches.append((len(leaves), leaves, match))
        if matches:
            found[node["id"]] = [
                (tuple(signals[leaf] for leaf in leaves), op, inverts)
                for _, leaves, (op, inverts) in sorted(matches)
            ]
    return found


def _merge_cuts(operands: list[list[Cut]], limit: int) -> list[tuple[Cut, ...]]:
    """One cut per operand for every non-dominated union of at most ``limit`` leaves.

    Dominated unions are dropped after each operand: whatever they would grow
    into is dominated as well. Cuts inside a surviving union all agree on the
    table: one that went past one of its leaves would make the union dominated.
    """
    # Bits are numbered per merge, so the masks stay short on large circuits.
    bit: dict[int, int] = {}
    merged: dict[int, tuple[Cut, ...]] = {0: ()}
    for position, cuts in enumerate(operands):
        masked = []
        for cut in cuts:
            mask = 0
            for leaf in cut[0]:
                mask |= bit.get(leaf) or bit.setdefault(leaf, 1 << len(bit))
            masked.append((mask, cut))
        grown: dict[int, tuple[Cut, ...]] = {}
        for mask, parts in merged.items():
            for other, cut in masked:
                union = mask | other
                if union not in grown and union.bit_count() <= limit:
                    grown[union] = (*parts, cut)
        # The cuts of a single operand are already free of dominated ones.
        merged = {mask: grown[mask] for mask in _non_dominated(list(grown))} if position else grown
    return list(merged.values())


def _non_dominated(masks: list[int]) -> list[int]:
    """The masks, all distinct, that are not a superset of another one."""
    kept: list[int] = []
    # Only a smaller mask can be inside another one.
    for _, group in groupby(sorted(masks, key=int.bit_count), key=int.bit_count):
        kept += [mask for mask in group if 0 not in map((~mask).__and__, kept)]
    return kept


# ---------------------------------------------------------------- truth tables


@cache
def _variable(index: int, n_vars: int) -> int:
    return sum(1 << row for row in range(1 << n_vars) if row >> index & 1)


@lru_cache(maxsize=1 << 16)
def _expand(table: int, positions: tuple[int, ...], n_vars: int) -> int:
    """``table`` rewritten over ``n_vars`` variables, its i-th one at ``positions[i]``.

    ``positions`` is ascending: the missing variables are inserted one by one.
    """
    rows = 1 << len(positions)
    for missing in range(n_vars):
        if missing in positions:
            continue
        half = 1 << missing
        wide = 0
        for start in range(0, rows, half):
            block = table >> start & ((1 << half) - 1)
            wide |= (block | block << half) << (2 * start)
        table, rows = wide, 2 * rows
    return table


def _evaluate(op: str, operands: list[int]) -> int:
    """Bit-parallel value of a gate."""
    if op == "&":
        return reduce(and_, operands)
    if op == "|":
        return reduce(or_, operands)
    if op == "^":
        return reduce(xor, operands)
    if op == "-":
        return operands[0]
    needed = len(operands) // 2 + 1
    # at_least[n]: the rows in which n or more of the operands seen so far are 1.
    at_least = [-1] + [0] * needed
    for value in operands:
        for n in range(needed, 0, -1):
            at_least[n] |= at_least[n - 1] & value
    return at_least[needed]


def _compose(
    gate: dict[str, Any], source: dict[int, int], reads: list[int], parts: tuple[Cut, ...]
) -> Cut:
    """The cut of a gate made of one cut per signal it reads."""
    union: set[int] = set()
    for leaves, _ in parts:
        union.update(leaves)
    merged = tuple(sorted(union))
    position = {leaf: i for i, leaf in enumerate(merged)}
    values = {
        read: _expand(table, tuple(map(position.__getitem__, leaves)), len(merged))
        for read, (leaves, table) in zip(reads, parts, strict=True)
    }
    full = (1 << (1 << len(merged))) - 1
    operands = [
        values[source[index]] ^ (full if invert else 0)
        for index, invert in zip(gate["input"], gate["invert"], strict=True)
    ]
    return merged, _evaluate(gate["op"], operands)


@cache
def _gate_tables(n_vars: int, with_xor: bool) -> dict[int, tuple[str, tuple[int, ...]]]:
    """The truth tables over ``n_vars`` leaves that are a gate worth restoring."""
    if n_vars == 2 and with_xor:
        return {0b0110: ("^", (0, 0)), 0b1001: ("^", (1, 0))}
    if n_vars < 3 or n_vars % 2 == 0:
        return {}
    full = (1 << (1 << n_vars)) - 1
    tables = {}
    # Majority is self-dual, so inverting inputs also covers an inverted output.
    for pattern in range(1 << n_vars):
        inverts = tuple(pattern >> i & 1 for i in range(n_vars))
        operands = [_variable(i, n_vars) ^ (full if inv else 0) for i, inv in enumerate(inverts)]
        tables[_evaluate("M", operands)] = ("M", inverts)
    return tables


# ---------------------------------------------------------------- selection


def _measure(
    overview: Overview,
    order: list[Node],
    candidates: dict[int, list[Candidate]],
    energies: Energies,
) -> dict[int, list[float]]:
    """Energy of every node and of every candidate, from a single simulation.

    Candidates are added to the circuit as extra gates. Whatever is chosen, the
    signals that stay keep their functions, so these energies keep holding.
    """
    next_id = 1 + max([*overview["pis"], *(node["id"] for node in order)])
    extra: list[Node] = []
    ids: dict[int, list[int]] = {}
    for node in order:
        ids[node["id"]] = [node["id"]]
        for candidate in candidates.get(node["id"], ()):
            extra.append({**_gate_node(node, candidate), "id": next_id})
            ids[node["id"]].append(next_id)
            next_id += 1
    measured = energies(_copy_overview(overview, [*overview["nodes"], *extra]))
    return {node: [measured[i] for i in group] for node, group in ids.items()}


def _is_cheaper(cost: Cost, other: Cost) -> bool:
    if abs(cost[0] - other[0]) > _TOLERANCE:
        return cost[0] < other[0]
    return cost[1] < other[1]


class _Cover:
    """Which nodes are needed once each has chosen the gate that implements it.

    Option 0 of a node is its own gate and option ``i`` its candidate ``i - 1``.
    A node is needed if it is a root or a needed node reads it.
    """

    def __init__(
        self, overview: Overview, order: list[Node], candidates: dict[int, list[Candidate]]
    ):
        inner = {node["id"] for node in order}
        self.order = [node["id"] for node in order]
        self.options: dict[int, list[tuple[int, ...]]] = {}
        read: set[int] = set()
        for node in order:
            gates = [node["fanin"], *(c[0] for c in candidates.get(node["id"], ()))]
            self.options[node["id"]] = [
                tuple(dict.fromkeys(source for source, _ in gate if source in inner))
                for gate in gates
            ]
            read.update(self.options[node["id"]][0])
        # Dangling nodes are kept: this is not a clean-up pass.
        self.roots = (inner - read) | (inner & set(overview["pos"]))

    def _count(self, choice: dict[int, int]) -> dict[int, int]:
        """References to every node, one extra for the roots."""
        refs = {node: int(node in self.roots) for node in self.order}
        for node in reversed(self.order):
            if refs[node]:
                for child in self.options[node][choice[node]]:
                    refs[child] += 1
        return refs

    def needed(self, choice: dict[int, int]) -> set[int]:
        return {node for node, count in self._count(choice).items() if count}

    def cost(self, weights: dict[int, list[float]], choice: dict[int, int]) -> Cost:
        needed = self.needed(choice)
        return math.fsum(weights[node][choice[node]] for node in needed), len(needed)

    def search(
        self, weights: dict[int, list[float]], start: dict[int, int]
    ) -> dict[int, int]:
        """Change one node at a time, from ``start``, while that lowers the cost.

        The cost of an option is what only this node needs when it takes it, as
        in the exact-area recovery of LUT mapping.
        """
        choice = dict(start)
        refs = self._count(choice)

        def reference(children: tuple[int, ...], step: int) -> Cost:
            """Add (``step`` 1) or drop (-1) a reader; cost of what comes or goes."""
            weight, gates = 0.0, 0
            stack = list(children)
            while stack:
                node = stack.pop()
                before = refs[node]
                refs[node] = before + step
                if before == (0 if step > 0 else 1):
                    weight += weights[node][choice[node]]
                    gates += 1
                    stack.extend(self.options[node][choice[node]])
            return weight, gates

        def trial(node: int, option: int) -> Cost:
            children = self.options[node][option]
            weight, gates = reference(children, 1)
            reference(children, -1)
            return weights[node][option] + weight, gates + 1

        changed = True
        while changed:
            changed = False
            for node in self.order:
                options = self.options[node]
                if len(options) == 1 or not refs[node]:
                    continue
                reference(options[choice[node]], -1)
                best, best_cost = choice[node], trial(node, choice[node])
                for option in range(len(options)):
                    if option == choice[node]:
                        continue
                    cost = trial(node, option)
                    if _is_cheaper(cost, best_cost):
                        best, best_cost = option, cost
                changed |= best != choice[node]
                choice[node] = best
                reference(options[best], 1)
        return choice


# ---------------------------------------------------------------- result


def _gate_node(node: Node, candidate: Candidate) -> Node:
    """``node`` implemented by ``candidate``."""
    leaves, op, inverts = candidate
    return {
        **node,
        "fanin": [list(leaf) for leaf in leaves],
        "fanout": [{"input": list(range(len(leaves))), "invert": list(inverts), "op": op}],
        "suport": list(node["suport"]),
    }


def _copy_node(node: Node) -> Node:
    return {
        **node,
        "fanin": [list(ref) for ref in node["fanin"]],
        "fanout": [
            {**entry, "input": list(entry["input"]), "invert": list(entry["invert"])}
            for entry in node["fanout"]
        ],
        "suport": list(node["suport"]),
    }


def _copy_overview(overview: Overview, nodes: list[Node]) -> Overview:
    return {
        "file_name": overview["file_name"],
        "pis": list(overview["pis"]),
        "pos": list(overview["pos"]),
        "nodes": nodes,
    }


def _rebuild(
    overview: Overview,
    order: list[Node],
    candidates: dict[int, list[Candidate]],
    needed: set[int],
    choice: dict[int, int],
) -> Overview:
    """The circuit of the needed nodes, with the levels of the new gates."""
    if not any(choice[node] for node in needed):
        return _copy_overview(overview, [_copy_node(node) for node in overview["nodes"]])
    built: dict[int, Node] = {}
    level = dict.fromkeys(overview["pis"], 0)
    for node in order:
        node_id = node["id"]
        if node_id not in needed:
            continue
        option = choice[node_id]
        new = _gate_node(node, candidates[node_id][option - 1]) if option else _copy_node(node)
        new["level"] = 1 + max((level[source] for source, _ in new["fanin"]), default=0)
        level[node_id] = new["level"]
        built[node_id] = new
    return _copy_overview(
        overview, [built[node["id"]] for node in overview["nodes"] if node["id"] in built]
    )
