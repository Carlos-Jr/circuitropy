"""Import of Verilog netlists as circuit overviews."""

from pathlib import Path

from .entropy_state import clear_saved_entropy
from .verilog_utils import build_gates, load_verilog, order_gates


def _build_signal_ids(inputs, gates):
    """Number the primary inputs and then the gate outputs, in netlist order."""
    signal_to_id: dict[str, int] = {}
    for name in inputs:
        if name in signal_to_id:
            raise ValueError(f"Duplicated primary input: {name}")
        signal_to_id[name] = len(signal_to_id)
    n_inputs = len(signal_to_id)
    for gate in gates:
        name = gate["output"]
        if name in signal_to_id:
            if signal_to_id[name] < n_inputs:
                raise ValueError(f"Signal '{name}' is both a primary input and a gate output")
            raise ValueError(f"Signal '{name}' is assigned more than once")
        signal_to_id[name] = len(signal_to_id)
    return signal_to_id


def _build_node_fanin_and_fanout(gate, signal_to_id):
    """Return the node's fanin references and its output's input/invert lists.

    A signal read twice gets a single fanin entry.
    """
    output_name = gate["output"]
    fanin_terms = gate["fanin"]

    fanin_refs: list[list[int]] = []
    ref_to_index: dict[tuple[int, int], int] = {}
    fanout_input: list[int] = []
    fanout_invert: list[int] = []

    for fanin_name, inv in fanin_terms:
        if fanin_name not in signal_to_id:
            raise ValueError(
                f"Signal '{fanin_name}' used by '{output_name}' has no assigned integer ID"
            )
        ref = (signal_to_id[fanin_name], 0)
        input_idx = ref_to_index.get(ref)
        if input_idx is None:
            input_idx = len(fanin_refs)
            ref_to_index[ref] = input_idx
            fanin_refs.append([ref[0], ref[1]])

        fanout_input.append(input_idx)
        fanout_invert.append(int(inv))

    return fanin_refs, fanout_input, fanout_invert


def _levels_and_supports(gates, signal_to_id, n_inputs):
    """Level and support of every signal, keyed by id.

    A support is a bit mask over the primary inputs, whose ids are
    ``0..n_inputs - 1``.
    """
    level_by_id = dict.fromkeys(range(n_inputs), 0)
    support_by_id = {pi: 1 << pi for pi in range(n_inputs)}
    for gate in order_gates(gates):
        level = 0
        support = 0
        for name in gate["signal_inputs"]:
            source_id = signal_to_id[name]
            level = max(level, level_by_id[source_id])
            support |= support_by_id[source_id]
        gate_id = signal_to_id[gate["output"]]
        level_by_id[gate_id] = level + 1
        support_by_id[gate_id] = support
    return level_by_id, support_by_id


def _bit_positions(mask):
    """Positions of the bits set in ``mask``, ascending."""
    return [bit for bit, digit in enumerate(reversed(f"{mask:b}")) if digit == "1"]


def _compute_overview(verilog_path: str):
    inputs, outputs, wires, assigns = load_verilog(verilog_path)
    assign_dests = [dest for dest, _ in assigns]
    # A dict keeps the declaration order and answers membership at once.
    all_signals = dict.fromkeys(inputs + outputs + wires + assign_dests)

    gates = build_gates(assigns, all_signals)
    signal_to_id = _build_signal_ids(inputs, gates)
    fanins = [_build_node_fanin_and_fanout(gate, signal_to_id) for gate in gates]
    level_by_id, support_by_id = _levels_and_supports(gates, signal_to_id, len(inputs))

    # Gate ids were handed out in this same order, so the nodes come out sorted.
    nodes = []
    for gate, (fanin, fanout_input, fanout_invert) in zip(gates, fanins, strict=True):
        gate_id = signal_to_id[gate["output"]]
        nodes.append(
            {
                "id": gate_id,
                "fanin": fanin,
                "fanout": [
                    {"input": fanout_input, "invert": fanout_invert, "op": gate["op"]}
                ],
                "level": level_by_id[gate_id],
                "suport": _bit_positions(support_by_id[gate_id]),
            }
        )

    pos = []
    for output_name in outputs:
        if output_name not in signal_to_id:
            raise ValueError(f"Output '{output_name}' has no driver in the parsed netlist")
        pos.append(signal_to_id[output_name])

    return {
        "file_name": Path(verilog_path).name,
        "pis": [signal_to_id[name] for name in inputs],
        "pos": pos,
        "nodes": nodes,
    }


def generate_overview(self):
    """Parse ``self.verilog_path``, load it into this object and return the overview."""
    if not self.verilog_path:
        raise ValueError(
            "This Circuitropy object has no verilog_path. "
            "Initialize with Circuitropy('netlist.v') or assign verilog_path before generate_overview()."
        )
    overview = _compute_overview(self.verilog_path)
    self.file_name = overview["file_name"]
    self.pi = overview["pis"]
    self.po = overview["pos"]
    self.node = overview["nodes"]
    self.entropy = None
    clear_saved_entropy(self)
    return overview


def _state_overview(self):
    """The circuit as a bare overview dict, sharing its lists with the object."""
    return {
        "file_name": self.file_name,
        "pis": self.pi,
        "pos": self.po,
        "nodes": self.node,
    }
