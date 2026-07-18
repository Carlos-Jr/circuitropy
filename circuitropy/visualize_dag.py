from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from .generate_overview import _state_overview

Edge = tuple[int, int, int, bool]
Point = tuple[float, float]


def _parse_level_window(level_window: Sequence[int] | None) -> tuple[int, int] | None:
    if level_window is None:
        return None
    if len(level_window) != 2:
        raise ValueError("level_window must contain exactly two integers: [start, end]")
    start, end = level_window
    if not isinstance(start, int) or not isinstance(end, int):
        raise ValueError("level_window values must be integers")
    if start > end:
        raise ValueError("level_window start must be <= end")
    return start, end


def _node_role(node_id: int, pis: set[int], pos: set[int]) -> str:
    if node_id in pis and node_id in pos:
        return "input_output"
    if node_id in pis:
        return "input"
    if node_id in pos:
        return "output"
    return "internal"


def _node_color(role: str, has_mixed_fanout_ops: bool) -> str:
    if role in ("input", "input_output"):
        return "#111827"
    if has_mixed_fanout_ops:
        return "#4DA3D9"
    return "#F8FAFC"


def _label_color(role: str) -> str:
    if role in ("input", "input_output"):
        return "#FFFFFF"
    return "#111827"


_FANOUT_EDGE_COLORS = (
    "#000000",  # fanout 0 -> black
    "#D62728",  # fanout 1 -> red
    "#1F77B4",  # fanout 2 -> blue
    "#2CA02C",  # fanout 3 -> green
    "#9467BD",  # fanout 4 -> purple
    "#FF7F0E",  # fanout 5 -> orange
    "#17BECF",  # fanout 6 -> cyan
    "#8C564B",  # fanout 7 -> brown
)


def _fanout_color(output_index: int) -> str:
    if output_index < 0:
        output_index = 0
    return _FANOUT_EDGE_COLORS[output_index % len(_FANOUT_EDGE_COLORS)]


def _primary_gate_op(fanout_ops: list[str]) -> str:
    for op in fanout_ops:
        if op != "-":
            return op
    return fanout_ops[0] if fanout_ops else ""


def _gate_label(
    node_id: int,
    node_kind_by_id: dict[int, str],
    pi_count: int,
    pis: set[int],
    pos: set[int],
) -> str:
    role = _node_role(node_id, pis, pos)
    if role == "input":
        return f"PI {node_id}"
    if role == "input_output":
        return f"PI {node_id}"
    gate = node_kind_by_id.get(node_id, "")
    adjusted_id = node_id - pi_count
    return f"{gate} {adjusted_id}" if gate else str(adjusted_id)


def _group_by_level(
    node_ids: Iterable[int],
    level_by_id: dict[int, int],
) -> list[tuple[int, list[int]]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for node_id in node_ids:
        grouped[level_by_id[node_id]].append(node_id)
    return [(level, sorted(grouped[level])) for level in sorted(grouped)]


def _centered_offsets(count: int, step: float, max_abs: float) -> list[float]:
    offsets = [(i - (count - 1) / 2.0) * step for i in range(count)]
    largest = max((abs(value) for value in offsets), default=0.0)
    if largest > max_abs:
        scale = max_abs / largest
        offsets = [value * scale for value in offsets]
    return offsets


def _weighted_neighbor_score(
    graph: object,
    node_id: int,
    neighbors: Iterable[int],
    centered_index_by_id: dict[int, float],
) -> float | None:
    total = 0.0
    total_weight = 0.0
    for neighbor in neighbors:
        if neighbor not in centered_index_by_id:
            continue
        weight = 1.0
        if graph.has_edge(neighbor, node_id):
            weight = float(graph[neighbor][node_id].get("weight", 1.0))
        elif graph.has_edge(node_id, neighbor):
            weight = float(graph[node_id][neighbor].get("weight", 1.0))
        total += centered_index_by_id[neighbor] * weight
        total_weight += weight
    if total_weight == 0.0:
        return None
    return total / total_weight


def _centered_index_by_id(
    ordered_by_level: dict[int, list[int]],
) -> dict[int, float]:
    centered: dict[int, float] = {}
    for nodes in ordered_by_level.values():
        count = len(nodes)
        for index, node_id in enumerate(nodes):
            centered[node_id] = index - (count - 1) / 2.0
    return centered


def _networkx_ordered_levels(
    grouped_levels: list[tuple[int, list[int]]],
    graph: object,
    iterations: int = 8,
) -> list[tuple[int, list[int]]]:
    if len(grouped_levels) <= 1:
        return grouped_levels

    levels = [level for level, _ in grouped_levels]
    ordered_by_level = {level: list(nodes) for level, nodes in grouped_levels}

    for _ in range(iterations):
        for level in levels[1:]:
            centered = _centered_index_by_id(ordered_by_level)
            current_nodes = ordered_by_level[level]
            current_center = (len(current_nodes) - 1) / 2.0
            scored = []
            for index, node_id in enumerate(current_nodes):
                score = _weighted_neighbor_score(
                    graph,
                    node_id,
                    graph.predecessors(node_id),
                    centered,
                )
                if score is None:
                    score = index - current_center
                scored.append((score, index, node_id))
            ordered_by_level[level] = [node_id for _, _, node_id in sorted(scored)]

        for level in reversed(levels[:-1]):
            centered = _centered_index_by_id(ordered_by_level)
            current_nodes = ordered_by_level[level]
            current_center = (len(current_nodes) - 1) / 2.0
            scored = []
            for index, node_id in enumerate(current_nodes):
                score = _weighted_neighbor_score(
                    graph,
                    node_id,
                    graph.successors(node_id),
                    centered,
                )
                if score is None:
                    score = index - current_center
                scored.append((score, index, node_id))
            ordered_by_level[level] = [node_id for _, _, node_id in sorted(scored)]

    return [(level, ordered_by_level[level]) for level in levels]


def _build_layout_graph(
    visible_ids: set[int],
    visible_edges: Sequence[Edge],
    level_by_id: dict[int, int],
) -> object:
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "networkx is required for DAG visualization. Install it with: pip install networkx"
        ) from exc

    graph = nx.DiGraph()
    for node_id in visible_ids:
        graph.add_node(node_id, subset=level_by_id[node_id])
    for src, dst, _, _ in visible_edges:
        if src == dst:
            continue
        if graph.has_edge(src, dst):
            graph[src][dst]["weight"] += 1
        else:
            graph.add_edge(src, dst, weight=1)
    return graph


def _build_positions(
    grouped_levels: list[tuple[int, list[int]]],
    orientation: str,
    layout_graph: object,
) -> tuple[dict[int, Point], dict[int, float], tuple[float, float, float, float]]:
    grouped_levels = _networkx_ordered_levels(grouped_levels, layout_graph)

    pos: dict[int, Point] = {}
    axis_by_level: dict[int, float] = {}

    level_gap = 4.4
    node_gap = 2.2
    max_span = 0.0

    for level_idx, (level, node_ids) in enumerate(grouped_levels):
        axis_value = level_idx * level_gap
        axis_by_level[level] = axis_value

        count = len(node_ids)
        for i, node_id in enumerate(node_ids):
            offset = (i - (count - 1) / 2.0) * node_gap
            if orientation == "horizontal":
                x, y = axis_value, -offset
            else:
                x, y = offset, -axis_value
            pos[node_id] = (x, y)
            max_span = max(max_span, abs(offset))

    if orientation == "horizontal":
        x_min = -1.8
        x_max = (len(grouped_levels) - 1) * level_gap + 1.8 if grouped_levels else 1.8
        y_min = -(max_span + 2.2)
        y_max = max_span + 2.2
    else:
        x_min = -(max_span + 2.2)
        x_max = max_span + 2.2
        y_min = -((len(grouped_levels) - 1) * level_gap + 1.8) if grouped_levels else -1.8
        y_max = 1.8

    return pos, axis_by_level, (x_min, x_max, y_min, y_max)


def _long_range_rad(
    src: int,
    dst: int,
    level_by_id: dict[int, int],
    pos_by_id: dict[int, tuple[float, float]],
    grouped_levels: list[tuple[int, list[int]]],
    orientation: str,
    clearance: float = 0.8,
) -> float:
    """
    Returns an arc3 curvature (rad) for edges that skip multiple levels so they
    route above or below the intermediate-level nodes instead of passing through them.

    For arc3, the perpendicular displacement at the midpoint ≈ rad * dist / 2, so
        rad = 2 * required_deflection / dist.

    The sign follows matplotlib's arc3 convention:
      - horizontal layout (arrow goes +x): rad > 0 → curves upward (+y)
      - vertical layout   (arrow goes -y): rad > 0 → curves rightward (+x)
    """
    src_level = level_by_id[src]
    dst_level = level_by_id[dst]

    if abs(dst_level - src_level) <= 1:
        return 0.0

    x0, y0 = pos_by_id[src]
    x1, y1 = pos_by_id[dst]

    min_level = min(src_level, dst_level)
    max_level = max(src_level, dst_level)

    if orientation == "horizontal":
        def get_trans(nid):
            return pos_by_id[nid][1]
        trans_mid = (y0 + y1) / 2.0
    else:
        def get_trans(nid):
            return pos_by_id[nid][0]
        trans_mid = (x0 + x1) / 2.0

    intermediate_trans = [
        get_trans(nid)
        for level, nodes in grouped_levels
        if min_level < level < max_level
        for nid in nodes
    ]

    if not intermediate_trans:
        return 0.0

    trans_max = max(intermediate_trans)
    trans_min = min(intermediate_trans)

    # Edge midpoint is already clear of all intermediate nodes — no correction needed.
    if trans_mid > trans_max + clearance or trans_mid < trans_min - clearance:
        return 0.0

    dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if dist < 1e-6:
        return 0.0

    # Deflection needed to clear above (+) vs below (-) the intermediate cluster.
    deflect_pos = (trans_max + clearance) - trans_mid
    deflect_neg = (trans_min - clearance) - trans_mid

    deflection = deflect_pos if abs(deflect_pos) <= abs(deflect_neg) else deflect_neg

    rad = 2.0 * deflection / dist
    return max(-0.45, min(0.45, rad))


def _transverse_value(
    node_id: int,
    pos_by_id: dict[int, Point],
    orientation: str,
) -> float:
    x, y = pos_by_id[node_id]
    return y if orientation == "horizontal" else x


def _spread_edge_values(
    edges: Sequence[Edge],
    key_func: Callable[[Edge], object],
    sort_key_func: Callable[[Edge], object],
    step: float,
    max_abs: float,
) -> dict[Edge, float]:
    values: dict[Edge, float] = defaultdict(float)
    groups: dict[object, list[Edge]] = defaultdict(list)
    for edge in edges:
        groups[key_func(edge)].append(edge)

    for group_edges in groups.values():
        if len(group_edges) <= 1:
            continue
        ordered = sorted(group_edges, key=sort_key_func)
        for edge, offset in zip(ordered, _centered_offsets(len(ordered), step, max_abs), strict=False):
            values[edge] += offset
    return dict(values)


def _edge_port_offsets(
    visible_edges: Sequence[Edge],
    level_by_id: dict[int, int],
    pos_by_id: dict[int, Point],
    orientation: str,
) -> tuple[dict[Edge, float], dict[Edge, float]]:
    def transverse(node_id: int) -> float:
        return _transverse_value(node_id, pos_by_id, orientation)

    source_offsets = _spread_edge_values(
        visible_edges,
        key_func=lambda edge: edge[0],
        sort_key_func=lambda edge: (
            level_by_id[edge[1]],
            transverse(edge[1]),
            edge[1],
            edge[2],
            edge[3],
        ),
        step=0.13,
        max_abs=0.34,
    )
    target_offsets = _spread_edge_values(
        visible_edges,
        key_func=lambda edge: edge[1],
        sort_key_func=lambda edge: (
            level_by_id[edge[0]],
            transverse(edge[0]),
            edge[0],
            edge[2],
            edge[3],
        ),
        step=0.13,
        max_abs=0.34,
    )
    return source_offsets, target_offsets


def _edge_curvatures(
    visible_edges: Sequence[Edge],
    level_by_id: dict[int, int],
    pos_by_id: dict[int, Point],
    grouped_levels: list[tuple[int, list[int]]],
    orientation: str,
) -> dict[Edge, float]:
    def transverse(node_id: int) -> float:
        return _transverse_value(node_id, pos_by_id, orientation)

    curvature: dict[Edge, float] = defaultdict(float)

    for edge, offset in _spread_edge_values(
        visible_edges,
        key_func=lambda edge: (edge[0], edge[1]),
        sort_key_func=lambda edge: (edge[2], edge[3]),
        step=0.22,
        max_abs=0.38,
    ).items():
        curvature[edge] += offset

    for edge, offset in _spread_edge_values(
        visible_edges,
        key_func=lambda edge: (edge[0], level_by_id[edge[1]]),
        sort_key_func=lambda edge: (
            transverse(edge[1]),
            edge[1],
            edge[2],
            edge[3],
        ),
        step=0.07,
        max_abs=0.16,
    ).items():
        curvature[edge] += offset

    for edge, offset in _spread_edge_values(
        visible_edges,
        key_func=lambda edge: (level_by_id[edge[0]], edge[1]),
        sort_key_func=lambda edge: (
            transverse(edge[0]),
            edge[0],
            edge[2],
            edge[3],
        ),
        step=0.07,
        max_abs=0.16,
    ).items():
        curvature[edge] += offset

    for edge, offset in _spread_edge_values(
        visible_edges,
        key_func=lambda edge: (
            level_by_id[edge[0]],
            level_by_id[edge[1]],
            round((transverse(edge[0]) + transverse(edge[1])) / 0.9),
        ),
        sort_key_func=lambda edge: (
            transverse(edge[0]),
            transverse(edge[1]),
            edge[0],
            edge[1],
            edge[2],
            edge[3],
        ),
        step=0.035,
        max_abs=0.10,
    ).items():
        curvature[edge] += offset

    long_range_cache: dict[tuple[int, int], float] = {}
    for src, dst, _, _ in visible_edges:
        key = (src, dst)
        if key not in long_range_cache:
            long_range_cache[key] = _long_range_rad(
                src,
                dst,
                level_by_id,
                pos_by_id,
                grouped_levels,
                orientation,
            )

    return {
        edge: max(-0.58, min(0.58, curvature[edge] + long_range_cache[(edge[0], edge[1])]))
        for edge in visible_edges
    }


def _with_transverse_offset(
    point: Point,
    offset: float,
    orientation: str,
) -> Point:
    x, y = point
    if orientation == "horizontal":
        return x, y + offset
    return x + offset, y


def _hidden_stub_offset(
    node_id: int,
    pos_by_id: dict[int, Point],
    orientation: str,
    direction: str,
) -> float:
    trans_values = [
        _transverse_value(other_id, pos_by_id, orientation)
        for other_id in pos_by_id
        if other_id != node_id
    ]
    if not trans_values:
        return 0.65

    trans = _transverse_value(node_id, pos_by_id, orientation)
    center = (min(trans_values) + max(trans_values)) / 2.0
    sign = 1.0 if trans >= center else -1.0
    if direction == "outgoing":
        sign *= -1.0
    return sign * 0.7


def _draw_po_stubs(
    ax,
    pos_raw: list[int],
    visible_ids: set[int],
    pos_by_id: dict[int, Point],
    orientation: str,
) -> None:
    for po_index, node_id in enumerate(pos_raw):
        if node_id not in visible_ids:
            continue

        x, y = pos_by_id[node_id]
        if orientation == "horizontal":
            start = (x, y)
            end = (x + 1.15, y)
            text_xy = (end[0] + 0.1, end[1] + 0.22)
            ha, va = "left", "bottom"
        else:
            start = (x, y)
            end = (x, y - 1.05)
            text_xy = (end[0] + 0.24, end[1] + 0.12)
            ha, va = "left", "center"

        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="#111827",
            linewidth=1.2,
            solid_capstyle="round",
            zorder=2.7,
        )
        ax.text(
            text_xy[0],
            text_xy[1],
            f"PO{po_index}",
            ha=ha,
            va=va,
            fontsize=8,
            color="#111827",
            zorder=6,
        )


def visualize_dag(
    self,
    output_path: str,
    orientation: str = "horizontal",
    level_window: Sequence[int] | None = None,
    figsize: tuple[float, float] = (14.0, 8.0),
    dpi: int = 180,
) -> None:
    """
    Renderiza o circuito como um grafo direcionado aciclico (DAG) em imagem.

    Args:
        output_path: Caminho da imagem de saida (ex.: dag.png, dag.svg, dag.pdf).
        orientation: "horizontal" (niveis da esquerda para direita) ou
            "vertical" (niveis de cima para baixo).
        level_window: Faixa de niveis [inicio, fim] para renderizacao parcial.
            Ex.: [4, 10].
        figsize: Tamanho da figura em polegadas.
        dpi: Resolucao da figura.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for DAG visualization. Install it with: pip install matplotlib"
        ) from exc

    if orientation not in ("horizontal", "vertical"):
        raise ValueError("orientation must be 'horizontal' or 'vertical'")

    parsed_window = _parse_level_window(level_window)

    overview = _state_overview(self)
    pis_raw = overview["pis"]
    pos_raw = overview["pos"]
    nodes_raw = overview["nodes"]

    if not isinstance(pis_raw, list) or not all(isinstance(v, int) for v in pis_raw):
        raise ValueError("Overview field 'pis' must be a list of integers")
    if not isinstance(pos_raw, list) or not all(isinstance(v, int) for v in pos_raw):
        raise ValueError("Overview field 'pos' must be a list of integers")
    if not isinstance(nodes_raw, list):
        raise ValueError("Overview field 'nodes' must be a list")

    pis = set(pis_raw)
    pos = set(pos_raw)

    node_kind_by_id: dict[int, str] = {}
    fanout_ops_by_id: dict[int, set[str]] = {}
    edge_set: set[tuple[int, int, int, bool]] = set()
    node_ids = set(pis) | set(pos)

    level_by_id: dict[int, int] = {}
    for node in nodes_raw:
        if not isinstance(node, dict):
            raise ValueError("Each node must be an object")
        node_id = node.get("id")
        fanin = node.get("fanin")
        fanout = node.get("fanout")
        node_level = node.get("level", 0)

        if not isinstance(node_id, int):
            raise ValueError("Each node must contain integer field 'id'")
        if not isinstance(fanin, list):
            raise ValueError(f"Node {node_id} fanin must be a list")
        if not isinstance(fanout, list) or not fanout:
            raise ValueError(f"Node {node_id} fanout must be a non-empty list")
        if not isinstance(node_level, int):
            raise ValueError(f"Node {node_id} field 'level' must be an integer")

        fanout_ops: list[str] = []
        invert_by_fanin: dict[int, set[bool]] = defaultdict(set)
        for fanout_idx, fanout_entry in enumerate(fanout):
            if not isinstance(fanout_entry, dict):
                raise ValueError(
                    f"Node {node_id} has invalid fanout entry at index {fanout_idx}"
                )
            op = fanout_entry.get("op")
            if op not in ("&", "|", "^", "M", "-"):
                raise ValueError(
                    f"Unsupported node operator for id {node_id} fanout[{fanout_idx}]: {op}"
                )
            input_raw = fanout_entry.get("input")
            invert_raw = fanout_entry.get("invert")
            if not isinstance(input_raw, list) or not isinstance(invert_raw, list):
                raise ValueError(
                    f"Node {node_id} fanout[{fanout_idx}] must contain list fields 'input' and 'invert'"
                )
            if len(input_raw) != len(invert_raw):
                raise ValueError(
                    f"Node {node_id} fanout[{fanout_idx}] fields 'input' and 'invert' must have the same length"
                )
            for local_idx, inv in zip(input_raw, invert_raw, strict=False):
                invert_by_fanin[local_idx].add(bool(inv))
            fanout_ops.append(op)

        node_kind_by_id[node_id] = _primary_gate_op(fanout_ops)
        fanout_ops_by_id[node_id] = set(fanout_ops)
        level_by_id[node_id] = node_level
        node_ids.add(node_id)

        for fanin_idx, item in enumerate(fanin):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"Node {node_id} has invalid fanin entry: {item}")
            src, output_index = item
            if not isinstance(src, int) or not isinstance(output_index, int) or output_index < 0:
                raise ValueError(f"Node {node_id} has invalid fanin literal: {item}")
            invert_variants = invert_by_fanin.get(fanin_idx) or {False}
            for inverted in invert_variants:
                edge_set.add((src, node_id, output_index, inverted))
            node_ids.add(src)

    for node_id in node_ids:
        if node_id not in level_by_id:
            level_by_id[node_id] = 0

    if not node_ids:
        raise ValueError("Overview has no nodes to visualize")

    has_mixed_fanout_ops_by_id = {
        node_id: node_id not in pis and len(fanout_ops_by_id.get(node_id, set())) > 1
        for node_id in node_ids
    }

    if parsed_window is None:
        visible_ids = set(node_ids)
        range_start = min(level_by_id.values())
        range_end = max(level_by_id.values())
    else:
        range_start, range_end = parsed_window
        visible_ids = {
            node_id
            for node_id in node_ids
            if range_start <= level_by_id[node_id] <= range_end
        }
        if not visible_ids:
            raise ValueError(
                f"No nodes found in level window [{range_start}, {range_end}]"
            )

    incoming_hidden: dict[int, int] = defaultdict(int)
    outgoing_hidden: dict[int, int] = defaultdict(int)
    visible_edges: list[Edge] = []
    for src, dst, out_idx, inverted in sorted(edge_set):
        src_visible = src in visible_ids
        dst_visible = dst in visible_ids
        if src_visible and dst_visible:
            visible_edges.append((src, dst, out_idx, inverted))
            continue
        if dst_visible and level_by_id[src] < range_start:
            incoming_hidden[dst] += 1
        if src_visible and level_by_id[dst] > range_end:
            outgoing_hidden[src] += 1

    grouped = _group_by_level(visible_ids, level_by_id)
    layout_graph = _build_layout_graph(visible_ids, visible_edges, level_by_id)
    pos_by_id, axis_by_level, (x_min, x_max, y_min, y_max) = _build_positions(
        grouped, orientation, layout_graph
    )
    edge_curvature_by_edge = _edge_curvatures(
        visible_edges, level_by_id, pos_by_id, grouped, orientation
    )
    source_port_offsets, target_port_offsets = _edge_port_offsets(
        visible_edges, level_by_id, pos_by_id, orientation
    )

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    for level, axis_value in axis_by_level.items():
        if orientation == "horizontal":
            ax.axvline(axis_value, color="#5F6B7A", linestyle="--", linewidth=1.0, alpha=0.35)
            ax.text(
                axis_value,
                y_max - 0.25,
                f"L{level}",
                ha="center",
                va="top",
                fontsize=9,
                color="#2C3E50",
            )
        else:
            y = -axis_value
            ax.axhline(y, color="#5F6B7A", linestyle="--", linewidth=1.0, alpha=0.35)
            ax.text(
                x_min + 0.25,
                y,
                f"L{level}",
                ha="left",
                va="bottom",
                fontsize=9,
                color="#2C3E50",
            )

    for edge in visible_edges:
        src, dst, out_idx, inverted = edge
        x0, y0 = _with_transverse_offset(
            pos_by_id[src], source_port_offsets.get(edge, 0.0), orientation
        )
        x1, y1 = _with_transverse_offset(
            pos_by_id[dst], target_port_offsets.get(edge, 0.0), orientation
        )
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "->",
                "linewidth": 1.2,
                "color": _fanout_color(out_idx),
                "linestyle": "--" if inverted else "-",
                "alpha": 0.86,
                "shrinkA": 15,
                "shrinkB": 15,
                "connectionstyle": f"arc3,rad={edge_curvature_by_edge[edge]:.3f}",
            },
        )

    if orientation == "horizontal":
        left_stub_x = x_min + 0.4
        right_stub_x = x_max - 0.4
        for dst, count in incoming_hidden.items():
            x1, y1 = pos_by_id[dst]
            stub_offset = _hidden_stub_offset(dst, pos_by_id, orientation, "incoming")
            ax.annotate(
                "",
                xy=(x1 - 0.35, y1),
                xytext=(left_stub_x, y1 + stub_offset),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.0,
                    "color": "#7F8C8D",
                    "linestyle": ":",
                    "alpha": 0.75,
                    "connectionstyle": "arc3,rad=0.220",
                },
            )
            ax.text(left_stub_x - 0.1, y1 + stub_offset + 0.15, f"+{count}", fontsize=8, ha="right", va="bottom")
        for src, count in outgoing_hidden.items():
            x0, y0 = pos_by_id[src]
            stub_offset = _hidden_stub_offset(src, pos_by_id, orientation, "outgoing")
            ax.annotate(
                "",
                xy=(right_stub_x, y0 + stub_offset),
                xytext=(x0 + 0.35, y0),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.0,
                    "color": "#7F8C8D",
                    "linestyle": ":",
                    "alpha": 0.75,
                    "connectionstyle": "arc3,rad=0.220",
                },
            )
            ax.text(right_stub_x + 0.1, y0 + stub_offset + 0.15, f"+{count}", fontsize=8, ha="left", va="bottom")
    else:
        top_stub_y = y_max - 0.4
        bottom_stub_y = y_min + 0.4
        for dst, count in incoming_hidden.items():
            x1, y1 = pos_by_id[dst]
            stub_offset = _hidden_stub_offset(dst, pos_by_id, orientation, "incoming")
            ax.annotate(
                "",
                xy=(x1, y1 + 0.35),
                xytext=(x1 + stub_offset, top_stub_y),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.0,
                    "color": "#7F8C8D",
                    "linestyle": ":",
                    "alpha": 0.75,
                    "connectionstyle": "arc3,rad=0.220",
                },
            )
            ax.text(x1 + stub_offset + 0.12, top_stub_y + 0.05, f"+{count}", fontsize=8, ha="left", va="bottom")
        for src, count in outgoing_hidden.items():
            x0, y0 = pos_by_id[src]
            stub_offset = _hidden_stub_offset(src, pos_by_id, orientation, "outgoing")
            ax.annotate(
                "",
                xy=(x0 + stub_offset, bottom_stub_y),
                xytext=(x0, y0 - 0.35),
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 1.0,
                    "color": "#7F8C8D",
                    "linestyle": ":",
                    "alpha": 0.75,
                    "connectionstyle": "arc3,rad=0.220",
                },
            )
            ax.text(x0 + stub_offset + 0.12, bottom_stub_y - 0.05, f"+{count}", fontsize=8, ha="left", va="top")

    _draw_po_stubs(ax, pos_raw, visible_ids, pos_by_id, orientation)

    visible_ids_sorted = sorted(visible_ids)
    ax.scatter(
        [pos_by_id[node_id][0] for node_id in visible_ids_sorted],
        [pos_by_id[node_id][1] for node_id in visible_ids_sorted],
        s=950,
        c=[
            _node_color(
                _node_role(node_id, pis, pos),
                has_mixed_fanout_ops_by_id.get(node_id, False),
            )
            for node_id in visible_ids_sorted
        ],
        marker="o",
        edgecolors="#1F2933",
        linewidths=1.0,
        zorder=3,
    )

    for node_id in visible_ids_sorted:
        x, y = pos_by_id[node_id]
        role = _node_role(node_id, pis, pos)
        ax.text(
            x,
            y,
            _gate_label(node_id, node_kind_by_id, len(pis), pis, pos),
            ha="center",
            va="center",
            fontsize=8,
            color=_label_color(role),
            zorder=4,
        )

    all_levels = set(level_by_id.values())
    hidden_before = sorted(level for level in all_levels if level < range_start)
    hidden_after = sorted(level for level in all_levels if level > range_end)

    info_lines: list[str] = []
    if hidden_before:
        info_lines.append(
            f"Niveis ocultos anteriores: {hidden_before[0]}..{hidden_before[-1]}"
        )
    if hidden_after:
        info_lines.append(
            f"Niveis ocultos posteriores: {hidden_after[0]}..{hidden_after[-1]}"
        )
    if parsed_window is not None:
        info_lines.append(f"Faixa exibida: {range_start}..{range_end}")
    if info_lines:
        if orientation == "vertical":
            info_x = x_min + 0.25
            info_y = y_min - 0.25
            info_ha = "left"
            info_va = "top"
        else:
            info_x = x_min + 0.25
            info_y = y_min + 0.25
            info_ha = "left"
            info_va = "bottom"
        ax.text(
            info_x,
            info_y,
            "\n".join(info_lines),
            ha=info_ha,
            va=info_va,
            fontsize=9,
            color="#374151",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F9FB", "ec": "#CBD5E1", "alpha": 0.9},
        )

    title_orientation = "Horizontal" if orientation == "horizontal" else "Vertical"
    ax.set_title(f"Circuit DAG ({title_orientation})", fontsize=12, color="#0F172A")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min - 0.9 if orientation == "vertical" and info_lines else y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
