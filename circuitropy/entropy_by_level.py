"""Per-level entropy aggregation and plotting.

Groups the per-gate information loss ``H(input_joint) - H(output_joint)`` by
the topological level of each node and renders the profile as a chart. The
per-gate energies come from a single simulation on the persistent
``circuit_sim serve`` process (via ``gate_energies``), or can be supplied
precomputed to avoid re-simulating.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from .visualize_dag import _parse_level_window

_BAR_COLOR = "#4DA3D9"
_BAR_EDGE_COLOR = "#1F2933"
_CUMULATIVE_COLOR = "#D62728"
_TEXT_COLOR = "#111827"
_MUTED_COLOR = "#5F6B7A"


def _gate_energy_value(gate_id: int, value) -> float:
    """Accept ``{gate: energy}`` or the ``detailed=True`` ``{gate: {...}}`` shape."""
    if isinstance(value, Mapping):
        try:
            return float(value["energy"])
        except KeyError as exc:
            raise ValueError(
                f"energies[{gate_id}] is a mapping without an 'energy' key"
            ) from exc
    return float(value)


def entropy_by_level(
    self,
    energies: Mapping[int, object] | None = None,
    as_arrays: bool = False,
    gpu: bool | None = None,
) -> dict:
    """Aggregate per-gate entropy loss by topological level.

    Runs one simulation on the persistent ``circuit_sim serve`` process (via
    ``gate_energies``, which also refreshes ``self.entropy``) unless
    precomputed energies are supplied.

    Parameters
    ----------
    energies : Mapping[int, float] | Mapping[int, dict] | None
        Optional precomputed per-gate energies keyed by gate id — either the
        plain ``gate_energies()`` shape or the ``gate_energies(detailed=True)``
        shape (any mapping with an ``"energy"`` key per gate works, e.g. the
        result of an incremental session's ``energies()``). When omitted, a
        simulation is run.
    as_arrays : bool
        When True, return the same data in columnar form — parallel lists
        aligned by index, ascending by level — convenient for stacking several
        circuits into one plot or DataFrame::

            {"levels": [...], "energy": [...], "gates": [...],
             "mean": [...], "max": [...], "max_gate": [...]}

        Plain Python lists: JSON-serializable and directly accepted by
        matplotlib/numpy/pandas.
    gpu : bool | None
        Where to run that simulation, as in ``update_entropy``. Unused when
        ``energies`` is given.

    Returns
    -------
    dict
        By default, keyed by level in ascending order, each value containing:

        - ``"energy"``: total ΔH of the level in bits;
        - ``"gates"``: number of nodes at the level;
        - ``"mean"``: ``energy / gates``;
        - ``"max"``: largest per-gate ΔH at the level;
        - ``"max_gate"``: id of the gate attaining ``"max"``.

        With ``as_arrays=True``, the columnar form described above.
    """
    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before entropy_by_level()."
        )
    if energies is None:
        energies = self.gate_energies(gpu=gpu)

    grouped: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for node in self.node:
        node_id = int(node["id"])
        level = int(node.get("level", 0))
        if node_id not in energies:
            raise ValueError(
                f"No energy for gate {node_id} in the provided energies. "
                "Pass the result of gate_energies() for this same circuit, or "
                "omit `energies` to simulate."
            )
        grouped[level].append((node_id, _gate_energy_value(node_id, energies[node_id])))

    stats: dict[int, dict] = {}
    for level in sorted(grouped):
        gates = grouped[level]
        total = sum(energy for _, energy in gates)
        max_gate, max_energy = max(gates, key=lambda pair: pair[1])
        stats[level] = {
            "energy": total,
            "gates": len(gates),
            "mean": total / len(gates),
            "max": max_energy,
            "max_gate": max_gate,
        }
    if as_arrays:
        return _stats_to_arrays(stats)
    return stats


def _stats_to_arrays(stats: dict[int, dict]) -> dict[str, list]:
    """Columnar view of per-level stats: parallel lists, ascending by level."""
    return {
        "levels": list(stats),
        "energy": [level_stats["energy"] for level_stats in stats.values()],
        "gates": [level_stats["gates"] for level_stats in stats.values()],
        "mean": [level_stats["mean"] for level_stats in stats.values()],
        "max": [level_stats["max"] for level_stats in stats.values()],
        "max_gate": [level_stats["max_gate"] for level_stats in stats.values()],
    }


def plot_entropy_by_level(
    self,
    output_path: str,
    kind: str = "bar",
    agg: str = "sum",
    cumulative: bool = False,
    annotate_gates: bool = True,
    level_window: Sequence[int] | None = None,
    energies: Mapping[int, object] | None = None,
    figsize: tuple[float, float] = (10.0, 5.5),
    dpi: int = 180,
    title: str | None = None,
    gpu: bool | None = None,
) -> dict[int, dict]:
    """Render the circuit's entropy-loss profile by topological level.

    Simulates once on the persistent server (unless ``energies`` is given),
    aggregates ΔH per level with :func:`entropy_by_level`, and saves the chart
    to ``output_path``.

    Parameters
    ----------
    output_path : str
        Path of the output image (e.g. ``profile.png``, ``profile.svg``).
    kind : str
        ``"bar"`` (default) or ``"line"``.
    agg : str
        ``"sum"`` (default) plots the total ΔH of each level — where the
        circuit's loss concentrates; ``"mean"`` plots ΔH per gate — the loss
        intensity, independent of level width.
    cumulative : bool
        When True (only with ``agg="sum"``), overlays the cumulative fraction
        of the total circuit ΔH on a secondary axis.
    annotate_gates : bool
        When True, writes the number of gates of each level above its bar.
    level_window : Sequence[int] | None
        Optional ``[start, end]`` level range to plot, as in
        ``visualize_dag``. Aggregation still covers the whole circuit; the
        window only restricts the view.
    energies : Mapping | None
        Optional precomputed per-gate energies (see :func:`entropy_by_level`).
    figsize, dpi : figure size in inches and resolution.
    title : str | None
        Custom title; defaults to one built from the circuit file name.
    gpu : bool | None
        Where to simulate (see :func:`entropy_by_level`).

    Returns
    -------
    dict[int, dict]
        The full per-level statistics from :func:`entropy_by_level`
        (not restricted by ``level_window``).
    """
    try:
        # Not pyplot: it looks for a window system, and this only writes files.
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for entropy plots. Install it with: pip install matplotlib"
        ) from exc

    if kind not in ("bar", "line"):
        raise ValueError("kind must be 'bar' or 'line'")
    if agg not in ("sum", "mean"):
        raise ValueError("agg must be 'sum' or 'mean'")
    if cumulative and agg != "sum":
        raise ValueError("cumulative=True requires agg='sum'")

    parsed_window = _parse_level_window(level_window)
    stats = entropy_by_level(self, energies=energies, gpu=gpu)

    if parsed_window is None:
        visible = stats
    else:
        window_start, window_end = parsed_window
        visible = {
            level: level_stats
            for level, level_stats in stats.items()
            if window_start <= level <= window_end
        }
        if not visible:
            raise ValueError(
                f"No levels found in level window [{window_start}, {window_end}]"
            )

    levels = list(visible)
    values = [
        visible[level]["energy"] if agg == "sum" else visible[level]["mean"]
        for level in levels
    ]

    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.subplots()

    if kind == "bar":
        ax.bar(
            levels,
            values,
            color=_BAR_COLOR,
            edgecolor=_BAR_EDGE_COLOR,
            linewidth=0.8,
            zorder=3,
        )
    else:
        ax.plot(
            levels,
            values,
            color=_BAR_COLOR,
            marker="o",
            markersize=5,
            markeredgecolor=_BAR_EDGE_COLOR,
            linewidth=1.6,
            zorder=3,
        )

    if annotate_gates:
        value_span = max(values) if values else 0.0
        for level, value in zip(levels, values, strict=False):
            ax.text(
                level,
                value + value_span * 0.02,
                f"n={visible[level]['gates']}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=_MUTED_COLOR,
                zorder=4,
            )

    if cumulative:
        total_energy = sum(level_stats["energy"] for level_stats in stats.values())
        cumulative_fractions = []
        running = 0.0
        for level in sorted(stats):
            running += stats[level]["energy"]
            if level in visible:
                cumulative_fractions.append(
                    running / total_energy if total_energy > 0 else 0.0
                )
        ax_cumulative = ax.twinx()
        ax_cumulative.plot(
            levels,
            cumulative_fractions,
            color=_CUMULATIVE_COLOR,
            linestyle="--",
            marker=".",
            linewidth=1.4,
            zorder=5,
        )
        ax_cumulative.set_ylabel(
            "Cumulative fraction of total ΔH", fontsize=10, color=_CUMULATIVE_COLOR
        )
        ax_cumulative.set_ylim(0.0, 1.05)
        ax_cumulative.tick_params(axis="y", labelcolor=_CUMULATIVE_COLOR)

    ax.set_xlabel("Topological level", fontsize=10, color=_TEXT_COLOR)
    ax.set_ylabel(
        "Total ΔH per level (bits)" if agg == "sum" else "Mean ΔH per gate (bits)",
        fontsize=10,
        color=_TEXT_COLOR,
    )
    if title is None:
        circuit_name = getattr(self, "file_name", None)
        title = "Entropy loss by level" + (f" — {circuit_name}" if circuit_name else "")
    ax.set_title(title, fontsize=12, color="#0F172A")
    ax.grid(axis="y", color=_MUTED_COLOR, linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.get_major_locator().set_params(integer=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")

    return stats
