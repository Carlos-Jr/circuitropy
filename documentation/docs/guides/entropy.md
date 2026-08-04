# Shannon Entropy

`update_entropy()` simulates the circuit and computes total entropy in bits. The
value represents the sum of information discarded by the logic gates:

```text
H_total = sum_gates [H(inputs) - H(output)]
```

For a two-input gate, this is `H(A, B) - H(Y)`, where `H(A, B)` is the joint
entropy of the gate inputs and `H(Y)` is the entropy of the output. The value
maps to the minimum thermodynamic energy dissipation through Landauer's
principle, `kT ln 2` per bit erased.

The result is also stored in `tb.entropy`.

## What counts as a gate input

`H(inputs)` spans the distinct signals the gate's outputs actually read, not the
raw fanin list. Two fanins wired to the same signal carry one bit between them
(`H(x, x) = H(x)`), and an operand no output reads carries none at all — either
because no output lists it, or because the ones that do cancel it (`x & ~x`,
`x | ~x`, `x ^ x`).

This is what keeps constant drivers free. `assign po = 1'b0` has no inputs, but
the circuit schema has no constant op, so the parser lowers it to
`anchor & ~anchor` over an arbitrary existing signal. That gate reads nothing,
so it reports `H(in) = H(out) = 0` and adds no energy. Charging it the entropy
of the anchor would add a spurious bit per constant output.

```python
from circuitropy import Circuitropy

tb = Circuitropy("tests/fixtures/half_adder.v")
energy = tb.update_entropy(chunks=2, parallel_chunks=2)

print(energy)
print(tb.entropy)
```

## Local gate energy

`energy_in(gate_id, detailed=False)` returns the local entropic contribution of
one gate:

```text
H(input_joint) - H(output_joint)
```

In this API, "energy" means this entropy difference in bits. It is computed from
saved chunk partial files; it does not run a new simulation and does not create
partials automatically.

```python
from circuitropy import Circuitropy

tb = Circuitropy("tests/fixtures/half_adder.v")
tb.update_entropy(chunks=8, save_entropy=True)

gate_energy = tb.energy_in(42)
details = tb.energy_in(42, detailed=True)
```

Call `update_entropy(chunks=N, save_entropy=True)` first. Without saved partials,
`energy_in()` raises an error explaining the required call.

## Per-gate energies in one simulation

`gate_energies()` returns the entropy difference of **every** gate from a
single run on the persistent server — no partial files needed. It also
refreshes `tb.entropy`.

```python
energies = tb.gate_energies()               # {gate_id: energy}
details = tb.gate_energies(detailed=True)   # adds input/output entropies, arities
```

Prefer `gate_energies()` when all gates matter; prefer
`update_entropy(save_entropy=True)` + `energy_in()` when partials must be kept
on disk (e.g. distributed runs).

## Entropy profile by level

`entropy_by_level()` groups per-gate losses by topological level, answering
*where in the depth* the circuit destroys information:

```python
stats = tb.entropy_by_level()
for level, s in stats.items():
    print(level, s["energy"], s["gates"], s["mean"], s["max_gate"])
```

`plot_entropy_by_level()` renders the profile directly:

```python
tb.plot_entropy_by_level("profile.png", cumulative=True)   # bars + cumulative ΔH
tb.plot_entropy_by_level("mean.svg", kind="line", agg="mean")
```

Both accept `energies=` to reuse a previous `gate_energies()` result instead of
re-simulating, and the plot accepts `level_window=[start, end]` to restrict the
view.

For cross-circuit comparisons, request the columnar form — parallel lists that
stack naturally into one figure or DataFrame:

```python
import matplotlib.pyplot as plt

for tb in circuits:
    a = tb.entropy_by_level(as_arrays=True)
    plt.plot(a["levels"], a["mean"], marker="o", label=tb.file_name)
plt.xlabel("Topological level"); plt.ylabel("Mean ΔH per gate (bits)")
plt.legend(); plt.savefig("comparison.png")
```

The arrays are plain Python lists (JSON-serializable), so per-circuit profiles
can be saved during a campaign and combined later.

## Incremental sessions

`tb.incremental()` starts an exact incremental entropy session preloaded with
the circuit: global truth tables stay cached in a dedicated server process and
each `add_gate`/`replace_gate`/`remove_gate` re-simulates only the affected
cone (~0.1 ms per frontier edit), reporting the exact new total. Limited to 24
primary inputs; see the [Public API](../api/circuitropy.md#incrementalthreadsnone)
for the full session interface.

## Rust simulator dependency

Before calling `update_entropy()`, build the simulator:

```bash
cd circuitropy/iron_circuit_sim
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

If the binary does not exist, the library raises `FileNotFoundError` with the
expected path.

## Execution modes

The method accepts these parameters:

| Parameter | Description |
|---|---|
| `chunks` | Total number of chunks the circuit is divided into. |
| `parallel_chunks` | Number of chunks executed simultaneously. Defaults to `2`. |
| `save_entropy` | Keep binary chunk partials so `energy_in(gate_id)` can query local entropy later. Defaults to `False`. |
| `entropy_dir` | Optional directory where saved partials are written when `save_entropy=True`. |
| `gpu` | Run the sweep on the video card instead of the CPU. Defaults to `False`. |

| Call | Mode |
|---|---|
| `update_entropy()` | Chunk mode with `chunks=2` and `parallel_chunks=2`. |
| `update_entropy(chunks=N)` | Chunk mode with `N` chunks and `parallel_chunks=2`. |
| `update_entropy(chunks=N, parallel_chunks=P)` | Chunk mode with `N` chunks and `P` simultaneous chunks. |
| `update_entropy(chunks=None)` | Full mode when the largest gate support has up to 25 PIs. |
| `update_entropy(gpu=True)` | GPU mode: the whole truth table on the video card. |

Chunks are dispatched in successive batches of `parallel_chunks` until all
chunks have been processed. Chunk results are merged automatically. Temporary
binary files are created and deleted in a system temp directory unless
`save_entropy=True`.

!!! note
    Without `save_entropy`, the simulation runs on a persistent
    `circuit_sim serve` process — no process spawn and no temporary files,
    with identical results; `chunks`/`parallel_chunks` then only select full
    vs chunk mode. Set `CIRCUITROPY_NO_SERVER=1` to force the legacy
    subprocess path.

To control chunking explicitly:

```python
entropy = tb.update_entropy(chunks=64, parallel_chunks=8)
```

To maximize throughput when enough CPU cores are available:

```python
entropy = tb.update_entropy(chunks=128, parallel_chunks=128)
```

To force full mode on circuits with manageable support:

```python
entropy = tb.update_entropy(chunks=None)
```

## GPU mode

`gpu=True` runs the same whole-table sweep on the video card, through
[wgpu](https://wgpu.rs) — so Vulkan, Metal, DX12 or GL, on AMD, NVIDIA, Intel
and Apple, with no vendor SDK to install. The adapter and its free memory are
detected automatically; the simulator picks the discrete GPU when there is one
and sizes its work to the memory the device reports.

```python
entropy = tb.update_entropy(gpu=True)
```

The counts behind the entropy are exact integers computed the same way as on
the CPU, so the result is **identical bit for bit** — only the runtime changes.
On an AMD Radeon RX 9060 XT against a 16-thread Ryzen 7 5700G, a 24-PI /
5416-gate circuit goes from 2.4 s to 0.27 s (**9×**), and a 30-PI / 6000-gate
sweep of 2²⁶ vectors from 10.2 s to 0.63 s (**16×**).

!!! note
    Opening the device costs about 100 ms, which is the whole runtime for a
    small circuit. GPU mode only pays off from a few hundred thousand input
    vectors up — roughly 18 PIs. Below that the CPU modes are faster.

!!! warning
    `gpu=True` raises if no GPU adapter is available, rather than falling back
    silently, and cannot be combined with `save_entropy=True` (the per-gate
    partial files come from the CPU chunk path). Run
    `circuit_sim devices` to see which adapters the build can reach.

## When to use chunks

| Number of PIs | Full table size | Recommendation |
|---|---:|---|
| Up to 20 | Up to 1 M rows | `chunks=2` by default; `chunks=None` keeps full mode viable. |
| 21 to 25 | 2 M to 33 M rows | `chunks=2` is usually fine; full mode can still be used explicitly. |
| 26 to 35 | 64 M to 34 G rows | Use chunk mode with roughly 32 to 1024 chunks, or `gpu=True`. |
| More than 35 | More than 34 G rows | Chunk mode is mandatory; use many chunks. |

From about 18 PIs upward, `gpu=True` replaces the chunk tuning entirely on a
machine with a video card: it sweeps the whole table in one call and needs no
`chunks`/`parallel_chunks` at all.

!!! warning
    Chunk mode accepts at most 63 primary inputs due to the 64-bit simulator
    limit.

## Measure entropy time

For batch measurements, use `circuitropy batch`. It stores `entropy_time_s`, which
measures only the time spent inside `update_entropy()` for each circuit/method
pair.
