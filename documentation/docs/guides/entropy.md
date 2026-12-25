# Shannon Entropy

`update_entropy()` simulates the circuit and sums the local information losses
in bits over all nodes, including nodes that do not feed a primary output.
A complete simulation gives equal weight to every input assignment.

```text
H_total = sum_gates [H(inputs) - H(output)]
```

For a two-input gate, this is `H(A, B) - H(Y)`, where `H(A, B)` is the joint
entropy of the gate inputs and `H(Y)` is the entropy of the output. For a
multi-output node, use the joint entropy of its outputs.

The sum depends on the representation. With two independent uniform inputs,
separate AND and XOR gates sum to about 2.189 bits. A single node with both
outputs loses 0.5 bit, because the outputs are correlated. Computing the
information loss of the Boolean function requires the joint distribution of
its primary outputs.

In an isothermal erasure model, multiply the relevant information loss by
`k_B T ln(2)` to obtain the Landauer contribution in joules, with temperature
`T` in kelvin. Specify which information is retained or erased and what
correlations the physical implementation can use.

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
energy = tb.update_entropy()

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
tb.update_entropy(chunks=2, save_entropy=True)

gate_id = tb.node[0]["id"]
gate_energy = tb.energy_in(gate_id)
details = tb.energy_in(gate_id, detailed=True)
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
| `gpu` | `None` (default): the video card when it is faster, else the CPU. `True`: always the video card. `False`: always the CPU. |
| `chunks` | Number of chunks when the run is split into processes (see below). Defaults to `2`. |
| `parallel_chunks` | Number of those chunks executed simultaneously. Defaults to `2`. |
| `save_entropy` | Keep binary chunk partials so `energy_in(gate_id)` can query local entropy later. Defaults to `False`. |
| `entropy_dir` | Optional directory where saved partials are written when `save_entropy=True`. |

By default the simulation runs on a persistent `circuit_sim serve` process,
which estimates the cost of each strategy for the circuit and picks the fastest:

| Strategy | What it does | Wins when |
|---|---|---|
| `full` | Simulates each gate over its own support, on the CPU. | Gates depend on a few of many inputs. |
| `chunk` | Sweeps the whole truth table on the CPU. | The table is small, or there is no video card. |
| `gpu` | Sweeps the whole truth table on the video card. | The table is large. |

The counts behind the entropy are exact integers, so the result is **identical
bit for bit** whichever one runs.

## Running on the video card

The GPU backend goes through [wgpu](https://wgpu.rs) — so Vulkan, Metal, DX12 or
GL, on AMD, NVIDIA, Intel and Apple, with no vendor SDK to install. The adapter
and its free memory are detected automatically, preferring a discrete GPU.

```python
tb.update_entropy()            # the video card whenever it is faster
tb.update_entropy(gpu=True)    # always the video card; raises if it cannot run
tb.update_entropy(gpu=False)   # never the video card
```

`gate_energies()`, `entropy_by_level()`, `plot_entropy_by_level()`,
`abc_trajectory()` and `OptimizationContext` take the same `gpu` argument, and
the CLI has `--gpu` and `--no-gpu`.

Opening the device costs roughly 25 ms, once per process: the server
keeps it open for the following calls. On Linux only the Vulkan drivers of the
cards present are loaded; setting a loader variable such as `VK_DRIVER_FILES`
turns this off. With `gpu=True` (`--mode gpu`) the card opens while the circuit
is being read, while the default has to read the circuit first. The GPU times
below are with `gpu=True`. On an AMD Radeon RX 9060 XT and a 16-thread
Ryzen 7 5700G:

| Circuit | Vectors | CPU | GPU | GPU, already open |
|---|---:|---:|---:|---:|
| `sin.v` (24 PIs, 5416 gates) | 2²⁴ | 266 ms | 107 ms | 105 ms |
| synthetic (30 PIs, 6000 gates) | 2²⁶ | 1303 ms | 472 ms | — |

!!! note
    Without a usable card, or for a circuit past the backend's limits (64 PIs,
    16 signals read by one gate), the default falls back to the CPU and only
    `gpu=True` raises. Run `circuitropy doctor` to see whether a card was found,
    and `circuit_sim devices` to list every adapter.

Incremental sessions always run on the CPU: an edit touches too few gates for
the transfer to pay off.

## Splitting the run into chunks

`chunks` and `parallel_chunks` matter in two cases: with `save_entropy=True`,
which keeps one partial file per chunk, and with `CIRCUITROPY_NO_SERVER=1` in
the environment, which runs every simulation in processes of its own instead of
on the server.

Up to `parallel_chunks` processes run at once, capped by the CPU count. The
merge checks the coverage and sums integer counts before applying Shannon
entropy. With `save_entropy=True`, each run gets its own folder under
`entropy_dir` and a manifest written after the merge succeeds.
`energy_in()` verifies that the circuit and saved run still match.

```python
tb.update_entropy(chunks=4, parallel_chunks=2, save_entropy=True)
```

`chunks=None` asks for a single run. It is refused when a gate depends on more
than 25 inputs, because the sweep may take long enough to deserve a deliberate
choice: pass a number of chunks, or `gpu=True`.

!!! warning
    The number of vectors doubles with every primary input. A whole-table sweep
    accepts at most 63 of them, but past about 35 it is only practical for small
    circuits.

## Measure entropy time

For batch measurements, use `circuitropy batch`. It stores `entropy_time_s`, which
measures only the time spent inside `update_entropy()` for each circuit/method
pair. The CSV's `energy` column is the sum of local losses in bits, written
at floating-point precision.
