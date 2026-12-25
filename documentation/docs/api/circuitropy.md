# Public API

## Imports

```python
from circuitropy import DEPTH_ORIENTED, ENERGY_ORIENTED, MAJORITY, Circuitropy
```

## `Circuitropy(verilog_path=None)`

Creates a circuit object. When `verilog_path` is provided, the library parses
the Verilog file immediately.

```python
tb = Circuitropy("tests/fixtures/half_adder.v")
blank = Circuitropy()
```

## Attributes

| Attribute | Description |
|---|---|
| `verilog_path` | Verilog path used to generate the circuit. |
| `file_name` | Loaded file name. |
| `pi` | Primary input IDs. |
| `po` | Primary output IDs. |
| `node` | DAG node list. |
| `entropy` | Last computed entropy value, or `None`. |

## `generate_overview()`

Reprocesses `self.verilog_path` and updates `file_name`, `pi`, `po`, and
`node`. Returns an overview dictionary.

```python
tb = Circuitropy()
tb.verilog_path = "tests/fixtures/half_adder.v"
overview = tb.generate_overview()
```

## `copy()`

Returns a deep copy of the object.

```python
tb2 = tb.copy()
```

## `apply(method, **options)`

Applies a registered transformation to the current circuit. The method mutates
the object (refreshes `file_name`, `pi`, `po`, `node`, and resets `entropy`) and
returns the same instance.

```python
tb.apply(ENERGY_ORIENTED)
tb.apply(MAJORITY, max_inputs=5)
```

Accepted methods:

- `ENERGY_ORIENTED` and `DEPTH_ORIENTED`, which take no options.
- `MAJORITY`, with the options `max_inputs=3`, `xor=True`, `objective="energy"`
  and `gpu=None`. See [Majority Recognition](../guides/majority.md#options).

EO and DO run through the `eo_do_rs` Rust binary
(`circuitropy/eo_do_rs/target/release/eo_do_rs`).
Build it once with `RUSTFLAGS="-C target-cpu=native" cargo build --release`
inside `circuitropy/eo_do_rs/`.
If the binary is missing, `apply()` falls back to the Python reference
implementation and emits a `RuntimeWarning`. See
[Apply Optimizations](../guides/optimization.md) for the
`CIRCUITROPY_EODO_BACKEND` and `CIRCUITROPY_EODO_BIN` environment variables.

## `update_entropy(chunks=2, parallel_chunks=2, save_entropy=False, entropy_dir=None, gpu=None)`

Computes total circuit entropy in bits, stores it in `self.entropy`, and returns
the value.

```python
energy = tb.update_entropy()
```

The simulation runs on the video card whenever that is expected to be faster,
and on the CPU otherwise. `gpu=True` requires the video card and `gpu=False`
rules it out; the result is bit-identical in every case. See
[Shannon Entropy](../guides/entropy.md#running-on-the-video-card).

It normally runs on a persistent `circuit_sim serve` process, with no process
spawn and no temporary files. `chunks` and `parallel_chunks` only apply when the
run is split into processes instead: with `save_entropy=True`, or with
`CIRCUITROPY_NO_SERVER=1` in the environment.

Pass `save_entropy=True` to keep binary partials for later local gate
queries. Each run gets a subdirectory under `entropy_dir` if specified.
Otherwise the circuit object keeps a temporary directory alive for the run:

```python
tb.update_entropy(chunks=2, save_entropy=True)
```

## `energy_in(gate_id, detailed=False)`

Returns the local entropic energy of a gate in bits:

```text
H(input_joint) - H(output_joint)
```

`input_joint` spans the distinct signals the gate's outputs actually read, so
`n_inputs` is that count and not `len(fanin)` — see
[Shannon Entropy](../guides/entropy.md#what-counts-as-a-gate-input).

This method requires saved partials from a previous
`update_entropy(chunks=N, save_entropy=True)` call on the same object. It does
not run a new simulation or generate partials automatically.

```python
tb.update_entropy(chunks=2, save_entropy=True)
gate_energy = tb.energy_in(2)
details = tb.energy_in(2, detailed=True)
```

With `detailed=False`, the return value is a `float`. With `detailed=True`, the
return value includes `input_entropy`, `output_entropy`, `energy`, gate metadata,
chunk metadata, and the saved partial paths.

## `gate_energies(detailed=False, gpu=None)`

Simulates once on the persistent server and returns the entropic energy of
**every** gate — no partial files and no per-gate re-simulation. Also refreshes
`self.entropy` with the total of the same run. `gpu` works as in
`update_entropy()`.

```python
energies = tb.gate_energies()                # {gate_id: energy}
details = tb.gate_energies(detailed=True)    # {gate_id: {"energy", "input_entropy",
                                             #   "output_entropy", "n_inputs",
                                             #   "n_outputs", "total"}}
```

## `entropy_by_level(energies=None, as_arrays=False, gpu=None)`

Aggregates per-gate entropy loss by topological level from a single
simulation (via `gate_energies()`), or from precomputed `energies`.

```python
stats = tb.entropy_by_level()
stats[3]["energy"]     # total ΔH of level 3 in bits
stats[3]["gates"]      # number of nodes at level 3
stats[3]["mean"]       # energy / gates
stats[3]["max"]        # largest per-gate ΔH at the level
stats[3]["max_gate"]   # gate id attaining the maximum
```

With `as_arrays=True`, the same data is returned in columnar form — parallel
plain lists in ascending level order, JSON-serializable and directly accepted
by matplotlib/numpy/pandas — convenient for stacking several circuits into one
plot or DataFrame:

```python
arrays = tb.entropy_by_level(as_arrays=True)
# {"levels": [...], "energy": [...], "gates": [...],
#  "mean": [...], "max": [...], "max_gate": [...]}
```

Pass `energies=` (the result of `gate_energies()`, with or without
`detailed=True`) to reuse a previous simulation instead of running a new one.

## `plot_entropy_by_level(output_path, ...)`

Renders the circuit's entropy-loss profile by topological level and saves the
chart. Returns the full per-level statistics from `entropy_by_level()`.

```python
tb.plot_entropy_by_level("profile.png", cumulative=True)
```

Parameters:

| Parameter | Description |
|---|---|
| `output_path` | Output image path (`.png`, `.svg`, `.pdf`, …). |
| `kind` | `"bar"` (default) or `"line"`. |
| `agg` | `"sum"` (default, total ΔH per level) or `"mean"` (ΔH per gate). |
| `cumulative` | Overlay the cumulative fraction of total ΔH on a secondary axis (requires `agg="sum"`). |
| `annotate_gates` | Write the gate count of each level above its bar. Defaults to `True`. |
| `level_window` | Optional `[start, end]` list to limit displayed levels (view only). |
| `energies` | Optional precomputed per-gate energies (see `entropy_by_level`). |
| `figsize`, `dpi`, `title` | Figure size, resolution, and custom title. |
| `gpu` | Where to simulate, as in `update_entropy`. |

## `incremental(threads=None)`

Starts an incremental entropy session preloaded with this circuit, backed by a
dedicated `circuit_sim serve` process. Edits (`add_gate` / `replace_gate` /
`remove_gate`) re-simulate only the affected cone and report the exact new
total entropy — the intended oracle for synthesis loops. Requires at most 24
primary inputs. The session is independent of the object; use
`session.overview()` to export.

```python
inc = tb.incremental()
inc.add_gate(500, [1, 2], [("&", [0, 1])])   # {"energy": ..., "recomputed": 1, ...}
inc.replace_gate(500, [1, 3], [("|", [0, 1])])
inc.energies(); inc.total_entropy(); inc.check()
circuit = inc.overview()
```

## `visualize_dag(output_path, orientation="horizontal", level_window=None, figsize=(14.0, 8.0), dpi=180)`

Draws the DAG. The extension of `output_path` picks the format (`.png`, `.svg`,
`.pdf`, …).

```python
tb.visualize_dag(
    output_path="circuit.png",
    orientation="horizontal",
    level_window=[1, 3],
)
```

Parameters:

| Parameter | Description |
|---|---|
| `output_path` | Output image path. |
| `orientation` | `"horizontal"` or `"vertical"`. |
| `level_window` | Optional `[start, end]` list to limit displayed levels. |
| `figsize`, `dpi` | Figure size in inches and resolution. |

## `write_json(output_path)` / `to_json(output_path=None, *, network_type=..., metadata=None)`

Export the current state as a versioned JSON document
(`schema: circuitropy.circuit`, `schema_version: 2`). `to_json` also returns
the document and accepts optional `metadata`.

```python
tb.write_json("circuit.json")
doc = tb.to_json("circuit.json", metadata={"source": "epfl"})
```

## `Circuitropy.from_json(source)` (classmethod)

Builds an object from a JSON file path or an in-memory dict. Accepts current
and legacy documents (legacy input is upgraded transparently) and validates
before populating the state.

```python
tb = Circuitropy.from_json("circuit.json")
```

## `validate_schema(raise_on_error=True)`

Validates the current state against the schema (unique IDs, reference
resolution, fanout indexes, levels, support). Raises
`circuitropy.SchemaError` on problems, or returns the list of errors with
`raise_on_error=False`. See [JSON Schema](../guides/schema.md).

## `Circuitropy.upgrade_schema(document)` (staticmethod)

Upgrades a circuit document of any known schema version to the current one
and returns the upgraded dict.

## `write_verilog(output_path, module_name=None)`

Generates Verilog from the current state.

```python
tb.write_verilog("rebuilt.v", module_name="rebuilt")
```

When `module_name` is not provided, the library derives the name from
`file_name` or uses a default name.

A majority is written as a sum of products, whose size grows exponentially with
its inputs: more than 19 raise `ValueError`.

## Module-level API

Beyond the `Circuitropy` class, the package exports:

| Name | Description |
|---|---|
| `run_abc(circuit, script)` | Run an ABC script, return the optimized circuit. See [ABC Integration](../guides/abc.md). |
| `abc_trajectory(circuit, script, ...)` | Per-step nodes/depth/entropy trajectory of an ABC script. |
| `abc_available()` | Whether an ABC binary was found. |
| `Pipeline`, `OptimizationContext`, `OptimizationPass`, `OptimizationResult`, `PipelineReport` | Pass/pipeline framework. See [Passes & Pipelines](../guides/passes.md). |
| `register_pass(name, factory)` / `get_pass(name, **options)` | Extend or query the pass registry. |
| `SCHEMA_NAME`, `SCHEMA_VERSION`, `SchemaError` | JSON schema constants and validation error. |
| `DEPTH_ORIENTED`, `ENERGY_ORIENTED`, `MAJORITY` | Method constants for `apply()`. |
| `__version__` | Package version (single source, read by the build backend). |
