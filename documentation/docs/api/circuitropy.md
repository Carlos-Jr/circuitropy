# Public API

## Imports

```python
from circuitropy import DEPTH_ORIENTED, ENERGY_ORIENTED, Circuitropy
```

## `Circuitropy(verilog_path=None)`

Creates a circuit object. When `verilog_path` is provided, the library parses
the Verilog file immediately.

```python
tb = Circuitropy("test_files/half_adder.v")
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
tb.verilog_path = "test_files/half_adder.v"
overview = tb.generate_overview()
```

## `copy()`

Returns a deep copy of the object.

```python
tb2 = tb.copy()
```

## `apply(method)`

Applies a registered transformation to the current circuit. The method mutates
the object (refreshes `file_name`, `pi`, `po`, `node`, and resets `entropy`) and
returns the same instance.

```python
tb.apply(ENERGY_ORIENTED)
```

Accepted methods:

- `ENERGY_ORIENTED`
- `DEPTH_ORIENTED`

The transformation runs through the `eo_do_rs` Rust binary
(`circuitropy/eo_do_rs/target/release/eo_do_rs`), parallelized with `rayon`.
Build it once with `RUSTFLAGS="-C target-cpu=native" cargo build --release`
inside `circuitropy/eo_do_rs/`.
If the binary is missing, `apply()` falls back to the Python reference
implementation and emits a `RuntimeWarning`. See
[Apply Optimizations](../guides/optimization.md) for the
`CIRCUITROPY_EODO_BACKEND` and `CIRCUITROPY_EODO_BIN` environment variables.

## `update_entropy(chunks=2, parallel_chunks=2)`

Computes total circuit entropy in bits, stores it in `self.entropy`, and returns
the value.

```python
energy = tb.update_entropy(chunks=2, parallel_chunks=2)
```

Use `chunks=None` to force full mode when the circuit is small enough.
Pass `save_entropy=True` in chunk mode to keep binary partials for later local
gate queries:

```python
tb.update_entropy(chunks=8, save_entropy=True)
```

## `energy_in(gate_id, detailed=False)`

Returns the local entropic energy of a gate in bits:

```text
H(input_joint) - H(output_joint)
```

This method requires saved partials from a previous
`update_entropy(chunks=N, save_entropy=True)` call on the same object. It does
not run a new simulation or generate partials automatically.

```python
tb.update_entropy(chunks=8, save_entropy=True)
gate_energy = tb.energy_in(42)
details = tb.energy_in(42, detailed=True)
```

With `detailed=False`, the return value is a `float`. With `detailed=True`, the
return value includes `input_entropy`, `output_entropy`, `energy`, gate metadata,
chunk metadata, and the saved partial paths.

## `visualize_dag(output_path, orientation="horizontal", level_window=None)`

Generates a PNG image of the DAG.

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

## `write_json(output_path)`

Exports the current state to JSON.

```python
tb.write_json("circuit.json")
```

## `write_verilog(output_path, module_name=None)`

Generates Verilog from the current state.

```python
tb.write_verilog("rebuilt.v", module_name="rebuilt")
```

When `module_name` is not provided, the library derives the name from
`file_name` or uses a default name.
