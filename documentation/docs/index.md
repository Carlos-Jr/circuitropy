# Circuitropy

Circuitropy is a Python library for inspecting combinational digital circuits
from Verilog netlists. It represents circuits as editable DAGs, applies
energy/depth-oriented transformations, renders circuit images, and computes
total Shannon entropy related to information loss at logic gates.

## What the library provides

- Load combinational Verilog netlists.
- Convert circuits into an editable internal representation.
- Export the current circuit state to JSON.
- Rebuild Verilog from the current state.
- Render DAG images with Matplotlib and NetworkX.
- Apply the `ENERGY_ORIENTED` and `DEPTH_ORIENTED` methods with the bundled
  parallel Rust transformer.
- Compute Shannon entropy with the bundled Rust simulator, served by a
  persistent process for repeated evaluations.
- Query the entropic energy of every gate in a single run (`gate_energies`).
- Aggregate and plot entropy loss by topological level
  (`entropy_by_level`, `plot_entropy_by_level`), with a columnar output for
  cross-circuit comparisons.
- Edit circuits with exact incremental entropy tracking (`incremental()`):
  each gate edit re-simulates only the affected cone.
- Run batch experiments with `run_tests.py` and save CSV reports.

## Quick example

```python
from circuitropy import ENERGY_ORIENTED, Circuitropy

tb = Circuitropy("test_files/half_adder.v")

original_energy = tb.update_entropy(chunks=None)
optimized = tb.copy().apply(ENERGY_ORIENTED)
optimized_energy = optimized.update_entropy(chunks=None)

optimized.visualize_dag("half_adder_eo.png", orientation="horizontal")

print(original_energy)
print(optimized_energy)
```

## Documentation map

- [Getting Started](getting-started.md): installation and first use.
- [Internal Representation](guides/overview.md): `pi`, `po`, and `node` fields.
- [DAG Visualization](guides/visualization.md): image generation and visual
  conventions.
- [Apply Optimizations](guides/optimization.md): applying optimization methods.
- [Shannon Entropy](guides/entropy.md): computation modes and the Rust simulator.
- [run_tests.py](cli/run-tests.md): batch execution and CSV reports.
- [Public API](api/circuitropy.md): summary of the main methods.
