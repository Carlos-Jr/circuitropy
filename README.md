<p align="center">
  <img src="https://raw.githubusercontent.com/Carlos-Jr/circuitropy/main/logo.svg" alt="Circuitropy logo" width="60%">
</p>

**Circuitropy** is a Python library for inspecting combinational digital circuits
from Verilog netlists, transforming them as editable DAGs, and estimating their
information loss through Shannon entropy.

In practice, it lets you:

- **Parse** a Verilog netlist into a simple internal representation (`pi`,
  `po`, `node`) that you can inspect and edit directly.
- **Measure** size, depth and Landauer-related entropy, using a bundled Rust
  simulator for the entropy runs. It uses the video card whenever that is faster
  and the CPU otherwise, with identical results.
- **Transform** circuits with energy-oriented (EO) and depth-oriented (DO)
  passes, external ABC scripts, or your own passes chained in a pipeline.
- **Recognise** the majority and XOR gates that synthesis tools break into ANDs
  and ORs, whenever putting them back saves energy.
- **Compare** the original and optimized versions of a circuit, side by side or
  in batch over a directory of netlists (CSV report).
- **Export** results as versioned JSON, reconstructed Verilog, or DAG images.

Everything is available both as a Python API and as an installed `circuitropy`
command-line tool.

## Start guide

**1. Install.** On Linux (x86_64 and ARM, glibc 2.28+) pip brings everything,
the compiled Rust binaries and their GPU support included:

```bash
pip install circuitropy
pip install "circuitropy[viz]"   # also DAG rendering and plots
```

Python 3.10+ is all you need; to use a video card, its graphics driver too.

On Windows and macOS the Rust part is built from a clone, which needs `cargo`
(Rust 1.88+) as well. Run the setup script (on Windows, follow
[these steps](https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/getting-started.md#building-on-windows)):

```bash
git clone https://github.com/Carlos-Jr/circuitropy.git
cd circuitropy
./fast_start.sh
```

The same works on Linux, and building from source with `target-cpu=native` (the
script's default) gives a faster CPU simulator than the one in the wheel.

**2. Check the environment.**

```bash
circuitropy doctor
```

**3. Analyze your first circuit.** Any Verilog netlist will do; the one below
comes with a clone of the repository:

```bash
circuitropy analyze tests/fixtures/half_adder.v
```

Or from Python:

```python
from circuitropy import ENERGY_ORIENTED, Circuitropy

tb = Circuitropy("tests/fixtures/half_adder.v")  # parse the netlist
tb.update_entropy()                              # run the entropy simulation
optimized = tb.copy().apply(ENERGY_ORIENTED)     # apply an EO pass on a copy
tb.to_json("half_adder.json")                    # export as versioned JSON
```

Other useful CLI commands:

```bash
circuitropy compare original.v optimized.v            # side-by-side metrics
circuitropy optimize circuit.v --method eo -o out.json
circuitropy optimize circuit.v --method majority      # AND/OR gates into majorities
circuitropy optimize circuit.aig --backend abc --script "balance; rewrite"  # needs ABC
circuitropy batch benchmarks/ -o results.csv          # CSV report for a directory
circuitropy visualize circuit.v                       # render the DAG
circuitropy visualize circuit.v --metric energy       # entropy loss by level
```

See the [CLI documentation](https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/cli/cli.md) for all options.

The repository only ships the minimal fixtures used by the tests; the full
benchmark collections (EDGE, EPFL, BCGEN adders) are kept in a dedicated
repository, [circuitropy-benchmarks](https://github.com/Carlos-Jr/circuitropy-benchmarks):

```bash
git clone https://github.com/Carlos-Jr/circuitropy-benchmarks.git
circuitropy batch circuitropy-benchmarks/EPFL -o results.csv
```

## Manual installation

If you prefer not to use `fast_start.sh` in a clone, install the package with
pip. Dependencies are declared only in `pyproject.toml`, as extras:

```bash
python -m pip install -e ".[viz]"     # runtime + DAG rendering
python -m pip install -e ".[dev]"     # development (viz + test + docs + tooling)
```

| Extra | Contents |
|---|---|
| `viz` | `matplotlib`, `networkx` |
| `test` | `pytest`, `pytest-cov` |
| `docs` | `mkdocs-material` |
| `dev` | `viz` + `test` + `docs` + `ruff`, `mypy`, `build`, `twine` |

Then build the two Rust binaries once:

```bash
# Entropy simulator, used by update_entropy()
# (add --no-default-features to skip the wgpu GPU backend)
cd circuitropy/iron_circuit_sim && RUSTFLAGS="-C target-cpu=native" cargo build --release && cd ../..

# EO/DO transformer, used by apply()
cd circuitropy/eo_do_rs && RUSTFLAGS="-C target-cpu=native" cargo build --release && cd ../..
```

The same build works with a video card of any vendor: nothing to choose and no
SDK to install, only the graphics driver at run time. See
[Video cards and other systems](https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/getting-started.md#video-cards-and-other-systems).

`RUSTFLAGS="-C target-cpu=native"` enables CPU-specific optimizations and
produces a noticeably faster binary on the machine that compiled it; omit it if
you need a binary portable across different CPUs. `fast_start.sh` accepts the
same trade-off via `--no-native`, and also takes `--dev`, `--docs`, `--no-gpu`
and `--help`.

If the EO/DO binary is missing, `apply()` falls back to the Python reference
implementation and emits a `RuntimeWarning`. Environment variables:

| Variable | Effect |
|---|---|
| `CIRCUITROPY_EODO_BACKEND=rust` | Turn a missing binary into an error. |
| `CIRCUITROPY_EODO_BACKEND=python` | Force the Python implementation. |
| `CIRCUITROPY_EODO_BIN=/path/to/eo_do_rs` | Override the binary location. |

The entropy simulator reads these:

| Variable | Effect |
|---|---|
| `CIRCUIT_SIM_GPU_DEVICE=<name>` | Pin the video card by a part of its name. |
| `CIRCUIT_SIM_GPU_TILE=<vectors>` | Cap the vectors held on the card at once. |
| `CIRCUITROPY_NO_SERVER=1` | Run each simulation in its own process. |

## Inspecting entropy per gate

`gate_energies()` returns the local entropic contribution of every gate from a
single simulation:

```python
energies = tb.gate_energies()      # {gate_id: energy}
```

Here "energy" means the local entropy difference
`H(input_joint) - H(output_joint)` in bits. To query gates later without
simulating again, keep the partial files of the run:

```python
tb.update_entropy(chunks=2, save_entropy=True)
gate_energy = tb.energy_in(2)
```

## Full documentation

The complete documentation is in [`documentation/docs`](https://github.com/Carlos-Jr/circuitropy/tree/main/documentation/docs).
Start with:

- [Getting Started](https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/getting-started.md)
- [Documentation index](https://github.com/Carlos-Jr/circuitropy/blob/main/documentation/docs/index.md)

To serve the documentation locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve -f documentation/mkdocs.yml
```

## Contributing, citing and security

- [CONTRIBUTING.md](https://github.com/Carlos-Jr/circuitropy/blob/main/CONTRIBUTING.md) — development setup, quality checks and
  the release process.
- [CHANGELOG.md](https://github.com/Carlos-Jr/circuitropy/blob/main/CHANGELOG.md) — notable changes per release.
- [CITATION.cff](https://github.com/Carlos-Jr/circuitropy/blob/main/CITATION.cff) — citation metadata (GitHub renders a
  "Cite this repository" box from it).
- [SECURITY.md](https://github.com/Carlos-Jr/circuitropy/blob/main/SECURITY.md) — how to report vulnerabilities.
