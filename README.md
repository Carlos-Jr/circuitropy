# Circuitropy

<p align="center">
  <img src="logo.svg" alt="Circuitropy logo" width="100%">
</p>

Circuitropy is a Python library for inspecting combinational digital circuits from Verilog netlists, transforming them as editable DAGs, and estimating their information loss through Shannon entropy.

It helps compare original and optimized circuit structures by parsing Verilog, exporting JSON or reconstructed Verilog, rendering DAG images, applying transformations, and computing Landauer-related entropy with a bundled Rust simulator.

The main advantages are a compact Python API, direct access to the internal `pi`, `po`, and `node` representation, reproducible optimization flows, visual inspection support, and batch CSV reporting for experiments across many netlists.

Highlights:

- **Installed CLI** — `circuitropy analyze | compare | optimize | batch | visualize | doctor`.
- **Versioned JSON circuits** — `from_json`/`to_json` with schema validation and automatic upgrade of legacy files.
- **Extensible pass pipeline** — chain EO/DO, ABC scripts and your own passes with per-step metrics.
- **ABC integration** — `run_abc()` and energy trajectories after each synthesis step.
- **Typed API** — ships `py.typed`; checked with mypy and Ruff.

## Quick start

The repository ships a setup script that installs the Python dependencies and
builds both Rust binaries (`iron_circuit_sim` for `update_entropy()` and
`eo_do_rs` for `apply()`) with native CPU optimizations enabled:

```bash
./fast_start.sh
```

Flags (combinable):

| Flag | Effect |
|---|---|
| `--dev` | Also install the `dev` extra (`pytest`, `ruff`, `mypy`, `build`, `twine`, ...). |
| `--docs` | Also install the `docs` extra (MkDocs Material). |
| `--no-native` | Drop `RUSTFLAGS="-C target-cpu=native"` for portable binaries. |
| `--help` | Print usage. |

Example for a full development machine:

```bash
./fast_start.sh --dev --docs
```

The script aborts early if `python3` or `cargo` is missing. If you prefer to do
each step by hand, follow the section below.

## Installation

Dependencies are declared only in `pyproject.toml`, as extras. From the
repository root:

```bash
python -m pip install -e ".[viz]"     # runtime + DAG rendering
python -m pip install -e ".[dev]"     # development (viz + test + docs + tooling)
```

| Extra | Contents |
|---|---|
| `viz` | `matplotlib`, `networkx` |
| `test` | `pytest`, `pytest-cov`, `hypothesis` |
| `docs` | `mkdocs-material` |
| `dev` | `viz` + `test` + `docs` + `ruff`, `mypy`, `build`, `twine` |

Installing the package provides the `circuitropy` command:

```bash
circuitropy doctor                                    # diagnose the environment
circuitropy analyze circuit.v                         # size/depth/entropy
circuitropy compare original.v optimized.v            # side-by-side metrics
circuitropy optimize circuit.v --method eo -o out.json
circuitropy optimize circuit.aig --backend abc --script "balance; rewrite"
circuitropy batch benchmarks/ -o results.csv          # replaces run_tests.py
circuitropy visualize circuit.v --metric energy
```

See the [CLI documentation](documentation/docs/cli/cli.md) for details.

The entropy simulator is a Rust binary bundled under `circuitropy/iron_circuit_sim/`. Build it once before calling `update_entropy()`:

```bash
cd circuitropy/iron_circuit_sim
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

To inspect the local entropic contribution of a gate, keep chunk partials during
the entropy run and query them afterward:

```python
tb.update_entropy(chunks=8, save_entropy=True)
gate_energy = tb.energy_in(42)
```

Here "energy" means the local entropy difference
`H(input_joint) - H(output_joint)` in bits. `energy_in()` requires saved partials
from `update_entropy(..., save_entropy=True)` and does not run a new simulation.

The EO/DO optimizations used by `apply()` are implemented in a second Rust binary bundled under `circuitropy/eo_do_rs/` and parallelized with [`rayon`](https://crates.io/crates/rayon). Build it once before calling `apply(ENERGY_ORIENTED)` or `apply(DEPTH_ORIENTED)`:

```bash
cd circuitropy/eo_do_rs
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The `RUSTFLAGS="-C target-cpu=native"` flag enables CPU-specific optimizations (AVX2, AVX-512, BMI2, etc.) and produces a noticeably faster binary on the machine that compiled it. Omit it if you need a binary portable across different CPUs.

If the binary is missing, `apply()` falls back to the Python reference implementation and emits a `RuntimeWarning`. Set `CIRCUITROPY_EODO_BACKEND=rust` to turn the missing binary into an error, or `CIRCUITROPY_EODO_BACKEND=python` to force the Python path. Use `CIRCUITROPY_EODO_BIN=/path/to/eo_do_rs` to override the binary location.

To build package artifacts:

```bash
python -m build
```

Artifacts will be created in `dist/`.

## Full Documentation

The complete documentation is in [`documentation/docs`](documentation/docs).
Start with:

- [Getting Started](documentation/docs/getting-started.md)
- [Documentation index](documentation/docs/index.md)

To serve the documentation locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve -f documentation/mkdocs.yml
```

## Contributing, citing and security

- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup, quality checks and
  the release process.
- [CHANGELOG.md](CHANGELOG.md) — notable changes per release.
- [CITATION.cff](CITATION.cff) — citation metadata (GitHub renders a
  "Cite this repository" box from it).
- [SECURITY.md](SECURITY.md) — how to report vulnerabilities.
