# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GPU simulation backend in `iron_circuit_sim`, built on wgpu so the same code
  runs on Vulkan, Metal, DX12 and GL (AMD, NVIDIA, Intel, Apple). One GPU
  invocation owns one 32-vector word and runs the whole circuit for it, since
  the bit-parallel kernel makes words independent. Reachable as
  `circuit_sim --mode gpu`, `{"cmd":"sim","mode":"gpu"}` on the JSONL server,
  `Circuitropy.update_entropy(gpu=True)`, and `SimMode::Gpu` /
  `GpuSimulator` from Rust. Counts are bit-identical to the CPU backends; the
  test suite asserts that on random circuits, unaligned ranges and multi-tile
  sweeps. Measured 9× (24 PIs, 5416 gates) to 16× (30 PIs, 6000 gates, 2^26
  vectors) against 16 CPU threads.
- Automatic GPU discovery: `circuit_sim devices` lists reachable adapters with
  backend, driver, buffer limits and free memory (DRM sysfs, `nvidia-smi` or
  host RAM depending on the device), ranking discrete GPUs first. Overridable
  with `CIRCUIT_SIM_GPU_DEVICE` and `CIRCUIT_SIM_GPU_TILE`. The GPU backend is
  the default `gpu` cargo feature; `--no-default-features` (or
  `./fast_start.sh --no-gpu`) builds without the wgpu dependency tree.
- `scripts/bench_gpu.py`: runs the same sweep in several modes, compares the
  state-count reports byte for byte and prints a timing table.
- Installed CLI `circuitropy` with subcommands `analyze`, `compare`, `optimize`,
  `batch`, `visualize` and `doctor` (`circuitropy doctor` diagnoses Python,
  Rust backends, optional tools and runs a minimal end-to-end circuit).
- Versioned JSON circuit documents (`schema: circuitropy.circuit`,
  `schema_version: 2`) with `Circuitropy.from_json()`, `to_json()`,
  `validate_schema()` and `upgrade_schema()`. Legacy (bare overview) files are
  upgraded transparently. Validation mirrors the Rust simulator checks
  (unique IDs, reference resolution, fanout indexes, levels, support).
- Extensible optimization-pass registry (`circuitropy.passes`):
  `OptimizationPass` protocol, `Pipeline`, `register_pass`/`get_pass`, and
  reproducible pipeline configuration files (JSON/YAML).
- ABC integration (`circuitropy.run_abc`, `circuitropy.abc_trajectory`,
  `circuitropy optimize --backend abc --script "..."`) with per-step
  nodes/depth/entropy trajectory tables.
- Typing support: `py.typed` marker, `TypedDict` views of the overview
  structures (`circuitropy.types`), mypy configuration and stricter Ruff rules.
- Project governance files: `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`,
  issue templates and GitHub Actions workflows for CI and PyPI releases.

### Changed
- Dependencies are now declared only in `pyproject.toml` via extras
  (`viz`, `test`, `docs`, `dev`); `requirements*.txt` files were removed and
  `fast_start.sh` installs the package with `pip install -e ".[extras]"`.
- The package version has a single source (`circuitropy.__version__`), read by
  the build backend via `[tool.setuptools.dynamic]`.
- `Circuitropy.write_json()` now writes versioned schema documents (the flat
  envelope keeps the bundled Rust binaries compatible with the same files).

### Fixed
- Entropy no longer gains a spurious bit per constant output. `assign po = 1'b0`
  (or `1'b1`) has no inputs, but the circuit schema has no constant op, so the
  parser lowers it to `anchor & ~anchor` over an arbitrary signal; the simulator
  took that anchor at face value and charged the gate `H(anchor) - H(0) = 1`
  bit. `H(inputs)` now spans only the distinct signals a gate's outputs actually
  read, so constant drivers report zero energy in every mode (full, chunk, saved
  partials, incremental). The same rule drops operands that cancel (`x ^ x`,
  `x | ~x`), fanins no output lists, and duplicate fanins wired to one signal.
  Circuits without such gates are unaffected, bit for bit. As a consequence
  `n_inputs` (per-gate reports, `energy_in`, `gate_energies`) is the number of
  signals read, which can be smaller than the gate's fanin count.

### Removed
- Root scripts `run_tests.py` (replaced by `circuitropy batch`) and
  `generate_overviews.py` (replaced by `circuitropy analyze <file> -o <file>.json`).
- Generated artifacts (PNG/CSV outputs) are no longer tracked in the repository.

## [0.1.0]

### Added
- Initial release: Verilog netlist parsing to overview DAGs, EO/DO
  optimizations (Python and Rust `eo_do_rs` backends), Shannon-entropy
  estimation with the bundled `iron_circuit_sim` Rust simulator, DAG and
  entropy-by-level visualization, JSON/Verilog export.
