# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- "Video cards and other systems" in Getting Started: drivers per system and
  card, building on Windows, checking that the card is found, and what has been
  tested.
- The simulator runs on the video card by default whenever it is expected to be
  faster. `circuit_sim --mode auto` estimates the cost of each strategy and falls
  back to the CPU without a usable card; `cpu` is the same choice without the GPU.
  In Python, `gpu=None` (the new default of `update_entropy`) means automatic,
  `True` requires the card and `False` rules it out. `gate_energies`,
  `entropy_by_level`, `plot_entropy_by_level`, `abc_trajectory`,
  `OptimizationContext` and pipeline files take the same option, and the CLI has
  `--gpu`/`--no-gpu`. It now also works with `save_entropy=True` and
  `CIRCUITROPY_NO_SERVER=1`.
- `circuit_sim --json` prints the total entropy in full precision and the backend
  that ran; server responses carry the same `backend` field.
- `circuitropy doctor` reports the video card, and the CLI reads binary AIGER
  (`.aig`) through ABC.
- GPU simulation backend in `iron_circuit_sim`, built on wgpu so the same code
  runs on Vulkan, Metal, DX12 and GL (AMD, NVIDIA, Intel, Apple). One GPU
  invocation owns one 128-vector block and runs the whole circuit for it, since
  the bit-parallel kernel makes words independent. Reachable as
  `circuit_sim --mode gpu`, `{"cmd":"sim","mode":"gpu"}` on the JSONL server,
  `Circuitropy.update_entropy(gpu=True)`, and `SimMode::Gpu` /
  `GpuSimulator` from Rust. Counts are bit-identical to the CPU backends; the
  test suite asserts that on random circuits, unaligned ranges and multi-tile
  sweeps.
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
- Opening the video card is faster: on Linux only the Vulkan drivers of the
  cards present are loaded, instead of one for every vendor installed (42 ms to
  25 ms on the machine measured). Setting a loader variable such as
  `VK_DRIVER_FILES` turns this off.
- `--mode gpu` opens the card while it reads the circuit.
- Faster simulation with the same counts. Whole-table sweep of `sin.v` (24 PIs,
  5416 gates): 1.87 s to 0.27 s on 16 CPU threads, 0.25 s to 0.11 s on the GPU
  with `--mode gpu`, including opening it.
- The Verilog importer computes levels and supports in one pass: `sin.v` loads in
  0.08 s instead of 2.9 s. Levels follow the signals a gate really reads, so an
  operand cancelled by a constant (`x & 1'b0`) no longer raises them.
- `eo_do_rs` is up to 19× faster on large circuits, no longer depends on `rayon`,
  and reports malformed overviews as errors instead of panicking.
- `validate_schema()` now rejects what the simulator rejects: supports that miss an
  input, wires and majorities with a wrong number of operands, and outputs without
  inputs.
- Circuits returned by `run_abc()` and `abc_trajectory()` keep the original file
  name instead of a temporary one.
- `visualize_dag()` writes its level notes in English.
- Dependencies are now declared only in `pyproject.toml` via extras
  (`viz`, `test`, `docs`, `dev`); `requirements*.txt` files were removed and
  `fast_start.sh` installs the package with `pip install -e ".[extras]"`.
- The package version has a single source (`circuitropy.__version__`), read by
  the build backend via `[tool.setuptools.dynamic]`.
- `Circuitropy.write_json()` now writes versioned schema documents (the flat
  envelope keeps the bundled Rust binaries compatible with the same files).

### Fixed
- Windows: the Python package finds the `circuit_sim.exe` and `eo_do_rs.exe`
  binaries and reads their output as UTF-8, and `run_parallel_chunks.py` no
  longer needs `/tmp`.
- The total entropy is added up in a fixed order, so repeated runs agree to the
  last digit.
- Combinational loops in a netlist are reported instead of getting level 0.
- Bad arguments to `circuit_sim` are error messages instead of panics, and the
  CLI reports simulator, ABC and missing-dependency errors without a traceback.
- `analyze --json -o` no longer mixes a status line into the JSON output, and ABC
  accepts input paths with spaces.
- The `abc` pass works with ABC builds that do not load `abc.rc`: `resyn` and
  `resyn2` are expanded by the library.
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
