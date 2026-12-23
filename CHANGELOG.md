# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-23

Majority gates from end to end: they can be read from Verilog, and recovered from
circuits in which a synthesis tool broke them into ANDs and ORs.

### Upgrading from 0.2.0

- **The energies 0.2.0 and earlier give for a majority that lists the same signal
  more than once are too high.** Majorities of distinct signals were always
  right.

### Added

- Majority recognition: `apply(MAJORITY)`, the `majority` pass and
  `circuitropy optimize --method majority` turn AND/OR gates back into the
  majority and XOR gates they compute, whenever that lowers the measured energy.
  It never changes the function nor increases energy, gates or depth. The method
  is described in the new "Majority Recognition" guide.
- The Verilog importer reads XOR, XNOR, majority and gates with three or more
  inputs, so what `write_verilog` exports can be read back. An `assign` is still
  one node: an expression that needs more than one gate is refused.

### Changed

- `write_verilog` refuses a majority of more than 19 inputs, whose sum of
  products is too large to write.

### Fixed

- The energy of a majority that lists the same signal more than once is now
  exact. `M(a, a, b)` is just `a`, so it erases nothing; it used to count 1 bit.
- Drawing a circuit or its energy profile no longer needs a window system. It
  failed on machines with an incomplete Tk, even though it only writes a file.

## [0.2.0] - 2026-12-23

Entropy simulation now runs on the video card (AMD, NVIDIA, Intel or Apple)
whenever that is faster, with the same counts as on the CPU. On Linux,
`pip install circuitropy` is all it takes: the wheels carry the compiled
simulator and EO/DO transformer. Importing and transforming large circuits is
much faster, and circuits can be read straight from AIGER files.

### Upgrading from 0.1.0

- The video card is used by default. Pass `gpu=False` (CLI `--no-gpu`) to stay
  on the CPU.
- `validate_schema()` is stricter and rejects what the simulator rejects:
  supports that miss an input, wires and majorities with a wrong number of
  operands, and outputs without inputs.
- A netlist with a combinational loop is now an error; it used to get level 0.
- Verilog buses and arrays (`input [3:0] a`) are now an error. They used to be
  read as single bits without any warning, so **results of 0.1.0 for such files
  are wrong**. Ranges with two equal ends, such as `[0:0]`, are still accepted.
- Circuit documents with values of the wrong type, such as `true` or `1.0` where
  an integer is expected, are rejected.
- Levels follow the signals a gate really reads, so an operand cancelled by a
  constant (`x & 1'b0`) no longer raises them: depth can be lower than before.
- The total entropy is added up in a fixed order, so its last digit can differ
  from 0.1.0.
- Building from source needs Rust 1.88 or newer.

### Added
- Linux wheels (x86_64 and ARM, glibc 2.28+) with the Rust binaries included.
- The source distribution now holds the Rust sources and the tests, so other
  systems can build from it.
- Python 3.13 and 3.14 are supported.
- GPU backend in `circuit_sim`, built on wgpu (Vulkan, Metal, DX12 or GL), on by
  default. Also `--mode gpu`, `update_entropy(gpu=True)` and `GpuSimulator` in
  Rust.
- Automatic choice of the fastest simulation: `circuit_sim --mode auto` falls
  back to the CPU without a usable card, and `cpu` rules the card out. The CLI
  has `--gpu`/`--no-gpu`, and pipelines and entropy queries take `gpu`.
- `circuit_sim devices` lists the video cards. `CIRCUIT_SIM_GPU_DEVICE` picks
  one and `CIRCUIT_SIM_GPU_TILE` limits the memory used.
- AIGER input (`.aig` and `.aag`) in `circuit_sim`, and `.aig` files in the CLI
  through ABC.
- `circuit_sim --json` prints the total entropy in full precision and the
  backend that ran.
- `circuitropy doctor` reports the video card.
- "Video cards and other systems" in Getting Started.
- `scripts/bench_gpu.py` compares the simulation modes.

### Changed
- Much faster simulation with the same counts. Whole-table sweep of `sin.v` (24
  inputs, 5416 gates): 1.87 s to 0.27 s on 16 CPU threads, and 0.11 s on the
  video card.
- `sin.v` loads in 0.08 s instead of 2.9 s.
- `eo_do_rs` is up to 19× faster on large circuits and no longer depends on
  `rayon`.
- Circuits returned by `run_abc()` and `abc_trajectory()` keep the original file
  name.
- `visualize_dag()` writes its level notes in English.

### Fixed
- ANSI-style port headers (`module m(input a, input b, output y);`) gave an extra
  input in place of the output, or an error. The gates and their entropy were
  right, the lists of inputs and outputs were not.
- Declarations with no space before the range (`output[0:0] z`) were ignored.
- `validate_schema()` reports malformed documents as `SchemaError`; some of them
  raised `TypeError`.
- `circuitropy doctor` failed when its output was redirected on Windows.
- Windows: the `.exe` binaries are found, their output is read as UTF-8, and
  `run_parallel_chunks.py` no longer needs `/tmp`.
- Repeated runs agree on the total entropy to the last digit.
- `eo_do_rs` reports malformed overviews as errors instead of panicking.
- Bad arguments to `circuit_sim` are error messages instead of panics.
- The CLI reports simulator, ABC and missing-dependency errors without a
  traceback.
- `analyze --json -o` no longer mixes a status line into the JSON output.
- ABC accepts input paths with spaces.
- The `abc` pass works with ABC builds that do not load `abc.rc`: `resyn` and
  `resyn2` are expanded by the library.

## [0.1.0] - 2026-07-27

### Added
- Initial release: Verilog netlist parsing to overview DAGs, EO/DO
  optimizations (Python and Rust `eo_do_rs` backends), Shannon-entropy
  estimation with the bundled `iron_circuit_sim` Rust simulator, DAG and
  entropy-by-level visualization, JSON/Verilog export.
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

[Unreleased]: https://github.com/Carlos-Jr/circuitropy/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Carlos-Jr/circuitropy/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Carlos-Jr/circuitropy/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Carlos-Jr/circuitropy/releases/tag/v0.1.0
