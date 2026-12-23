# Getting Started

## Requirements

- Python 3.10 or newer.
- Rust/Cargo to build the entropy simulator and the EO/DO transformer.
- `matplotlib` and `networkx` for DAG visualization.

## Install the package

`pyproject.toml` is the single source of dependencies. From the repository
root:

```bash
python -m pip install -e ".[viz]"
```

Available extras:

| Extra | Contents |
|---|---|
| `viz` | `matplotlib`, `networkx` (DAG rendering and entropy plots) |
| `test` | `pytest`, `pytest-cov` |
| `docs` | `mkdocs-material` |
| `dev` | `viz` + `test` + `docs` + `ruff`, `mypy`, `build`, `twine` |

For development:

```bash
python -m pip install -e ".[dev]"
```

Or run the one-shot setup script (installs extras and builds both Rust
binaries):

```bash
./fast_start.sh --dev
```

Installing the package also installs the `circuitropy` command-line tool. Run
`circuitropy doctor` at any time to diagnose your environment (Python, Rust
backends, video card, optional tools such as ABC, plus a minimal end-to-end circuit run).
See [Command-Line Interface](cli/cli.md).

## Build package artifacts

To build the package distribution files:

```bash
python -m build
```

The generated artifacts are written to `dist/`.

## Build the Rust simulator

`update_entropy()` calls the `circuit_sim` binary located at
`circuitropy/iron_circuit_sim/target/release/circuit_sim`. Build it once before
computing entropy:

```bash
cd circuitropy/iron_circuit_sim
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

This includes the GPU backend, which needs no vendor SDK: the simulator uses the
video card when there is one and it is faster, and the CPU otherwise. Add
`--no-default-features` to leave it out of the build.

Then return to the repository root before running the examples:

```bash
cd ../..
```

## Video cards and other systems

There is no per-card build: the same `cargo build --release` (or
`./fast_start.sh`) serves AMD, NVIDIA, Intel and Apple. Compiling needs no CUDA,
ROCm or Vulkan SDK. The driver is found when the program runs, so a binary built
on a machine without a card works on one that has it. When moving binaries
between machines, build without `-C target-cpu=native` (`./fast_start.sh
--no-native`); that flag is about the CPU, not the card.

### Requirements

Rust 1.88 or newer to build and, at run time, the graphics driver:

| System and card | What to install |
|---|---|
| Linux, AMD or Intel | Mesa's Vulkan driver: `mesa-vulkan-drivers` (Debian/Ubuntu, Fedora); `vulkan-radeon` or `vulkan-intel` (Arch) |
| Linux, NVIDIA | The proprietary driver, which includes Vulkan (Arch: `nvidia-utils`), or Mesa's open driver (NVK) with nouveau, from the Mesa package (Arch: `vulkan-nouveau`) |
| Linux, all cards | The Vulkan loader, normally pulled in by the driver: `libvulkan1` (Debian/Ubuntu), `vulkan-loader` (Fedora), `vulkan-icd-loader` (Arch) |
| Windows | The vendor's normal driver (DX12 or Vulkan) |
| macOS | Nothing: Metal is part of the system |

### Building on Windows

`fast_start.sh` is a bash script, so in PowerShell run the steps yourself, from
the repository root:

```powershell
python -m pip install -e ".[viz]"

cd circuitropy/iron_circuit_sim
$env:RUSTFLAGS="-C target-cpu=native"
cargo build --release

cd ../eo_do_rs
cargo build --release
cd ../..
```

### Checking the card

```bash
circuitropy doctor
circuitropy/iron_circuit_sim/target/release/circuit_sim devices
```

If no card shows up, install the driver above. On Linux,
`vulkaninfo --summary` (from `vulkan-tools`) must list the card; if only
llvmpipe is listed, the vendor driver is missing. The simulator keeps working on
the CPU meanwhile.

### Options

| Need | Setting |
|---|---|
| Choose between several cards | `CIRCUIT_SIM_GPU_DEVICE=<part of the name>` |
| Share a card, or use a small one | `CIRCUIT_SIM_GPU_TILE=<vectors>` caps the vectors held on it at once |
| Build without the GPU backend | `--no-default-features`, or `./fast_start.sh --no-gpu` |

### What has been tested

Results are exact integers and do not depend on the card. The GPU backend has
been run and measured on AMD (RADV, Linux). Windows, macOS (Apple silicon) and
ARM Linux are checked to compile (`cargo check`) but have not been run by us;
reports with the output of `circuit_sim devices` are welcome as issues. The
automatic choice was tuned on that AMD machine: on a much slower or faster card,
force it with `--gpu` or `--no-gpu`.

## Build the Rust EO/DO transformer

`apply(ENERGY_ORIENTED)` and `apply(DEPTH_ORIENTED)` call the `eo_do_rs`
binary located at `circuitropy/eo_do_rs/target/release/eo_do_rs` and refresh
`file_name`, `pi`, `po`, and `node` from its result. Build it once before running
`apply()`:

```bash
cd circuitropy/eo_do_rs
RUSTFLAGS="-C target-cpu=native" cargo build --release
cd ../..
```

`RUSTFLAGS="-C target-cpu=native"` enables CPU-specific instructions
(AVX2, AVX-512, BMI2, …) and yields a noticeably faster binary on the same
machine that compiled it. Drop the flag if you need a portable build.

If the binary is missing, `apply()` falls back to the Python reference
implementation and emits a `RuntimeWarning`. Two environment variables control
the dispatch:

| Variable | Effect |
|---|---|
| `CIRCUITROPY_EODO_BACKEND=auto` | Default. Prefer Rust; fall back to Python with a warning when the binary is missing. |
| `CIRCUITROPY_EODO_BACKEND=rust` | Require the Rust binary; raise `RuntimeError` when it is unavailable. |
| `CIRCUITROPY_EODO_BACKEND=python` | Force the Python reference implementation. |
| `CIRCUITROPY_EODO_BIN=/path/to/eo_do_rs` | Override the binary location. |

## Load a circuit

Input paths can be absolute or relative to the current working directory.

```python
from circuitropy import Circuitropy

tb = Circuitropy("tests/fixtures/half_adder.v")

print(tb.file_name)
print(tb.pi)
print(tb.po)
print(tb.node[0])
```

## Copy a circuit

Use `copy()` before applying transformations when the original circuit must be
preserved:

```python
from circuitropy import ENERGY_ORIENTED, Circuitropy

tb = Circuitropy("tests/fixtures/half_adder.v")
optimized = tb.copy().apply(ENERGY_ORIENTED)
```

## Export JSON and Verilog

```python
tb.to_json("half_adder.json")
tb.write_verilog("half_adder_rebuilt.v", module_name="half_adder_rebuilt")
```

JSON files are versioned documents (`schema_version: 2`) and can be loaded
back with `Circuitropy.from_json("half_adder.json")`. Legacy files without the
schema envelope are upgraded automatically. See
[JSON Schema](guides/schema.md).

## Render an image

```python
tb.visualize_dag("half_adder.png", orientation="horizontal")
```

Use `orientation="vertical"` for the vertical layout.

## Verilog parser notes

- The parser supports combinational `assign` expressions using `&`, `|`, and
  `~`.
- One-bit constants `1'b0` and `1'b1` are accepted.
- Operators such as `^` and `+` are not parsed from Verilog input.
- Each `assign` generates one node with a single `fanout` entry.
- Unary assignments are represented with `op: "-"`.
