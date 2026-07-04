# Iron Circuit Sim

Exact combinational circuit simulator in Rust. The program processes all nodes in the circuit, collects joint input and joint output state counts for every node, and computes the informational entropy per node and for the entire circuit.

## What the program computes

Each node can have multiple outputs (fanout). For each node, the simulator stores:

- `input_joint`: counts for every joint pattern of the node fanins
- `output_joint`: counts for every joint pattern of the node fanout outputs

The metric reported per node is:

```text
H(X) - H(Y)
```

where `H(X)` is the Shannon entropy of the joint input distribution and `H(Y)` is the entropy of the joint output distribution.

The total circuit entropy is the sum over all nodes.

## Input JSON format

The circuit is read from a JSON file with the following structure:

```json
{
  "file_name": "original_name",
  "pis": [1, 2, 3],
  "pos": [4],
  "nodes": [
    {
      "id": 4,
      "fanin": [
        [1, 0],
        [2, 0],
        [3, 0]
      ],
      "fanout": [
        {"input": [0, 1, 2], "invert": [0, 0, 0], "op": "M"},
        {"input": [0, 1], "invert": [0, 0], "op": "&"},
        {"input": [0], "invert": [0], "op": "-"},
        {"input": [1], "invert": [1], "op": "-"}
      ],
      "level": 1,
      "suport": [1, 2, 3]
    }
  ]
}
```

### JSON fields

- `pis`: Primary Input IDs
- `pos`: Primary Output IDs
- `nodes`: list of circuit nodes

### Node fields

- `id`: unique node identifier
- `fanin`: list of input signal references, each in the format `[node_id, output_index]`
  - `node_id`: ID of the source node (can be a PI or another node)
  - `output_index`: which output of the source node is being used (position in that node's `fanout` vector). For PIs, this is always `0`
- `fanout`: list of node outputs (see below)
- `level`: topological level of the node (1 = first level after PIs)
- `suport`: set of PIs the node depends on (transitively)

### Output fields (`fanout`)

Each element in `fanout` describes an independent output of the node:

- `input`: vector of indices (0-indexed) referencing positions in the same node's `fanin` vector. Defines which inputs participate in this output
- `invert`: vector of the same size as `input`, with `0` or `1`, indicating whether each corresponding input is negated before applying the operator
- `op`: logical operator applied to the selected inputs:
  - `"&"` — AND of all inputs
  - `"|"` — OR of all inputs
  - `"^"` — XOR of all inputs
  - `"M"` — MAJORITY: returns `1` if the majority of inputs are `1`. Requires an odd number of inputs
  - `"-"` — Wire: passes the single input value through directly. Requires exactly 1 input

### Detailed example

In the example above, node 4 receives 3 inputs (`fanin` references PIs 1, 2, 3) and produces 4 outputs:

| Output | Op | Inputs | Description |
|--------|-----|--------|-------------|
| 0 | `M` | fanin[0], fanin[1], fanin[2] | MAJ(PI1, PI2, PI3) |
| 1 | `&` | fanin[0], fanin[1] | PI1 AND PI2 |
| 2 | `-` | fanin[0] | Passes PI1 through |
| 3 | `-` | fanin[1] | Passes NOT PI2 (invert=1) |

When another node references this node, it uses `[4, output_index]` in its `fanin` to indicate which of the 4 outputs it is consuming.

### Parser validations

- Indices in `fanout[*].input` must be valid positions within the same node's `fanin`
- `fanout[*].invert` must have the same size as `fanout[*].input`
- Every `fanout` entry must have at least 1 input
- When `op` is `"-"`, `input` must have exactly 1 element
- When `op` is `"M"`, `input` must have an odd number of elements
- Node ids must be unique and must not collide with PI ids; `pis` has no duplicates
- Every `fanin` reference must point at an existing PI or node; PI references
  use output index `0` and node references use a valid output index
- Levels start at `1` and every fanin must come from a strictly lower level
  (same-level dependencies are rejected in both modes)
- `suport` must be a duplicate-free set of PI ids containing every PI the node
  reads directly and the `suport` of every fanin node. This is enforced because
  full mode sizes and reindexes truth tables by `suport`: an undeclared
  dependency would silently produce wrong counts instead of failing

## Simulation modes

### `--mode auto`

Default mode. The program decides as follows:

- if the largest local support in the circuit is less than or equal to `25`, runs `full`
- if it is greater than `25`, refuses automatic execution and asks for an explicit choice

When `auto` receives `--start` or `--count`, it switches to `chunk`.

### `--mode full`

Forces full simulation using local truth tables, even for large circuits. This mode is useful when you want to compare performance, debug results, or know that the circuit fits in memory despite exceeding the automatic mode threshold.

Restrictions:

- `--start` and `--count` cannot be used with `--mode full`
- `--binary` cannot be used with `--mode full`
- the largest local support must still fit in the program's internal representation

### `--mode chunk`

Simulates a slice of the global truth table, represented by the range:

```text
[start, start + count)
```

This mode exists for large circuits and for distributed execution across multiple independent jobs. Each job can generate a binary partial file, later combined with `merge`.

The range is processed as parallel vertical blocks: the range is split into
blocks of `--block-size` vectors (default `2^20`, auto-shrunk for small runs
so every core gets work) and each rayon thread simulates the whole circuit
over one block at a time, accumulating per-gate histograms. Peak memory is
`threads × live signals × block size / 8` bytes — independent of the total
`count` — so a single process can sweep very large ranges (e.g. 45 PIs).

Rules:

- `--start` is optional, defaults to `0`
- `--count` is optional only when the number of PIs is `<= 63`
- `--block-size` is optional; it only affects speed/memory, never the results
- `--binary` writes the partial result in binary format
- `[start, start + count)` must lie inside the truth table: `start + count <= 2^n_pis`.
  Out-of-range vectors would wrap around and silently count patterns more than
  once, so the program rejects them
- before simulating, the program estimates the peak memory
  (threads × (live signal vectors × words per block + histogram accumulators))
  and refuses to run when the estimate exceeds the available memory reported
  by the OS, suggesting the largest power-of-two `--block-size` that fits.
  Set `CIRCUIT_SIM_FORCE_MEM=1` to bypass the check

## Command-line interface

### Simulation

```bash
circuit_sim <input.json> [-o states.txt] [--no-report] [--mode auto|full|chunk] \
  [--start <u64>] [--count <u64>] [--block-size <u64>] [--binary <partial.bin>]
```

`--no-report` skips writing the state-counts file; the process still prints
`total_circuit_entropy` on stdout. Useful when only the total matters.

Examples:

```bash
# automatic mode
cargo run --release -- circuit.json

# force full simulation
cargo run --release -- circuit.json --mode full -o full_states.txt

# manual chunk
cargo run --release -- circuit.json --mode chunk --start 0 --count 1048576 \
  --binary part_0.bin -o part_0.txt

# auto switches to chunk when start/count are provided
cargo run --release -- circuit.json --count 64 -o quick_chunk.txt
```

### Merging partials

```bash
circuit_sim merge <p1.bin> [p2.bin ...] [-o merged.txt]
```

Example:

```bash
cargo run --release -- merge part_0.bin part_1.bin -o merged.txt
```

### Local energy from saved partials

```bash
circuit_sim energy <gate_id> <p1.bin> [p2.bin ...] [--json]
```

Example:

```bash
cargo run --release -- energy 42 part_0.bin part_1.bin --json
```

The command reads the new binary partial format, merges only the requested gate
counts, and returns `H(input_joint) - H(output_joint)` for that gate. It does
not simulate the circuit.

### Server mode (repeated evaluations)

```bash
circuit_sim serve
```

Starts a long-lived JSONL server on stdin/stdout for repeated in-process
evaluations (e.g. a synthesis loop) without paying process spawn + temp file +
report parsing per call. One JSON request per line, one JSON response per line
(flushed after every request):

```text
{"cmd":"ping"}
  → {"ok":true,"pong":true,"version":"0.1.0"}
{"cmd":"sim","circuit":{...overview JSON...},"mode":"auto|full|chunk",
 "start":u64?,"count":u64?,"block_size":u64?,"per_gate":bool?,"force_memory":bool?}
  → {"ok":true,"total_entropy":f64,"n_nodes":n,"n_pis":k,
     "nodes":[{"gate","n_inputs","n_outputs","total",
               "input_entropy","output_entropy","energy"}...]?}
{"cmd":"exit"}
  → {"ok":true,"bye":true}
```

- `mode` defaults to `auto`: full when the largest support is ≤ 25, otherwise
  a whole-table chunk sweep
- `nodes` is included only when `per_gate` is true; `energy` is
  `H(input_joint) − H(output_joint)` per gate
- any error (parse, validation, memory guard, internal panic) is reported as
  `{"ok":false,"error":"..."}` without killing the server
- the Python wrapper (`circuitropy.iron_server.IronSimServer` /
  `Circuitropy.update_entropy` / `Circuitropy.gate_energies`) uses this mode
  automatically

### Incremental sessions (synthesis oracle)

The server also hosts one stateful incremental session: global truth tables
(2^n_pis bits per node output, capped at 24 PIs) plus per-gate histograms and
energies stay cached between requests, and every edit re-simulates **only the
edited gate and its transitive fanout**. All counts remain exact integers, so
the state is always bit-identical to a from-scratch simulation.

```text
{"cmd":"inc_init","pis":[...],"pos":[...]?}          start empty
{"cmd":"inc_load","circuit":{...overview...}}         start from a circuit
{"cmd":"inc_add","id":u32,"fanin":[[src,out]...],"fanout":[{input,invert,op}...]}
{"cmd":"inc_replace", ...same fields...}              rewires + recomputes TFO
{"cmd":"inc_remove","id":u32}                         only if nothing reads it
{"cmd":"inc_set_pos","pos":[...]}
{"cmd":"inc_total"} / {"cmd":"inc_energy","id":u32} / {"cmd":"inc_energies"}
{"cmd":"inc_check"}                                   exact check vs scratch sim
{"cmd":"inc_overview","file_name":"..."?}             export as overview JSON
```

Edits respond with `energy` (of the edited gate), `total_entropy` and
`recomputed` (size of the recomputed cone). Cycles, removals of gates still
in use, and output-index breakage are rejected before any state changes.
`suport`/`level` are not needed on input — `inc_overview` recomputes both, and
its output parses back through the regular parser.

From Rust the same engine is `circuit_sim::IncrementalCircuit`; from Python,
`circuitropy.iron_server.IronIncremental` or `Circuitropy.incremental()`:

```python
inc = tb.incremental()                      # session preloaded with tb's circuit
inc.add_gate(500, [1, 2], [("&", [0, 1])])  # → {"energy":..., "total_entropy":..., ...}
inc.replace_gate(500, [1, 3], [("|", [0, 1])])
inc.energies(); inc.total_entropy(); inc.check()
circuit = inc.overview()                    # valid overview JSON
```

Measured on a 2000-gate / 16-PI circuit: frontier `add_gate` ≈ 0.11 ms and
`remove_gate` ≈ 0.08 ms per edit (~108× faster than re-simulating the whole
circuit); `replace_gate` costs proportionally to the affected cone.

### Rust library API

The crate is also usable as a library, without any disk I/O:

```rust
use circuit_sim::{parse_circuit, simulate, total_entropy, SimMode, SimOptions};

let (circuit, _hash) = parse_circuit(&json_text)?; // Result<_, String>
let results = simulate(&circuit, &SimOptions { mode: SimMode::Auto, ..Default::default() })?;
let s = total_entropy(&results);
```

`parse_circuit`, `simulate` and the memory guards return `Result` instead of
exiting the process; `load_circuit`, `process_circuit`, `simulate_chunk`,
`pushforward_output_joint`, `entropy`, `local_entropy` and `NodeResult` are
also re-exported at the crate root.

## Generated outputs

### Text report

The text output is compact JSON. Pattern labels are omitted to reduce file size;
the array index is the pattern number. For example,
`input_patterns_count=[2,3,2,1]` means pattern `0` occurred twice, pattern `1`
occurred three times, pattern `2` occurred twice, and pattern `3` occurred once.

```json
{
  "format": "circuitropy-counts-v2",
  "pis": 2,
  "nodes": [
    {
      "gate": 4,
      "n_inputs": 2,
      "n_outputs": 1,
      "total": 8,
      "input_patterns_count": [2, 3, 2, 1],
      "output_patterns_count": [5, 3]
    }
  ]
}
```

### Binary partial file

Binary format version 5 replaces the older partial format. Older partials are
not read by this version.

Header, little-endian:

```text
  magic[4]       = "CSIM"
  version u8     = 5
  flags   u8     = 0
  n_pis   u32
  start   u64
  count   u64
  circuit_hash u64
  n_records u32
```

Each record:

```text
  codec              u8       0=raw compact payload, 1=LZ4 payload
  gate_id            LEB128
  n_inputs           LEB128
  n_outputs          LEB128
  raw_payload_len    LEB128
  stored_payload_len LEB128
  payload bytes
```

The raw payload stores `input_joint` followed by `output_joint`. Counts are
LEB128 varints and histogram runs use tags for zero runs, repeated values, and
literal runs. The writer compresses each compact record payload with LZ4 and
stores the compressed form only when it is smaller than raw.

The merge validates:

- `circuit_hash`
- `n_pis`
- record schema
- overlap between `[start, start + count)` ranges

## How the program works

### 1. Circuit representation

The circuit is loaded into:

- `Circuit`: PIs, POs, gates, topological levels, and metadata
- `Gate`: fanins, fanouts (each with op, input indices, and inversions), local support
- `NodeResult`: final joint input/output counts for each node

### 2. `full` mode

Each node is simulated over its local support:

- Local PIs are generated as bitsets
- Intermediate signals can be expanded from a smaller support to a larger one
- Each `fanout` output is evaluated independently, producing its truth table and counts

This mode works well when the circuit's largest support is moderate.

### 3. `chunk` mode

Instead of materializing local tables per node, `chunk` mode simulates a range of the global truth table, split into vertical blocks processed in parallel:

- The range `[start, start + count)` is divided into blocks of `--block-size` vectors
- Each rayon thread simulates the entire circuit over one block at a time:
  signals occupy `ceil(block / 64)` 64-bit words and stay hot in cache across levels
- PIs are generated analytically per block, without materializing global vectors
- Per-gate histograms are accumulated per thread and reduced at the end;
  sums are exact integer additions, so results are deterministic and identical
  for any block size
- Peak memory does not depend on the total `count`
- Results can be saved as partials for later merging

### 4. Bit-parallel kernel

The evaluation kernel (`eval_output_words`) is generalized for N inputs:

- Applies per-input inversion as indicated in the `fanout`
- Computes the operation (`AND`, `OR`, `XOR`, `Majority`, `Wire`)
- Counts the 2^N joint input combinations via popcount

For `Majority` with arbitrary odd N inputs, it uses a word-level adder tree to efficiently compute the threshold.

The joint **output** distribution is never counted over the output signal
words. Every output is a deterministic function of the node's joint fanin
pattern, so `output_joint` is derived as the pushforward of `input_joint`:
each input pattern is mapped to its output pattern once and the counts are
moved. This costs O(2^n_inputs) per node — independent of the number of
simulated vectors and of 2^n_outputs — so nodes with many outputs (e.g. wide
fanout-garbage nodes) no longer blow up simulation time. In chunk mode, blocks
accumulate only input histograms; the output histograms are materialized once
after the final reduce.

### 5. Memory management

The program uses reference counting to release intermediate signals as soon as they are no longer needed. This reduces peak memory usage in both `full` and `chunk` modes.

## Code organization

`src/` structure:

- `main.rs`: binary bootstrap
- `lib.rs`: module registration
- `cli.rs`: command-line parsing
- `app.rs`: orchestration of simulation and merge flows
- `circuit.rs`: circuit domain and JSON parser
- `stats.rs`: entropy from counts
- `sim/shared.rs`: generalized bit-parallel kernel and shared utilities
- `sim/full.rs`: full simulation
- `sim/chunk.rs`: chunk simulation
- `io/report.rs`: compact JSON text output
- `io/partial_bin.rs`: compact binary partial read, write, merge, and local energy lookup

## Building

```bash
cargo build --release
```

Recommended optimization for the local CPU:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## Limits and notes

- `chunk` supports up to `64` PIs
- `chunk` without `--count` only works when `n_pis <= 63`
- `chunk` validates `start + count <= 2^n_pis` and estimates peak memory
  before allocating (see the chunk mode rules above)
- `chunk` memory is bounded by the block size, not by `count`; a single
  process can sweep a 45-PI table, and `scripts/run_parallel_chunks.py` is
  only needed to distribute work across multiple machines
- `full` depends on the size of the largest local support, not just the total number of PIs
- Forced `full` may be correct but still infeasible in memory/time for some circuits
- Automatic mode is conservative by design

## Recommended workflow

- Use `auto` for small or medium circuits.
- Use `--mode full` when you want to force full simulation by local support.
- Use `--mode chunk --count ... --binary ...` for large circuits or distributed execution.
- Use `merge` to combine partials from the entire circuit into a final report.
- Use `energy <gate_id> ... --json` to query one gate from saved partials.
