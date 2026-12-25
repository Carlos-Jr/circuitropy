# Iron Circuit Sim

Iron Circuit Sim is an **exact** combinational circuit simulator written in
Rust. It enumerates input vectors of a circuit, collects the joint input and
joint output state counts of every node, and computes the informational
(Shannon) entropy lost at each node and in the whole circuit. It is the engine
behind `Circuitropy.update_entropy()`, but it is also a standalone CLI, a JSONL
server, and a Rust library.

This document is a complete article on how the simulator works: the metric it
computes, a small circuit worked out by hand, the input formats (overview JSON
and AIGER), each simulation mode with usage examples (CPU and GPU), and the
bit-parallel kernel that makes it fast.

## 1. What the simulator computes

Landauer's principle ties the erasure of information to a minimum energy
dissipation. A logic gate erases information whenever its output distribution
carries less entropy than its input distribution. For every node the simulator
therefore stores two exact histograms, counted over the simulated input
vectors:

- `input_joint` — how many times each **joint pattern of the signals the node
  reads** occurred;
- `output_joint` — how many times each **joint pattern of the node's outputs**
  occurred.

"The signals the node reads" is narrower than the raw fanin list, and
deliberately so: `H(X)` has to span the information the node actually takes in,
or the node gets charged for erasing bits it never saw. Two fanins wired to the
same signal are collapsed (`H(x, x) = H(x)`), and an operand no output reads is
dropped — either no output lists it, or the ones that do cancel it out
(`x & ~x`, `x | ~x`, `x ^ x`). Constant drivers are the case that matters in
practice: `assign po = 1'b0` has no inputs, but the schema has no constant op,
so the parser lowers it to `anchor & ~anchor`. Such a node reads nothing, giving
`H(X) = H(Y) = 0` and zero energy.

The metric reported per node is the entropy difference

```text
energy(node) = H(X) - H(Y)
```

where `H(X)` is the Shannon entropy of the joint input distribution and `H(Y)`
the entropy of the joint output distribution, both in bits
(`H = -Σ p·log2(p)` over the histogram frequencies). Because every output is a
deterministic function of the inputs, `H(Y) ≤ H(X)` always holds, so the
difference is the information destroyed by the node. The **total circuit
entropy** is the sum over all nodes.

All counts are exact integers — no sampling, no floating-point accumulation —
so results are deterministic and identical across modes, block sizes, thread
counts and hardware: the GPU backend (section 4.4) returns the same numbers as
the CPU ones, bit for bit.

## 2. A worked example: half adder

Take the small netlist shipped with circuitropy
(`tests/fixtures/half_adder.v`), with inputs `a = pi0`, `b = pi1`:

```verilog
assign n1  = pi0 & pi1;    // carry
assign n2  = pi0 & ~n1;
assign n3  = pi1 & ~n1;
assign po0 = ~n2 & ~n3;    // complement of the sum bit
assign po1 = ~n3 & pi1;    // equals the carry
```

Parsed into the overview JSON (section 3), each `assign` becomes a node with
one fanout output; for example `n2` becomes node 3:

```json
{"id": 3, "fanin": [[0, 0], [2, 0]],
 "fanout": [{"input": [0, 1], "invert": [0, 1], "op": "&"}],
 "level": 2, "suport": [0, 1]}
```

read as: fanins are PI 0 (`pi0`) and output 0 of node 2 (`n1`); the single
output ANDs fanin 0 with the **inversion** of fanin 1 — exactly `pi0 & ~n1`.

With 2 PIs the simulator enumerates all `2^2 = 4` input vectors. The signal
values per vector:

| vector | a | b | n1 | n2 | n3 | po0 | po1 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| 2 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |

Now count joint patterns per node. For node 2 (`n1 = a & b`), the fanin pair
`(a, b)` takes each of the four patterns once, and the output is `1` once and
`0` three times:

```text
input_joint  = [1, 1, 1, 1]      H(X) = -4·(1/4)·log2(1/4)            = 2.0
output_joint = [3, 1]            H(Y) = -(3/4)·log2(3/4) - (1/4)·log2(1/4) = 0.8113
energy(n1)   = 2.0 - 0.8113 = 1.1887 bits
```

For node 3 (`n2 = a & ~n1`), the fanin pair `(a, n1)` only ever takes three
patterns — `(0,0)` twice, `(1,0)` once, `(1,1)` once — because `n1 = 1` forces
`a = 1`:

```text
input_joint  = [2, 0, 1, 1]      H(X) = -(1/2)·log2(1/2) - 2·(1/4)·log2(1/4) = 1.5
output_joint = [3, 1]            H(Y) = 0.8113
energy(n2)   = 1.5 - 0.8113 = 0.6887 bits
```

(Pattern indexing is big-endian: `fanin[0]` is the most significant bit, so
`input_joint[2]` is the count of pattern `(1,0)`.)

Repeating this for every node:

| node | computes | `input_joint` | H(X) | `output_joint` | H(Y) | energy |
|---|---|---|---|---|---|---|
| 2 | `n1 = a & b` | `[1,1,1,1]` | 2.0 | `[3,1]` | 0.8113 | 1.1887 |
| 3 | `n2 = a & ~n1` | `[2,0,1,1]` | 1.5 | `[3,1]` | 0.8113 | 0.6887 |
| 4 | `n3 = b & ~n1` | `[2,0,1,1]` | 1.5 | `[3,1]` | 0.8113 | 0.6887 |
| 5 | `po0 = ~n2 & ~n3` | `[2,1,1,0]` | 1.5 | `[2,2]` | 1.0 | 0.5 |
| 6 | `po1 = ~n3 & b` | `[2,1,0,1]` | 1.5 | `[3,1]` | 0.8113 | 0.6887 |

```text
total_circuit_entropy = 1.1887 + 0.6887 + 0.6887 + 0.5 + 0.6887 = 3.754888 bits
```

You can reproduce this end-to-end:

```bash
# via the circuitropy CLI (parses the Verilog, runs this simulator)
circuitropy analyze tests/fixtures/half_adder.v
#   entropy: 3.754888 bits

# or directly, from an overview JSON exported with Circuitropy.to_json()
cargo run --release -- half_adder.json -o counts.txt
```

## 3. Input formats

The simulator reads two kinds of file and picks between them from the file's
own leading bytes rather than from its extension: an AIGER netlist announces
itself with `aig`/`aag` in its header line, and anything else is read as the
overview JSON.

### 3.1 Overview JSON

The circuit is read from an *overview* JSON (the same document
`Circuitropy.to_json()` writes — the versioned schema envelope is accepted,
since unknown fields are ignored):

```json
{
  "file_name": "original_name",
  "pis": [1, 2, 3],
  "pos": [4],
  "nodes": [
    {
      "id": 4,
      "fanin": [[1, 0], [2, 0], [3, 0]],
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

- `pis` / `pos`: primary input / output IDs; `nodes`: the gates.
- `fanin`: input references `[node_id, output_index]` — `output_index` selects
  which output of the source node is consumed (always `0` for PIs).
- `fanout`: the node's outputs. Nodes are **multi-output**: each entry is an
  independent function of a subset of the fanins, described by `input`
  (0-indexed positions into `fanin`), `invert` (per-input negation flags) and
  `op`:
  - `"&"` AND · `"|"` OR · `"^"` XOR · `"M"` majority (odd number of inputs)
    · `"-"` wire (exactly 1 input, passes it through, possibly inverted).
- `level`: topological level (1 = first level after the PIs); every fanin must
  come from a strictly lower level.
- `suport`: the set of PIs the node transitively depends on.

In the example, node 4 has 3 fanins and 4 outputs: `MAJ(1,2,3)`, `1 AND 2`, a
wire of input 1 and an inverted wire of input 2. Another node consuming output
1 would reference it as `[4, 1]`.

#### Parser validations

The parser rejects malformed circuits instead of producing silent garbage:

- `fanout[*].input` indices must be valid positions in the node's `fanin`;
  `invert` must have the same length; at least 1 input per output; `"-"`
  requires exactly 1 input and `"M"` an odd number.
- Node ids are unique and do not collide with PI ids; `pis` has no duplicates.
- Every `fanin` reference points at an existing PI (output index `0`) or node
  (valid output index).
- Levels start at `1` and every fanin comes from a strictly lower level.
- `suport` must be a duplicate-free superset check: it contains every PI read
  directly plus the `suport` of every fanin node. Full mode sizes and
  reindexes truth tables by `suport`, so an undeclared dependency would
  silently produce wrong counts — hence it is validated up front.

### 3.2 AIGER netlists (`.aig`, `.aag`)

Both AIGER encodings are read natively — the binary `.aig` that ABC and the
public benchmark suites ship, and the ASCII `.aag`. They go anywhere a circuit
JSON goes:

```bash
cargo run --release -- circuit.aig -o counts.txt
cargo run --release -- circuit.aig --mode gpu --no-report
cargo run --release -- circuit.aag --mode chunk --start 0 --count 65536 --binary part_0.bin
```

An AIG is a special case of the schema above: every gate is a two-input `&`
whose inversions sit on the fanin **edges**, which is exactly what a fanout
entry's `invert` flags encode. The translation is therefore structural — one
AIGER AND gate becomes one node, with the same two fanins and the same
polarities — so what gets reported is the entropy of the AIG as written, not of
some re-synthesized version of it. AIGER variable indices become node ids, and
the inputs keep their file order, since PI `k` owns bit `k` of the enumerated
vector.

Two things AIGER expresses at the literal level have no literal-level
counterpart in the schema, so they become explicit nodes. Both are free:

- a **negated output**, because `pos` lists node ids and carries no polarity:
  it becomes a `-` wire with `invert = 1`. A wire is a bijection, so
  `H(X) = H(Y)` and it contributes exactly 0 bits. Two negated outputs of one
  signal share a single inverter;
- a **constant output**, because the schema has no constant op: it is lowered
  to `anchor & ~anchor` (or `anchor | ~anchor`), exactly as the Verilog front
  end lowers `assign po = 1'b0` (section 1). Such a node reads nothing, so
  `H(X) = H(Y) = 0`.

A netlist whose outputs are all negated therefore reports more nodes than the
file has AND gates, and the same total entropy. Constants *inside* the netlist
are folded rather than materialized (`x & 0 = 0`, `x & 1 = x`), which keeps an
anchor PI out of the `suport` of everything downstream; a gate reading both
polarities of one signal (`x & ~x`) is a real gate in the file and is kept as a
node, reading nothing and costing nothing.

The reader is checked against ABC on real netlists: reading `circuit.aig`
directly, and reading the JSON circuitropy derives from
`abc -c 'read_aiger circuit.aig; write_verilog circuit.v'`, give the same
per-gate joint histograms gate for gate — the only extra nodes on the AIGER
side being the zero-energy ones above. `full`, `chunk` and `gpu` then agree
bit for bit on the `.aig` as they do on any other input.

The two front ends can still differ in the last ULP of the *total*, because
they do not always order a gate's two fanins the same way: the histogram is
then a permutation of the same integer counts, and `H = -Σ p·log2(p)` sums the
same terms in a different order. That is float non-associativity across two
front ends, not a difference in what was counted; every count is exact.

#### What is rejected

Latches (this simulator is combinational — strip them with
`abc -c 'read in.aig; comb; write out.aig'`), the AIGER 1.9 model-checking
sections (bad states, invariant constraints, justice, fairness), headers whose
counts do not fit the bytes that follow, literals naming no variable, a
variable defined twice or used as both an input and a gate, and cyclic
definitions. The `.aag` gates may come in **any** order — the AIGER spec's own
half-adder example defines its first gate in terms of two gates listed below it
— so definitions are resolved by an explicit topological walk rather than by
trusting file order. Whatever the front end, the resulting circuit then goes
through the same structural validation as the JSON path (section 3.1).

## 4. Simulation modes

The number of vectors to enumerate is `2^n_pis`, which quickly becomes the
whole problem. The simulator has three strategies — `full`, `chunk` and `gpu` —
plus an automatic chooser.

### 4.1 `--mode auto` (default)

Auto estimates what each strategy would cost on this circuit and runs the
cheapest:

- `full` visits `2^support` vectors per gate, so it wins on circuits whose gates
  each depend on a few of many PIs. It is considered up to a support of 25.
- `chunk` and `gpu` visit every vector for every gate. The GPU is several times
  faster per vector but has to be opened first, so it takes over once the sweep
  is long enough to pay for that — for a circuit of about 5000 gates, somewhere
  around 2²² vectors.

With `--start`/`--count` only the two sweeps compete. Auto never fails because
of the GPU: with no adapter, a circuit past the GPU's limits, or an error in the
middle of the run, the CPU does the work. It never picks a software adapter.

From the command line, a circuit with a support above 25 runs on the GPU when
there is one and the table has at most 2³⁴ vectors; otherwise auto refuses and
asks for an explicit mode, since the run could take hours.

`--mode cpu` is the same chooser without the GPU.

```bash
cargo run --release -- circuit.json                 # whichever is fastest
cargo run --release -- circuit.json --mode cpu      # full or chunk
cargo run --release -- circuit.json --count 64      # a slice: chunk or gpu
```

The choice changes neither the entropies nor the report: when a sweep stands in
for `full`, its counts are scaled down to each gate's local table, which is
exact because every local pattern repeats `2^(n_pis-k)` times.

### 4.2 `--mode full` — local truth tables

Full mode never materializes the global `2^n_pis` table. Each node is
simulated over its **local support** only: if a node depends on `k` PIs, its
truth table has `2^k` entries, regardless of how many PIs the circuit has.

- Local PI tables are generated directly as bitsets.
- When a fanin has a smaller support than the node consuming it, its table is
  *stretched*: index bits for the missing PIs are inserted (a word-level
  Morton-mask expansion) so both tables become addressable by the same
  support.
- Each fanout output is evaluated independently with the bit-parallel kernel
  (section 5), producing its truth table and counts.
- Counts stay over the local `2^k` table (`total = 2^k` in the report). This
  loses nothing: every local pattern occurs exactly `2^(n_pis-k)` times in the
  global table, so the frequencies — and therefore the entropies — are
  identical to a global enumeration.

Cost is driven by the **supports**, not by the PI count, which is why auto adds
up `2^support` over the gates before choosing this mode.

```bash
# force full simulation even past the auto threshold
cargo run --release -- circuit.json --mode full -o full_states.txt
```

Restrictions: `--start`, `--count` and `--binary` are not accepted in full
mode; the largest support must fit the internal representation (and forced
full can be correct yet infeasible in time/memory).

### 4.3 `--mode chunk` — sweeping a slice of the global table

Chunk mode simulates an explicit range `[start, start + count)` of the global
truth table. It exists for large circuits and for distributed execution.

The range is processed as **vertical blocks**: it is split into blocks of
`--block-size` vectors and each rayon thread simulates the *entire circuit* over
one block at a time. By default a block is sized so that the circuit's live
signals take about 1 MiB per thread, between `2^14` and `2^20` vectors, and
smaller for short runs so every core gets work:

- signals occupy `ceil(block/64)` 64-bit words and stay hot in cache across
  topological levels;
- PI words are generated analytically per block (section 5) — the global
  vector list is never materialized;
- per-gate histograms accumulate per thread and are reduced at the end with
  exact integer additions, so the result is identical for any block size or
  thread count;
- peak memory is `threads × live signals × block_size / 8` bytes —
  **independent of the total `count`** — so a single process can sweep a
  45-PI table.

```bash
# one process, whole table (count optional when n_pis <= 63)
cargo run --release -- circuit.json --mode chunk -o states.txt

# explicit slice, saved as a binary partial for later merging
cargo run --release -- circuit.json --mode chunk --start 0 --count 1048576 \
  --binary part_0.bin -o part_0.txt

# a second job takes the next slice (e.g. on another machine)
cargo run --release -- circuit.json --mode chunk --start 1048576 --count 1048576 \
  --binary part_1.bin

# combine the partials into a final report
cargo run --release -- merge part_0.bin part_1.bin -o merged.txt

# query one gate's energy from saved partials, without re-simulating
cargo run --release -- energy 42 part_0.bin part_1.bin --json
```

Rules:

- `--start` defaults to `0`; `--count` is optional only when `n_pis ≤ 63`;
  chunk supports up to 64 PIs.
- `--block-size` only affects speed/memory, never results.
- `start + count ≤ 2^n_pis` is enforced — out-of-range vectors would wrap
  around and silently count patterns twice.
- Before allocating, the program estimates peak memory
  (threads × (signal words per block + histogram accumulators)) and refuses to
  run past the available memory reported by the OS, suggesting the largest
  power-of-two `--block-size` that fits. `CIRCUIT_SIM_FORCE_MEM=1` bypasses
  the check.
- `scripts/run_parallel_chunks.py` is only needed to spread slices across
  multiple machines; one process already sweeps large tables alone.

### 4.4 `--mode gpu` — the same sweep on the video card

GPU mode enumerates exactly the same `[start, start + count)` range as chunk
mode and produces **bit-identical counts**; only the hardware changes. It is
built on [wgpu](https://wgpu.rs), so the same code runs on Vulkan, Metal, DX12
and GL — AMD, NVIDIA, Intel and Apple alike — with no vendor SDK to install.
See [Video cards and other systems](../../documentation/docs/getting-started.md#video-cards-and-other-systems)
for the driver each system needs.

```bash
# whole truth table on the GPU (count optional when n_pis <= 63)
cargo run --release -- circuit.json --mode gpu -o states.txt

# an explicit slice, saved as a binary partial like any other chunk job
cargo run --release -- circuit.json --mode gpu --start 0 --count 1048576 \
  --binary part_0.bin

# what the build can see
cargo run --release -- devices
#   [0] AMD Radeon RX 9060 XT (RADV GFX1200) [Vulkan · DiscreteGpu · radv Mesa 26.1.5],
#       memory 13.84 GiB free of 15.92 GiB, max buffer 2.00 GiB
```

**Device and memory discovery.** `devices` (and every `--mode gpu` run)
enumerates the adapters wgpu can reach and ranks them: discrete GPU, then
integrated, then virtual, and a software rasterizer last — running the kernel
on llvmpipe is slower than this crate's own CPU backend. For the chosen adapter
the simulator reports the backend, driver, the device's buffer limits, and how
much memory it has free. wgpu exposes no memory query, so that last number is a
platform probe: the DRM nodes on Linux (`mem_info_vram_total`/`_used`, matched
to the adapter by PCI id), `nvidia-smi` for the proprietary NVIDIA stack, and
host RAM for integrated parts that have no memory of their own. When nothing
can be probed the tile size falls back to the wgpu buffer limits alone, which
are already conservative.

On Linux, only the Vulkan drivers of the cards present are loaded, because the
loader would otherwise load one for every vendor installed. The simulator sets
`VK_LOADER_DRIVERS_SELECT` while it looks for the adapter and searches again
without it if no hardware adapter turns up. A card with an unfamiliar kernel
driver, or setting a loader variable such as `VK_DRIVER_FILES` yourself, turns
this off. `devices` always lists everything.

Two environment variables override the automatic choices:

- `CIRCUIT_SIM_GPU_DEVICE=<substring>` pins the adapter by name, for machines
  with more than one card.
- `CIRCUIT_SIM_GPU_TILE=<vectors>` caps how many vectors live on the device at
  once, for a card shared with a desktop session.

**When it is worth it.** The GPU pays a fixed cost of roughly 25 ms to open the
device, plus compiling the kernel for each circuit, and wins once there is real
work. `auto` makes this decision by itself; `--mode gpu` forces the GPU, fails
if it cannot run, and opens the card while it reads the circuit (`auto` has to
read the circuit first). The GPU totals below are with `--mode gpu`.
Measured on an AMD Radeon RX 9060 XT against an AMD Ryzen 7 5700G (16 threads),
with `scripts/bench_gpu.py`:

| circuit | vectors | CPU `chunk` | GPU total | GPU kernel | speedup |
|---|---|---|---|---|---|
| synthetic — 30 PIs, 6000 gates | 2²⁶ = 67.1 M | 1303 ms | 472 ms | 443 ms | **2.8×** |
| `sin.v` — 24 PIs, 5416 gates | 2²⁴ = 16.7 M | 266 ms | 107 ms | 80 ms | **2.5×** |
| `sin.v` — 24 PIs, 5416 gates | 2²² = 4.2 M | 87 ms | 47 ms | 21 ms | **1.8×** |
| `sin.v` — 24 PIs, 5416 gates | 2¹⁶ = 65 k | 23 ms | 37 ms | 11 ms | 0.62× |

The device is opened once per process. With `--mode gpu` it opens while the
circuit is read, so for a circuit the size of `sin.v` a first run costs nearly
the same as a request to a server (section 7) that already has it open, about
105 ms. Small circuits are read too quickly to hide it and still pay it on the
first run. The state-count reports are byte-identical either way,
which is what `scripts/bench_gpu.py` verifies on every run.

```bash
scripts/bench_gpu.py circuit.json --repeat 3 --modes gpu,chunk,full
```

Restrictions: up to 64 PIs, at most 16 signals in one gate's joint input
(2¹⁶ histogram bins), and at most 255 literals in one fanout output. Past any
of those the run stops with a message naming the node instead of degrading
silently — `auto` and chunk mode handle the circuit on the CPU. `--block-size` is a CPU
knob and is rejected here: the GPU sizes its own tiles.

## 5. The bit-parallel kernel

Everything above runs on the same evaluation core (`sim/shared.rs`), which
processes **64 input vectors per CPU word**. A signal is a `Vec<u64>` where
bit `i` of word `w` holds the signal's value on vector `64·w + i`.

### 5.1 Generating PI words analytically

On vector `v`, PI `j` has value `(v >> j) & 1` — it toggles with period
`2^(j+1)`. For `j < 6` the pattern fits inside a word and is a constant
(`0xAAAA…`, `0xCCCC…`, `0xF0F0…`, …) possibly rotated for unaligned starts;
for `j ≥ 6` a word is at most two contiguous runs, built from the block
position. No PI vector is ever stored globally.

For the half adder (4 vectors in the low bits of one word):

```text
a = pi0 → 0b…1010        (toggles every vector)
b = pi1 → 0b…1100        (toggles every 2 vectors)
```

### 5.2 Evaluating an output (`eval_output_words`)

Per fanout output, for each word:

- inversions are folded in with an XOR mask (`x ^ 0` = identity,
  `x ^ !0` = NOT) — no operand is copied or pre-masked;
- `&`, `|`, `^` fold across the inputs word by word; `-` is a (possibly
  inverted) copy;
- `M` (majority of any odd N) uses a **word-level adder tree**: a per-bit
  binary counter kept in `u64` registers sums the N inputs across all 64
  lanes at once, then a bitwise MSB-first comparison marks the lanes where
  the sum reaches `N/2 + 1`;
- out-of-range bits of the last word are masked once on the result.

Half adder again, one word per signal:

```text
n1 = a & b                = 1010 & 1100          = 1000
n2 = a & ~n1              = 1010 & 0111          = 0010
n3 = b & ~n1              = 1100 & 0111          = 0100
po0 = ~n2 & ~n3           = 1101 & 1011          = 1001
po1 = ~n3 & b             = 1011 & 1100          = 1000
```

— five word-ops replace twenty per-vector gate evaluations; with full words
the ratio is 64×.

### 5.3 Counting joint input patterns (`compute_joint_counts`)

For up to 4 signals, the joint histogram comes from the popcounts of the ANDs of
every subset of them, turned into pattern counts by inclusion–exclusion. That
needs no complement and vectorizes well, so the loop has an AVX2 build chosen at
run time when the CPU supports it.

Wider joints use a mask-refinement tree: start from the word mask and split it by one signal at a time
(`m & ~s`, `m & s`), so each word costs about `2^(n+1)` ANDs instead of
`n · 2^n`; the leaves are popcounted into the `2^n` histogram slots. On node 2
of the half adder (`signals = a, b`, mask `1111`) the tree looks like this:

```text
split by a:  0101 (a=0)               1010 (a=1)
split by b:  0001 (00)  0100 (01)     0010 (10)  1000 (11)
popcount  →  input_joint = [1, 1, 1, 1]
```

### 5.4 Output joint as a pushforward

The joint **output** histogram is never counted over the output words. Every
output is a deterministic function of the node's joint fanin pattern, so
`output_joint` is the *pushforward* of `input_joint`: each input pattern is
mapped once to its output pattern and the count moved. This costs
`O(2^n_inputs)` per node — independent of the number of simulated vectors and
of `2^n_outputs` — so nodes with many outputs (e.g. wide fanout-garbage
nodes) do not blow up simulation time. In chunk mode, blocks accumulate only
input histograms; output histograms are materialized once after the final
reduce. For node 2: `input_joint = [1,1,1,1]`, AND maps patterns
`00,01,10 → 0` and `11 → 1`, giving `output_joint = [3, 1]`.

### 5.5 Memory management

A signal is released as soon as its last consumer has been simulated. The order
is worked out once (`sim/schedule.rs`) and assigns every signal a reusable
*slot*, so the sweeps allocate their buffers up front and need only as many
slots as the circuit has signals alive at the same time.

### 5.6 The same kernel on the GPU

The GPU backend is the same idea taken one step further, and it works because
of one property of section 5.2: **every operator is bitwise, so words never
interact**. Word `w` of a signal depends only on word `w` of its fanins. The
topological order therefore imposes no ordering *between* words — only inside
one.

So a GPU invocation owns one block of words and runs the entire circuit for it, start to
finish, with no barrier between gates and no communication with any other
invocation. Where the CPU has a few dozen threads each holding a block, the GPU
has tens of thousands of invocations. WGSL has no 64-bit integer in its core
feature set, so a block is a `vec4<u32>`: 128 vectors evaluated at once. The
arithmetic is otherwise identical, down to the majority adder tree and the
mask-refinement histogram.

Three pieces make that work:

- **The circuit becomes a program.** `sim/gpu/program.rs` flattens the levels
  into a flat instruction stream the kernel interprets: per gate, its outputs
  (op, destination, literals) and the signals its input histogram spans.
  Signals are addressed by *slot*, and slots are recycled with the same
  reference counting the CPU backends use, so the device buffer holds the
  circuit's peak live signal count — 394 slots for `sin.v`, not 5416.
- **The kernel is generated per circuit.** `sim/gpu/shader.rs` emits WGSL with
  the circuit's own constants baked in, such as how wide the histogram scratch
  has to be. Histogram bins are atomics in global memory.
- **Tiles are kept small.** The range is cut into tiles of 2²² vectors, or fewer
  if the device memory does not allow that much, dispatched one after another
  into the same buffers. Larger tiles are slower: their signals stop fitting the
  card's cache. Device histograms are `u32`; they are drained into the host's
  `u64` accumulators before a bin could ever wrap, and each gate's histogram is
  checked to add up to the number of vectors simulated.

The output joints are *not* computed on the GPU. As in chunk mode they are the
pushforward of the merged input histogram (section 5.4), computed once on the
CPU at the end — `O(2^n_inputs)` per node, independent of how many vectors were
simulated.

Because the counts are integers and every vector is visited exactly once, the
result does not depend on tile size, workgroup count or scheduling. The test
suite asserts that directly: random circuits covering every op, both
polarities, repeated fanins, dead operands and multi-output nodes are simulated
on both backends and the `NodeResult`s compared for equality, along with
unaligned ranges, partial last words, multi-tile sweeps and PI indices past the
32-bit split.

## 6. Command-line interface

```bash
circuit_sim <input.json|.aig|.aag> [-o states.txt] [--no-report] [--json] \
  [--mode auto|cpu|full|chunk|gpu] [--start <u64>] [--count <u64>] \
  [--block-size <u64>] [--binary <partial.bin>]
circuit_sim merge <p1.bin> [p2.bin ...] [-o merged.txt] [--require-complete] [--json]
circuit_sim energy <gate_id> <p1.bin> [p2.bin ...] [--require-complete] [--json]
circuit_sim devices
circuit_sim serve
```

`devices` lists the GPU adapters this build can reach, with their memory and
buffer limits, and exits.

`--no-report` skips the state-counts file; the process still prints
`total_circuit_entropy` on stdout. With `--json`, stdout carries
`{"total_entropy","n_nodes","backend"}` instead, with the entropy in full
precision; `backend` is the mode that really ran, which is how to see what
`auto` chose. `energy` reads binary partials, merges only
the requested gate and returns its `H(input_joint) - H(output_joint)` without
simulating.

`merge` and `energy` include a JSON `coverage` object with the sorted
`[start, count]` ranges, total vectors, number of primary inputs, and
`complete`. Use `--require-complete` to reject a missing slice or a gap
when collecting a full-table run.

## 7. Server mode (repeated evaluations)

`circuit_sim serve` starts a long-lived JSONL server on stdin/stdout for
repeated in-process evaluations (e.g. a synthesis loop) without paying process
spawn + temp files + report parsing per call. One JSON request per line, one
response per line (flushed after every request):

```text
{"cmd":"ping"}
  → {"ok":true,"pong":true,"version":"0.3.0"}
{"cmd":"sim","circuit":{...overview JSON...},"mode":"auto|cpu|full|chunk|gpu",
 "start":u64?,"count":u64?,"block_size":u64?,"per_gate":bool?,"force_memory":bool?}
  → {"ok":true,"total_entropy":f64,"n_nodes":n,"n_pis":k,
     "backend":"full|chunk|gpu",
     "nodes":[{"gate","n_inputs","n_outputs","total",
               "input_entropy","output_entropy","energy"}...]?}
{"cmd":"sim","circuit_file":"/path/to/circuit.aig","mode":"full"}
  → same response, with the circuit read from disk
{"cmd":"exit"}
  → {"ok":true,"bye":true}
```

- `sim` and `inc_load` take the circuit either inline in `circuit` (overview
  JSON) or as a path in `circuit_file`, which accepts every input format of
  section 3. `circuit_file` is the only way to hand the server an `.aig`: it is
  binary, so it cannot travel inside a JSONL field. Sending both is an error.
- `nodes` is included only when `per_gate` is true; `n_inputs` is how many
  signals the node reads (section 1), which can be fewer than its fanins.
- The default mode is `auto`, and `backend` in the response tells what ran. The
  GPU is opened the first time it is needed and stays open, so later requests
  skip that cost. A server also keeps track of the time the GPU would have saved
  so far: many medium-sized requests eventually justify opening it even though
  none of them would alone.
- Any error (parse, validation, memory guard, internal panic) is reported as
  `{"ok":false,"error":"..."}` without killing the server.
- The Python wrapper (`circuitropy.iron_server.IronSimServer`,
  `Circuitropy.update_entropy`, `Circuitropy.gate_energies`) uses this mode
  automatically.

### Incremental sessions (synthesis oracle)

The server also hosts one stateful incremental session: global truth tables
(`2^n_pis` bits per node output, capped at 24 PIs) plus per-gate histograms
and energies stay cached between requests, and every edit re-simulates **only
the edited gate and its transitive fanout**. All counts remain exact integers,
so the state is always bit-identical to a from-scratch simulation.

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
`recomputed` (size of the recomputed cone). Cycles, removals of gates still in
use, and output-index breakage are rejected before any state changes.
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

## 8. Rust library API

The crate is also usable as a library, without any disk I/O:

```rust
use circuit_sim::{parse_circuit, simulate, total_entropy, SimMode, SimOptions};

let (circuit, _hash) = parse_circuit(&json_text)?; // Result<_, String>
let results = simulate(&circuit, &SimOptions { mode: SimMode::Auto, ..Default::default() })?;
let s = total_entropy(&results);
```

`parse_circuit`, `simulate` and the memory guards return `Result` instead of
exiting the process; `load_circuit`, `process_circuit`, `simulate_chunk`,
`pushforward_output_joint`, `entropy`, `local_entropy`, `fanin_joint_map` and
`NodeResult` are also re-exported at the crate root.

The input formats of section 3 have entry points of their own. `parse_circuit`
is JSON-only; `parse_circuit_bytes` takes raw bytes and dispatches on the
format, which is what `load_circuit` does for a path:

```rust
use circuit_sim::{is_aiger, parse_aiger, parse_circuit_bytes};

let bytes = std::fs::read("circuit.aig")?;
assert!(is_aiger(&bytes));
let (circuit, hash) = parse_aiger(&bytes)?;      // or parse_circuit_bytes(&bytes)
```

`SimMode::Auto` uses the GPU when it pays off, `SimMode::Cpu` never does, and
`SimMode::Gpu` always does. `simulate_with_backend` also returns which one ran.
All of them share one device, opened on first use. To control its lifetime
yourself, open one:

```rust
use circuit_sim::sim::gpu::GpuSimulator;

let gpu = GpuSimulator::open()?;          // picks the best adapter
println!("running on {}", gpu.info());    // name, backend, memory, limits
let results = gpu.simulate(&circuit, 0, 1 << circuit.pis.len())?;
```

`circuit_sim::gpu_devices()` returns every adapter the build can reach as
`GpuInfo` (name, backend, device type, driver, total/free memory, buffer
limits), best candidate first — the data behind `circuit_sim devices`.

## 9. Output formats

### Text report

Compact JSON; pattern labels are omitted and the array index is the pattern
number (`input_patterns_count=[2,3,2,1]` means pattern `0` occurred twice,
pattern `1` three times, …):

```json
{
  "format": "circuitropy-counts-v2",
  "pis": 3,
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

The simulator writes version 6. It also reads version 5, which uses the same
header and records without the checksum. Header, little-endian:

```text
  magic[4]       = "CSIM"
  version u8     = 6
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
literal runs. Each record is LZ4-compressed and the compressed form is stored
only when smaller than raw. Version 6 ends with a little-endian 64-bit FNV-1a
checksum of the header and records to detect accidental corruption.
`merge` validates the circuit identity, ranges, record shapes and histogram
totals before adding counts. `energy` requires the requested gate in every
partial and checks its shape and histogram totals.

## 10. Code organization

- `main.rs` — binary bootstrap · `lib.rs` — module registration
- `cli.rs` — command-line parsing · `app.rs` — orchestration of sim/merge flows
- `circuit.rs` — circuit domain, JSON parser, format dispatch and the
  structural validation every front end runs
- `io/aiger.rs` — AIGER reader, both encodings (section 3.2)
- `stats.rs` — entropy from counts
- `sim/shared.rs` — bit-parallel kernel and shared utilities (section 5)
- `sim/schedule.rs` — evaluation order and signal slots of the sweeps
- `sim/full.rs` — full simulation · `sim/chunk.rs` — chunk simulation
- `sim/gpu/` — GPU backend: `device.rs` adapter and memory discovery ·
  `program.rs` circuit → instruction stream · `shader.rs` WGSL generation ·
  `mod.rs` tiling and dispatch
- `incremental.rs` — incremental engine · `server.rs` — JSONL server
- `api.rs` — library entry points and the automatic mode choice
- `host_memory.rs` — available system memory
- `io/report.rs` — text output · `io/partial_bin.rs` — binary partials

## 11. Building

```bash
cargo build --release

# recommended: optimize for the local CPU (AVX2/AVX-512/BMI2 where available)
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Omit `target-cpu=native` if the binary must be portable across CPUs.

The GPU backend is behind the `gpu` cargo feature, **enabled by default**. It
pulls in wgpu, which is a large dependency tree; a build that will only ever
run on the CPU can skip it entirely:

```bash
cargo build --release --no-default-features
```

`--mode gpu` then reports that this build has no GPU backend, and everything
else is unchanged. `./fast_start.sh --no-gpu` does the same for the bundled
build.

## 12. Choosing a mode — summary

| Situation | Use |
|---|---|
| Almost always | `auto` (the GPU when it pays off, else the best CPU mode) |
| Leave the video card alone | `--mode cpu` |
| Fail rather than run on the CPU | `--mode gpu` |
| Large support but you know it fits | `--mode full` |
| More than 34 PIs, or no GPU and a support above 25 | `--mode chunk` (memory bounded by `--block-size`) or `--mode gpu` |
| Many PIs, several machines | `--start/--count --binary` per job (any mode but `full`) + `merge` |
| One gate's energy after the fact | `energy <gate_id> <partials...>` |
| Repeated evaluations from a loop | `serve` (JSONL) |
| Gate-level edits with instant feedback | incremental session (`inc_*` / `Circuitropy.incremental()`) |
