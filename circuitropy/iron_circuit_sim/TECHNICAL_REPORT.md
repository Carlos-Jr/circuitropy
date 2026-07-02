# Iron Circuit Sim: An Exact Bit-Parallel Simulator for Information-Theoretic Energy Analysis of Combinational Circuits

**A technical report on methodology, implementation, and performance**

---

## Abstract

We present **Iron Circuit Sim**, an exact simulator for combinational logic
circuits whose purpose is not functional verification but the *information-theoretic*
characterization of computation. For every node of a circuit the simulator
computes the full joint probability distribution of its inputs and of its
outputs over the complete (or a sampled contiguous slice of the) primary-input
space, and reports the Shannon-entropy difference `H(X) − H(Y)` per node. This
quantity is the amount of information discarded by the node and, through
Landauer's principle, a lower bound on the heat the node must dissipate. The
implementation is a bit-parallel kernel written in Rust that packs 64 truth-table
vectors per machine word and processes them with population counts. Two
execution strategies are provided: a **full** mode based on per-node local truth
tables, and a **chunk** mode that sweeps the global truth table in parallel
vertical blocks with memory independent of the swept range, enabling exact
analysis of circuits with up to 64 primary inputs and distributed execution
across machines. We describe the model, the kernel algorithms and their
complexity, the on-disk partial format and streaming merge, the memory and
correctness safeguards, and a differential-testing methodology that validates
every kernel against a reference implementation. Representative measurements on a
16-thread x86-64 machine show kernel speedups of up to ~5× over the previous
baseline and full-mode speedups of ~6×, with byte-identical results.

---

## 1. Introduction

### 1.1 Motivation

Rolf Landauer established in 1961 that logical irreversibility carries an
unavoidable thermodynamic cost: erasing one bit of information in an environment
at temperature `T` dissipates at least

```
E_min = k_B · T · ln 2
```

joules of heat, where `k_B` is the Boltzmann constant. A combinational logic
gate that maps several input states onto fewer distinguishable output states is
logically irreversible, and the number of bits it "erases" — the reduction of
information entropy between its inputs and its outputs — sets a floor on the
energy it must dissipate, independent of any particular physical realization.

While Landauer's bound is usually discussed for single idealized bit erasures,
the cumulative, *structural* information loss of a real digital circuit is a
well-defined quantity that depends on the circuit topology, the gate functions,
and the statistics of the input space. Iron Circuit Sim computes this quantity
exactly. It is the simulation engine of the **circuitropy** research program,
which studies the thermodynamic cost of computation at the granularity of
individual circuit nodes.

### 1.2 Problem statement

Given a combinational circuit `C` with `n` primary inputs (PIs), and assuming the
`2^n` input assignments occur (we treat them as equiprobable over the truth
table, or over a contiguous slice of it), we want, for every node `v`:

1. the **joint input distribution** — how often each combination of `v`'s fanin
   signals occurs across the input space;
2. the **joint output distribution** — how often each combination of `v`'s
   fanout outputs occurs;
3. the per-node **information loss** `ΔH(v) = H(X_v) − H(Y_v)`, where `H` is
   Shannon entropy in bits, `X_v` is the joint input random variable and `Y_v`
   the joint output random variable; and
4. the circuit total `ΔH(C) = Σ_v ΔH(v)`.

The central computational difficulty is that an exact answer requires evaluating
the circuit over its entire `2^n` input space. For `n = 45` this is
`3.5 × 10^13` input vectors; the design goal of the tool is to make such
exhaustive analyses tractable, both on a single machine and distributed across
many.

### 1.3 Contributions

- An exact, bit-parallel evaluation kernel that computes joint distributions of
  arbitrary fanin/fanout arity directly from packed truth-table words.
- Two interchangeable execution strategies — local-support **full** mode and
  global-sweep **chunk** mode — proven to agree up to a known scale factor.
- A constant-memory (in the swept range) blocked sweep that brings 45-PI
  analyses within reach of a single process and is trivially divisible across
  machines via a compact binary partial format and a streaming merge.
- A differential-testing methodology and a set of memory/arity safeguards that
  make the exact computation robust against silent corruption and out-of-memory
  failures.

---

## 2. Theoretical background

### 2.1 Entropy of a node

Let a node `v` have `a` fanin signals and `b` fanout outputs. Over the swept
population of `N` input vectors, let `c^in_p` be the number of vectors for which
the `a` fanin signals take joint pattern `p ∈ {0,…,2^a − 1}`, and `c^out_q` the
analogous count for the `b` outputs taking pattern `q ∈ {0,…,2^b − 1}`. The
empirical joint distributions are `Pr[X_v = p] = c^in_p / N` and
`Pr[Y_v = q] = c^out_q / N`, and the Shannon entropies are

```
H(X_v) = − Σ_p (c^in_p / N) · log2(c^in_p / N)
H(Y_v) = − Σ_q (c^out_q / N) · log2(c^out_q / N).
```

The reported per-node quantity is

```
ΔH(v) = H(X_v) − H(Y_v).
```

### 2.2 Interpretation and the Landauer connection

Because every fanout output is a deterministic function of the fanins, `Y_v` is a
function of `X_v`, so `H(Y_v) ≤ H(X_v)` and `ΔH(v) ≥ 0`. The difference is
exactly the information that becomes indistinguishable at the node's outputs:
the bits the node *destroys*. By Landauer's principle the minimum energy the node
must dissipate while processing the whole population is

```
E_min(v) = k_B · T · ln 2 · ΔH(v)   [joules, with ΔH in bits].
```

The tool deliberately reports `ΔH` in bits; multiplying by `k_B T ln 2` converts
to energy at any chosen temperature, keeping the physics separate from the
combinatorics. The circuit total `ΔH(C) = Σ_v ΔH(v)` is an additive,
node-decomposable figure of merit that exposes *where* in a circuit information —
and therefore the energy floor — is concentrated.

### 2.3 Scale invariance of the metric

`ΔH(v)` depends only on the *shape* of the two distributions, not on the
population size `N`: scaling every count by a constant leaves the probabilities,
and hence the entropies, unchanged. This property is what allows the two
execution modes (§4) to be cross-validated: full mode counts a node over
`2^{|support(v)|}` local vectors while chunk mode counts it over `N = count`
global vectors, yet both yield the same `ΔH(v)`.

---

## 3. Circuit model and input format

### 3.1 Domain model

A circuit is parsed into the following structures (`src/circuit.rs`):

- **`Circuit`** — the ordered lists of primary inputs (`pis`) and outputs
  (`pos`), a map of gates by id, the maximum topological level, and a
  `level → [gate ids]` index used to schedule evaluation.
- **`Gate`** — a unique id; a `fanin` list of `(source_id, source_output_index)`
  references; a `fanout` list of independent outputs; and a sorted `support`,
  the set of PIs the gate transitively depends on.
- **`FanoutEntry`** — one node output: the indices into the gate's `fanin` it
  consumes, a per-input inversion flag, and an operator.
- **`NodeResult`** — the computed result for a node: the joint input and output
  count histograms, their lengths `2^a` and `2^b`, and the population total.

Supported operators are AND (`&`), OR (`|`), XOR (`^`), MAJORITY (`M`, odd arity,
threshold `⌊a/2⌋+1`), and WIRE (`-`, a single pass-through input). A node may
expose several outputs from one shared fanin set — for example a full adder node
exposing both sum (XOR) and carry (MAJORITY) — which is why fanin and fanout are
modeled separately and outputs index into the shared fanin vector.

### 3.2 JSON schema

The input is a JSON document with top-level `pis`, `pos`, and `nodes`. Each node
declares its `id`, `fanin` (a list of `[node_id, output_index]` pairs), `fanout`
(a list of `{input, invert, op}` objects), `level`, and `suport` (the transitive
PI support). The parser validates that fanout input indices are in range, that
`invert` matches `input` in length, that WIRE has exactly one input, and that
MAJORITY has an odd number of inputs. Big-endian pattern indexing is fixed by
convention: `fanin[0]` (respectively `fanout[0]`) is the most significant bit of
the histogram index, so pattern `p`'s bit for signal `i` sits at position
`a − 1 − i`.

The pattern-indexing convention is part of the on-disk contract: a histogram of
length `2^a` is interpreted with `fanin[0]` as the MSB, so external tooling can
map indices back to concrete input assignments deterministically.

---

## 4. Execution strategies

The simulator offers two mathematically equivalent strategies, selected
automatically (`auto`) or forced (`--mode full|chunk`). Auto mode runs full when
the largest local support is `≤ 25` and otherwise asks the user to choose;
supplying `--start`/`--count` switches auto to chunk.

### 4.1 Full mode: per-node local truth tables

Full mode (`src/sim/full.rs`) processes nodes level by level in topological
order, materializing for each signal a truth table over that gate's *local
support* rather than over all `n` PIs. Because most gates depend on a small
subset of the inputs, local tables are far smaller than the global `2^n` table.

For a gate with support of size `k`:

- **Primary-input tables** are generated analytically. A PI at support position
  `pos` contributes the periodic column pattern of period `2^{pos+1}`; for
  `pos < 6` the whole word equals a precomputed constant, and for `pos ≥ 6` the
  table is runs of all-ones/all-zeros words.
- **Intermediate signals** computed at a lower level over a *smaller* support are
  **expanded** to the gate's larger support by `expand_tt` (§5.4).
- Each fanout output is evaluated by the shared kernel (§5), and the joint input
  and output histograms are accumulated by population count.

Reference counting (§6) frees a stored table as soon as its last consumer has
been evaluated, bounding peak memory to the set of simultaneously live tables.
Levels are evaluated in parallel across gates with Rayon. Full mode is exact and
fast when the largest support is moderate, but its cost and memory grow as
`2^{max support}`, so a memory estimate guards it before allocation (§6.3).

### 4.2 Chunk mode: blocked global sweep

Chunk mode (`src/sim/chunk.rs`) evaluates the circuit over a contiguous range
`[start, start + count)` of the global truth table. Rather than materializing
global per-signal vectors, it splits the range into **vertical blocks** of
`--block-size` vectors (default `2^20`, auto-shrunk so every core gets at least a
few blocks on small runs) and assigns whole blocks to Rayon threads. Each thread
simulates the *entire circuit* over one block at a time:

- a signal occupies `⌈block/64⌉` 64-bit words and stays resident in cache across
  all circuit levels;
- PI words are generated analytically per block, so no global vector is ever
  stored;
- per-gate histograms are folded into per-thread accumulators and reduced at the
  end. Because the reduction is exact integer addition, the result is
  deterministic and **identical for any block size**.

The decisive property is that peak memory is
`threads × (live signals × words-per-block × 8 + histogram accumulators)`,
**independent of `count`**. A single process can therefore sweep a 45-PI table
(or any range up to `2^64`) at bounded memory; the previous design's memory grew
linearly with `count`. Chunk mode supports up to 64 PIs and validates that the
requested range lies inside the truth table, since out-of-range vectors would
wrap and silently double-count patterns.

### 4.3 Equivalence of the two modes

For a node `v` with support size `k`, full mode counts over `2^k` local vectors
and chunk mode (sweeping the whole table) over `2^n` global vectors. Every local
pattern is replicated `2^{n−k}` times in the global table, so the global counts
equal the local counts scaled by `2^{n−k}`. By the scale invariance of §2.3 the
two modes report identical `ΔH(v)`. This identity is used as an end-to-end
correctness oracle (§8).

---

## 5. The bit-parallel kernel

All evaluation reduces to operations on `u64` words, each packing the values of
64 consecutive truth-table vectors for one signal. The kernel lives in
`src/sim/shared.rs` and is shared verbatim by both execution modes.

### 5.1 Output evaluation without operand copies

`eval_output_words` evaluates one fanout output from a slice of
`(word_vector, inverted)` pairs. Inversion is folded into the operation through
an XOR mask `inv = if inverted { !0 } else { 0 }`, so that an operand is read as
`word ^ inv` at the point of use. AND/OR/XOR reduce the (possibly inverted) first
operand against the rest in place; WIRE copies the single (possibly inverted)
input. Bits beyond the valid range of the final, partially filled word are masked
exactly **once** on the result — AND, OR, and XOR all preserve that masking
regardless of any garbage the operands carry beyond the range, which removes the
need to pre-mask every operand. The previous implementation allocated and copied
a masked, inverted clone of every operand for every output; the current kernel
allocates only the result vector.

### 5.2 Majority by a register-resident adder tree

`compute_majority_words` computes an `a`-input majority word by word. For each
word it maintains a binary counter of the per-bit population across the 64 bit
positions entirely in `u64` registers — `sum_bits[k]` is bit `k` of the count —
adding each (inversion-folded) input via a ripple of XOR/AND carries that breaks
early once the carry clears. It then compares the per-bit sum against the
threshold `⌊a/2⌋ + 1` most-significant-bit first using two running masks (`gt`,
`eq`). The earlier version allocated two vectors per input per sum bit; the
register-resident version allocates nothing per word and makes a single pass over
the data.

### 5.3 Joint counts by a mask-refinement tree

`compute_joint_counts` is the hottest routine — it is called twice per gate (for
inputs and for outputs) over every word. The naive method recomputes, for each of
the `2^a` patterns, `a` AND operations and `a` complements, costing `O(a · 2^a)`
per word. The kernel instead refines a frontier of pattern masks one signal at a
time:

```
masks = [ word_mask ]                       # the (range-masked) full word
for each signal s, MSB-first:
    new[2j]   = masks[j] & ~s[w]            # signal s = 0
    new[2j+1] = masks[j] &  s[w]            # signal s = 1
counts[p] += popcount(masks[p])             # after all signals
```

After processing all `a` signals the frontier holds the `2^a` disjoint pattern
masks, and a single population count per pattern accumulates the histogram. The
cost per word falls from `a · 2^a` to `2 + 4 + … + 2^{a+1} ≈ 2^{a+1}` AND
operations — an asymptotic `a/2×` reduction. Two ping-pong buffers of size `2^a`
are allocated once outside the per-word loop and reused, and each signal word is
read into a local before the inner loop, eliminating repeated bounds checks. The
MSB-first split order preserves the big-endian pattern-index convention exactly.

### 5.4 Word-level support expansion

When full mode feeds a signal computed over a small support into a gate with a
larger support, `expand_tt` lifts the truth table to the larger variable set. The
expansion inserts one "don't-care" variable at a time, in increasing support
position, doubling the table at each step. Inserting a free variable at support
position `p`:

- **`p ≥ 6` (word-granularity):** the inserted variable selects a whole word
  block; each old word is duplicated into both halves of its `2^{p−6}`-word
  block with plain copies.
- **`p < 6` (sub-word granularity):** each old word is *stretched* across two new
  words by a Morton-style butterfly over a 128-bit value. The routine opens a gap
  at index bit `p` — moving every higher index bit up by one, highest first, with
  fixed mask constants — and then duplicates the now-empty positions into their
  partners, so the inserted bit becomes a true don't-care.

This replaces a bit-by-bit scatter that cost `O(2^{old support} · old support)`
with `O(words × insertions)` work. For a support of 25 the old scatter performed
tens of millions of per-bit index reassemblies per expanded fanin; the word-level
version touches each output word a constant number of times.

### 5.5 Analytic primary-input word generation

`gen_pi_word(base, j)` returns the word of PI `j` for the 64-vector window
starting at vector `base`: bit `i` of the result is `((base + i) >> j) & 1`. The
window need not be 64-aligned — a non-aligned `--start`, or a `--block-size` that
is not a multiple of 64, makes a word straddle a flip of bit `j`. For `j < 6` the
period `2^{j+1} ≤ 64` and a rotation of a precomputed constant by `base mod
period` produces the correct phase. For `j ≥ 6` the half-period `2^j ≥ 64` so a
64-wide window contains at most one flip; the word is two contiguous runs split
at the flip offset `2^j − (base mod 2^j)`. Generating PI words analytically (as
opposed to materializing global signal vectors) is what makes the chunk sweep's
memory independent of `count`.

---

## 6. Memory management and safeguards

### 6.1 Reference counting

Both modes use atomic reference counting (`compute_gate_refcounts`,
`release_refcount`) to free a signal's storage the moment its last consumer has
read it. Each gate's refcount starts at one plus its number of downstream
consumers; after a gate is evaluated, every fanin source and the gate itself are
decremented, and storage is dropped on reaching zero. This bounds peak storage to
the set of simultaneously live signals, which is far smaller than the full set of
nodes for typical layered circuits.

### 6.2 Chunk memory estimation

Before a chunk run, the orchestrator (`src/app.rs`) estimates peak memory as

```
threads × (peak live signals × words-per-block × 8 + histogram bytes)
```

using a static traversal (`estimate_peak_live_vectors`) that mirrors the
allocation/release pattern without simulating. If the estimate exceeds the
`MemAvailable` reported by the OS, the run is refused with a message suggesting
the largest power-of-two `--block-size` that fits; `CIRCUIT_SIM_FORCE_MEM=1`
bypasses the check. Because the estimate is independent of `count`, the guard
never penalizes large sweeps for the size of the range alone.

### 6.3 Full-mode memory estimation

Full mode is guarded analogously: peak memory is estimated as
`peak live truth tables × 2^{max support} / 8 + histogram bytes`. When it
exceeds available memory the run is refused with a suggestion to switch to chunk
mode, again bypassable by `CIRCUIT_SIM_FORCE_MEM`.

### 6.4 Arity ceiling

A node's joint histogram has `2^{arity}` entries, so a pathological or corrupt
node with 30 fanins would silently demand an 8 GB allocation. The parser and the
partial decoder both enforce `MAX_GATE_ARITY = 28`, turning such inputs into a
clear, immediate error. Typical fanins are `≤ 8`.

### 6.5 Schema validation

The parser detects the legacy pre-`fanout` schema (nodes carrying `op` directly
and lacking a `fanout` array) and emits an actionable error instead of a generic
deserialization failure, telling the user to regenerate the file in the current
format.

---

## 7. Distributed execution and data formats

### 7.1 Binary partial format (version 5)

A chunk run can persist its per-node histograms to a compact binary partial
(`src/io/partial_bin.rs`). The file has a 34-byte fixed header (`"CSIM"` magic,
version, flags, `n_pis`, `start`, `count`, `circuit_hash`) followed by a record
count and one record per node. Each record stores a codec byte, the node id and
arities and payload lengths as LEB128 varints, and a payload that concatenates
the input and output histograms. Histograms are run-length encoded with tags for
zero runs, repeated-value runs, and literal runs, and each compact payload is
additionally LZ4-compressed when that is smaller than the raw encoding. The
encoding exploits the sparsity typical of joint histograms: a sparse 256-entry
histogram is stored in a small fraction of the dense layout's size.

### 7.2 Streaming merge

`merge_partials` combines partials from disjoint ranges of the same circuit into
a final report. It proceeds in two passes:

1. **Header pass.** Only the fixed headers are read, validating that all
   partials share a `circuit_hash` and `n_pis`, sorting them by `start`, and
   confirming the ranges do not overlap while accumulating the total population.
2. **Accumulation pass.** Partials are decoded **one at a time** in range order,
   their per-node histograms summed into an accumulator, and their per-record
   schema validated against the first; each decoded partial is dropped before the
   next is read.

Peak merge memory is therefore one decoded partial plus the accumulator, rather
than all partials at once — essential when a 45-PI sweep is split into thousands
of partials.

### 7.3 Local energy query

`energy <gate_id>` answers `ΔH` for a single node directly from saved partials,
without re-simulating. It reuses the header-validation pass and then, for each
file, reads only the targeted record: records whose id does not match are skipped
by advancing past their stored payload **without** LZ4-decompression or histogram
decoding. Querying one node across many large partials thus avoids almost all of
the decode work.

### 7.4 Multi-machine orchestration

`scripts/run_parallel_chunks.py` divides the full truth table into contiguous
balanced chunks, runs the simulator on each, and merges the partials. It
dispatches chunks through a bounded worker pool (`--max-workers`, default the CPU
count) and exports a coherent `RAYON_NUM_THREADS = cores // max_workers` to each
child, so that `W` worker processes each using all cores cannot oversubscribe the
machine — important when memory forces a large number of chunks. Because chunk
memory is bounded by block size, a single machine no longer needs this script for
memory reasons; it is now an inter-machine orchestrator.

---

## 8. Validation methodology

Correctness is enforced by differential testing against independent reference
implementations and by the cross-mode identity of §4.3.

- **Kernel differential tests.** `compute_joint_counts`, `eval_output_words`, and
  the majority adder are checked against straightforward reference
  implementations over pseudo-random signals for fanin `1…10`, including full and
  partially filled last words.
- **Expansion differential tests.** `expand_tt` is checked against the original
  bit-by-bit scatter for random nested supports up to 16 variables, across all
  subset sizes and including mixed sub-word and cross-word insertions.
- **PI generation regression.** `gen_pi_word` is checked bit-by-bit against the
  defining formula `((base + i) >> j) & 1` for many aligned and non-aligned
  bases. This test guards a subtle correctness property described below.
- **End-to-end equivalence.** Full and chunk outputs are compared after
  normalizing by the `2^{n − support}` scale factor; they agree to the exact
  integer counts and the reported circuit entropy matches. A single full-range
  chunk and a merge of several disjoint (and deliberately misaligned,
  out-of-order) partials produce byte-identical reports.

**A correctness defect discovered during validation.** The PI generator's `j ≥ 6`
path historically returned a constant word, implicitly assuming a 64-aligned
window. With a non-aligned `--start` or a `--block-size` that is not a multiple
of 64 — both of which the orchestration script produces — a 64-vector word
straddles a flip of bit `j`, and the counts for circuits with `≥ 7` PIs were
silently wrong. The corrected generator (§5.5) emits the two-run word, and the
regression test pins the behavior; after the fix, misaligned merges reproduce a
single full-range run exactly.

---

## 9. Complexity and performance

### 9.1 Asymptotic costs

Let `W` be the number of 64-vector words a signal occupies in a block (chunk) or
local table (full), `a` a node's fanin arity, and `b` its fanout arity.

| Operation | Cost per node |
|---|---|
| Output evaluation (AND/OR/XOR/WIRE) | `O(a · W)` |
| Majority | `O(a · W)`, register-resident |
| Joint input counts | `O(2^a · W)` (was `O(a · 2^a · W)`) |
| Joint output counts | `O(2^b · W)` |
| Support expansion (full) | `O(W · insertions)` (was `O(2^{old support} · old support)`) |

The joint-count refinement removes the `a` factor from the dominant routine, an
`a/2×` reduction that grows with arity.

### 9.2 Representative measurements

The following were measured on a 16-thread x86-64 machine with
`cargo build --release`, comparing the optimized kernel against the immediately
preceding baseline of the same codebase. All optimized outputs were
**byte-identical** to the baseline.

| Workload | Range | Baseline | Optimized | Speedup |
|---|---|---|---|---|
| Layered, 1440 gates, fanin 2–4 | `2^23` chunk | 1003 ms | 635 ms | 1.6× |
| Layered, 640 gates, fanin 5–8 | `2^20` chunk | 9236 ms | 1870 ms | **4.9×** |
| 24 PIs, max support 24, full mode | full table | 227 ms | 38 ms | **5.9×** |

The fanin-dependence of the chunk speedup confirms the predicted `a/2×` behavior
of the joint-count kernel: low-arity circuits see a modest gain, while typical
and high-arity circuits approach the `3–5×` regime. The full-mode gain is
dominated by the word-level support expansion of §5.4.

These figures compound with an earlier round of optimization (vertical block
parallelism), which on a 12-thread machine reduced a 1440-gate `2^24` chunk from
6.54 s to 4.28 s while cutting peak resident memory from 1.27 GB to 159 MB and
making memory independent of `count`.

### 9.3 Scaling to large input spaces

Because chunk cost scales linearly in the number of swept vectors and memory is
bounded by block size, an exhaustive `2^45` analysis is feasible by partitioning
the range across machines and merging the partials. With the kernel and memory
properties described here, the dominant remaining cost is raw throughput
(vectors per second per core), which the bit-parallel kernel maximizes by
processing 64 vectors per machine word and reducing per-pattern work to a single
population count.

---

## 10. Outputs

### 10.1 Text report

The human-readable report is compact JSON tagged `circuitropy-counts-v2`. Pattern
labels are omitted; the array index *is* the pattern number. Each node entry
carries its id, arities, population total, and the two count histograms. The
program also prints the total circuit entropy `ΔH(C)` and the node count.

### 10.2 Binary partial

The version-5 binary partial (§7.1) is the interchange format for distributed
runs and the input to `merge` and `energy`.

---

## 11. Possible results and applications

The exact, node-decomposable entropy budget enables several lines of analysis:

- **Energy hot-spot localization.** Ranking nodes by `ΔH(v)` identifies where a
  circuit concentrates its irreversible information loss, and therefore its
  Landauer-bound energy floor — a structural complement to switching-activity
  power estimates, which capture dynamic but not thermodynamic-minimum cost.
- **Architecture comparison.** Two functionally equivalent implementations of the
  same Boolean function can be compared by their total `ΔH(C)`, quantifying how
  much information (and minimum energy) each design destroys, independent of
  technology node or supply voltage.
- **Reversibility analysis.** Nodes with `ΔH(v) = 0` are information-lossless
  (e.g., a pass-through, or a bijection over its support). The distribution of
  `ΔH` across a circuit measures how far it sits from logical reversibility, which
  bears directly on the feasibility of low-dissipation or adiabatic
  implementations.
- **Input-statistics sensitivity.** Sweeping a contiguous slice rather than the
  whole table evaluates the metric under a restricted input population, allowing
  the study of how realistic input distributions change the information/energy
  budget relative to the uniform case.
- **Benchmark-scale studies.** With distributed chunking and streaming merge, the
  methodology applies to circuits whose input space (`≤ 2^45` and beyond by
  partitioning) was previously out of reach for exact analysis, supporting
  empirical surveys across standard logic-synthesis benchmark suites.

The expected qualitative result is that information loss is highly non-uniform:
concentrated at reductive nodes (wide ANDs/ORs, majority voters, deep fanin
cones) and absent at structural pass-throughs, producing a per-node energy map
that a designer can act on. We emphasize that the tool reports the
*information-theoretic lower bound*; the realized energy of any physical circuit
is higher and technology-dependent, but the bound is a fundamental, design-level
invariant.

---

## 12. Limitations

- Chunk mode supports at most 64 PIs (the truth-table index must fit in a `u64`);
  without `--count`, the full-sweep convenience requires `≤ 63`.
- Full mode cost and memory grow as `2^{max support}`, independent of the total
  PI count; a forced full run can be correct yet infeasible.
- The metric assumes a defined population over the input space (the whole table,
  or a contiguous slice treated uniformly); non-contiguous or arbitrarily
  weighted input distributions are outside the current sweep model.
- The reported quantity is a thermodynamic *lower bound* in bits; converting to
  joules and to realized dissipation requires the temperature and a physical
  model not provided by the tool.

---

## 13. Reproducibility

Build:

```bash
cargo build --release
# CPU-tuned build:
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Representative invocations:

```bash
# Automatic mode (full when max support <= 25)
circuit_sim circuit.json -o states.txt

# Forced full simulation
circuit_sim circuit.json --mode full -o full_states.txt

# Manual chunk with a binary partial
circuit_sim circuit.json --mode chunk --start 0 --count 1048576 \
    --binary part_0.bin -o part_0.txt

# Merge disjoint partials into a final report
circuit_sim merge part_0.bin part_1.bin -o merged.txt

# Query one node's Delta-H from saved partials
circuit_sim energy 42 part_0.bin part_1.bin --json

# Distributed sweep across a worker pool
scripts/run_parallel_chunks.py circuit.json 64 --max-workers 8
```

The test suite (`cargo test`) exercises the kernel, expansion, PI generation,
streaming merge, and energy paths against reference implementations.

### Source organization

| File | Responsibility |
|---|---|
| `src/main.rs`, `src/lib.rs` | Binary bootstrap and module registration |
| `src/cli.rs` | Command-line parsing |
| `src/app.rs` | Flow orchestration; memory guards |
| `src/circuit.rs` | Domain model; JSON parser; arity/schema validation |
| `src/sim/shared.rs` | Bit-parallel kernel; PI generation; reference counting |
| `src/sim/full.rs` | Full mode; word-level support expansion |
| `src/sim/chunk.rs` | Chunk mode; blocked vertical parallelism |
| `src/stats.rs` | Entropy from counts |
| `src/io/report.rs` | Compact JSON report |
| `src/io/partial_bin.rs` | Binary partial I/O; streaming merge; energy query |

---

## 14. Conclusion

Iron Circuit Sim makes the exact information-theoretic energy budget of a
combinational circuit — the per-node entropy loss that lower-bounds dissipation
through Landauer's principle — computable at scale. A shared bit-parallel kernel
evaluates arbitrary-arity nodes directly from packed truth-table words; a
local-support full mode and a constant-memory blocked chunk sweep give two
mutually validating routes to the same answer; and a compact partial format with
a streaming merge extends the analysis across machines to input spaces of `2^45`
and beyond. Differential testing against reference implementations, the cross-mode
identity, and a corrected analytic PI generator together establish the numerical
trustworthiness on which a thermodynamic interpretation depends. The result is a
foundation for empirical study of *where*, and *how much*, computation must pay
its minimum energy.

---

## References

1. R. Landauer, "Irreversibility and Heat Generation in the Computing Process,"
   *IBM Journal of Research and Development*, 5(3):183–191, 1961.
2. C. E. Shannon, "A Mathematical Theory of Communication," *Bell System
   Technical Journal*, 27:379–423, 623–656, 1948.
3. C. H. Bennett, "The Thermodynamics of Computation — a Review," *International
   Journal of Theoretical Physics*, 21(12):905–940, 1982.
4. A. Bérut et al., "Experimental verification of Landauer's principle linking
   information and thermodynamics," *Nature*, 483:187–189, 2012.
