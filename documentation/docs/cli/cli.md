# Command-Line Interface

Installing the package (`pip install -e .`) provides the `circuitropy`
command. It replaces the old root scripts `run_tests.py` (now
`circuitropy batch`) and `generate_overviews.py` (now
`circuitropy analyze <file> -o <file>.json`).

Inputs may be Verilog netlists (`.v`/`.sv`), Circuitropy JSON circuit documents
(`.json`, any known schema version) or combinational AIGER netlists
(`.aig` or `.aag`). Analysis reads AIGER through the simulator's native parser.

## Entropy options

Every command that computes entropy uses the video card when that is faster and
the CPU otherwise. The results are identical, and these options override it:

| Option | Effect |
|---|---|
| `--gpu` | Always the video card; an error if it cannot run the circuit. |
| `--no-gpu` | Always the CPU. |
| `--chunks N`, `--parallel-chunks P` | How to split the run into processes, when `CIRCUITROPY_NO_SERVER=1` is set. See [Shannon Entropy](../guides/entropy.md#splitting-the-run-into-chunks). |
| `--entropy`, `--no-entropy` | Compute it or not (`analyze`, `compare` and `optimize`). |

## analyze

Metrics (and entropy, by default) of one netlist:

```bash
circuitropy analyze circuit.v
circuitropy analyze circuit.v --json            # machine-readable output
circuitropy analyze circuit.v --no-entropy      # skip the simulation
circuitropy analyze circuit.v -o circuit.json   # also export the circuit
```

## compare

Side-by-side metrics of two netlists, with percentage deltas:

```bash
circuitropy compare original.v optimized.v
circuitropy compare original.v optimized.json --no-entropy
```

## optimize

Apply an optimization and print the trajectory (one row per step):

```bash
# Built-in methods (Rust eo_do_rs backend when available)
circuitropy optimize circuit.v --method eo -o optimized.json
circuitropy optimize circuit.v --method do --entropy

# Turn AND/OR gates back into majority and XOR gates
circuitropy optimize circuit.v --method majority --entropy -o recognised.json

# ABC backend: measure after each script step
circuitropy optimize circuit.aig --backend abc --script "balance; rewrite; balance" --entropy

# Reproducible pipeline configuration (JSON, or YAML with pyyaml installed)
circuitropy optimize circuit.v --pipeline pipeline.json -o out.json
```

Example trajectory output:

```
step                            nodes   depth      entropy   time_s
-------------------------------------------------------------------
original                          525      28     281.4012    0.000
balance                           441      23     279.2201    0.014
rewrite                           390      22     254.8703    0.012
energy_oriented                   390      35     201.1600    0.021
```

Entropy is off by default for `optimize` (each measurement runs the Rust
simulator); enable it with `--entropy`.

!!! note "Exporting to Verilog re-expands multi-output nodes"
    EO/DO produce nodes with multiple fanout functions. Writing them to `.v`
    expands each function into separate `assign` statements, so re-importing
    the Verilog yields different node/depth counts. Use `.json` output to
    preserve the optimized structure exactly.

## batch

Sweep a directory of netlists (recursive) into a CSV report — the successor of
`run_tests.py`, with the same columns and flags:

```bash
circuitropy batch benchmarks/ -o results.csv
circuitropy batch benchmarks/ --energy-oriented --images-dir imgs/
circuitropy batch benchmarks/ --original-only --no-gpu
```

## visualize

Render the DAG or the entropy-by-level profile:

```bash
circuitropy visualize circuit.v                       # DAG → circuit_dag.png
circuitropy visualize circuit.v --metric energy       # ΔH by level
circuitropy visualize circuit.v --orientation vertical --level-window 4 10
```

Requires the `viz` extra (`pip install -e ".[viz]"`).

## doctor

Diagnose the installation:

```bash
circuitropy doctor
```

Checks: Python version and platform, CPU SIMD capabilities, temp-directory
permissions, the `eo_do_rs` and `circuit_sim` Rust binaries, the selected
EO/DO backend, the video card the simulator would use, optional tools (ABC, Yosys, aigverse, matplotlib), and a
minimal end-to-end circuit run (parse → validate → entropy). Exits non-zero
when a required component is broken, which makes it useful in CI and bug
reports.
