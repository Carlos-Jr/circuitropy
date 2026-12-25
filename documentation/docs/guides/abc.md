# ABC Integration

Circuitropy can drive [Berkeley ABC](https://github.com/berkeley-abc/abc) and
measure the energy (entropy) impact of each synthesis step.

ABC is optional. The binary is located via the `CIRCUITROPY_ABC_BIN`
environment variable, or by searching `PATH` for `abc`, `yosys-abc` or
`berkeley-abc`. `circuitropy doctor` reports whether it was found.

## Python API

```python
import circuitropy as tb

circuit = tb.Circuitropy("circuit.v")

# One-shot: run a script, get the optimized circuit back
optimized = tb.run_abc(circuit, "balance; rewrite; balance")

# Trajectory: measure nodes/depth/entropy after each script step
report = tb.abc_trajectory(circuit, "balance; rewrite", compute_entropy=True)
print(report.format_table())
```

```
step                            nodes   depth      entropy   time_s
-------------------------------------------------------------------
original                         1420      38     281.4012    0.000
balance                          1431      29     279.2201    0.014
rewrite                          1205      31     254.8703    0.012
```

Both functions also accept a file path (Verilog or binary AIGER, `.aig`) instead
of a `Circuitropy` object. `abc_trajectory` takes the same `entropy_chunks`,
`parallel_chunks` and `gpu` options as `OptimizationContext`. ABC runs **once** for a trajectory: the script is
interleaved with `write_verilog` dumps, and each intermediate netlist is
reloaded into Circuitropy for measurement.

## CLI

```bash
circuitropy optimize circuit.aig --backend abc --script "balance; rewrite" --entropy
```

The CLI uses the native simulator parser to analyze both `.aig` and `.aag`.
When optimizing a binary `.aig` with the ABC backend, the CLI passes the file
directly to ABC. When optimizing a `.aag` through the CLI, ABC receives the
Verilog export of the imported circuit. The ABC trajectory's `import_s`
column measures the reimport of each intermediate netlist.

## Combining ABC with EO/DO

ABC passes participate in pipelines, so a trajectory can mix ABC steps with
the built-in energy-oriented transformation:

```python
from circuitropy import Pipeline

pipeline, context = Pipeline.from_config({
    "passes": [{"abc": {"script": "balance; rewrite"}}, "energy_oriented"],
    "compute_entropy": True,
})
report = pipeline.run(circuit, context)
```

## Notes and caveats

- Circuits are exchanged with ABC through structural Verilog
  (`write_verilog` → `read_verilog`), preceded by `strash`. Multi-output
  EO/DO nodes are expanded into single-output assigns in that export, so
  running ABC *after* EO changes the structure EO produced.
- ABC works on AND/inverter graphs, so majority and XOR nodes come back from it
  decomposed into 2-input ANDs, which erase more. Follow it with the `majority`
  pass to recover them: see [Majority Recognition](majority.md).
- `resyn` and `resyn2` work with every ABC build. Other script aliases come from
  ABC's `abc.rc`; if your build does not load it, spell out the underlying
  commands.
- Errors printed by ABC are surfaced as Python `RuntimeError`s with the full
  ABC output attached.
