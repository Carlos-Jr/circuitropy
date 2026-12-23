# Optimization Passes and Pipelines

`circuitropy.passes` provides an extensible registry of optimization passes
and a `Pipeline` to chain them with per-step measurement.

## Built-in passes

| Name | Effect |
|---|---|
| `energy_oriented` (alias `eo`) | EO restructuring via `apply()` |
| `depth_oriented` (alias `do`) | DO restructuring via `apply()` |
| `majority` (alias `maj`) | [Majority recognition](majority.md) via `apply()` (options: `max_inputs`, `xor`, `objective`) |
| `abc` | Run an ABC script (option: `script`) |
| `validate_schema` (alias `validate`) | Fail the pipeline if the circuit breaks the schema |

## Running a pipeline

```python
from circuitropy import Pipeline, OptimizationContext, Circuitropy

circuit = Circuitropy("circuit.v")
pipeline = Pipeline(["abc", "energy_oriented", "validate_schema"])
report = pipeline.run(circuit, OptimizationContext(compute_entropy=True))

print(report.format_table())
optimized = report.final_circuit
rows = report.rows()          # list of dicts, ready for pandas/CSV
```

`compute_entropy=False` (the default) keeps runs cheap; enable it to record
the entropy trajectory (each measurement runs the Rust simulator, on the video
card when that is faster; set `gpu` to `True` or `False` to decide yourself).

## Writing your own pass

Any object with a `name` and a `run(circuit, context)` method satisfies the
`OptimizationPass` protocol. The `CircuitPass` base class reduces that to a
single `transform` method (timing and measurement are handled for you):

```python
from circuitropy.passes import CircuitPass, register_pass

class CleanupDangling(CircuitPass):
    name = "cleanup_dangling"

    def transform(self, circuit, context):
        result = circuit.copy()
        # ... drop nodes not reachable from the primary outputs ...
        return result

register_pass("cleanup_dangling", CleanupDangling)
```

Registered passes are immediately usable by name in `Pipeline([...])` and in
pipeline configuration files.

## Reproducible configuration files

`Pipeline.from_config_file()` accepts JSON (always) or YAML (when `pyyaml` is
installed):

```yaml
passes:
  - abc:
      script: "balance; rewrite; balance"
  - energy_oriented
  - validate_schema
seed: 42
compute_entropy: true
entropy_chunks: 4
parallel_chunks: 2
gpu: null            # true: always the video card, false: never
```

```python
pipeline, context = Pipeline.from_config_file("pipeline.yaml")
report = pipeline.run(circuit, context)
```

The same file drives the CLI:

```bash
circuitropy optimize circuit.v --pipeline pipeline.yaml -o out.json
```
