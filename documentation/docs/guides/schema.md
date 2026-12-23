# JSON Schema

Circuit files written by Circuitropy are versioned documents:

```json
{
  "schema": "circuitropy.circuit",
  "schema_version": 2,
  "network_type": "generic-combinational",
  "metadata": {},
  "file_name": "half_adder.v",
  "pis": [0, 1],
  "pos": [5, 6],
  "nodes": [
    {
      "id": 2,
      "fanin": [[0, 0], [1, 0]],
      "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
      "level": 1,
      "suport": [0, 1]
    }
  ]
}
```

The envelope is **flat**: `pis`, `pos` and `nodes` stay at the top level, so
the bundled Rust binaries (which ignore unknown JSON keys) read versioned and
legacy files alike.

## Version history

| Version | Shape |
|---|---|
| 0 (pre-fanout) | Bare overview; nodes carry a top-level `op` and `fanin` pairs of `[source, invert]`, no `fanout`. |
| 1 (legacy) | Bare overview `{file_name, pis, pos, nodes}`, no envelope; nodes have `fanout` lists. |
| 2 (current) | Adds `schema`, `schema_version`, `network_type`, `metadata`. |

Versions 0 and 1 are detected by shape and upgraded transparently by
`from_json` / `upgrade_schema`, so old experiment files remain loadable even
though the current Rust simulators only accept the fanout representation.

## API

```python
from circuitropy import Circuitropy

tb = Circuitropy.from_json("circuit.json")   # accepts v0, v1 or v2, validates
tb.to_json("out.json", metadata={"source": "epfl"})   # writes v2
tb.validate_schema()                          # raises SchemaError on problems
doc = Circuitropy.upgrade_schema(legacy_dict) # v0/v1 dict → v2 document
```

Lower-level functions live in `circuitropy.schema`:
`load_document`, `upgrade_document`, `validate_document`, `collect_errors`,
plus the constants `SCHEMA_NAME`, `SCHEMA_VERSION` and `SUPPORTED_OPS`.

## Validation

`validate_schema()` / `validate_document()` run the same structural checks as
the Rust simulator, but in Python, *before* a simulation is launched:

- required keys and types on the document and each node;
- unique node IDs, and no collision with primary-input IDs;
- every `fanin` reference resolves to a known signal, and its output index is
  valid for the source node (primary inputs only expose output 0);
- `fanout` entries: at least one input, `input`/`invert` same length, indexes
  within the fanin, inversion flags `0` or `1`, `op` in `&`, `|`, `^`, `M`
  (odd number of inputs) or `-` (exactly one input);
- `level` ≥ 1 and strictly greater than the level of every fanin node;
- `suport` entries are distinct primary-input IDs and cover everything the fanin
  depends on;
- every `pos` entry references a known signal.

All problems are collected and reported at once in
`SchemaError.errors`:

```python
from circuitropy import SchemaError

try:
    tb.validate_schema()
except SchemaError as exc:
    for problem in exc.errors:
        print(problem)
```

## Evolving the format

Any change to the on-disk shape requires bumping `SCHEMA_VERSION` in
`circuitropy/schema.py` and adding an upgrade path in `upgrade_document()`,
so that `from_json` keeps reading every previously written file.
