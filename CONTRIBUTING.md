# Contributing to Circuitropy

Thanks for your interest in improving Circuitropy!

## Development setup

Requirements: Python ≥ 3.10 and a Rust toolchain (`cargo`).

```bash
git clone https://github.com/Carlos-Jr/circuitropy.git
cd circuitropy
./fast_start.sh --dev        # installs -e ".[viz,dev]" and builds both Rust binaries
```

Or manually:

```bash
python -m pip install -e ".[dev]"
(cd circuitropy/iron_circuit_sim && cargo build --release)
(cd circuitropy/eo_do_rs && cargo build --release)
```

Verify your environment:

```bash
circuitropy doctor
```

## Quality checks

All of these must pass before a pull request is merged (CI runs them too):

```bash
ruff check circuitropy tests
mypy
pytest
```

For the Rust crates:

```bash
(cd circuitropy/iron_circuit_sim && cargo test)
(cd circuitropy/eo_do_rs && cargo test)
```

## Guidelines

- Dependencies live only in `pyproject.toml` (extras `viz`, `test`, `docs`,
  `dev`). Do not reintroduce `requirements*.txt` files.
- The circuit JSON format is versioned (`circuitropy/schema.py`). Any change to
  the on-disk shape requires bumping `SCHEMA_VERSION` and adding an upgrade
  path in `upgrade_document()`.
- New optimization algorithms should be exposed as passes registered in
  `circuitropy/passes.py` so they are usable from `Pipeline` and the CLI.
- Public functions need type annotations; the package ships `py.typed`.

## Release process

1. Update `__version__` in `circuitropy/__init__.py` (single source; the build
   backend reads it) and the `version` field in `CITATION.cff`.
2. Move the `Unreleased` section of `CHANGELOG.md` under the new version.
3. Commit, then tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. The `release` workflow builds the sdist/wheel and publishes to PyPI via
   [trusted publishing](https://docs.pypi.org/trusted-publishers/) (configure
   the publisher once in the PyPI project settings: repository
   `Carlos-Jr/circuitropy`, workflow `release.yml`, environment `pypi`).
5. Optional provenance: enable the GitHub↔Zenodo integration to mint a DOI per
   release, and keep `CITATION.cff` in sync so GitHub renders the citation box.
