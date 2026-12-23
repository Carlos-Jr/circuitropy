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

For the Rust crates (in each of `circuitropy/iron_circuit_sim` and
`circuitropy/eo_do_rs`):

```bash
cargo clippy --release --all-targets --locked -- -D warnings
cargo test --release --locked
```

The simulator must also pass both with `--no-default-features`. CI runs the GPU
tests on Mesa's software Vulkan with `CIRCUIT_SIM_REQUIRE_GPU=1`, which makes a
missing video card a failure instead of a silent pass. It also checks that the
crates build with Rust 1.88, that the documentation builds
(`mkdocs build --strict -f documentation/mkdocs.yml`) and that the release
artifacts can be built and installed.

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

1. Set the new version in `circuitropy/__init__.py`, `CITATION.cff` (with
   `date-released`), both `Cargo.toml` files (let `cargo build` update each
   `Cargo.lock`) and the ping example in the simulator README.
   `tests/test_versions.py` checks that they agree.
2. In `CHANGELOG.md`, move the `Unreleased` entries under
   `## [X.Y.Z] - YYYY-MM-DD` and update the links at the bottom. The section
   becomes the release notes; preview them with
   `python scripts/changelog_section.py X.Y.Z`.
3. Merge into `main`, then tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. The `release` workflow checks that the tag matches the version, builds the
   Linux wheels and the sdist, creates the GitHub release and publishes to PyPI.
   The two publications are independent: if one fails, re-run only that job.
5. Optional provenance: enable the GitHub↔Zenodo integration to mint a DOI per
   release, and keep `CITATION.cff` in sync so GitHub renders the citation box.

PyPI uses [trusted publishing](https://docs.pypi.org/trusted-publishers/), with
the publisher registered once in the project settings: project `circuitropy`,
owner `Carlos-Jr`, repository `circuitropy`, workflow `release.yml`, environment
`pypi`. Renaming the workflow or the environment breaks it.
