import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .entropy_state import clear_saved_entropy
from .generate_overview import _state_overview
from .iron_server import shared_server

_BINARY = Path(__file__).parent / "iron_circuit_sim" / "target" / "release" / "circuit_sim"

# Gates with support > this threshold are expensive in full mode (2^k truth tables)
# and should be simulated with chunk mode instead.
_FULL_MODE_MAX_SUPPORT = 25


def _check_binary():
    if not _BINARY.exists():
        raise FileNotFoundError(
            f"circuit_sim binary not found at {_BINARY}. "
            "Run: cd iron_circuit_sim && cargo build --release"
        )


def _parse_entropy(stdout: str) -> float:
    match = re.search(r"total_circuit_entropy\s*=\s*([0-9.+-eE]+)", stdout)
    if not match:
        raise RuntimeError(f"Unexpected output from circuit_sim:\n{stdout}")
    return float(match.group(1))


def _circuit_identifier(circuit_json: dict[str, Any]) -> str:
    payload = json.dumps(
        circuit_json,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_full(json_path: str) -> float:
    result = subprocess.run(
        [str(_BINARY), json_path, "--mode", "full", "-o", os.devnull],
        capture_output=True,
        text=True,
        check=True,
    )
    return _parse_entropy(result.stdout)


def _build_chunk_plan(n_pis: int, n_chunks: int) -> list[tuple[int, int, int]]:
    if n_chunks <= 0:
        raise ValueError("chunks must be a positive integer")

    if n_pis > 63:
        raise ValueError(
            f"n_pis={n_pis} exceeds the 63-PI limit of chunk mode. "
            "Split the circuit or reduce the number of primary inputs."
        )

    total = 1 << n_pis
    if n_chunks > total:
        raise ValueError(f"chunks={n_chunks} is larger than total vectors={total}")

    base_count, remainder = divmod(total, n_chunks)
    plan: list[tuple[int, int, int]] = []
    start = 0
    for chunk_idx in range(n_chunks):
        count = base_count + (1 if chunk_idx < remainder else 0)
        plan.append((chunk_idx, start, count))
        start += count
    return plan


def _run_chunks_parallel(
    json_path: str,
    n_pis: int,
    n_chunks: int,
    parallel_chunks: int,
    partials_dir: Path | None = None,
) -> tuple[float, list[str]]:
    plan = _build_chunk_plan(n_pis, n_chunks)

    if partials_dir is None:
        with tempfile.TemporaryDirectory(prefix="circuit_sim_") as tmpdir:
            entropy, _ = _run_chunks_in_dir(
                json_path,
                plan,
                parallel_chunks,
                Path(tmpdir),
            )
        return entropy, []

    partials_dir.mkdir(parents=True, exist_ok=True)
    return _run_chunks_in_dir(json_path, plan, parallel_chunks, partials_dir)


def _run_chunks_in_dir(
    json_path: str,
    plan: list[tuple[int, int, int]],
    parallel_chunks: int,
    partials_dir: Path,
) -> tuple[float, list[str]]:
    bin_files: list[str] = [
        str(partials_dir / f"chunk_{chunk_idx}.bin") for chunk_idx, _, _ in plan
    ]
    failures: list[str] = []

    # Each simulator process parallelizes internally with rayon, so concurrent
    # processes must share the core budget or they oversubscribe the machine
    # (parallel_chunks x all cores).
    cores = os.cpu_count() or 1
    concurrent = min(parallel_chunks, len(plan))
    child_env = dict(os.environ)
    child_env["RAYON_NUM_THREADS"] = str(max(1, cores // concurrent))

    for batch_start in range(0, len(plan), parallel_chunks):
        batch = plan[batch_start : batch_start + parallel_chunks]
        processes: list[tuple[int, subprocess.Popen[str]]] = []

        for chunk_idx, start, count in batch:
            bin_path = bin_files[chunk_idx]
            proc = subprocess.Popen(
                [
                    str(_BINARY),
                    json_path,
                    "--mode",
                    "chunk",
                    "--start",
                    str(start),
                    "--count",
                    str(count),
                    "--binary",
                    bin_path,
                    "-o",
                    os.devnull,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=child_env,
            )
            processes.append((chunk_idx, proc))

        for chunk_idx, proc in processes:
            stdout, _ = proc.communicate()
            if proc.returncode != 0:
                failures.append(
                    f"chunk {chunk_idx} failed with exit code {proc.returncode}:\n{stdout}"
                )

    if failures:
        raise RuntimeError("\n\n".join(failures))

    merge_txt = str(partials_dir / "merged.txt")
    result = subprocess.run(
        [str(_BINARY), "merge", *bin_files, "-o", merge_txt],
        capture_output=True,
        text=True,
        check=True,
    )

    return _parse_entropy(result.stdout), bin_files


def update_entropy(
    self,
    chunks: int | None = 2,
    parallel_chunks: int = 2,
    save_entropy: bool = False,
    entropy_dir: str | os.PathLike[str] | None = None,
    gpu: bool = False,
) -> float:
    """Simulate the circuit and store the total Shannon entropy in self.entropy.

    Parameters
    ----------
    chunks : int | None
        Total number of chunks the circuit is divided into for simulation.
        - 2 (default) → divide the simulation into 2 chunks.
        - None        → full mode if max gate support ≤ 25, otherwise require
                        the caller to choose a chunk count explicitly.
        - int         → always use chunk mode with that many chunks.
    parallel_chunks : int
        Number of chunks that can be executed simultaneously (default: 2).
        Must be a positive integer. Chunks are dispatched in successive
        batches of this size until all ``chunks`` have been processed.
        Concurrent processes split the CPU cores between them
        (``RAYON_NUM_THREADS = cores // parallel_chunks``), so the machine
        is never oversubscribed regardless of this value.

        ``chunks``/``parallel_chunks`` only shape execution on the legacy
        subprocess path (used when ``save_entropy=True``). Without
        ``save_entropy``, the simulation runs on a persistent
        ``circuit_sim serve`` process that parallelizes internally with all
        cores, and these parameters only select full vs chunk mode. Results
        are identical either way. Set ``CIRCUITROPY_NO_SERVER=1`` to force
        the legacy subprocess path.
    save_entropy : bool
        When ``True``, keep the binary partial files generated by chunk mode so
        ``energy_in(gate_id)`` can query local entropy later. This requires
        chunk mode; ``energy_in`` never runs a new simulation automatically.
    entropy_dir : str | os.PathLike | None
        Optional directory for saved partial files. When omitted and
        ``save_entropy=True``, a temporary directory is kept alive by this
        object.
    gpu : bool
        Run the whole-table sweep on the video card instead of the CPU. The
        counts are exact integers computed the same way, so the entropy is
        bit-identical; only the runtime changes. Opening the device costs
        about 100 ms, so it only pays off from a few hundred thousand input
        vectors up — roughly 18 PIs. Raises if no GPU adapter is available
        rather than falling back silently, and is incompatible with
        ``save_entropy`` (which needs the chunk-partial subprocess path).

    Returns
    -------
    float
        Total circuit entropy in bits (also stored in self.entropy).
    """
    if not isinstance(parallel_chunks, int) or parallel_chunks <= 0:
        raise ValueError("parallel_chunks must be a positive integer")
    if save_entropy and chunks is None:
        raise ValueError(
            "save_entropy=True requires chunk mode. "
            "Call update_entropy(chunks=N, save_entropy=True)."
        )
    if gpu and save_entropy:
        raise ValueError(
            "gpu=True cannot be combined with save_entropy=True; the partial "
            "files come from the CPU chunk path. Run update_entropy(gpu=True) "
            "for the total, or drop gpu=True to keep per-gate partials."
        )
    if gpu and os.environ.get("CIRCUITROPY_NO_SERVER"):
        raise ValueError(
            "gpu=True needs the persistent server path; unset CIRCUITROPY_NO_SERVER."
        )
    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before update_entropy()."
        )

    _check_binary()

    circuit_json = _state_overview(self)
    circuit_id = _circuit_identifier(circuit_json)
    n_pis = len(self.pi)
    max_support = max((len(n["suport"]) for n in self.node), default=0)

    use_chunk = chunks is not None or max_support > _FULL_MODE_MAX_SUPPORT
    # GPU mode sweeps the global table, so the full-mode support ceiling that
    # forces an explicit chunk count on the CPU does not apply to it.
    if chunks is None and max_support > _FULL_MODE_MAX_SUPPORT and not gpu:
        raise ValueError(
            "This circuit requires chunk mode because max gate support exceeds 25. "
            "Pass chunks=<N> to choose how many parallel chunks to run."
        )

    # Fast path: no partial files needed, so run on the persistent server
    # (no process spawn, no temp file, no text report). Identical results.
    if not save_entropy and not os.environ.get("CIRCUITROPY_NO_SERVER"):
        clear_saved_entropy(self)
        response = shared_server().simulate(
            circuit_json,
            # GPU mode sweeps the whole truth table like chunk mode does, so it
            # replaces both CPU modes rather than only the chunk one.
            mode="gpu" if gpu else ("chunk" if use_chunk else "full"),
        )
        self.entropy = float(response["total_entropy"])
        return self.entropy

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        json.dump(circuit_json, tmp, ensure_ascii=False)
        json_path = tmp.name

    clear_saved_entropy(self)
    tempdir_holder = None
    partials_dir: Path | None = None
    if save_entropy:
        if entropy_dir is None:
            tempdir_holder = tempfile.TemporaryDirectory(prefix="circuitropy_entropy_")
            partials_dir = Path(tempdir_holder.name)
        else:
            partials_dir = Path(entropy_dir)

    try:
        if use_chunk:
            assert chunks is not None
            entropy, partials = _run_chunks_parallel(
                json_path,
                n_pis,
                chunks,
                parallel_chunks,
                partials_dir=partials_dir,
            )
        else:
            entropy = _run_full(json_path)
            partials = []
    finally:
        Path(json_path).unlink(missing_ok=True)

    self.entropy = entropy
    if save_entropy:
        self._entropy_tempdir = tempdir_holder
        self._entropy_partials = {
            "paths": partials,
            "chunks": chunks,
            "parallel_chunks": parallel_chunks,
            "circuit_id": circuit_id,
            "n_pis": n_pis,
            "directory": str(partials_dir) if partials_dir is not None else None,
        }
    return entropy


def gate_energies(self, detailed: bool = False):
    """Simulate once and return H(input_joint) - H(output_joint) for every gate.

    Runs on the persistent ``circuit_sim serve`` process — no partial files,
    no temporary files and no per-gate re-simulation. Also refreshes
    ``self.entropy`` with the total circuit entropy of the same run.

    Parameters
    ----------
    detailed : bool
        - False (default) → ``{gate_id: energy}``.
        - True → ``{gate_id: {"energy", "input_entropy", "output_entropy",
          "n_inputs", "n_outputs", "total"}}``.

    Returns
    -------
    dict
        Keyed by integer gate id.
    """
    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before gate_energies()."
        )

    response = shared_server().simulate(_state_overview(self), mode="auto", per_gate=True)
    self.entropy = float(response["total_entropy"])

    if detailed:
        return {
            int(node["gate"]): {
                "energy": float(node["energy"]),
                "input_entropy": float(node["input_entropy"]),
                "output_entropy": float(node["output_entropy"]),
                "n_inputs": int(node["n_inputs"]),
                "n_outputs": int(node["n_outputs"]),
                "total": int(node["total"]),
            }
            for node in response["nodes"]
        }
    return {int(node["gate"]): float(node["energy"]) for node in response["nodes"]}


def incremental(self, threads: int | None = None):
    """Start an incremental entropy session preloaded with this circuit.

    Returns an :class:`~circuitropy.iron_server.IronIncremental` bound to a
    dedicated ``circuit_sim serve`` process, with global truth tables and
    per-gate energies cached. Edits (``add_gate``/``replace_gate``/
    ``remove_gate``) re-simulate only the affected cone and report the exact
    new total entropy — the intended oracle for synthesis loops. Requires at
    most 24 primary inputs. The session is independent of this object:
    later edits do not modify ``self``; use ``session.overview()`` to export.
    """
    from .iron_server import IronIncremental

    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before incremental()."
        )
    return IronIncremental.from_overview(_state_overview(self), threads=threads)


def energy_in(self, gate_id: int, detailed: bool = False):
    """Return local entropic energy H(input_joint) - H(output_joint) for a gate.

    This query depends on binary partial files saved by a previous
    ``update_entropy(chunks=N, save_entropy=True)`` call on the same object. It
    does not run simulation and does not generate partials automatically.
    """
    metadata = getattr(self, "_entropy_partials", None)
    if not metadata or not metadata.get("paths"):
        raise RuntimeError(
            "energy_in() requires saved partial files. First run "
            "circuit.update_entropy(chunks=N, save_entropy=True). "
            "energy_in() does not run a new simulation or generate partials automatically."
        )

    try:
        gate_id_int = int(gate_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("gate_id must be an integer") from exc
    if gate_id_int < 0:
        raise ValueError("gate_id must be a non-negative integer")

    _check_binary()

    partials = [str(path) for path in metadata["paths"]]
    missing = [path for path in partials if not Path(path).exists()]
    if missing:
        raise RuntimeError(
            "Saved entropy partial files are missing. Re-run "
            "circuit.update_entropy(chunks=N, save_entropy=True). "
            f"Missing: {missing[:3]}"
        )

    try:
        result = subprocess.run(
            [str(_BINARY), "energy", str(gate_id_int), *partials, "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        output = "\n".join(part for part in (exc.stdout, exc.stderr) if part)
        if exc.returncode == 2:
            raise ValueError(
                f"gate_id {gate_id_int} was not found in the saved partial files"
            ) from exc
        raise RuntimeError(f"circuit_sim energy failed:\n{output}") from exc

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Unexpected output from circuit_sim energy:\n{result.stdout}") from exc

    if not detailed:
        return float(payload["energy"])

    payload["partials"] = partials
    payload["chunks"] = metadata["chunks"]
    payload["parallel_chunks"] = metadata["parallel_chunks"]
    payload["circuit_id"] = metadata["circuit_id"]
    payload["directory"] = metadata["directory"]
    return payload
