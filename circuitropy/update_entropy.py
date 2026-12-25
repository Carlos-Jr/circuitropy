"""Entropy queries on a circuit, answered by the bundled ``circuit_sim`` binary.

Every query runs on the video card by default when that is the fastest way to
answer it (see the ``gpu`` argument). The counts are exact integers whatever
runs them, so the results do not depend on the choice.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ._platform import build_hint
from .entropy_state import clear_saved_entropy
from .generate_overview import _state_overview
from .iron_server import _BINARY, IronSimError, IronSimServer, _u32, shared_server

# Gates with support > this threshold are expensive in full mode (2^k truth tables)
# and should be simulated with chunk mode instead.
_FULL_MODE_MAX_SUPPORT = 25


def _check_binary() -> None:
    if not _BINARY.exists():
        raise FileNotFoundError(
            f"circuit_sim binary not found at {_BINARY}. "
            f"{build_hint('iron_circuit_sim')}"
        )


def _server_mode(gpu: bool | None) -> str:
    """Simulation mode the server runs for a ``gpu`` argument."""
    if gpu is None:
        return "auto"
    return "gpu" if gpu else "cpu"


def _run_json(*args: str) -> dict[str, Any]:
    """Run ``circuit_sim <args> --json`` and return the object it prints."""
    result = subprocess.run(
        [str(_BINARY), *args, "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        raise IronSimError(
            f"circuit_sim failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise IronSimError(f"Unexpected output from circuit_sim:\n{result.stdout}") from exc


def _circuit_identifier(circuit_json: dict[str, Any]) -> str:
    payload = json.dumps(
        circuit_json,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def _run_chunks(
    json_path: str,
    plan: list[tuple[int, int, int]],
    parallel_chunks: int,
    partials_dir: Path,
    mode: str,
) -> tuple[dict[str, Any], list[str]]:
    """Simulate every chunk of ``plan`` in its own process and merge the partials.

    Returns the merge result and the partial files, which stay in
    ``partials_dir`` together with the merged report.
    """
    bin_files = [str(partials_dir / f"chunk_{chunk_idx}.bin") for chunk_idx, _, _ in plan]

    # Each simulator process parallelizes internally with rayon, so concurrent
    # processes must share the core budget or they oversubscribe the machine
    # (parallel_chunks x all cores).
    cores = os.cpu_count() or 1
    concurrent = min(parallel_chunks, len(plan), cores)
    child_env = {
        **os.environ,
        "RAYON_NUM_THREADS": str(cores // concurrent),
        "CIRCUIT_SIM_MEMORY_WORKERS": str(concurrent),
    }

    def run_one(task: tuple[int, int, int]) -> str | None:
        chunk_idx, start, count = task
        proc = subprocess.run(
            [
                str(_BINARY), json_path, "--mode", mode, "--start", str(start),
                "--count", str(count), "--binary", bin_files[chunk_idx], "--no-report",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env=child_env,
            check=False,
        )
        if proc.returncode != 0:
            return f"chunk {chunk_idx} failed with exit code {proc.returncode}:\n{proc.stdout}"
        return None

    with ThreadPoolExecutor(max_workers=concurrent) as executor:
        failures = [error for error in executor.map(run_one, plan) if error is not None]
    if failures:
        raise IronSimError("\n\n".join(failures))

    merged = _run_json(
        "merge", *bin_files, "--require-complete", "-o", str(partials_dir / "merged.txt")
    )
    if merged["coverage"]["ranges"] != [[start, count] for _, start, count in plan]:
        raise IronSimError("Merged partials do not match the requested chunk plan")
    return merged, bin_files


def update_entropy(
    self,
    chunks: int | None = 2,
    parallel_chunks: int = 2,
    save_entropy: bool = False,
    entropy_dir: str | os.PathLike[str] | None = None,
    gpu: bool | None = None,
) -> float:
    """Simulate the circuit and store the total Shannon entropy in self.entropy.

    Parameters
    ----------
    chunks : int | None
        How many chunks the truth table is divided into when the simulation
        runs as separate processes (see below). ``None`` asks for a single
        run, and is rejected when a gate depends on more than 25 inputs unless
        ``gpu=True``: such a sweep is long enough to deserve a deliberate choice.
    parallel_chunks : int
        Number of chunks that can be executed simultaneously (default: 2).
        Must be a positive integer. The number of simultaneous processes is
        also capped by the detected CPU count. Those processes share the
        CPU thread budget.

        ``chunks`` and ``parallel_chunks`` only shape execution with
        ``save_entropy=True`` or ``CIRCUITROPY_NO_SERVER=1`` in the
        environment. Otherwise the simulation runs on a persistent
        ``circuit_sim serve`` process that divides the work by itself.
        Results are identical either way.
    save_entropy : bool
        When ``True``, keep the binary partial files generated by the chunks so
        ``energy_in(gate_id)`` can query local entropy later. This requires
        ``chunks``; ``energy_in`` never runs a new simulation automatically.
    entropy_dir : str | os.PathLike | None
        Optional parent directory for saved partial files. Each run gets its
        own subdirectory. When omitted and
        ``save_entropy=True``, a temporary directory is kept alive by this
        object.
    gpu : bool | None
        Where to simulate. The entropy is bit-identical in every case.

        - ``None`` (default) → the video card whenever it is expected to finish
          sooner, the CPU for circuits too small to pay for the transfer and on
          machines without a usable card.
        - ``True`` → always the video card; raises if there is none or it
          cannot run this circuit.
        - ``False`` → always the CPU.

    Returns
    -------
    float
        Total circuit entropy in bits (also stored in self.entropy).
    """
    if type(parallel_chunks) is not int or parallel_chunks <= 0:
        raise ValueError("parallel_chunks must be a positive integer")
    if chunks is not None and (type(chunks) is not int or chunks <= 0):
        raise ValueError("chunks must be a positive integer or None")
    if save_entropy and chunks is None:
        raise ValueError(
            "save_entropy=True requires chunk mode. "
            "Call update_entropy(chunks=N, save_entropy=True)."
        )
    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before update_entropy()."
        )

    _check_binary()

    max_support = max(len(node["suport"]) for node in self.node)
    if chunks is None and max_support > _FULL_MODE_MAX_SUPPORT and not gpu:
        raise ValueError(
            "This circuit requires chunk mode because max gate support exceeds 25. "
            "Pass chunks=<N> to choose how many parallel chunks to run, or gpu=True "
            "to sweep it on the video card."
        )

    circuit_json = _state_overview(self)
    # Fast path: no partial files needed, so run on the persistent server
    # (no process spawn, no temp file, no text report).
    if not save_entropy and not os.environ.get("CIRCUITROPY_NO_SERVER"):
        response = shared_server().simulate(circuit_json, mode=_server_mode(gpu))
        clear_saved_entropy(self)
        self.entropy = float(response["total_entropy"])
        return self.entropy

    with tempfile.TemporaryDirectory(prefix="circuit_sim_") as work_dir:
        json_path = str(Path(work_dir) / "circuit.json")
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(circuit_json, handle, ensure_ascii=False)

        if chunks is None:
            result = _run_json(json_path, "--mode", _server_mode(gpu), "--no-report")
            clear_saved_entropy(self)
            self.entropy = float(result["total_entropy"])
            return self.entropy

        plan = _build_chunk_plan(len(self.pi), chunks)
        kept_dir = None
        if not save_entropy:
            partials_dir = Path(work_dir)
        elif entropy_dir is None:
            kept_dir = tempfile.TemporaryDirectory(prefix="circuitropy_entropy_")
            partials_dir = Path(kept_dir.name)
        else:
            parent = Path(entropy_dir).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            partials_dir = Path(tempfile.mkdtemp(prefix="run-", dir=parent))

        # Partials hold counts over the global table, which full mode does not
        # produce: on the CPU they always come from chunk mode.
        mode = "chunk" if gpu is False else _server_mode(gpu)
        metadata = None
        try:
            merged, partials = _run_chunks(json_path, plan, parallel_chunks, partials_dir, mode)
            if save_entropy:
                with open(json_path, encoding="utf-8") as handle:
                    simulated_circuit = json.load(handle)
                metadata = {
                    "paths": partials,
                    "chunks": chunks,
                    "parallel_chunks": parallel_chunks,
                    "circuit_id": _circuit_identifier(simulated_circuit),
                    "circuit_hash": merged["circuit_hash"],
                    "coverage": merged["coverage"],
                    "directory": str(partials_dir),
                }
                manifest = partials_dir / "manifest.json"
                pending = manifest.with_suffix(".tmp")
                pending.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                pending.replace(manifest)
        except BaseException:
            if kept_dir is not None:
                kept_dir.cleanup()
            elif save_entropy:
                shutil.rmtree(partials_dir, ignore_errors=True)
            raise

    clear_saved_entropy(self)
    self._entropy_tempdir = kept_dir
    self._entropy_partials = metadata
    self.entropy = float(merged["total_entropy"])
    return self.entropy


def _simulate_per_gate(overview: dict[str, Any], gpu: bool | None) -> dict[str, Any]:
    """Server response for ``overview`` with the entropies of every gate."""
    if os.environ.get("CIRCUITROPY_NO_SERVER"):
        with IronSimServer() as server:
            return server.simulate(overview, mode=_server_mode(gpu), per_gate=True)
    return shared_server().simulate(overview, mode=_server_mode(gpu), per_gate=True)


def _energy_by_gate(response: dict[str, Any]) -> dict[int, float]:
    return {int(node["gate"]): float(node["energy"]) for node in response["nodes"]}


def gate_energies(self, detailed: bool = False, gpu: bool | None = None):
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
    gpu : bool | None
        Where to simulate, as in :meth:`update_entropy`: ``None`` (default)
        picks the video card when it pays off, ``True`` requires it, ``False``
        keeps the run on the CPU.

    Returns
    -------
    dict
        Keyed by integer gate id.
    """
    if not self.node:
        raise ValueError(
            "Circuit has no nodes. Run generate_overview() before gate_energies()."
        )

    response = _simulate_per_gate(_state_overview(self), gpu)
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
    return _energy_by_gate(response)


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

    if metadata["circuit_id"] != _circuit_identifier(_state_overview(self)):
        raise RuntimeError(
            "The circuit changed since entropy was saved. Re-run update_entropy(save_entropy=True)."
        )

    gate_id_int = _u32(gate_id, "gate_id")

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
            [str(_BINARY), "energy", str(gate_id_int), *partials, "--require-complete", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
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

    if (
        payload["circuit_hash"] != metadata["circuit_hash"]
        or payload["coverage"] != metadata["coverage"]
    ):
        raise RuntimeError("Saved entropy partials do not match the original simulation.")

    if not detailed:
        return float(payload["energy"])

    payload["partials"] = partials
    payload["chunks"] = metadata["chunks"]
    payload["parallel_chunks"] = metadata["parallel_chunks"]
    payload["circuit_id"] = metadata["circuit_id"]
    payload["directory"] = metadata["directory"]
    return payload
