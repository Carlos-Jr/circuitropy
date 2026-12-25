"""Persistent circuit_sim server client (JSONL over stdin/stdout).

Keeps one `circuit_sim serve` process alive and sends circuits to it as JSON
lines, avoiding the per-call cost of spawning a process, writing a temporary
overview file and parsing a text report. Intended for repeated entropy
evaluations (e.g. synthesis loops); results are identical to the subprocess
path.
"""

import contextlib
import json
import os
import subprocess
import threading
from operator import index
from pathlib import Path

from ._platform import binary_path, build_hint

_BINARY = binary_path("circuit_sim", "iron_circuit_sim")


class IronSimError(RuntimeError):
    """Raised when the circuit_sim server reports or suffers an error."""


class IronSimServer:
    """Client for a long-lived ``circuit_sim serve`` process.

    Thread-safe: requests are serialized through a lock. The process is
    started lazily on the first request and restarted automatically if it
    died. Use as a context manager or call :meth:`close` to stop it.
    """

    def __init__(self, binary=None, threads=None, show_progress=False):
        self._binary = str(binary or _BINARY)
        self._threads = threads
        self._show_progress = show_progress
        self._proc = None
        self._lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------

    def _ensure_started_locked(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if not Path(self._binary).exists():
            raise FileNotFoundError(
                f"circuit_sim binary not found at {self._binary}. "
                f"{build_hint('iron_circuit_sim')}"
            )
        env = None
        if self._threads is not None:
            env = {**os.environ, "RAYON_NUM_THREADS": str(self._threads)}
        self._proc = subprocess.Popen(
            [self._binary, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None if self._show_progress else subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=env,
        )
        response = self._request_locked({"cmd": "ping"})
        if not response.get("pong"):
            self._kill_locked()
            raise IronSimError(f"unexpected handshake from circuit_sim serve: {response}")

    def _kill_locked(self):
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._proc = None

    def close(self):
        """Stop the server process (it restarts on the next request)."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = None
                return
            try:
                self._proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
                self._proc = None
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self._kill_locked()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()

    # -- requests ------------------------------------------------------

    def _request_locked(self, payload):
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._kill_locked()
            raise IronSimError(f"circuit_sim server pipe failed: {exc}") from exc
        if not line:
            self._kill_locked()
            raise IronSimError(
                "circuit_sim server exited unexpectedly. If the binary predates "
                f"the `serve` command, it is outdated. {build_hint('iron_circuit_sim')}"
            )
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            self._kill_locked()
            raise IronSimError(f"invalid response from circuit_sim serve: {line!r}") from exc
        if not response.get("ok"):
            raise IronSimError(response.get("error", f"unknown server error: {response}"))
        return response

    def request(self, payload):
        """Send one command and return its response, raising IronSimError on failure."""
        with self._lock:
            self._ensure_started_locked()
            return self._request_locked(payload)

    def simulate(
        self,
        overview,
        mode="auto",
        start=None,
        count=None,
        block_size=None,
        per_gate=False,
        force_memory=False,
    ):
        """Simulate an overview dict; returns the server response dict.

        The response always carries ``total_entropy``, ``n_nodes`` and
        ``backend``, the mode that really ran (``full``, ``chunk`` or
        ``gpu``); with ``per_gate=True`` it also carries ``nodes`` with
        per-gate entropies and energies. The entropies are bit-identical in
        every mode, so ``mode`` only decides what does the work:

        - ``"auto"`` (default) → the fastest of the three for this circuit,
          by estimated cost. The video card is opened once and kept open, so
          a server that has already used it picks it more readily. Falls back
          to the CPU when there is no card or it fails.
        - ``"cpu"`` → like ``auto``, without the video card.
        - ``"gpu"`` → the whole table on the video card; an error if no
          adapter can run it.
        - ``"full"`` / ``"chunk"`` → each gate over its own support / the
          whole table, both on the CPU.
        """
        payload = {"cmd": "sim", "circuit": overview, "mode": mode, "per_gate": per_gate}
        if start is not None:
            payload["start"] = int(start)
        if count is not None:
            payload["count"] = int(count)
        if block_size is not None:
            payload["block_size"] = int(block_size)
        if force_memory:
            payload["force_memory"] = True
        return self.request(payload)


_shared_lock = threading.Lock()
_shared_server = None


def shared_server() -> IronSimServer:
    """Process-wide lazily started server, shared by all Circuitropy objects."""
    global _shared_server
    with _shared_lock:
        if _shared_server is None:
            _shared_server = IronSimServer()
        return _shared_server


def _u32(value, field):
    try:
        if isinstance(value, bool):
            raise TypeError
        number = index(value)
    except TypeError as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if not 0 <= number <= 0xFFFF_FFFF:
        raise ValueError(f"{field} must be an unsigned 32-bit integer")
    return number


def _normalize_fanin(fanin):
    """Accept ``[src, ...]`` or ``[(src, out_idx), ...]``; bare ids mean output 0."""
    normalized = []
    for ref in fanin:
        if not isinstance(ref, (list, tuple)):
            normalized.append([_u32(ref, "fanin source"), 0])
        else:
            if len(ref) not in (1, 2):
                raise ValueError("fanin must contain a source and optional output index")
            normalized.append([
                _u32(ref[0], "fanin source"),
                _u32(ref[1], "fanin output index") if len(ref) == 2 else 0,
            ])
    return normalized


def _normalize_fanout(fanout):
    """Accept fanout dicts (``{"op","input","invert"?}``) or ``(op, input, invert?)`` tuples."""
    normalized = []
    for spec in fanout:
        if isinstance(spec, dict):
            op = spec["op"]
            inputs = list(spec["input"])
            invert = list(spec.get("invert") or [])
        else:
            op, inputs, *rest = spec
            inputs = list(inputs)
            invert = list(rest[0]) if rest else []
        if not invert:
            invert = [0] * len(inputs)
        flags = [_u32(v, "invert flag") for v in invert]
        if any(flag > 1 for flag in flags):
            raise ValueError("invert flags must be 0 or 1")
        normalized.append({
            "op": op, "input": [_u32(i, "fanout input index") for i in inputs], "invert": flags
        })
    return normalized


class IronIncremental:
    """Incremental entropy oracle backed by a dedicated ``circuit_sim serve``.

    Keeps global truth tables and per-gate histograms cached inside the server
    process; each edit re-simulates only the edited gate and its transitive
    fanout, so entropy stays exact after every ``add_gate``/``replace_gate``/
    ``remove_gate`` at a per-edit cost independent of the circuit size outside
    the affected cone. Limited to circuits with at most 24 primary inputs.

    Each instance owns its server process (sessions hold state, so they are
    not shared). Use as a context manager or call :meth:`close`.

    Example
    -------
    >>> inc = IronIncremental(pis=[1, 2, 3])
    >>> inc.add_gate(10, [1, 2], [("&", [0, 1])])["energy"]
    1.188721875540867
    >>> inc.replace_gate(10, [1, 2], [("|", [0, 1])])["total_entropy"]
    1.188721875540867
    """

    def __init__(self, pis=None, pos=None, binary=None, threads=None):
        self._srv = IronSimServer(binary=binary, threads=threads)
        if pis is not None:
            self.init(pis, pos or [])

    @classmethod
    def from_overview(cls, overview, binary=None, threads=None):
        """Start a session preloaded with an existing overview dict."""
        inc = cls(binary=binary, threads=threads)
        inc.load(overview)
        return inc

    # -- session ---------------------------------------------------------

    def init(self, pis, pos=()):
        """Start an empty session over the given primary inputs."""
        return self._srv.request(
            {
                "cmd": "inc_init",
                "pis": [_u32(p, "PI") for p in pis],
                "pos": [_u32(p, "PO") for p in pos],
            }
        )

    def load(self, overview):
        """Start a session from an overview dict (simulates it once)."""
        return self._srv.request({"cmd": "inc_load", "circuit": overview})

    # -- edits -------------------------------------------------------------

    def add_gate(self, gate_id, fanin, fanout):
        """Add a gate; returns ``{"energy", "total_entropy", "recomputed", ...}``."""
        return self._srv.request(
            {
                "cmd": "inc_add",
                "id": _u32(gate_id, "gate_id"),
                "fanin": _normalize_fanin(fanin),
                "fanout": _normalize_fanout(fanout),
            }
        )

    def replace_gate(self, gate_id, fanin, fanout):
        """Replace a gate's definition; recomputes its transitive fanout."""
        return self._srv.request(
            {
                "cmd": "inc_replace",
                "id": _u32(gate_id, "gate_id"),
                "fanin": _normalize_fanin(fanin),
                "fanout": _normalize_fanout(fanout),
            }
        )

    def remove_gate(self, gate_id):
        """Remove an unused gate (rejected while anything still reads it)."""
        return self._srv.request({"cmd": "inc_remove", "id": _u32(gate_id, "gate_id")})

    def set_pos(self, pos):
        """Declare the primary outputs, by gate or PI id."""
        return self._srv.request({"cmd": "inc_set_pos", "pos": [_u32(p, "PO") for p in pos]})

    # -- queries -----------------------------------------------------------

    def total_entropy(self) -> float:
        """Total entropy of the current circuit, in bits."""
        return float(self._srv.request({"cmd": "inc_total"})["total_entropy"])

    def energy(self, gate_id) -> float:
        """Energy ``H(inputs) - H(outputs)`` of one gate, in bits."""
        return float(self._srv.request({"cmd": "inc_energy", "id": _u32(gate_id, "gate_id")})["energy"])

    def energies(self) -> dict:
        """Energy of every gate, keyed by gate id."""
        response = self._srv.request({"cmd": "inc_energies"})
        return {int(n["gate"]): float(n["energy"]) for n in response["nodes"]}

    def check(self) -> bool:
        """Re-simulate from scratch inside the server and compare exactly."""
        return bool(self._srv.request({"cmd": "inc_check"})["consistent"])

    def overview(self, file_name="incremental") -> dict:
        """Export the current circuit as an overview dict (valid input JSON)."""
        return self._srv.request({"cmd": "inc_overview", "file_name": file_name})["circuit"]

    # -- lifecycle -----------------------------------------------------------

    def close(self):
        """Stop the session's server process; the session is lost."""
        self._srv.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
