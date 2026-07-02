"""Persistent circuit_sim server client (JSONL over stdin/stdout).

Keeps one `circuit_sim serve` process alive and sends circuits to it as JSON
lines, avoiding the per-call cost of spawning a process, writing a temporary
overview file and parsing a text report. Intended for repeated entropy
evaluations (e.g. synthesis loops); results are identical to the subprocess
path.
"""

import json
import os
import subprocess
import threading
from pathlib import Path

_BINARY = Path(__file__).parent / "iron_circuit_sim" / "target" / "release" / "circuit_sim"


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
                "Run: cd iron_circuit_sim && cargo build --release"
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
        try:
            self.close()
        except Exception:
            pass

    # -- requests ------------------------------------------------------

    def _request_locked(self, payload):
        proc = self._proc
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
                "the `serve` command, rebuild it: cd iron_circuit_sim && cargo build --release"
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

        The response always carries ``total_entropy`` and ``n_nodes``; with
        ``per_gate=True`` it also carries ``nodes`` with per-gate entropies
        and energies. ``mode="auto"`` runs full when max support ≤ 25 and a
        whole-table chunk sweep otherwise.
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
