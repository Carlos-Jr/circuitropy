"""Integration with the ABC logic-synthesis tool (Berkeley abc).

ABC is an optional external dependency. The binary is located via the
``CIRCUITROPY_ABC_BIN`` environment variable or by searching ``PATH`` for
``abc``/``yosys-abc``/``berkeley-abc``.

Typical usage::

    import circuitropy as tb

    circuit = tb.Circuitropy("circuit.v")
    optimized = tb.run_abc(circuit, "balance; rewrite; balance")

    report = tb.abc_trajectory(circuit, "balance; rewrite", compute_entropy=True)
    print(report.format_table())

The trajectory runs ABC once, dumping an intermediate netlist after each
script step, then reloads every intermediate into Circuitropy to measure
node count, depth and (optionally) entropy — producing tables like::

    step        nodes    depth    entropy
    original     1420       38     281.40
    balance      1431       29     279.22
    rewrite      1205       31     254.87
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Union

from .passes import OptimizationContext, PipelineReport, measure

if TYPE_CHECKING:
    from .circuitropy import Circuitropy

_ENV_BIN = "CIRCUITROPY_ABC_BIN"
_BIN_NAMES = ("abc", "yosys-abc", "berkeley-abc")

# Aliases as ABC's own abc.rc defines them. Builds such as yosys-abc come without
# that file, so they are expanded here.
_SCRIPT_ALIASES = {
    "resyn": "balance; rewrite; rewrite -z; balance; rewrite -z; balance",
    "resyn2": (
        "balance; rewrite; refactor; balance; rewrite; rewrite -z; "
        "balance; refactor -z; rewrite -z; balance"
    ),
}

CircuitLike = Union["Circuitropy", str, os.PathLike]


class AbcUnavailable(RuntimeError):
    """Raised when no usable ABC binary can be located."""


def locate_abc() -> Path:
    """Return the path to the ABC binary, honoring CIRCUITROPY_ABC_BIN."""

    override = os.environ.get(_ENV_BIN)
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise AbcUnavailable(
            f"{_ENV_BIN}={override!r} does not point to an executable file"
        )
    for name in _BIN_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    raise AbcUnavailable(
        "ABC binary not found. Install Berkeley abc (or yosys-abc) and make it "
        f"available on PATH, or set {_ENV_BIN}=/path/to/abc."
    )


def abc_available() -> bool:
    """Return True when an ABC binary can be located."""

    try:
        locate_abc()
    except AbcUnavailable:
        return False
    return True


def _script_steps(script: str) -> list[str]:
    """Split a script at its semicolons."""

    steps = [step.strip() for step in script.split(";") if step.strip()]
    if not steps:
        raise ValueError("script must contain at least one ABC command")
    return steps


def _run_abc_commands(commands: Sequence[str], work_dir: Path) -> str:
    """Run ABC commands inside ``work_dir`` and return what it printed.

    File names in the commands are relative to ``work_dir``: ABC splits its
    command line on spaces, so a full path could break it.
    """
    binary = locate_abc()
    completed = subprocess.run(
        [
            str(binary),
            "-c",
            "; ".join(_SCRIPT_ALIASES.get(command, command) for command in commands),
        ],
        cwd=work_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    if completed.returncode != 0:
        raise RuntimeError(f"abc failed (exit {completed.returncode}):\n{output}")
    # ABC often exits 0 while printing an error line; surface those too.
    for line in output.splitlines():
        if line.strip().lower().startswith(("error", "cannot", "** cmd error")):
            raise RuntimeError(f"abc reported an error:\n{output}")
    return output


def _materialize_input(circuit: CircuitLike, work_dir: Path) -> tuple[str, str]:
    """Put the input in ``work_dir``.

    Returns the ABC command that reads it and the circuit's file name.
    """

    if not isinstance(circuit, (str, os.PathLike)):
        circuit.write_verilog(str(work_dir / "circuit.v"), module_name="circuitropy_abc_in")
        return "read_verilog circuit.v", circuit.file_name

    path = Path(circuit)
    if not path.is_file():
        raise FileNotFoundError(f"Input netlist not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".aag":
        raise ValueError(
            f"ABC does not read ASCII AIGER ({path.name}); convert it with: "
            "aigtoaig in.aag out.aig"
        )
    if suffix == ".aig":
        shutil.copyfile(path, work_dir / "circuit.aig")
        return "read_aiger circuit.aig", path.name
    shutil.copyfile(path, work_dir / "circuit.v")
    return "read_verilog circuit.v", path.name


def _load_result(path: Path, file_name: str) -> Circuitropy:
    """Import a netlist written by ABC under the name of the original circuit."""

    from .circuitropy import Circuitropy

    if not path.is_file():
        raise RuntimeError("abc did not produce an output netlist")
    circuit = Circuitropy(str(path))
    circuit.file_name = file_name
    # The netlist lives in a temporary directory.
    circuit.verilog_path = None
    return circuit


def read_aiger(path: str | os.PathLike[str]) -> Circuitropy:
    """Import an ASCII or binary AIGER netlist through the simulator's parser."""
    from .circuitropy import Circuitropy
    from .iron_server import IronSimServer, shared_server

    request = {"cmd": "overview", "circuit_file": str(Path(path).resolve())}
    if os.environ.get("CIRCUITROPY_NO_SERVER"):
        with IronSimServer() as server:
            response = server.request(request)
    else:
        response = shared_server().request(request)
    return Circuitropy.from_json(response["circuit"])


def run_abc(circuit: CircuitLike, script: str) -> Circuitropy:
    """Run an ABC script over a circuit and return the optimized circuit.

    ``circuit`` may be a :class:`Circuitropy` instance or a path to a
    Verilog or binary AIGER (``.aig``) file. The result is re-imported through
    ABC's ``write_verilog`` output, so it is always a structural netlist.
    """

    steps = _script_steps(script)
    with tempfile.TemporaryDirectory(prefix="circuitropy_abc_") as tmp:
        work_dir = Path(tmp)
        read_command, file_name = _materialize_input(circuit, work_dir)
        _run_abc_commands(
            [read_command, "strash", *steps, "write_verilog output.v"], work_dir
        )
        return _load_result(work_dir / "output.v", file_name)


def abc_trajectory(
    circuit: CircuitLike,
    script: str,
    *,
    compute_entropy: bool = False,
    entropy_chunks: int | None = 2,
    parallel_chunks: int = 2,
    gpu: bool | None = None,
) -> PipelineReport:
    """Measure the circuit after each step of an ABC script.

    ABC runs once; after every ``;``-separated step the intermediate network
    is dumped and reloaded into Circuitropy for measurement. Entropy is only
    computed when ``compute_entropy=True`` (each measurement runs the bundled
    Rust simulator), with ``entropy_chunks``, ``parallel_chunks`` and ``gpu``
    passed on to :meth:`Circuitropy.update_entropy`.
    Each step's ``elapsed_s`` measures the reimport of its netlist.

    ``circuit`` is a :class:`Circuitropy` instance or a file, as in
    :func:`run_abc`. The original binary AIGER graph is measured through the
    native importer before comparing it with the networks produced by ABC.
    """

    steps = _script_steps(script)
    context = OptimizationContext(
        compute_entropy=compute_entropy,
        entropy_chunks=entropy_chunks,
        parallel_chunks=parallel_chunks,
        gpu=gpu,
    )

    with tempfile.TemporaryDirectory(prefix="circuitropy_abc_") as tmp:
        work_dir = Path(tmp)
        read_command, file_name = _materialize_input(circuit, work_dir)

        commands = [read_command]
        commands.append("strash")
        for index, step in enumerate(steps):
            commands += [step, f"write_verilog step_{index}.v"]
        _run_abc_commands(commands, work_dir)

        if read_command.startswith("read_aiger"):
            original = read_aiger(work_dir / "circuit.aig")
            original.file_name = file_name
        elif isinstance(circuit, (str, os.PathLike)):
            original = _load_result(work_dir / "circuit.v", file_name)
        else:
            original = circuit
        results = [measure(original, context, "original")]
        for index, step in enumerate(steps):
            step_started = time.perf_counter()
            step_circuit = _load_result(work_dir / f"step_{index}.v", file_name)
            elapsed_s = time.perf_counter() - step_started
            results.append(measure(step_circuit, context, step, elapsed_s))
        return PipelineReport(results)


__all__ = [
    "AbcUnavailable",
    "abc_available",
    "abc_trajectory",
    "locate_abc",
    "read_aiger",
    "run_abc",
]
