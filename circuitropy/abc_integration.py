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
from pathlib import Path
from typing import TYPE_CHECKING, Union

from .passes import OptimizationContext, PipelineReport, measure

if TYPE_CHECKING:
    from .circuitropy import Circuitropy

_ENV_BIN = "CIRCUITROPY_ABC_BIN"
_BIN_NAMES = ("abc", "yosys-abc", "berkeley-abc")

CircuitLike = Union["Circuitropy", str, os.PathLike]


class AbcUnavailable(RuntimeError):
    """Raised when no usable ABC binary can be located."""


def locate_abc() -> Path:
    """Return the path to the ABC binary, honoring CIRCUITROPY_ABC_BIN."""

    override = os.environ.get(_ENV_BIN)
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise AbcUnavailable(
            f"{_ENV_BIN}={override!r} does not point to an executable file"
        )
    for name in _BIN_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found)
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


def _read_command(path: Path) -> str:
    if path.suffix.lower() in {".aig", ".aag"}:
        return f"read_aiger {path}"
    return f"read_verilog {path}"


def _run_abc_commands(commands: str) -> str:
    binary = locate_abc()
    completed = subprocess.run(
        [str(binary), "-c", commands],
        capture_output=True,
        text=True,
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


def _materialize_input(circuit: CircuitLike, work_dir: Path) -> Path:
    """Write a Circuitropy circuit to disk (or pass through an existing file)."""

    if isinstance(circuit, (str, os.PathLike)):
        path = Path(circuit)
        if not path.is_file():
            raise FileNotFoundError(f"Input netlist not found: {path}")
        return path
    input_path = work_dir / "input.v"
    circuit.write_verilog(str(input_path), module_name="circuitropy_abc_in")
    return input_path


def run_abc(circuit: CircuitLike, script: str) -> Circuitropy:
    """Run an ABC script over a circuit and return the optimized circuit.

    ``circuit`` may be a :class:`Circuitropy` instance or a path to a
    Verilog/AIGER file. The result is re-imported through ABC's
    ``write_verilog`` output, so it is always a structural netlist.
    """

    from .circuitropy import Circuitropy

    script = script.strip().strip(";")
    if not script:
        raise ValueError("script must contain at least one ABC command")

    with tempfile.TemporaryDirectory(prefix="circuitropy_abc_") as tmp:
        work_dir = Path(tmp)
        input_path = _materialize_input(circuit, work_dir)
        output_path = work_dir / "output.v"
        commands = (
            f"{_read_command(input_path)}; strash; {script}; write_verilog {output_path}"
        )
        _run_abc_commands(commands)
        if not output_path.is_file():
            raise RuntimeError("abc did not produce an output netlist")
        return Circuitropy(str(output_path))


def abc_trajectory(
    circuit: CircuitLike,
    script: str,
    *,
    compute_entropy: bool = False,
    entropy_chunks: int | None = 2,
    parallel_chunks: int = 2,
) -> PipelineReport:
    """Measure the circuit after each step of an ABC script.

    ABC runs once; after every ``;``-separated step the intermediate network
    is dumped and reloaded into Circuitropy for measurement. Entropy is only
    computed when ``compute_entropy=True`` (each measurement launches the
    bundled Rust simulator).
    """

    from .circuitropy import Circuitropy

    steps = [step.strip() for step in script.split(";") if step.strip()]
    if not steps:
        raise ValueError("script must contain at least one ABC command")

    context = OptimizationContext(
        compute_entropy=compute_entropy,
        entropy_chunks=entropy_chunks,
        parallel_chunks=parallel_chunks,
    )

    with tempfile.TemporaryDirectory(prefix="circuitropy_abc_") as tmp:
        work_dir = Path(tmp)
        input_path = _materialize_input(circuit, work_dir)

        commands = [_read_command(input_path), "strash"]
        step_outputs: list[Path] = []
        for index, step in enumerate(steps):
            step_output = work_dir / f"step_{index}.v"
            commands.append(step)
            commands.append(f"write_verilog {step_output}")
            step_outputs.append(step_output)
        _run_abc_commands("; ".join(commands))

        original = (
            circuit
            if not isinstance(circuit, (str, os.PathLike))
            else Circuitropy(str(input_path))
        )
        results = [measure(original, context, "original")]
        for step, step_output in zip(steps, step_outputs, strict=False):
            if not step_output.is_file():
                raise RuntimeError(f"abc did not produce output for step {step!r}")
            step_started = time.perf_counter()
            step_circuit = Circuitropy(str(step_output))
            results.append(
                measure(
                    step_circuit,
                    context,
                    step,
                    elapsed_s=time.perf_counter() - step_started,
                )
            )
        return PipelineReport(results)


__all__ = [
    "AbcUnavailable",
    "abc_available",
    "abc_trajectory",
    "locate_abc",
    "run_abc",
]
