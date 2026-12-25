"""Installed command-line interface for Circuitropy.

Entry point: ``circuitropy`` (declared in ``[project.scripts]``).

Subcommands
-----------
- ``analyze``    metrics (and optional entropy) of one netlist
- ``compare``    side-by-side metrics of two netlists
- ``optimize``   apply EO/DO, majority recognition, an ABC script or a pipeline config
- ``batch``      sweep a directory of netlists into a CSV report
- ``visualize``  render the circuit DAG or its energy-by-level profile
- ``doctor``     diagnose the local installation and its backends

Inputs may be Verilog netlists (``.v``/``.sv``), Circuitropy JSON circuit
documents (``.json``, any known schema version) or, when ABC is installed,
binary AIGER netlists (``.aig``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import __version__
from ._platform import build_hint
from .circuitropy import Circuitropy


def _load_circuit(path: str) -> Circuitropy:
    """Import a circuit file, picking the reader from its extension."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    if file_path.suffix.lower() == ".json":
        return Circuitropy.from_json(file_path)
    if file_path.suffix.lower() in {".aig", ".aag"}:
        from .abc_integration import read_aiger

        return read_aiger(file_path)
    return Circuitropy(str(file_path))


def _compute_entropy(circuit: Circuitropy, args: argparse.Namespace) -> float:
    return circuit.update_entropy(
        chunks=args.chunks, parallel_chunks=args.parallel_chunks, gpu=args.gpu
    )


def _metrics(circuit: Circuitropy) -> dict[str, int]:
    return {
        "inputs": len(circuit.pi),
        "outputs": len(circuit.po),
        "nodes": len(circuit.node),
        "depth": max((int(node.get("level", 0)) for node in circuit.node), default=0),
    }


def _write_output(circuit: Circuitropy, output: str) -> None:
    suffix = Path(output).suffix.lower()
    if suffix == ".json":
        circuit.to_json(output)
    elif suffix in {".v", ".sv"}:
        circuit.write_verilog(output)
    else:
        raise ValueError(f"Unsupported output extension {suffix!r} (use .json, .v or .sv)")


# ---------------------------------------------------------------- analyze

def cmd_analyze(args: argparse.Namespace) -> int:
    circuit = _load_circuit(args.input)
    metrics = _metrics(circuit)
    entropy = None
    if args.entropy:
        started = time.perf_counter()
        entropy = _compute_entropy(circuit, args)
        elapsed = time.perf_counter() - started

    if args.json:
        payload = {"file": args.input, **metrics}
        if entropy is not None:
            payload["entropy"] = entropy
        print(json.dumps(payload, indent=2))
    else:
        print(f"file:    {args.input}")
        for key, value in metrics.items():
            print(f"{key + ':':<9}{value}")
        if entropy is not None:
            print(f"entropy: {entropy:.6f} bits  ({elapsed:.3f}s)")
    if args.output:
        _write_output(circuit, args.output)
        # Keep stdout parseable under --json.
        print(f"written: {args.output}", file=sys.stderr if args.json else sys.stdout)
    return 0


# ---------------------------------------------------------------- compare

def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    for path in (args.original, args.optimized):
        circuit = _load_circuit(path)
        metrics = _metrics(circuit)
        entropy = None
        if args.entropy:
            entropy = _compute_entropy(circuit, args)
        rows.append((Path(path).name, metrics, entropy))

    header = f"{'circuit':<32} {'nodes':>8} {'depth':>7} {'inputs':>7} {'outputs':>8}"
    if args.entropy:
        header += f" {'entropy':>12}"
    print(header)
    print("-" * len(header))
    for name, metrics, entropy in rows:
        line = (
            f"{name:<32} {metrics['nodes']:>8} {metrics['depth']:>7} "
            f"{metrics['inputs']:>7} {metrics['outputs']:>8}"
        )
        if args.entropy:
            line += f" {entropy:>12.4f}"
        print(line)

    (_, m0, e0), (_, m1, e1) = rows
    def _delta(before: float, after: float) -> str:
        if before == 0:
            return "n/a"
        return f"{100.0 * (after - before) / before:+.2f}%"

    print()
    print(f"nodes: {_delta(m0['nodes'], m1['nodes'])}   depth: {_delta(m0['depth'], m1['depth'])}", end="")
    if args.entropy and e0 is not None and e1 is not None:
        print(f"   entropy: {_delta(e0, e1)}")
    else:
        print()
    return 0


# ---------------------------------------------------------------- optimize

def cmd_optimize(args: argparse.Namespace) -> int:
    from .passes import OptimizationContext, Pipeline

    if args.backend == "abc" and not args.pipeline:
        from .abc_integration import abc_trajectory

        report = abc_trajectory(
            args.input if Path(args.input).suffix.lower() == ".aig" else _load_circuit(args.input),
            args.script or "balance; rewrite; balance",
            compute_entropy=args.entropy,
            entropy_chunks=args.chunks,
            parallel_chunks=args.parallel_chunks,
            gpu=args.gpu,
        )
    else:
        circuit = _load_circuit(args.input)
        if args.pipeline:
            pipeline, context = Pipeline.from_config_file(args.pipeline)
            context.compute_entropy = context.compute_entropy or args.entropy
            if args.gpu is not None:
                context.gpu = args.gpu
        else:
            pipeline = Pipeline([args.method])
            context = OptimizationContext(
                compute_entropy=args.entropy,
                entropy_chunks=args.chunks,
                parallel_chunks=args.parallel_chunks,
                gpu=args.gpu,
            )
        report = pipeline.run(circuit, context)

    time_label = "import_s" if args.backend == "abc" and not args.pipeline else "time_s"
    print(report.format_table(time_label=time_label))
    if args.output:
        _write_output(report.final_circuit, args.output)
        print(f"written: {args.output}")
    return 0


# ---------------------------------------------------------------- batch

def _find_netlists(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".v", ".sv"}
    )


def _batch_methods(args: argparse.Namespace) -> list[tuple[str, str | None]]:
    from .apply_methods import DEPTH_ORIENTED, ENERGY_ORIENTED

    methods: list[tuple[str, str | None]] = [("original", None)]
    if args.original_only:
        return methods
    run_all = not args.energy_oriented and not args.depth_oriented
    if args.energy_oriented or run_all:
        methods.append(("eo", ENERGY_ORIENTED))
    if args.depth_oriented or run_all:
        methods.append(("do", DEPTH_ORIENTED))
    return methods


def cmd_batch(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    images_dir = (
        Path(args.images_dir).expanduser().resolve() if args.images_dir else None
    )

    if not input_dir.is_dir():
        print(f"Directory not found: {input_dir}", file=sys.stderr)
        return 1
    if args.chunks <= 0 or args.parallel_chunks <= 0:
        print("--chunks and --parallel-chunks must be positive integers.", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if images_dir is not None:
        images_dir.mkdir(parents=True, exist_ok=True)

    netlists = _find_netlists(input_dir)
    methods = _batch_methods(args)

    print(f"input_dir={input_dir}")
    print(f"output={output_path}")
    print(f"methods={','.join(label for label, _ in methods)}")
    print(f"total_files={len(netlists)}")
    if not netlists:
        print("No Verilog files found.")
        return 0

    ok_count = 0
    error_count = 0
    total_started = time.perf_counter()

    with output_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "file",
                "method",
                "size",
                "depth",
                "energy",
                "entropy_time_s",
                "image_path",
            ],
        )
        writer.writeheader()
        out.flush()

        for netlist in netlists:
            relative = netlist.relative_to(input_dir)
            try:
                circuit = Circuitropy(str(netlist))
            except Exception as exc:
                print(
                    f"ERROR\t{relative}\tload\t{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                error_count += 1
                continue

            for label, method in methods:
                started = time.perf_counter()
                try:
                    variant = (
                        circuit.copy().apply(method) if method is not None else circuit
                    )
                    metrics = _metrics(variant)
                    entropy_started = time.perf_counter()
                    energy = _compute_entropy(variant, args)
                    entropy_time_s = time.perf_counter() - entropy_started
                    image_path = ""
                    if images_dir is not None:
                        png_path = (
                            images_dir / relative.parent / f"{relative.stem}_{label}.png"
                        )
                        png_path.parent.mkdir(parents=True, exist_ok=True)
                        variant.visualize_dag(
                            str(png_path), orientation=args.image_orientation
                        )
                        image_path = str(png_path)
                    writer.writerow(
                        {
                            "file": str(relative),
                            "method": label,
                            "size": metrics["nodes"],
                            "depth": metrics["depth"],
                            "energy": energy,
                            "entropy_time_s": f"{entropy_time_s:.3f}",
                            "image_path": image_path,
                        }
                    )
                    out.flush()
                    elapsed_s = time.perf_counter() - started
                    print(
                        f"OK\t{relative}\t{label}"
                        f"\tsize={metrics['nodes']}\tdepth={metrics['depth']}"
                        f"\tenergy={energy:.6f}\telapsed_s={elapsed_s:.3f}"
                    )
                    ok_count += 1
                except Exception as exc:
                    print(
                        f"ERROR\t{relative}\t{label}\t{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    error_count += 1

    total_elapsed = time.perf_counter() - total_started
    print(f"done\tok={ok_count}\terrors={error_count}\ttotal_elapsed_s={total_elapsed:.3f}")
    return 0 if error_count == 0 else 2


# ---------------------------------------------------------------- visualize

def cmd_visualize(args: argparse.Namespace) -> int:
    circuit = _load_circuit(args.input)
    output = args.output or f"{Path(args.input).stem}_{args.metric}.png"

    if args.metric == "dag":
        circuit.visualize_dag(
            output,
            orientation=args.orientation,
            level_window=args.level_window,
        )
    else:  # energy
        circuit.plot_entropy_by_level(
            output,
            level_window=args.level_window,
            gpu=args.gpu,
        )
    print(f"written: {output}")
    return 0


# ---------------------------------------------------------------- doctor

def _doctor_line(status: str, label: str, detail: str = "") -> None:
    symbol = {"ok": "✓", "warn": "!", "fail": "✗", "skip": "-"}[status]
    line = f"[{symbol}] {label}"
    if detail:
        line += f": {detail}"
    print(line)


def _doctor_gpu(iron_binary: Path) -> None:
    """Report the video card the simulator would use. Not having one is fine."""
    try:
        listing = subprocess.run(
            [str(iron_binary), "devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _doctor_line("warn", "GPU (optional)", str(exc))
        return
    adapters = [
        line.strip()
        for line in listing.stdout.splitlines()
        if line.lstrip().startswith("[")
    ]
    # The simulator only picks a software adapter by itself as a last resort.
    hardware = [line for line in adapters if "· Cpu ·" not in line]
    if hardware:
        _doctor_line("ok", "GPU (optional)", hardware[0].split("] ", 1)[1])
    else:
        _doctor_line("skip", "GPU (optional)", "no usable adapter, simulating on the CPU")


def cmd_doctor(args: argparse.Namespace) -> int:
    failures = 0

    print(f"circuitropy {__version__} — environment diagnosis\n")

    _doctor_line("ok", "Python", f"{platform.python_version()} ({sys.executable})")
    _doctor_line(
        "ok", "Platform", f"{platform.system()} {platform.release()} / {platform.machine()}"
    )

    # Native SIMD capabilities (informational; relevant for -C target-cpu=native builds)
    flags = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("flags"):
                flags = line
                break
        native = [f for f in ("avx2", "avx512f", "bmi2") if f in flags]
        _doctor_line("ok", "CPU SIMD", ", ".join(native) if native else "none detected")
    else:
        _doctor_line("skip", "CPU SIMD", "unavailable on this platform")

    # Temp directory
    try:
        with tempfile.NamedTemporaryFile(prefix="circuitropy_doctor_") as handle:
            handle.write(b"ok")
        _doctor_line("ok", "Temp directory", tempfile.gettempdir())
    except OSError as exc:
        _doctor_line("fail", "Temp directory", str(exc))
        failures += 1

    # EO/DO backend
    from .optimization_methods.eo_do_rs_bridge import (
        RustBinaryUnavailable,
        locate_binary,
    )

    backend_env = os.environ.get("CIRCUITROPY_EODO_BACKEND", "auto")
    try:
        eodo_bin = locate_binary()
        _doctor_line("ok", "eo_do_rs binary", str(eodo_bin))
        selected = "rust" if backend_env in {"auto", "rust"} else "python"
    except RustBinaryUnavailable as exc:
        if backend_env == "rust":
            _doctor_line("fail", "eo_do_rs binary", str(exc).splitlines()[0])
            failures += 1
        else:
            _doctor_line("warn", "eo_do_rs binary", "not built (Python fallback will be used)")
        selected = "python"
    _doctor_line("ok", "EO/DO backend", f"{selected} (CIRCUITROPY_EODO_BACKEND={backend_env})")

    # Entropy simulator
    from .iron_server import _BINARY as iron_binary

    iron_available = iron_binary.is_file() and os.access(iron_binary, os.X_OK)
    if iron_available:
        _doctor_line("ok", "circuit_sim binary", str(iron_binary))
        _doctor_gpu(iron_binary)
    else:
        _doctor_line(
            "fail",
            "circuit_sim binary",
            f"not found at {iron_binary}. {build_hint('iron_circuit_sim')}",
        )
        failures += 1

    # Optional external tools
    from .abc_integration import AbcUnavailable, locate_abc

    try:
        abc_bin = locate_abc()
        _doctor_line("ok", "ABC (optional)", str(abc_bin))
    except AbcUnavailable:
        _doctor_line("skip", "ABC (optional)", "not found on PATH")

    yosys = shutil.which("yosys")
    _doctor_line("ok" if yosys else "skip", "Yosys (optional)", yosys or "not found on PATH")

    try:
        import aigverse  # type: ignore[import-not-found]

        _doctor_line("ok", "aigverse (optional)", getattr(aigverse, "__version__", "installed"))
    except ImportError:
        _doctor_line("skip", "aigverse (optional)", "not installed")

    try:
        import matplotlib

        _doctor_line("ok", "matplotlib (viz extra)", matplotlib.__version__)
    except ImportError:
        _doctor_line("skip", "matplotlib (viz extra)", "not installed (pip install circuitropy[viz])")

    # End-to-end smoke test on a minimal circuit
    try:
        with tempfile.TemporaryDirectory(prefix="circuitropy_doctor_") as tmp:
            netlist = Path(tmp) / "half_adder.v"
            netlist.write_text(
                "module half_adder(a, b, s, c);\n"
                "    input a, b;\n"
                "    output s, c;\n"
                "    wire n1, n2;\n"
                "    assign c = a & b;\n"
                "    assign n1 = a & ~b;\n"
                "    assign n2 = ~a & b;\n"
                "    assign s = n1 | n2;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            circuit = Circuitropy(str(netlist))
            circuit.validate_schema()
            detail = f"{len(circuit.node)} nodes parsed and validated"
            if iron_available:
                entropy = circuit.update_entropy(chunks=None)
                detail += f", entropy={entropy:.4f} bits"
            _doctor_line("ok", "Minimal circuit run", detail)
    except Exception as exc:
        _doctor_line("fail", "Minimal circuit run", f"{type(exc).__name__}: {exc}")
        failures += 1

    print()
    if failures:
        print(f"{failures} problem(s) found.")
        return 1
    print("No problems found.")
    return 0


# ---------------------------------------------------------------- parser

def _add_gpu_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Always / never simulate on the video card "
        "(default: whenever it is faster; results are identical).",
    )


def _add_entropy_options(parser: argparse.ArgumentParser, default: bool) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--entropy",
        dest="entropy",
        action="store_true",
        default=default,
        help="Compute Shannon entropy (runs the bundled Rust simulator).",
    )
    group.add_argument(
        "--no-entropy",
        dest="entropy",
        action="store_false",
        help="Skip entropy computation.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=2,
        help="Number of simulation chunks (default: 2).",
    )
    parser.add_argument(
        "--parallel-chunks",
        type=int,
        default=2,
        help="Chunks simulated concurrently (default: 2).",
    )
    _add_gpu_option(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="circuitropy",
        description="Analyze, optimize and visualize combinational circuits "
        "with Landauer-entropy metrics.",
    )
    parser.add_argument("--version", action="version", version=f"circuitropy {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze", help="Show metrics (and optional entropy) of one netlist."
    )
    analyze.add_argument("input", help="Verilog (.v/.sv), circuit JSON or AIGER (.aig, needs ABC) file.")
    analyze.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    analyze.add_argument("-o", "--output", help="Also export the circuit (.json/.v).")
    _add_entropy_options(analyze, default=True)
    analyze.set_defaults(func=cmd_analyze)

    compare = subparsers.add_parser(
        "compare", help="Compare metrics of two netlists side by side."
    )
    compare.add_argument("original")
    compare.add_argument("optimized")
    _add_entropy_options(compare, default=True)
    compare.set_defaults(func=cmd_compare)

    optimize = subparsers.add_parser(
        "optimize", help="Optimize a netlist with EO/DO, majority, ABC or a pipeline config."
    )
    optimize.add_argument("input")
    optimize.add_argument(
        "--method",
        choices=("eo", "do", "energy_oriented", "depth_oriented", "majority", "maj"),
        default="eo",
        help="Built-in method (default: eo).",
    )
    optimize.add_argument(
        "--backend",
        choices=("builtin", "abc"),
        default="builtin",
        help="Optimization backend (default: builtin).",
    )
    optimize.add_argument(
        "--script",
        help='ABC script for --backend abc (e.g. "balance; rewrite; balance").',
    )
    optimize.add_argument(
        "--pipeline",
        help="JSON/YAML pipeline configuration file (overrides --method/--backend).",
    )
    optimize.add_argument("-o", "--output", help="Write the optimized circuit (.json/.v).")
    _add_entropy_options(optimize, default=False)
    optimize.set_defaults(func=cmd_optimize)

    batch = subparsers.add_parser(
        "batch", help="Sweep a directory of netlists into a CSV report."
    )
    batch.add_argument("input_dir")
    batch.add_argument("-o", "--output", default="entropy_results.csv")
    batch.add_argument("--chunks", type=int, default=2)
    batch.add_argument("--parallel-chunks", dest="parallel_chunks", type=int, default=2)
    batch.add_argument("--energy-oriented", action="store_true")
    batch.add_argument("--depth-oriented", action="store_true")
    batch.add_argument("--original-only", "--no-transforms", action="store_true")
    batch.add_argument("--images-dir", default=None)
    batch.add_argument(
        "--image-orientation", choices=("horizontal", "vertical"), default="horizontal"
    )
    _add_gpu_option(batch)
    batch.set_defaults(func=cmd_batch)

    visualize = subparsers.add_parser(
        "visualize", help="Render the DAG or the energy-by-level profile."
    )
    visualize.add_argument("input")
    visualize.add_argument("-o", "--output", help="Output image (default: <input>_<metric>.png).")
    visualize.add_argument(
        "--metric",
        choices=("dag", "energy"),
        default="dag",
        help="dag: circuit structure; energy: entropy-loss profile by level.",
    )
    visualize.add_argument(
        "--orientation", choices=("horizontal", "vertical"), default="horizontal"
    )
    visualize.add_argument(
        "--level-window",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Restrict rendering to a level range.",
    )
    _add_gpu_option(visualize)
    visualize.set_defaults(func=cmd_visualize)

    doctor = subparsers.add_parser(
        "doctor", help="Diagnose the installation, backends and optional tools."
    )
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Redirected Windows output cannot encode ✓/✗.
        sys.stdout.reconfigure(errors="replace")
    try:
        return int(args.func(args))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
