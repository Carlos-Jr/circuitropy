#!/usr/bin/env python3
"""
Uso:
    scripts/bench_gpu.py <circuit.json> [--count N] [--repeat R] [--modes gpu,chunk,full]

Comportamento:
    1. Garante que exista um build release de circuit_sim, a menos que SIM_BIN esteja definido.
    2. Roda a mesma faixa da tabela-verdade em cada modo pedido (gpu, chunk, full).
    3. Compara as distribuições de cada repetição por porta. O modo full pode
       usar totais diferentes porque enumera o suporte local de cada porta.
    4. Imprime uma tabela com o tempo de cada modo e o speedup em relação ao chunk.

O tempo reportado é o de compute (o que o simulador imprime), não o do processo
inteiro: parsing do JSON e escrita do relatório são iguais nos dois caminhos.
Para GPU, `kernel` é só o tempo dos dispatches e `compute` inclui abrir o
device e compilar o shader — um custo fixo de ~25 ms que só importa em
varreduras curtas.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TypedDict

ALL_MODES = ("gpu", "chunk", "full")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", help="Path to the circuit JSON file")
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Vectors to sweep (default: the whole 2^n_pis truth table)",
    )
    parser.add_argument("--start", type=int, default=0, help="First vector of the sweep")
    parser.add_argument(
        "--repeat", type=int, default=1, help="Runs per mode; the fastest is reported"
    )
    parser.add_argument(
        "--modes",
        default="gpu,chunk",
        help=f"Comma-separated subset of {','.join(ALL_MODES)} (default: gpu,chunk)",
    )
    return parser.parse_args()


def build_or_find_binary(repo_root: Path) -> Path:
    sim_bin_env = os.environ.get("SIM_BIN")
    if sim_bin_env:
        sim_bin = Path(sim_bin_env).expanduser().resolve()
        if not sim_bin.is_file() or not os.access(sim_bin, os.X_OK):
            raise SystemExit(f"Simulator binary not found or not executable: {sim_bin}")
        return sim_bin

    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "--manifest-path", str(repo_root / "Cargo.toml")],
        check=True,
        cwd=repo_root,
    )
    exe = ".exe" if sys.platform == "win32" else ""
    sim_bin = repo_root / "target" / "release" / f"circuit_sim{exe}"
    if not sim_bin.is_file() or not os.access(sim_bin, os.X_OK):
        raise SystemExit(f"Simulator binary not found or not executable: {sim_bin}")
    return sim_bin


def load_metadata(json_path: Path) -> dict[str, int]:
    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {
        "pis": len(data["pis"]),
        "gates": len(data["nodes"]),
        "max_support": max((len(node["suport"]) for node in data["nodes"]), default=0),
    }


COMPUTE_RE = re.compile(r"(?:Compute|Chunk compute|GPU compute) done in ([0-9.]+)ms")
KERNEL_RE = re.compile(r"GPU kernel time ([0-9.]+)ms")


class Run(TypedDict):
    """One timed execution of a mode. `kernel_ms` is None outside GPU mode,
    which is the only one that reports a kernel time apart from `compute`."""

    compute_ms: float
    kernel_ms: float | None
    wall_ms: float
    entropy: float


def run_once(
    sim_bin: Path, json_path: Path, mode: str, start: int, count: int | None, out: Path
) -> Run:
    cmd = [str(sim_bin), str(json_path), "--mode", mode, "-o", str(out), "--json"]
    # Full mode enumerates each node's local support, so it takes no range.
    if mode != "full":
        cmd += ["--start", str(start)]
        if count is not None:
            cmd += ["--count", str(count)]

    wall = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    wall = (time.perf_counter() - wall) * 1000.0
    if proc.returncode != 0:
        raise SystemExit(f"mode {mode} failed:\n{proc.stderr}")

    compute = COMPUTE_RE.search(proc.stderr)
    kernel = KERNEL_RE.search(proc.stderr)
    return {
        "compute_ms": float(compute.group(1)) if compute else wall,
        "kernel_ms": float(kernel.group(1)) if kernel else None,
        "wall_ms": wall,
        "entropy": json.loads(proc.stdout)["total_entropy"],
    }


def same_distributions(reference: Path, candidate: Path) -> bool:
    want = json.loads(reference.read_bytes())
    got = json.loads(candidate.read_bytes())
    if want["pis"] != got["pis"] or len(want["nodes"]) != len(got["nodes"]):
        return False
    for a, b in zip(want["nodes"], got["nodes"], strict=True):
        if any(a[key] != b[key] for key in ("gate", "n_inputs", "n_outputs")):
            return False
        for key in ("input_patterns_count", "output_patterns_count"):
            x, y = a[key], b[key]
            if (
                len(x) != len(y)
                or a["total"] <= 0
                or b["total"] <= 0
                or sum(x) != a["total"]
                or sum(y) != b["total"]
                or any(p * b["total"] != q * a["total"] for p, q in zip(x, y, strict=True))
            ):
                return False
    return True


def main() -> int:
    args = parse_args()
    json_path = Path(args.json_path).expanduser().resolve()
    if not json_path.is_file():
        raise SystemExit(f"JSON file not found: {json_path}")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in ALL_MODES]
    if unknown:
        raise SystemExit(f"Unknown mode(s): {', '.join(unknown)}")
    if not modes or args.repeat < 1:
        raise SystemExit("Provide at least one mode and a positive --repeat")
    modes = list(dict.fromkeys(modes))

    meta = load_metadata(json_path)
    full_count = 1 << meta["pis"]
    count = args.count if args.count is not None else full_count - args.start
    if args.start < 0 or count <= 0 or args.start + count > full_count:
        raise SystemExit("The sweep window must be nonempty and inside the truth table")
    if "full" in modes and (args.start != 0 or count != full_count):
        raise SystemExit("Mode full can only be compared on the complete truth table")
    repo_root = Path(__file__).resolve().parent.parent
    sim_bin = build_or_find_binary(repo_root)

    print(
        f"{json_path.name}: {meta['pis']} PIs, {meta['gates']} gates, "
        f"max support {meta['max_support']}; sweeping {count} vectors from {args.start}",
        file=sys.stderr,
    )

    results: dict[str, Run] = {}
    with tempfile.TemporaryDirectory(prefix="circuit_sim_bench.") as tmp:
        reference = Path(tmp) / "reference.txt"
        candidate = Path(tmp) / "candidate.txt"
        for mode in modes:
            best: Run | None = None
            for repeat in range(1, args.repeat + 1):
                # With a nonzero start, the CLI requires the length of the
                # suffix explicitly. Leave the default for a whole sweep.
                window_count = count if args.start or args.count is not None else None
                run = run_once(sim_bin, json_path, mode, args.start, window_count, candidate)
                if not reference.exists():
                    candidate.replace(reference)
                elif not same_distributions(reference, candidate):
                    print(f"{mode}, run {repeat}: state-count distributions DIFFER", file=sys.stderr)
                    return 1
                if best is None or run["compute_ms"] < best["compute_ms"]:
                    best = run
            assert best is not None
            results[mode] = best
            print(f"  {mode}: {best['compute_ms']:.3f}ms", file=sys.stderr)

        chunk = results.get("chunk")
        baseline = chunk["compute_ms"] if chunk else None
        print()
        print(f"{'mode':<8}{'compute (ms)':>14}{'kernel (ms)':>14}{'speedup':>10}  entropy")
        for mode in modes:
            r = results[mode]
            kernel = f"{r['kernel_ms']:.3f}" if r["kernel_ms"] is not None else "-"
            speed = (
                f"{baseline / r['compute_ms']:.2f}x"
                if baseline and mode != "chunk"
                else ("1.00x" if mode == "chunk" else "-")
            )
            print(
                f"{mode:<8}{r['compute_ms']:>14.3f}{kernel:>14}{speed:>10}  {r['entropy']}"
            )
        print()
        agreement = "identical" if len(modes) * args.repeat > 1 else "n/a"
        print(f"state-count distributions across {', '.join(modes)}: {agreement}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
