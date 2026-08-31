#!/usr/bin/env python3
"""
Uso:
    scripts/bench_gpu.py <circuit.json> [--count N] [--repeat R] [--modes gpu,chunk,full]

Comportamento:
    1. Garante que exista um build release de circuit_sim, a menos que SIM_BIN esteja definido.
    2. Roda a mesma faixa da tabela-verdade em cada modo pedido (gpu, chunk, full).
    3. Compara os relatórios de contagens byte a byte: o modo GPU só é considerado
       válido se produzir exatamente o mesmo arquivo que a CPU.
    4. Imprime uma tabela com o tempo de cada modo e o speedup em relação ao chunk.

O tempo reportado é o de compute (o que o simulador imprime), não o do processo
inteiro: parsing do JSON e escrita do relatório são iguais nos dois caminhos.
Para GPU, `kernel` é só o tempo dos dispatches e `compute` inclui abrir o
device e compilar o shader — um custo fixo de ~100 ms que só importa em
varreduras curtas.
"""

from __future__ import annotations

import argparse
import filecmp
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
    sim_bin = repo_root / "target" / "release" / "circuit_sim"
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
ENTROPY_RE = re.compile(r"total_circuit_entropy\s*=\s*([0-9.+-eE]+)")


class Run(TypedDict):
    """One timed execution of a mode. `kernel_ms` is None outside GPU mode,
    which is the only one that reports a kernel time apart from `compute`."""

    compute_ms: float
    kernel_ms: float | None
    wall_ms: float
    entropy: str


def run_once(
    sim_bin: Path, json_path: Path, mode: str, start: int, count: int | None, out: Path
) -> Run:
    cmd = [str(sim_bin), str(json_path), "--mode", mode, "-o", str(out)]
    # Full mode enumerates each node's local support, so it takes no range.
    if mode != "full":
        cmd += ["--start", str(start)]
        if count is not None:
            cmd += ["--count", str(count)]

    wall = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = (time.perf_counter() - wall) * 1000.0
    if proc.returncode != 0:
        raise SystemExit(f"mode {mode} failed:\n{proc.stderr}")

    compute = COMPUTE_RE.search(proc.stderr)
    kernel = KERNEL_RE.search(proc.stderr)
    entropy = ENTROPY_RE.search(proc.stdout)
    return {
        "compute_ms": float(compute.group(1)) if compute else wall,
        "kernel_ms": float(kernel.group(1)) if kernel else None,
        "wall_ms": wall,
        "entropy": entropy.group(1) if entropy else "?",
    }


def main() -> int:
    args = parse_args()
    json_path = Path(args.json_path).expanduser().resolve()
    if not json_path.is_file():
        raise SystemExit(f"JSON file not found: {json_path}")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in ALL_MODES]
    if unknown:
        raise SystemExit(f"Unknown mode(s): {', '.join(unknown)}")

    repo_root = Path(__file__).resolve().parent.parent
    sim_bin = build_or_find_binary(repo_root)
    meta = load_metadata(json_path)
    count = args.count if args.count is not None else 1 << meta["pis"]

    print(
        f"{json_path.name}: {meta['pis']} PIs, {meta['gates']} gates, "
        f"max support {meta['max_support']}; sweeping {count} vectors from {args.start}",
        file=sys.stderr,
    )

    results: dict[str, Run] = {}
    reports: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="circuit_sim_bench.") as tmp:
        for mode in modes:
            out = Path(tmp) / f"counts_{mode}.txt"
            best: Run | None = None
            for _ in range(max(1, args.repeat)):
                run = run_once(sim_bin, json_path, mode, args.start, args.count, out)
                if best is None or run["compute_ms"] < best["compute_ms"]:
                    best = run
            assert best is not None
            results[mode] = best
            reports[mode] = out
            print(f"  {mode}: {best['compute_ms']:.3f}ms", file=sys.stderr)

        # Identical counts are the whole point: a faster wrong answer is no answer.
        # Full mode counts over each node's local support, so its totals differ by
        # construction and it is only compared when it is the sole CPU reference.
        comparable = [m for m in modes if m != "full"]
        agreement = "n/a"
        if len(comparable) > 1:
            base = comparable[0]
            same = all(
                filecmp.cmp(reports[base], reports[m], shallow=False)
                for m in comparable[1:]
            )
            agreement = "identical" if same else "DIFFERENT"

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
        print(f"state-count reports across {', '.join(comparable)}: {agreement}")
        if agreement == "DIFFERENT":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
