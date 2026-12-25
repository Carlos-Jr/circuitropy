"""Extensible optimization-pass registry and pipeline.

A *pass* transforms a circuit and reports the resulting metrics. The built-in
transformations (energy-oriented, depth-oriented and majority recognition) are
exposed as passes, and external tools (e.g. ABC) or user code can register
additional ones::

    from circuitropy.passes import Pipeline, register_pass

    pipeline = Pipeline(["energy_oriented"])
    report = pipeline.run(circuit)
    print(report.format_table())

Pipelines can also be built from a reproducible configuration dict (loaded
from JSON/YAML by the caller or by :meth:`Pipeline.from_config_file`)::

    passes:
      - abc:
          script: "balance; resyn2"
      - energy_oriented
    seed: 42
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from .optimization_methods.majority import MAJORITY, check_options

if TYPE_CHECKING:
    from .circuitropy import Circuitropy


@dataclass
class OptimizationContext:
    """Shared knobs for a pipeline run.

    ``compute_entropy=False`` keeps pipeline runs cheap; enable it to record
    the entropy trajectory (each measurement runs the Rust simulator).
    ``entropy_chunks``, ``parallel_chunks`` and ``gpu`` are passed on to
    :meth:`Circuitropy.update_entropy`; by default the simulator uses the video
    card whenever that is faster. ``seed`` and ``options`` are not read by the
    built-in passes: they are there for custom ones.
    """

    seed: int | None = None
    compute_entropy: bool = False
    entropy_chunks: int | None = 2
    parallel_chunks: int = 2
    gpu: bool | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Outcome of a single pass over a circuit."""

    pass_name: str
    circuit: Circuitropy
    size: int
    depth: int
    entropy: float | None
    elapsed_s: float


@runtime_checkable
class OptimizationPass(Protocol):
    """Anything with a ``name`` and a ``run(circuit, context)`` method."""

    name: str

    def run(
        self,
        circuit: Circuitropy,
        context: OptimizationContext,
    ) -> OptimizationResult: ...


def measure(
    circuit: Circuitropy,
    context: OptimizationContext,
    pass_name: str,
    elapsed_s: float = 0.0,
) -> OptimizationResult:
    """Build an :class:`OptimizationResult` for a circuit's current state."""

    size = len(circuit.node)
    depth = max((int(node.get("level", 0)) for node in circuit.node), default=0)
    entropy: float | None = None
    if context.compute_entropy:
        entropy = circuit.update_entropy(
            chunks=context.entropy_chunks,
            parallel_chunks=context.parallel_chunks,
            gpu=context.gpu,
        )
    return OptimizationResult(
        pass_name=pass_name,
        circuit=circuit,
        size=size,
        depth=depth,
        entropy=entropy,
        elapsed_s=elapsed_s,
    )


class CircuitPass:
    """Convenience base class: subclasses implement ``transform`` only."""

    name = "circuit-pass"

    def transform(
        self,
        circuit: Circuitropy,
        context: OptimizationContext,
    ) -> Circuitropy:
        """Return the transformed circuit, leaving ``circuit`` untouched."""
        raise NotImplementedError

    def run(
        self,
        circuit: Circuitropy,
        context: OptimizationContext,
    ) -> OptimizationResult:
        started = time.perf_counter()
        transformed = self.transform(circuit, context)
        elapsed_s = time.perf_counter() - started
        return measure(transformed, context, self.name, elapsed_s)


class EnergyOrientedPass(CircuitPass):
    """Energy-oriented (EO) restructuring via ``Circuitropy.apply``."""

    name = "energy_oriented"

    def transform(self, circuit, context):
        from .apply_methods import ENERGY_ORIENTED

        return circuit.copy().apply(ENERGY_ORIENTED)


class DepthOrientedPass(CircuitPass):
    """Depth-oriented (DO) restructuring via ``Circuitropy.apply``."""

    name = "depth_oriented"

    def transform(self, circuit, context):
        from .apply_methods import DEPTH_ORIENTED

        return circuit.copy().apply(DEPTH_ORIENTED)


class MajorityPass(CircuitPass):
    """Restore majority and XOR gates via ``Circuitropy.apply``."""

    name = MAJORITY

    def __init__(self, max_inputs: int = 3, xor: bool = True, objective: str = "energy"):
        check_options(max_inputs, xor, objective)
        self.max_inputs = max_inputs
        self.xor = xor
        self.objective = objective

    def transform(self, circuit, context):
        return circuit.copy().apply(
            MAJORITY,
            max_inputs=self.max_inputs,
            xor=self.xor,
            objective=self.objective,
            gpu=context.gpu,
        )


class AbcPass(CircuitPass):
    """Run an ABC script over the circuit (requires the ``abc`` binary)."""

    name = "abc"

    def __init__(self, script: str = "balance; resyn2"):
        self.script = script
        self.name = f"abc[{script}]"

    def transform(self, circuit, context):
        from .abc_integration import run_abc

        return run_abc(circuit, self.script)


class ValidateSchemaPass(CircuitPass):
    """Fail the pipeline if the circuit no longer satisfies the schema."""

    name = "validate_schema"

    def transform(self, circuit, context):
        circuit.validate_schema()
        return circuit


PassFactory = Callable[..., OptimizationPass]

PASS_REGISTRY: dict[str, PassFactory] = {}

_ALIASES = {
    "eo": "energy_oriented",
    "energy-oriented": "energy_oriented",
    "do": "depth_oriented",
    "depth-oriented": "depth_oriented",
    "maj": "majority",
    "validate": "validate_schema",
}


def register_pass(name: str, factory: PassFactory) -> None:
    """Register a pass factory under a public name."""

    key = name.strip().lower()
    if key in PASS_REGISTRY:
        raise ValueError(f"A pass named {key!r} is already registered")
    PASS_REGISTRY[key] = factory


def get_pass(name: str, **options: Any) -> OptimizationPass:
    """Instantiate a registered pass by name, forwarding keyword options."""

    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    factory = PASS_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(sorted(PASS_REGISTRY))
        raise ValueError(f"Unknown pass {name!r}. Registered passes: {available}")
    return factory(**options)


register_pass("energy_oriented", EnergyOrientedPass)
register_pass("depth_oriented", DepthOrientedPass)
register_pass("majority", MajorityPass)
register_pass("abc", AbcPass)
register_pass("validate_schema", ValidateSchemaPass)


@dataclass
class PipelineReport:
    """Trajectory of a pipeline run, one row per step (plus the original)."""

    results: list[OptimizationResult]

    @property
    def final_circuit(self) -> Circuitropy:
        """The circuit produced by the last step."""
        return self.results[-1].circuit

    def rows(self) -> list[dict[str, Any]]:
        """One plain dict per step, ready for a DataFrame or a CSV."""
        return [
            {
                "step": result.pass_name,
                "nodes": result.size,
                "depth": result.depth,
                "entropy": result.entropy,
                "elapsed_s": result.elapsed_s,
            }
            for result in self.results
        ]

    def format_table(self, *, time_label: str = "time_s") -> str:
        """Fixed-width text table with one line per step."""
        header = f"{'step':<28} {'nodes':>8} {'depth':>7} {'entropy':>12} {time_label:>8}"
        lines = [header, "-" * len(header)]
        for result in self.results:
            entropy = f"{result.entropy:.4f}" if result.entropy is not None else "-"
            lines.append(
                f"{result.pass_name:<28} {result.size:>8} {result.depth:>7} "
                f"{entropy:>12} {result.elapsed_s:>8.3f}"
            )
        return "\n".join(lines)


class Pipeline:
    """Ordered sequence of optimization passes.

    Accepts pass instances or registered pass names. ``run`` measures the
    original circuit first, then every intermediate result, producing a
    trajectory like::

        step          nodes   depth   entropy
        original       1420      38    281.40
        abc[balance]   1431      29    279.22
        energy_oriented 1205     35    201.16
    """

    def __init__(self, passes: Sequence[OptimizationPass | str]):
        self.passes: list[OptimizationPass] = [
            get_pass(item) if isinstance(item, str) else item for item in passes
        ]

    def run(
        self,
        circuit: Circuitropy,
        context: OptimizationContext | None = None,
    ) -> PipelineReport:
        context = context or OptimizationContext()
        results = [measure(circuit, context, "original")]
        current = circuit
        for pass_ in self.passes:
            result = pass_.run(current, context)
            results.append(result)
            current = result.circuit
        return PipelineReport(results)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> tuple[Pipeline, OptimizationContext]:
        """Build a pipeline and context from a reproducible configuration dict.

        Expected shape::

            {
              "passes": ["validate_schema", {"abc": {"script": "balance; resyn2"}},
                         "energy_oriented"],
              "seed": 42,
              "compute_entropy": true,
              "entropy_chunks": 4,
              "parallel_chunks": 2,
              "gpu": null
            }

        ``gpu`` is ``true`` (always the video card), ``false`` (never) or
        ``null``/absent (whenever it is faster).
        """

        raw_passes = config.get("passes", [])
        passes: list[OptimizationPass] = []
        for item in raw_passes:
            if isinstance(item, str):
                passes.append(get_pass(item))
            elif isinstance(item, dict) and len(item) == 1:
                name, options = next(iter(item.items()))
                passes.append(get_pass(name, **(options or {})))
            else:
                raise ValueError(
                    "Each pipeline pass must be a name or a single-key mapping "
                    f"{{name: options}} (got {item!r})"
                )
        context = OptimizationContext(
            seed=config.get("seed"),
            compute_entropy=bool(config.get("compute_entropy", False)),
            entropy_chunks=config.get("entropy_chunks", 2),
            parallel_chunks=int(config.get("parallel_chunks", 2)),
            gpu=config.get("gpu"),
            options=dict(config.get("options", {})),
        )
        return cls(passes), context

    @classmethod
    def from_config_file(
        cls, path: str | os.PathLike[str]
    ) -> tuple[Pipeline, OptimizationContext]:
        """Load a pipeline configuration from a JSON or YAML file."""

        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        suffix = str(path).lower()
        if suffix.endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required for YAML pipeline configs. "
                    "Install it with: pip install pyyaml (or use a JSON config)."
                ) from exc
            config = yaml.safe_load(text)
        else:
            config = json.loads(text)
        if not isinstance(config, dict):
            raise ValueError("Pipeline config must be a mapping")
        return cls.from_config(config)


__all__ = [
    "PASS_REGISTRY",
    "AbcPass",
    "CircuitPass",
    "DepthOrientedPass",
    "EnergyOrientedPass",
    "MajorityPass",
    "OptimizationContext",
    "OptimizationPass",
    "OptimizationResult",
    "Pipeline",
    "PipelineReport",
    "ValidateSchemaPass",
    "get_pass",
    "measure",
    "register_pass",
]
