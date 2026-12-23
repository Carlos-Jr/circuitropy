from ._init_method import init_circuitropy
from .apply_methods import apply
from .circuit_json import from_json, to_json, upgrade_schema, validate_schema, write_json
from .copy_methods import copy_circuitropy, deepcopy_dunder
from .entropy_by_level import entropy_by_level, plot_entropy_by_level
from .generate_overview import generate_overview
from .overview_to_verilog import write_verilog
from .types import NodeDict
from .update_entropy import energy_in, gate_energies, incremental, update_entropy
from .visualize_dag import visualize_dag


class Circuitropy:
    """A combinational circuit and everything that can be done with it.

    Build one from a Verilog netlist with ``Circuitropy("netlist.v")``, from a
    circuit document with ``Circuitropy.from_json(...)``, or empty and fill
    ``pi``, ``po`` and ``node`` by hand.
    """

    # Attribute declarations for static type checking; values are set by
    # init_circuitropy / generate_overview / from_json.
    verilog_path: str | None
    file_name: str
    pi: list[int]
    po: list[int]
    node: list[NodeDict]
    entropy: float | None

    __init__ = init_circuitropy
    copy = copy_circuitropy
    __copy__ = copy_circuitropy
    __deepcopy__ = deepcopy_dunder
    generate_overview = generate_overview
    from_json = classmethod(from_json)
    to_json = to_json
    write_json = write_json
    validate_schema = validate_schema
    upgrade_schema = staticmethod(upgrade_schema)
    write_verilog = write_verilog
    visualize_dag = visualize_dag
    update_entropy = update_entropy
    energy_in = energy_in
    gate_energies = gate_energies
    entropy_by_level = entropy_by_level
    plot_entropy_by_level = plot_entropy_by_level
    incremental = incremental
    apply = apply
