from .apply_methods import apply
from .copy_methods import copy_circuitropy, deepcopy_dunder
from ._init_method import init_circuitropy
from .generate_overview import generate_overview, write_json
from .overview_to_verilog import write_verilog
from .update_entropy import energy_in, gate_energies, update_entropy
from .visualize_dag import visualize_dag


class Circuitropy:
    __init__ = init_circuitropy
    copy = copy_circuitropy
    __copy__ = copy_circuitropy
    __deepcopy__ = deepcopy_dunder
    generate_overview = generate_overview
    write_json = write_json
    write_verilog = write_verilog
    visualize_dag = visualize_dag
    update_entropy = update_entropy
    energy_in = energy_in
    gate_energies = gate_energies
    apply = apply
