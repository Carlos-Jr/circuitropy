"""What the schema, the Verilog importer and the Verilog writer refuse."""

import copy
import itertools
import json
from pathlib import Path

import pytest

from circuitropy import Circuitropy, SchemaError, schema
from circuitropy.verilog_utils import extract_gate_from_expr, parse_signal_list


def _document() -> dict:
    """y = a & b."""
    node = {
        "id": 2,
        "fanin": [[0, 0], [1, 0]],
        "fanout": [{"input": [0, 1], "invert": [0, 0], "op": "&"}],
        "level": 1,
        "suport": [0, 1],
    }
    return {"file_name": "t.v", "pis": [0, 1], "pos": [2], "nodes": [node]}


def _changed(path: tuple, value) -> dict:
    document = _document()
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return document


NODE = ("nodes", 0)
ENTRY = (*NODE, "fanout", 0)


# -- schema ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("file_name",), 3, "file_name must be a string"),
        (("pis",), [0, True], "pis must be a list of integers"),
        (("pos",), "2", "pos must be a list of integers"),
        (("pis",), [0, 1, 1], "duplicated IDs"),
        (("pos",), [9], "pos[0] references unknown signal 9"),
        (("nodes",), {}, "nodes must be a list"),
        (NODE, 7, "nodes[0] must be an object"),
        (("nodes",), [{"id": 2}], "missing required key 'fanin'"),
        (("nodes",), [_document()["nodes"][0]] * 2, "duplicated node ID"),
        ((*NODE, "id"), 1, "collides with a primary input"),
        ((*NODE, "level"), 0, "level must be an integer >= 1"),
        ((*NODE, "fanin"), [[0], [1, 0]], "must be a [source_id, output_index] pair"),
        ((*NODE, "fanin"), [[0, 1], [1, 0]], "only expose output 0"),
        ((*NODE, "suport"), [0, 1, 2], "is not a primary input ID"),
        ((*NODE, "fanout"), ["&"], "must be an object"),
        ((*ENTRY, "op"), "NAND", "unsupported op"),
        ((*ENTRY, "input"), 0, "input and invert must be lists"),
        ((*ENTRY, "invert"), [0], "must have the same length"),
        ((*ENTRY, "input"), [0, 2], "out of range"),
    ],
)
def test_the_schema_names_the_problem(path: tuple, value, message: str) -> None:
    assert schema.collect_errors(_document()) == []

    with pytest.raises(SchemaError) as raised:
        schema.validate_document(_changed(path, value))

    assert any(message in error for error in raised.value.errors), raised.value.errors


def test_a_fanin_must_be_a_shallower_existing_output() -> None:
    document = _document()
    second = copy.deepcopy(document["nodes"][0])
    second.update(id=3, fanin=[[2, 1], [1, 0]])
    document["nodes"].append(second)

    errors = schema.collect_errors(document)

    assert any("output 1 of node 2, which has 1" in error for error in errors)
    assert any("level 1 is not greater" in error for error in errors)


@pytest.mark.parametrize(
    ("envelope", "message"),
    [
        ({"schema_version": "2"}, "schema_version must be an integer"),
        ({"schema_version": 3}, "Unsupported schema_version 3"),
        ({"schema": "something.else"}, "schema must be"),
        ({"network_type": 1}, "network_type must be a string"),
        ({"metadata": []}, "metadata must be an object"),
    ],
)
def test_a_bad_envelope(envelope: dict, message: str) -> None:
    document = dict(schema.make_document(_document()), **envelope)
    errors = schema.collect_errors(document)
    assert any(message in error for error in errors), errors
    with pytest.raises(SchemaError):
        Circuitropy.from_json(document)


@pytest.mark.parametrize(
    "text", ["[1, 2]", '{"nodes": []}', '{"schema_version": 2, "schema": "x"}']
)
def test_a_file_that_is_not_a_circuit_document(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SchemaError):
        Circuitropy.from_json(path)


def test_extract_overview_drops_the_envelope() -> None:
    assert schema.extract_overview(schema.make_document(_document())) == _document()


# -- Verilog import ----------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("", "empty"),
        ("a + b", "Unsupported token"),
        ("a[0] & b", "Unsupported token"),
        ("!a", "Unsupported token"),
        ("(a & b", "unbalanced"),
        ("a) & (b", "unbalanced"),
        ("a b", "Literals"),
        ("~&", "Literals"),
        ("()", "Literals"),
        ("a &", "Literals"),
        ("a && b", "Literals"),
        ("a || b", "Literals"),
        ("^a", "Literals"),
        ("~|a", "Literals"),
        ("&a", "Literals"),
        ("a ~ b", "Literals"),
        ("a & z", "Unknown signal"),
        ("a ^ z", "Unknown signal"),
        ("(a & z) | (a & z)", "Unknown signal"),
        ("2'b10", "Only 1-bit"),
        ("1'bx", "only 0/1"),
        ("1'b0 & a & 2'b10", "Only 1-bit"),
    ],
)
def test_unsupported_expressions(expr: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extract_gate_from_expr(expr, ["a", "b", "c"], "y")


@pytest.mark.parametrize(
    "declaration", ["input [3:0] a, b;", "output [7:0] y;", "wire signed [0:1] n;"]
)
def test_buses_are_refused_instead_of_read_as_one_bit(declaration: str) -> None:
    with pytest.raises(ValueError, match="Buses are not supported"):
        parse_signal_list(declaration)


def test_a_one_bit_range_and_qualifiers_are_accepted() -> None:
    assert parse_signal_list("input wire [0:0] a, b;") == ["a", "b"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("input a, a; output y; assign y = a;", "Duplicated primary input"),
        ("input a; output y; assign y[0] = a;", "Unsupported assignment destination"),
        ("output y; assign y = 1'b1;", "at least one existing signal"),
    ],
)
def test_unsupported_netlists(tmp_path: Path, body: str, message: str) -> None:
    netlist = tmp_path / "bad.v"
    netlist.write_text(f"module bad(y);\n{body}\nendmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Circuitropy(str(netlist))


@pytest.mark.parametrize(
    "expr",
    [
        "a & b | c",
        "(a | b) & c",
        "a ^ b & c",
        "~(a ^ b) | c",
        # Majorities of 3 with a product missing, repeated in place of
        # another, or with one polarity flipped.
        "(a & b) | (a & c)",
        "(a & b) | (a & b) | (a & c)",
        "(a & b) | (a & c) | (~b & c)",
        "(a | b) & (a | c) & (b | ~c)",
        # A majority of 5 with its last product missing.
        " | ".join("&".join(p) for p in list(itertools.combinations("abcde", 3))[:-1]),
        # A majority of 5 with one polarity flipped in one product.
        " | ".join("&".join(p) for p in itertools.combinations("abcde", 3)).replace(
            "c&d&e", "c&d&~e"
        ),
        " | ".join(f"(x{i} & y{i})" for i in range(7)),
    ],
)
def test_expressions_that_need_more_than_one_gate(expr: str) -> None:
    known = ["a", "b", "c", "d", "e"] + [f"{n}{i}" for n in "xy" for i in range(7)]
    with pytest.raises(ValueError, match=r"not a single gate.*one assign per gate"):
        extract_gate_from_expr(expr, known, "y")


def test_a_long_refused_expression_is_shortened_in_the_message() -> None:
    expr = "a & b | " * 1000 + "c"
    with pytest.raises(ValueError, match="not a single gate") as raised:
        extract_gate_from_expr(expr, ["a", "b", "c"], "y")
    assert len(str(raised.value)) < 200


# -- Verilog export ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("pis",), 0, "'pis' must be a list"),
        (("pos",), ["2"], "only integers"),
        (("pis",), [0, 0], "duplicated ids"),
        (("pis",), [0, 1, 2], "share IDs"),
        (("pos",), [9], "no source signal"),
        (("nodes",), None, "'nodes' must be a list"),
        (NODE, [], "must be an object"),
        ((*NODE, "id"), "2", "integer field 'id'"),
        (("nodes",), [_document()["nodes"][0]] * 2, "Duplicated node id"),
        ((*NODE, "fanin"), None, "'fanin' must be a list"),
        ((*NODE, "fanin"), [[0]], "invalid fanin entry"),
        ((*NODE, "fanin"), [["0", 0], [1, 0]], "non-integer fanin id"),
        ((*NODE, "fanin"), [[0, -1], [1, 0]], "invalid fanin output index"),
        ((*NODE, "fanin"), [[7, 0], [1, 0]], "unknown fanin id"),
        ((*NODE, "fanin"), [[0, 1], [1, 0]], "primary input 0 with invalid output"),
        ((*NODE, "fanout"), [], "non-empty list"),
        ((*NODE, "fanout"), [1], "invalid fanout entry"),
        ((*ENTRY, "input"), None, "'input' must be a list"),
        ((*ENTRY, "invert"), None, "'invert' must be a list"),
        ((*ENTRY, "invert"), [0], "same length"),
        ((*ENTRY, "op"), "NAND", "Unsupported node operator"),
        ((*ENTRY, "input"), [0, -1], "invalid input index"),
        ((*ENTRY, "input"), [0, 2], "references fanin index 2"),
        ((*ENTRY, "invert"), [0, 2], "invalid invert flag"),
        ((*NODE, "fanout"), [{"input": [], "invert": [], "op": "&"}], "must have inputs"),
        ((*ENTRY, "op"), "-", "exactly 1 input"),
        ((*ENTRY, "op"), "M", "odd number"),
        ((*NODE, "level"), "1", "'level' must be an integer"),
    ],
)
def test_the_writer_refuses_a_broken_circuit(
    tmp_path: Path, path: tuple, value, message: str
) -> None:
    document = json.loads(json.dumps(_changed(path, value)))
    circuit = Circuitropy()
    circuit.file_name, circuit.pi = document["file_name"], document["pis"]
    circuit.po, circuit.node = document["pos"], document["nodes"]
    output = tmp_path / "out.v"

    with pytest.raises(ValueError, match=message):
        circuit.write_verilog(str(output))
    assert not output.exists()


# -- buses -------------------------------------------------------------------


@pytest.mark.parametrize(
    "netlist",
    [
        "module m(a, y); input [3:0] a; output y; assign y = a; endmodule",
        "module m(a, y); input [N-1:0] a; output y; assign y = a; endmodule",
        "module m(a, y); input [`W:0] a; output y; assign y = a; endmodule",
        "module m(a, y); input[3:0] a; output y; assign y = a; endmodule",
        "module m(a, y); input a; output [W-1:0] y; assign y = a; endmodule",
        "module m(a, y, z); input a; output y; output[1:0] z; assign y = a; endmodule",
        "module m(a, y); input a; output y; wire [WIDTH:1] n; assign n = a; assign y = n; endmodule",
        "module m(a, b, y); input a, [1:0] b; output y; assign y = a; endmodule",
        "module m(a, y); input a [4]; output y; assign y = a; endmodule",
        "module m(a, y); input [1:0][0:0] a; output y; assign y = a; endmodule",
        "module m(input [3:0] a, output y); assign y = a; endmodule",
        "module m(input a, input [N:0] b, output y); assign y = a; endmodule",
        "module m(input a, output reg [7:0] y); assign y = a; endmodule",
    ],
)
def test_every_kind_of_bus_declaration_is_refused(tmp_path: Path, netlist: str) -> None:
    path = tmp_path / "bus.v"
    path.write_text(netlist, encoding="utf-8")
    with pytest.raises(ValueError, match="Buses are not supported"):
        Circuitropy(str(path))


@pytest.mark.parametrize("bounds", ["[0:0]", "[3:3]", "[ 0 : 0 ]", "[W-1:W-1]"])
def test_a_range_with_equal_ends_is_one_bit(tmp_path: Path, bounds: str) -> None:
    path = tmp_path / "one.v"
    path.write_text(
        f"module m(a, b, y); input {bounds} a, b; output{bounds} y; wire {bounds} n;\n"
        "assign n = a & b; assign y = n; endmodule",
        encoding="utf-8",
    )
    circuit = Circuitropy(str(path))
    assert (len(circuit.pi), len(circuit.po), len(circuit.node)) == (2, 1, 2)


def test_brackets_and_keywords_inside_escaped_names_are_not_buses(tmp_path: Path) -> None:
    path = tmp_path / "escaped.v"
    path.write_text(
        "module m(\\a[3] , \\b[1:0] , \\wire[0] , y);\n"
        "input \\a[3] , \\b[1:0] , \\wire[0] ;\noutput y;\nwire \\n[2] ;\n"
        "assign \\n[2] = \\a[3] & \\b[1:0] ;\nassign y = \\n[2] | \\wire[0] ;\nendmodule",
        encoding="utf-8",
    )
    circuit = Circuitropy(str(path))
    assert (len(circuit.pi), len(circuit.po), len(circuit.node)) == (3, 1, 2)


# -- wrong types -------------------------------------------------------------

WRONG_VALUES = [None, True, 1.5, 1.0, "1", [1], [[0]], {"a": 1}]


def _paths(value, path=()):
    """The path of every field and element below ``value``."""
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, child in items:
        yield (*path, key)
        if isinstance(child, (dict, list)):
            yield from _paths(child, (*path, key))


def _v0_document() -> dict:
    node = {"id": 2, "op": "&", "fanin": [[0, 0], [1, 1]], "level": 1, "suport": [0, 1]}
    return {"file_name": "t.v", "pis": [0, 1], "pos": [2], "nodes": [node]}


@pytest.mark.parametrize(
    "make",
    [_document, lambda: dict(schema.make_document(_document())), _v0_document],
    ids=["v1", "v2", "v0"],
)
def test_a_wrong_type_anywhere_is_a_schema_error(make) -> None:
    assert schema.collect_errors(make()) == []
    for path in _paths(make()):
        for value in WRONG_VALUES:
            document = make()
            target = document
            for key in path[:-1]:
                target = target[key]
            original = target[path[-1]]
            target[path[-1]] = copy.deepcopy(value)
            case = f"{path} = {value!r}"
            # v0 has always read true/false as the inversion flag of a fanin.
            v0_flag = (
                make is _v0_document and path[-3:-2] == ("fanin",) and path[-1] == 1
            ) and value is True

            errors = schema.collect_errors(document)
            try:
                Circuitropy.from_json(document)
            except SchemaError:
                assert errors, case
            else:
                assert not errors, case
            if type(value) is not type(original) and not v0_flag:
                assert errors, case


@pytest.mark.parametrize("document", [None, 3, [], "text"])
def test_a_document_that_is_not_an_object(document) -> None:
    assert schema.collect_errors(document) == ["Top-level JSON value must be an object"]


def test_the_writer_refuses_a_majority_too_wide_to_expand(tmp_path: Path) -> None:
    node = {
        "id": 21,
        "fanin": [[pi, 0] for pi in range(21)],
        "fanout": [{"input": list(range(21)), "invert": [0] * 21, "op": "M"}],
        "level": 1,
        "suport": list(range(21)),
    }
    document = {"file_name": "wide.v", "pis": list(range(21)), "pos": [21], "nodes": [node]}
    output = tmp_path / "wide.v"

    with pytest.raises(ValueError, match=r"Node 21 .*majority of 21 inputs.*at most 19"):
        Circuitropy.from_json(document).write_verilog(str(output))
    assert not output.exists()
