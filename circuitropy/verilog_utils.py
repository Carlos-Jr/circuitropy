"""Helpers for parsing a simple Verilog subset and computing gate metadata."""
import re
from collections import Counter
from collections.abc import Collection, Sequence
from itertools import combinations
from math import comb
from string import ascii_letters
from typing import Any

_PLAIN_SIGNAL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")
_ESCAPED_SIGNAL_RE = re.compile(r"\\[^\s]+\Z")
_BINARY_CONST_RE = re.compile(r"([0-9]+)'[bB]([01xXzZ]+)\Z")
_ESCAPED_NAME_RE = re.compile(r"\\\S+")
_MODULE_TOKEN_RE = re.compile(r'\\\S+|"[^"\n]*"|(?<![\w$])(?:endmodule|module)(?![\w$])')
# A range such as [0:0] or [W:W]: both ends read the same, so it is one bit wide.
_ONE_BIT_RANGE_RE = re.compile(r"\[\s*([^][:]+?)\s*:\s*\1\s*\]")
# The final \S catches whatever is not a token, so that it can be reported.
_EXPR_TOKEN_RE = re.compile(
    r"\~\^|\^\~|[~&|^()]|\\\S+|[A-Za-z_][A-Za-z0-9_$]*|[0-9]+'[bB][01xXzZ]+|\S"
)
_NAME_START = frozenset(ascii_letters + "_")
# Widest truth table built to find the gate an expression computes.
_MAX_TABLE_SIGNALS = 12


def _strip_comments(text: str) -> str:
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def _is_signal_name(token: str) -> bool:
    return bool(_PLAIN_SIGNAL_RE.fullmatch(token) or _ESCAPED_SIGNAL_RE.fullmatch(token))


def _parse_const_token(token: str) -> int:
    match = _BINARY_CONST_RE.fullmatch(token)
    if not match:
        raise ValueError(f"Unsupported constant literal: {token}")
    width = int(match.group(1))
    bits = match.group(2).lower()
    if width != 1 or len(bits) != 1:
        raise ValueError(f"Only 1-bit binary constants are supported: {token}")
    if bits not in ("0", "1"):
        raise ValueError(f"Unsupported constant value (only 0/1): {token}")
    return int(bits)


def parse_signal_list(decl_line: str) -> list[str]:
    """Return the names in a declaration: ``input pi0, pi1;`` gives ``['pi0', 'pi1']``.

    The list may span several lines before the ``;``. Buses and arrays are
    refused: only a range with two identical ends, such as ``[0:0]``, is read.
    """
    decl_line = decl_line.strip()
    # Brackets inside an escaped name such as \a[3] are part of the name.
    plain = _ESCAPED_NAME_RE.sub("", decl_line)
    if "[" in _ONE_BIT_RANGE_RE.sub("", plain):
        raise ValueError(f"Buses are not supported: {' '.join(decl_line.split())}")
    decl_line = re.sub(r"^(input|output|wire)\b", "", decl_line).strip()
    decl_line = decl_line.rstrip(" ;")
    names = [s.strip() for s in decl_line.replace("\n", " ").split(",")]

    out: list[str] = []
    for name in names:
        if not name:
            continue
        cleaned = name
        # Drop the qualifiers commonly found in port and wire declarations.
        while True:
            updated = re.sub(r"^(wire|reg|logic|signed|unsigned)\b\s*", "", cleaned)
            if updated == cleaned:
                break
            cleaned = updated.strip()
        cleaned = re.sub(r"^\[[^\]]+\]\s*", "", cleaned).strip()
        if " " in cleaned:
            cleaned = cleaned.split()[-1]
        if cleaned:
            out.append(cleaned)
    return out


def _declared(text: str, keyword: str) -> list[str]:
    """Names in every ``keyword`` declaration of ``text``.

    A declaration ends at ``;``, or in an ANSI port header such as
    ``(input a, b, output y)`` at ``)`` or at the next direction.
    """
    # The keyword may touch its range, as in input[3:0], but it is not one when
    # it is part of a name such as \wire[0].
    start = rf"(?<![^\s();,]){keyword}(?=[\s\[\\])"
    next_direction = r"(?<![^\s,])(?:input|output|inout)(?=[\s\[\\])"
    # Escaped names are taken whole: they may hold ")" or ";".
    body = rf"(?:(?!{next_direction})(?:\\\S+|[^;)\\]))+"
    names: list[str] = []
    for match in re.finditer(rf"{start}({body})", text):
        names.extend(parse_signal_list(f"{keyword} {match.group(1)};"))
    return names


def parse_verilog(text: str):
    """Parse the supported Verilog subset.

    Only ``input``, ``output`` and ``wire`` declarations and
    ``assign <dest> = <expr>;`` statements are read; anything else in the text
    is ignored. Returns ``(inputs, outputs, wires, assigns)``, with ``assigns``
    a list of ``(dest, expr)`` pairs.
    """
    text = _strip_comments(text)

    boundaries = [
        match for match in _MODULE_TOKEN_RE.finditer(text)
        if match[0] in ("module", "endmodule")
    ]
    if boundaries:
        if [match[0] for match in boundaries] != ["module", "endmodule"]:
            raise ValueError("Expected one flat Verilog module with a matching endmodule")
        text = text[boundaries[0].end():boundaries[1].start()]

    inputs = _declared(text, "input")
    outputs = _declared(text, "output")
    wires = _declared(text, "wire")

    assigns: list[tuple[str, str]] = []
    for m_a in re.finditer(r"\bassign\b\s+(.+?)\s*=\s*([^;]+);", text, re.MULTILINE | re.DOTALL):
        dest = m_a.group(1).strip()
        expr = m_a.group(2).strip()
        if not _is_signal_name(dest):
            raise ValueError(f"Unsupported assignment destination: {dest}")
        assigns.append((dest, expr))

    return inputs, outputs, wires, assigns


# A parsed expression is a tree of (kind, inv, payload) tuples. The kind is "&",
# "|" or "^" with the operands as payload, _SIGNAL with the name as payload, or
# _CONSTANT with the value in place of inv.
_SIGNAL = "signal"
_CONSTANT = "constant"
_Tree = tuple[str, int, Any]
_Literal = tuple[str, int]


def _shorten(expr: str) -> str:
    text = " ".join(expr.split())
    return text if len(text) <= 80 else f"{text[:77]}..."


def _syntax_error(expr: str) -> ValueError:
    return ValueError(
        "Invalid expression syntax: Literals must be signal names or 1-bit constants, "
        f"optionally prefixed by '~', joined by '&', '^', '~^' or '|': {_shorten(expr)!r}"
    )


def _negate(tree: _Tree) -> _Tree:
    kind, inv, payload = tree
    return kind, inv ^ 1, payload


def _combine(op: str, operands: list[_Tree], inv: int = 0) -> _Tree:
    """Apply ``op`` to the operands, folding the constants among them."""
    if len(operands) > 1:
        kept = [tree for tree in operands if tree[0] != _CONSTANT]
        if len(kept) < len(operands):
            values = [tree[1] for tree in operands if tree[0] == _CONSTANT]
            if op == "^":
                inv ^= sum(values) & 1
            else:
                absorbing = int(op == "|")
                if absorbing in values:
                    return _CONSTANT, absorbing ^ inv, None
                if not kept:
                    return _CONSTANT, absorbing ^ 1 ^ inv, None
            if not kept:
                return _CONSTANT, inv, None
            operands = kept
    if len(operands) == 1:
        return _negate(operands[0]) if inv else operands[0]
    return op, inv, operands


def _parse_expr(expr: str) -> tuple[_Tree, bool]:
    """Parse an expression with Verilog precedence, without recursion.

    Returns the tree and whether it was written as more than one gate of up to
    two literals, which is when an unknown signal may be hidden by folding.
    """
    tokens = _EXPR_TOKEN_RE.findall(expr)
    if not tokens:
        raise ValueError("Expression is empty")

    # Operands collected at each precedence level of the innermost parentheses.
    ors: list[_Tree] = []
    xors: list[_Tree] = []
    ands: list[_Tree] = []
    xnor = 0  # parity of the '~^' operators in xors
    outer: list[tuple[list[_Tree], list[_Tree], list[_Tree], int, int]] = []
    inv = 0  # pending '~'
    want_operand = True
    leaves = 0
    has_xor = False

    for token in tokens:
        if want_operand:
            if token == "~":
                inv ^= 1
            elif token == "(":
                outer.append((ors, xors, ands, xnor, inv))
                ors, xors, ands, xnor, inv = [], [], [], 0, 0
            else:
                if token[0] in _NAME_START or (token[0] == "\\" and len(token) > 1):
                    ands.append((_SIGNAL, inv, token))
                elif _BINARY_CONST_RE.fullmatch(token):
                    ands.append((_CONSTANT, _parse_const_token(token) ^ inv, None))
                elif token in ("&", "|", "^", ")", "~^", "^~"):
                    raise _syntax_error(expr)
                else:
                    raise ValueError(f"Unsupported token in expression: {token!r}")
                inv = 0
                leaves += 1
                want_operand = False
        elif token == "&":
            want_operand = True
        elif token in ("^", "~^", "^~"):
            has_xor = True
            xors.append(_combine("&", ands))
            ands = []
            xnor ^= token != "^"
            want_operand = True
        elif token == "|":
            xors.append(_combine("&", ands))
            ors.append(_combine("^", xors, xnor))
            ands, xors, xnor = [], [], 0
            want_operand = True
        elif token == ")":
            if not outer:
                raise ValueError("Invalid expression syntax: unbalanced parentheses")
            xors.append(_combine("&", ands))
            ors.append(_combine("^", xors, xnor))
            group = _combine("|", ors)
            ors, xors, ands, xnor, negated = outer.pop()
            ands.append(_negate(group) if negated else group)
        elif token == "(" or token == "~" or token[0] in _NAME_START or token[0] in "\\0123456789":
            raise _syntax_error(expr)
        else:
            raise ValueError(f"Unsupported token in expression: {token!r}")

    if outer:
        raise ValueError("Invalid expression syntax: unbalanced parentheses")
    if want_operand:
        raise _syntax_error(expr)
    xors.append(_combine("&", ands))
    ors.append(_combine("^", xors, xnor))
    return _combine("|", ors), has_xor or leaves > 2


def _flatten(tree: _Tree) -> tuple[Any, list[list[Any]], dict[str, None]]:
    """Push the inversions down to the literals and merge nested equal gates.

    Returns the root, which is a ``(name, inv)`` literal or an ``[op, operands]``
    list, every such list with parents before children, and the signal names in
    the order written. Inverting an XOR inverts its first operand.
    """
    top: list[Any] = []
    gates: list[list[Any]] = []
    names: dict[str, None] = {}
    stack: list[tuple[_Tree, int, list[Any], str]] = [(tree, 0, top, "")]
    while stack:
        (kind, inv, payload), outer_inv, siblings, parent_op = stack.pop()
        inv ^= outer_inv
        if kind == _SIGNAL:
            siblings.append((payload, inv))
            names[payload] = None
            continue
        op = kind
        if inv and op != "^":
            op = "|" if op == "&" else "&"
        if op != parent_op:
            gate: list[Any] = [op, []]
            siblings.append(gate)
            gates.append(gate)
            siblings = gate[1]
        first = payload[0]
        rest_inv = 0 if kind == "^" else inv
        # Reversed, so that the operands come off the stack in the order written.
        stack.extend((child, rest_inv, siblings, op) for child in reversed(payload[1:]))
        stack.append((first, inv, siblings, op))
    return top[0], gates, names


def _is_flat(gate: list[Any]) -> bool:
    return all(type(operand) is tuple for operand in gate[1])


def _majority_operands(root: list[Any]) -> list[_Literal] | None:
    """Operands of a majority written as a sum of products, or ``None``.

    That is an OR of every AND of ``t`` out of ``2t - 1`` operands, as
    :func:`~circuitropy.overview_to_verilog.write_verilog` writes it, or the
    dual AND of sums. An operand may be listed more than once.
    """
    op, terms = root
    inner = {"|": "&", "&": "|"}.get(op)
    if inner is None or type(terms[0]) is tuple:
        return None
    size = len(terms[0][1])
    width = 2 * size - 1
    if not all(
        type(term) is list and term[0] == inner and len(term[1]) == size and _is_flat(term)
        for term in terms
    ):
        return None
    # The first test keeps comb() small when the terms are long and few.
    if len(terms) < width or len(terms) != comb(width, size):
        return None

    per_operand = comb(width - 1, size - 1)
    operands: list[_Literal] = []
    index: dict[_Literal, int] = {}
    for literal, count in Counter(lit for term in terms for lit in term[1]).items():
        times, rest = divmod(count, per_operand)
        if rest:
            return None
        index[literal] = len(operands)
        operands.extend([literal] * times)

    written = sorted(tuple(sorted([index[lit] for lit in term[1]])) for term in terms)
    expected = sorted(combinations([index[lit] for lit in operands], size))
    return operands if written == expected else None


def _truth_table(gates: list[list[Any]], variables: dict[str, int], full: int) -> int:
    """Value of the first gate, one bit per input vector."""
    values: dict[int, int] = {}
    for gate in reversed(gates):
        op, operands = gate
        value = full if op == "&" else 0
        for operand in operands:
            if type(operand) is tuple:
                name, inv = operand
                bits = variables[name] ^ full if inv else variables[name]
            else:
                bits = values[id(operand)]
            if op == "&":
                value &= bits
            elif op == "|":
                value |= bits
            else:
                value ^= bits
        values[id(gate)] = value
    return values[id(gates[0])]


def _cube_literals(table: int, variables: dict[str, int], full: int) -> list[_Literal] | None:
    """Literals whose AND is ``table``, or ``None``."""
    literals: list[_Literal] = []
    product = full
    for name, mask in variables.items():
        if not table & mask:
            literals.append((name, 1))
            product &= mask ^ full
        elif not table & (mask ^ full):
            literals.append((name, 0))
            product &= mask
        else:
            return None
    return literals if product == table else None


def _majority_literals(table: int, variables: dict[str, int], full: int) -> list[_Literal] | None:
    """Literals whose majority is ``table``, or ``None``."""
    if len(variables) % 2 == 0:
        return None
    threshold = len(variables) // 2 + 1
    # at_least[k] marks the vectors where k or more literals are true.
    at_least = [full] + [0] * threshold
    literals: list[_Literal] = []
    for name, mask in variables.items():
        low = table & (mask ^ full)
        # mask & -mask is its first set bit, at the distance between cofactors.
        high = (table & mask) >> ((mask & -mask).bit_length() - 1)
        if not low & ~high:
            inv = 0
        elif not high & ~low:
            inv = 1
        else:
            return None
        literals.append((name, inv))
        bits = mask ^ full if inv else mask
        for k in range(threshold, 0, -1):
            at_least[k] |= at_least[k - 1] & bits
    return literals if at_least[threshold] == table else None


def _gate_of_function(
    gates: list[list[Any]], names: Collection[str]
) -> tuple[str, list[_Literal]] | int | None:
    """The gate computing the expression, its value if constant, or ``None``."""
    size = 1 << len(names)
    full = (1 << size) - 1
    variables = {
        name: full ^ full // ((1 << (1 << i)) + 1) for i, name in enumerate(names)
    }
    table = _truth_table(gates, variables, full)
    support = {
        name: mask
        for i, (name, mask) in enumerate(variables.items())
        if (table & mask) >> (1 << i) != table & (mask ^ full)
    }

    if not support:
        return int(table == full)
    if len(support) == 1:
        ((name, mask),) = support.items()
        return "-", [(name, int(table != mask))]
    literals = _cube_literals(table, support, full)
    if literals is not None:
        return "&", literals
    literals = _cube_literals(table ^ full, support, full)
    if literals is not None:
        return "|", [(name, inv ^ 1) for name, inv in literals]
    parity = 0
    for mask in support.values():
        parity ^= mask
    if table in (parity, parity ^ full):
        literals = [(name, 0) for name in support]
        literals[0] = (literals[0][0], int(table != parity))
        return "^", literals
    literals = _majority_literals(table, support, full)
    if literals is not None:
        return "M", literals
    return None


def _pick_anchor_signal(known_signals: Collection[str], output_signal: str) -> str:
    """First known signal other than the output being defined.

    The schema has no constant operator, so constants are written as
    ``x & ~x`` or ``x | ~x`` over an arbitrary existing signal.
    """
    for signal_name in known_signals:
        if signal_name != output_signal and _is_signal_name(signal_name):
            return signal_name
    raise ValueError(
        "Cannot represent a constant assignment without at least one existing signal"
    )


def _const_to_gate(value: int, anchor_signal: str) -> tuple[str, list[tuple[str, int]]]:
    if value not in (0, 1):
        raise ValueError(f"Invalid constant bit value: {value}")
    if value == 1:
        return "|", [(anchor_signal, 0), (anchor_signal, 1)]
    return "&", [(anchor_signal, 0), (anchor_signal, 1)]


def _check_known(names: Collection[str], known_signals: Collection[str]) -> None:
    for name in names:
        if name not in known_signals:
            raise ValueError(f"Unknown signal in expression: {name}")


def extract_gate_from_expr(
    expr: str,
    known_signals: Collection[str],
    output_signal: str,
) -> tuple[str, list[tuple[str, int]]]:
    """Read an expression as one gate, returned as ``(op, literals)``.

    Expressions use ``~``, ``&``, ``^``, ``~^``, ``|``, parentheses, signal
    names and 1-bit constants, with Verilog precedence. Constants are folded
    away. What is left must compute a single gate: a wire or a constant, or an
    AND, OR, XOR or majority of signals, each possibly inverted. It is read as
    written when it is one operator over literals or a majority as a sum of
    products, and by its truth table otherwise, over at most 12 signals.

    A single literal is a wire: ``x`` and ``~x`` both give op ``-``, the second
    one inverted.

    ``known_signals`` is searched once per literal: pass a set or a dict, in
    declaration order if it is a dict.
    """
    tree, check_all = _parse_expr(expr)

    if tree[0] == _CONSTANT:
        return _const_to_gate(tree[1], _pick_anchor_signal(known_signals, output_signal))
    if tree[0] == _SIGNAL:
        if check_all:
            _check_known((tree[2],), known_signals)
        return "-", [(tree[2], tree[1])]

    root, gates, names = _flatten(tree)
    _check_known(names, known_signals)
    if _is_flat(root):
        return root[0], root[1]
    operands = _majority_operands(root)
    if operands is not None:
        return "M", operands

    gate = None
    if len(names) <= _MAX_TABLE_SIGNALS:
        gate = _gate_of_function(gates, names)
    if gate is None:
        raise ValueError(
            f"Expression is not a single gate: {_shorten(expr)!r}. "
            "Split it into one assign per gate."
        )
    if isinstance(gate, int):
        return _const_to_gate(gate, _pick_anchor_signal(known_signals, output_signal))
    return gate


def build_gates(
    assigns: Sequence[tuple[str, str]],
    known_signals: Collection[str],
) -> list[dict[str, Any]]:
    """Turn each assignment into a gate dict.

    ``output`` and ``op`` describe the gate, ``fanin`` its ``(signal, inverted)``
    literals, and ``signal_inputs`` the distinct signals among them.
    """
    gates: list[dict[str, Any]] = []
    for dest, expr in assigns:
        gate_op, fanin = extract_gate_from_expr(expr, known_signals, output_signal=dest)
        gates.append(
            {
                "output": dest,
                "op": gate_op,
                "fanin": fanin,
                "signal_inputs": list(dict.fromkeys(name for name, _ in fanin)),
            }
        )
    return gates


def order_gates(gates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the gates with every gate after the ones it reads.

    Raises if they form a loop: only combinational circuits are supported.
    """
    gate_by_output = {gate["output"]: gate for gate in gates}
    missing = {
        output: sum(name in gate_by_output for name in gate["signal_inputs"])
        for output, gate in gate_by_output.items()
    }
    readers: dict[str, list[str]] = {output: [] for output in gate_by_output}
    for output, gate in gate_by_output.items():
        for name in gate["signal_inputs"]:
            if name in readers:
                readers[name].append(output)

    ordered = [output for output, count in missing.items() if count == 0]
    # The list grows while it is walked: each gate releases its readers.
    for output in ordered:
        for reader in readers[output]:
            missing[reader] -= 1
            if missing[reader] == 0:
                ordered.append(reader)

    if len(ordered) < len(gate_by_output):
        looped = next(output for output, count in missing.items() if count > 0)
        raise ValueError(f"The netlist has a combinational loop involving '{looped}'")
    return [gate_by_output[output] for output in ordered]


def load_verilog(verilog_path: str):
    """Parse a Verilog file; see :func:`parse_verilog`."""
    with open(verilog_path, encoding="utf-8") as f:
        text = f.read()
    return parse_verilog(text)
