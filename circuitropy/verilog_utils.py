"""Helpers for parsing a simple Verilog subset and computing gate metadata."""
import re
from collections.abc import Collection, Sequence
from typing import Any

_PLAIN_SIGNAL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")
_ESCAPED_SIGNAL_RE = re.compile(r"\\[^\s]+\Z")
_BINARY_CONST_RE = re.compile(r"([0-9]+)'[bB]([01xXzZ]+)\Z")
_ESCAPED_NAME_RE = re.compile(r"\\\S+")
# A range such as [0:0] or [W:W]: both ends read the same, so it is one bit wide.
_ONE_BIT_RANGE_RE = re.compile(r"\[\s*([^][:]+?)\s*:\s*\1\s*\]")
_EXPR_TOKEN_RE = re.compile(
    r"""\s*(
        ~|\&|\||\(|\)|
        \\[^\s]+|
        [A-Za-z_][A-Za-z0-9_$]*|
        [0-9]+'[bB][01xXzZ]+
    )""",
    re.VERBOSE,
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def _is_signal_name(token: str) -> bool:
    return bool(_PLAIN_SIGNAL_RE.fullmatch(token) or _ESCAPED_SIGNAL_RE.fullmatch(token))


def _is_const_token(token: str) -> bool:
    return bool(_BINARY_CONST_RE.fullmatch(token))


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


def _tokenize_expr(expr: str) -> list[str]:
    expr = expr.strip()
    if not expr:
        raise ValueError("Expression is empty")

    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        match = _EXPR_TOKEN_RE.match(expr, pos)
        if not match:
            snippet = expr[pos : pos + 20]
            raise ValueError(f"Unsupported token in expression near: {snippet!r}")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


def _top_level_binary_ops(tokens: Sequence[str]) -> list[str]:
    ops: list[str] = []
    depth = 0
    for token in tokens:
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Invalid expression syntax: unbalanced parentheses")
        elif depth == 0 and token in ("&", "|"):
            ops.append(token)

    if depth != 0:
        raise ValueError("Invalid expression syntax: unbalanced parentheses")
    return ops


def _is_outer_parenthesized(tokens: Sequence[str]) -> bool:
    if len(tokens) < 2 or tokens[0] != "(" or tokens[-1] != ")":
        return False

    depth = 0
    for idx, token in enumerate(tokens):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Invalid expression syntax: unbalanced parentheses")
            if depth == 0 and idx < len(tokens) - 1:
                return False

    if depth != 0:
        raise ValueError("Invalid expression syntax: unbalanced parentheses")
    return True


def _strip_outer_parentheses(tokens: Sequence[str]) -> list[str]:
    tokens = list(tokens)
    while _is_outer_parenthesized(tokens):
        tokens = tokens[1:-1]
    return tokens


def _parse_gate_literal_tokens(tokens: Sequence[str]) -> tuple[str, int]:
    inv = 0
    current = _strip_outer_parentheses(tokens)
    while current and current[0] == "~":
        inv ^= 1
        current = current[1:]
        current = _strip_outer_parentheses(current)

    if len(current) != 1:
        raise ValueError("Literals must be a signal name optionally prefixed by '~'")

    token = current[0]
    if _is_signal_name(token) or _is_const_token(token):
        return token, inv
    raise ValueError("Literals must be a signal name optionally prefixed by '~'")


def _collect_gate_literals(
    tokens: Sequence[str],
    op_symbol: str,
    out_literals: list[tuple[str, int]],
) -> None:
    current = _strip_outer_parentheses(tokens)
    top_ops = _top_level_binary_ops(current)
    if top_ops:
        if set(top_ops) != {op_symbol}:
            raise ValueError(
                f"Mixed operators are not supported in one assignment: expected only '{op_symbol}'"
            )

        depth = 0
        start = 0
        for idx, token in enumerate(current):
            if token == "(":
                depth += 1
            elif token == ")":
                depth -= 1
            elif depth == 0 and token == op_symbol:
                _collect_gate_literals(current[start:idx], op_symbol, out_literals)
                start = idx + 1

        _collect_gate_literals(current[start:], op_symbol, out_literals)
        return

    signal_name, inv = _parse_gate_literal_tokens(current)
    out_literals.append((signal_name, inv))


def _literal_const_value(literal: tuple[str, int]) -> int | None:
    signal_name, inv = literal
    if not _is_const_token(signal_name):
        return None
    return _parse_const_token(signal_name) ^ inv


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


def extract_gate_from_expr(
    expr: str,
    known_signals: Collection[str],
    output_signal: str,
) -> tuple[str, list[tuple[str, int]]]:
    """Read an expression as one gate, returned as ``(op, literals)``.

    Only ``&``, ``|`` and ``~`` are allowed, with ``~`` applied directly to a
    signal, and an expression has one or two literals. A single literal is a
    wire: ``x`` and ``~x`` both give op ``-``, the second one inverted.
    One-bit constants are folded away.

    ``known_signals`` is searched once per literal: pass a set or a dict, in
    declaration order if it is a dict.
    """
    tokens = _strip_outer_parentheses(_tokenize_expr(expr))

    top_ops = _top_level_binary_ops(tokens)
    gate_op = "&"
    if top_ops:
        unique_ops = set(top_ops)
        if len(unique_ops) != 1:
            raise ValueError("Gate expressions only allow '&' and '|' binary operators")
        gate_op = top_ops[0]

    literals: list[tuple[str, int]] = []
    _collect_gate_literals(tokens, gate_op, literals)

    if len(literals) not in (1, 2):
        raise ValueError(
            f"Assignments must have exactly 1 or 2 literals: {expr}"
        )

    # Fold 1-bit constants such as 1'b1.
    simplified_literal: tuple[str, int] | None = None
    simplified_const: int | None = None

    if len(literals) == 1:
        simplified_literal = literals[0]
    else:
        left_const = _literal_const_value(literals[0])
        right_const = _literal_const_value(literals[1])

        if left_const is not None and right_const is not None:
            simplified_const = left_const & right_const if gate_op == "&" else left_const | right_const
        elif left_const is not None or right_const is not None:
            const_value = left_const if left_const is not None else right_const
            other_literal = literals[1] if left_const is not None else literals[0]
            if gate_op == "&":
                if const_value == 0:
                    simplified_const = 0
                else:
                    simplified_literal = other_literal
            else:
                if const_value == 1:
                    simplified_const = 1
                else:
                    simplified_literal = other_literal

    if simplified_literal is not None:
        signal_name, inv = simplified_literal
        if _is_const_token(signal_name):
            const_value = _parse_const_token(signal_name) ^ inv
            anchor_signal = _pick_anchor_signal(known_signals, output_signal)
            return _const_to_gate(const_value, anchor_signal)
        return "-", [(signal_name, inv)]
    elif simplified_const is not None:
        anchor_signal = _pick_anchor_signal(known_signals, output_signal)
        return _const_to_gate(simplified_const, anchor_signal)

    for signal_name, _ in literals:
        if signal_name not in known_signals:
            raise ValueError(f"Unknown signal in expression: {signal_name}")
    return gate_op, literals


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
