//! Objetivo: ler netlists AIGER (`.aig` binario e `.aag` ASCII) como `Circuit`.
//! Entradas: bytes de um arquivo AIGER combinacional (sem latches).
//! Saidas: o mesmo `Circuit` que o overview JSON produz, mais o hash do arquivo.
//!
//! An AIG is a special case of the overview schema: every gate is a two-input
//! `&` whose inversions live on the fanin edges, which is exactly what a
//! `FanoutEntry`'s `invert` flags encode. So the translation is structural, not
//! a re-synthesis — one AIGER AND gate becomes one node, and the entropy the
//! simulator reports is the entropy of the AIG as written.
//!
//! Two things AIGER expresses with literals have no literal-level counterpart
//! in the schema and become explicit (zero-energy) nodes:
//!
//! - a **negated output**, because `pos` lists node ids and carries no
//!   polarity: it becomes a `-` wire with `invert = 1`, a bijection, so
//!   `H(X) = H(Y)` and it adds 0 bits;
//! - a **constant output**, because the schema has no constant op: it is
//!   lowered to `anchor & ~anchor` (or `anchor | ~anchor`) the same way the
//!   Verilog front end lowers `assign po = 1'b0`. Such a node reads nothing, so
//!   `H(X) = H(Y) = 0`.
//!
//! Constants *inside* the netlist are folded instead of materialized
//! (`x & 0 = 0`, `x & 1 = x`), so a constant operand never drags an anchor PI
//! into the `suport` of everything downstream.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::circuit::{
    ensure, fanin_joint_map, fnv1a_hash, validate_circuit, Circuit, FanoutEntry, Gate, Op,
};

/// Largest maximum-variable-index this reader accepts. A header is read before
/// any of the data it describes, so this is what keeps a corrupt or hostile
/// `M` from turning into a multi-gigabyte index allocation. 2^26 variables is
/// already far past what the simulator could enumerate.
const MAX_VARS: u32 = 1 << 26;

/// True when `data` is an AIGER netlist. Both formats start with their magic
/// followed by the header numbers, so the first four bytes settle it.
pub fn is_aiger(data: &[u8]) -> bool {
    data.starts_with(b"aig ") || data.starts_with(b"aag ")
}

/// Parse an AIGER netlist into a `Circuit` and the hash of the file bytes.
///
/// The hash plays the same role as for JSON input: binary partials record it,
/// and `merge` refuses to combine partials from different circuits.
pub fn parse_aiger(data: &[u8]) -> Result<(Circuit, u64), String> {
    let circuit_hash = fnv1a_hash(data);

    let mut cursor = Cursor::new(data);
    let header = parse_header(cursor.line("header")?)?;
    header.check_declared_sizes(cursor.remaining())?;

    let netlist = if header.binary {
        read_binary(&mut cursor, &header)?
    } else {
        read_ascii(&mut cursor, &header)?
    };

    let circuit = build(netlist)?;
    validate_circuit(&circuit)?;
    Ok((circuit, circuit_hash))
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

struct Header {
    binary: bool,
    max_var: u32,
    n_inputs: u32,
    n_latches: u32,
    n_outputs: u32,
    n_ands: u32,
}

fn parse_header(line: &[u8]) -> Result<Header, String> {
    let text = std::str::from_utf8(line)
        .map_err(|_| String::from("AIGER header line is not valid ASCII"))?;
    let mut fields = text.split_whitespace();

    let binary = match fields.next().unwrap_or("") {
        "aig" => true,
        "aag" => false,
        other => {
            return Err(format!(
                "AIGER header starts with '{}'; expected 'aig' (binary) or 'aag' (ASCII)",
                other
            ))
        }
    };

    let mut numbers: Vec<u32> = Vec::with_capacity(9);
    for field in fields {
        numbers.push(field.parse::<u32>().map_err(|_| {
            format!("AIGER header field '{}' is not a 32-bit number", field)
        })?);
    }
    ensure!(
        numbers.len() >= 5,
        "AIGER header must list M I L O A; found {} numbers",
        numbers.len()
    );
    ensure!(
        numbers.len() <= 9,
        "AIGER header has {} numbers; at most 9 are defined (M I L O A B C J F)",
        numbers.len()
    );

    // AIGER 1.9 appends B (bad states), C (invariant constraints), J (justice)
    // and F (fairness). They describe model-checking properties, not logic, so
    // they are rejected rather than skipped: their sections would otherwise
    // shift the offset of the AND section and silently corrupt the parse.
    const PROPERTIES: [&str; 4] = [
        "bad-state properties",
        "invariant constraints",
        "justice properties",
        "fairness constraints",
    ];
    for (k, &value) in numbers[5..].iter().enumerate() {
        ensure!(
            value == 0,
            "AIGER file declares {} {}; this simulator reads plain combinational netlists only",
            value,
            PROPERTIES[k]
        );
    }

    let header = Header {
        binary,
        max_var: numbers[0],
        n_inputs: numbers[1],
        n_latches: numbers[2],
        n_outputs: numbers[3],
        n_ands: numbers[4],
    };

    ensure!(
        header.n_latches == 0,
        "AIGER file has {} latches; this simulator is combinational only. Strip them first, e.g. \
         `abc -c 'read in.aig; comb; write out.aig'`.",
        header.n_latches
    );
    ensure!(
        header.n_inputs > 0,
        "AIGER file declares 0 inputs; there is no truth table to enumerate"
    );
    ensure!(
        header.max_var <= MAX_VARS,
        "AIGER file declares M = {} variables; this reader supports up to {}",
        header.max_var,
        MAX_VARS
    );
    let declared = header.n_inputs as u64 + header.n_latches as u64 + header.n_ands as u64;
    ensure!(
        declared <= header.max_var as u64,
        "AIGER header is inconsistent: I + L + A = {} exceeds the maximum variable index M = {}",
        declared,
        header.max_var
    );

    Ok(header)
}

impl Header {
    /// Reject a header whose counts cannot fit in the bytes that follow. The
    /// index tables are sized from the header, so this runs before allocating:
    /// it turns a truncated or corrupt file into a message instead of a wild
    /// allocation followed by a confusing EOF.
    fn check_declared_sizes(&self, remaining: usize) -> Result<(), String> {
        // Shortest possible encoding of each section: one output literal is
        // "0\n"; one binary AND is two varint bytes; one ASCII AND is "0 0 0\n".
        let minimum = self.n_outputs as u64 * 2
            + if self.binary {
                self.n_ands as u64 * 2
            } else {
                self.n_inputs as u64 * 2 + self.n_ands as u64 * 6
            };
        ensure!(
            minimum <= remaining as u64,
            "AIGER header declares {} outputs and {} AND gates, which need at least {} bytes, but \
             only {} bytes follow the header; the file is truncated or the header is corrupt",
            self.n_outputs,
            self.n_ands,
            minimum,
            remaining
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Byte cursor
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// The next `\n`-terminated line, without the terminator and without a
    /// trailing `\r` so files written on Windows parse too. `what` names the
    /// section for the truncation message and is always a literal, so nothing
    /// is formatted unless the file really is short.
    fn line(&mut self, what: &str) -> Result<&'a [u8], String> {
        ensure!(
            self.pos < self.data.len(),
            "AIGER file ends before the {} section is complete",
            what
        );
        let end = self.data[self.pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(self.data.len(), |off| self.pos + off);
        let mut stop = end;
        if stop > self.pos && self.data[stop - 1] == b'\r' {
            stop -= 1;
        }
        let line = &self.data[self.pos..stop];
        self.pos = (end + 1).min(self.data.len());
        Ok(line)
    }

    /// AIGER's delta encoding: 7 payload bits per byte, least significant
    /// group first, high bit set on every byte but the last.
    ///
    /// This runs twice per AND gate, so the gate index and operand name are
    /// passed raw and only formatted on the error paths.
    fn varint(&mut self, gate: u32, operand: &str) -> Result<u32, String> {
        let mut value: u32 = 0;
        let mut shift: u32 = 0;
        loop {
            let byte = *self.data.get(self.pos).ok_or_else(|| {
                format!(
                    "AIGER file ends inside the {} delta of AND gate {}",
                    operand, gate
                )
            })?;
            self.pos += 1;
            ensure!(
                shift < 32,
                "AIGER {} delta of AND gate {} is longer than a 32-bit literal allows",
                operand,
                gate
            );
            let chunk = ((byte & 0x7f) as u64) << shift;
            ensure!(
                chunk <= u32::MAX as u64,
                "AIGER {} delta of AND gate {} does not fit in 32 bits",
                operand,
                gate
            );
            value |= chunk as u32;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }
}

// ---------------------------------------------------------------------------
// Netlist: the file's literals, before any circuit is built
// ---------------------------------------------------------------------------

/// Literals as AIGER writes them: `2*var` is the variable, `2*var + 1` its
/// negation, and literals 0 and 1 are the constants FALSE and TRUE.
struct Netlist {
    max_var: u32,
    /// Variable index of each input, in the order the file lists them. The
    /// order is load-bearing: the simulator enumerates vectors with PI `k` on
    /// bit `k`, so it decides which column of the truth table each input owns.
    inputs: Vec<u32>,
    /// Output literals, in file order.
    outputs: Vec<u32>,
    /// `ands[v]` holds the two right-hand-side literals of variable `v`.
    ands: Vec<Option<(u32, u32)>>,
    is_input: Vec<bool>,
}

impl Netlist {
    fn new(header: &Header) -> Self {
        let slots = header.max_var as usize + 1;
        Self {
            max_var: header.max_var,
            inputs: Vec::with_capacity(header.n_inputs as usize),
            outputs: Vec::with_capacity(header.n_outputs as usize),
            ands: vec![None; slots],
            is_input: vec![false; slots],
        }
    }

    fn declare_input(&mut self, lit: u32) -> Result<(), String> {
        ensure!(
            lit >= 2,
            "AIGER input literal {} is a constant; inputs must be variables",
            lit
        );
        ensure!(
            lit.is_multiple_of(2),
            "AIGER input literal {} is negated; input literals must be even",
            lit
        );
        let var = lit / 2;
        ensure!(
            var <= self.max_var,
            "AIGER input literal {} is past the declared maximum variable index M = {}",
            lit,
            self.max_var
        );
        ensure!(
            !self.is_input[var as usize],
            "AIGER declares variable {} as an input twice",
            var
        );
        self.is_input[var as usize] = true;
        self.inputs.push(var);
        Ok(())
    }

    fn declare_output(&mut self, lit: u32) -> Result<(), String> {
        ensure!(
            lit / 2 <= self.max_var,
            "AIGER output literal {} is past the declared maximum variable index M = {}",
            lit,
            self.max_var
        );
        self.outputs.push(lit);
        Ok(())
    }

    fn declare_and(&mut self, lhs: u32, rhs0: u32, rhs1: u32) -> Result<(), String> {
        ensure!(
            lhs >= 2,
            "AIGER AND gate drives literal {}; a gate cannot redefine a constant",
            lhs
        );
        ensure!(
            lhs.is_multiple_of(2),
            "AIGER AND gate drives negated literal {}; gate outputs must be even",
            lhs
        );
        let var = lhs / 2;
        ensure!(
            var <= self.max_var,
            "AIGER AND gate drives literal {}, past the declared maximum variable index M = {}",
            lhs,
            self.max_var
        );
        ensure!(
            !self.is_input[var as usize],
            "AIGER variable {} is declared both as an input and as an AND gate",
            var
        );
        ensure!(
            self.ands[var as usize].is_none(),
            "AIGER variable {} is defined by more than one AND gate",
            var
        );
        for lit in [rhs0, rhs1] {
            ensure!(
                lit / 2 <= self.max_var,
                "AIGER AND gate {} reads literal {}, past the declared maximum variable index M = {}",
                var,
                lit,
                self.max_var
            );
        }
        self.ands[var as usize] = Some((rhs0, rhs1));
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The two encodings
// ---------------------------------------------------------------------------

/// ASCII (`aag`): every literal is spelled out, one section after another —
/// inputs, latches (none here), outputs, then `lhs rhs0 rhs1` per AND gate.
/// Anything after the last gate is the symbol table and the comment section,
/// which carry names rather than logic, so parsing stops there.
fn read_ascii(cursor: &mut Cursor, header: &Header) -> Result<Netlist, String> {
    let mut netlist = Netlist::new(header);

    for _ in 0..header.n_inputs {
        let line = cursor.line("input")?;
        netlist.declare_input(parse_literal(line, "input")?)?;
    }
    for _ in 0..header.n_outputs {
        let line = cursor.line("output")?;
        netlist.declare_output(parse_literal(line, "output")?)?;
    }
    for k in 0..header.n_ands {
        let line = cursor.line("AND gate")?;
        let text = std::str::from_utf8(line)
            .map_err(|_| format!("AIGER AND gate {} line is not valid ASCII", k))?;
        let mut fields = text.split_whitespace();
        let mut next = |what: &str| -> Result<u32, String> {
            let field = fields
                .next()
                .ok_or_else(|| format!("AIGER AND gate {} is missing its {} literal", k, what))?;
            field.parse::<u32>().map_err(|_| {
                format!(
                    "AIGER AND gate {}: {} literal '{}' is not a 32-bit number",
                    k, what, field
                )
            })
        };
        let lhs = next("output")?;
        let rhs0 = next("first input")?;
        let rhs1 = next("second input")?;
        ensure!(
            fields.next().is_none(),
            "AIGER AND gate {} has more than the three literals `lhs rhs0 rhs1`",
            k
        );
        netlist.declare_and(lhs, rhs0, rhs1)?;
    }

    Ok(netlist)
}

/// Binary (`aig`): inputs are implicit (variables `1..=I`) and so are the gate
/// outputs (`I+L+1..=M`, in order), so only the outputs and the two deltas per
/// gate are stored. `lhs > rhs0 >= rhs1` is what makes the deltas positive, and
/// it is also what guarantees the gates arrive already sorted topologically.
fn read_binary(cursor: &mut Cursor, header: &Header) -> Result<Netlist, String> {
    let mut netlist = Netlist::new(header);

    for k in 0..header.n_inputs {
        netlist.declare_input(2 * (k + 1))?;
    }
    for _ in 0..header.n_outputs {
        let line = cursor.line("output")?;
        netlist.declare_output(parse_literal(line, "output")?)?;
    }
    for k in 0..header.n_ands {
        let var = header.n_inputs + header.n_latches + 1 + k;
        let lhs = 2 * var;

        let delta0 = cursor.varint(k, "first-input")?;
        ensure!(
            delta0 > 0 && delta0 <= lhs,
            "AIGER AND gate {} has a first-input delta of {}, which does not land inside \
             [0, {}); the binary format requires lhs > rhs0",
            k,
            delta0,
            lhs
        );
        let rhs0 = lhs - delta0;

        let delta1 = cursor.varint(k, "second-input")?;
        ensure!(
            delta1 <= rhs0,
            "AIGER AND gate {} has a second-input delta of {}, which does not land inside \
             [0, {}]; the binary format requires rhs0 >= rhs1",
            k,
            delta1,
            rhs0
        );
        let rhs1 = rhs0 - delta1;

        netlist.declare_and(lhs, rhs0, rhs1)?;
    }

    Ok(netlist)
}

fn parse_literal(line: &[u8], what: &str) -> Result<u32, String> {
    let text = std::str::from_utf8(line)
        .map_err(|_| format!("AIGER {} line is not valid ASCII", what))?;
    let trimmed = text.trim();
    trimmed
        .parse::<u32>()
        .map_err(|_| format!("AIGER {} literal '{}' is not a 32-bit number", what, trimmed))
}

// ---------------------------------------------------------------------------
// Netlist → Circuit
// ---------------------------------------------------------------------------

/// What a literal ends up denoting once constants have been folded through.
#[derive(Clone, Copy, Debug)]
enum Value {
    Const(bool),
    /// Output 0 of node `id`, possibly negated on the edge.
    Sig { id: u32, inv: bool },
}

impl Value {
    fn negate(self) -> Self {
        match self {
            Value::Const(b) => Value::Const(!b),
            Value::Sig { id, inv } => Value::Sig { id, inv: !inv },
        }
    }
}

const UNVISITED: u8 = 0;
const VISITING: u8 = 1;
const DONE: u8 = 2;

struct Builder {
    /// Resolved meaning of each variable, indexed by variable number.
    value: Vec<Option<Value>>,
    gates: HashMap<u32, Gate>,
    level_of: HashMap<u32, u32>,
    levels: BTreeMap<u32, Vec<u32>>,
    max_level: u32,
    /// First PI, used to anchor the lowered constant nodes.
    anchor: u32,
    /// Ids for the nodes AIGER expresses as edge attributes; variables own
    /// `1..=max_var`, so synthetic nodes start past that and cannot collide.
    next_id: u32,
    /// Memoized `~x` node per source, so two negated outputs of one signal
    /// share a single inverter.
    inverter_of: HashMap<u32, u32>,
    /// Memoized constant-FALSE and constant-TRUE nodes.
    constant_node: [Option<u32>; 2],
}

fn build(netlist: Netlist) -> Result<Circuit, String> {
    let slots = netlist.max_var as usize + 1;
    let mut builder = Builder {
        value: vec![None; slots],
        gates: HashMap::with_capacity(netlist.ands.iter().filter(|a| a.is_some()).count()),
        level_of: HashMap::new(),
        levels: BTreeMap::new(),
        max_level: 0,
        anchor: netlist.inputs[0],
        next_id: netlist.max_var + 1,
        inverter_of: HashMap::new(),
        constant_node: [None, None],
    };

    for &var in &netlist.inputs {
        builder.value[var as usize] = Some(Value::Sig {
            id: var,
            inv: false,
        });
    }

    // Resolve every AND gate. Well-formed files are already topological, but
    // walking the definitions explicitly costs one pass, keeps a hand-written
    // `.aag` in any order working, and turns a cyclic file into a message
    // instead of a variable that never gets a value.
    let mut state = vec![UNVISITED; slots];
    for var in 1..=netlist.max_var {
        if netlist.ands[var as usize].is_some() && state[var as usize] != DONE {
            builder.resolve(var, &netlist, &mut state)?;
        }
    }

    let mut pos = Vec::with_capacity(netlist.outputs.len());
    for (k, &lit) in netlist.outputs.iter().enumerate() {
        pos.push(builder.output_node(lit, k)?);
    }

    let pi_set: HashSet<u32> = netlist.inputs.iter().copied().collect();
    Ok(Circuit {
        pis: netlist.inputs,
        pos,
        pi_set,
        gates: builder.gates,
        max_level: builder.max_level,
        levels: builder.levels,
    })
}

impl Builder {
    /// Iterative post-order walk over the AND definitions reachable from
    /// `root`. An explicit stack rather than recursion: AIG chains are as deep
    /// as the circuit's logic depth, which a native stack would not survive.
    fn resolve(&mut self, root: u32, netlist: &Netlist, state: &mut [u8]) -> Result<(), String> {
        let mut stack = vec![root];
        while let Some(&var) = stack.last() {
            match state[var as usize] {
                DONE => {
                    stack.pop();
                }
                VISITING => {
                    // Both operands are resolved by now: this is the post-order
                    // visit, where the node itself is built.
                    stack.pop();
                    self.finalize(var, netlist)?;
                    state[var as usize] = DONE;
                }
                _ => {
                    state[var as usize] = VISITING;
                    let (rhs0, rhs1) = netlist.ands[var as usize]
                        .expect("resolve only walks variables that an AND gate defines");
                    for lit in [rhs0, rhs1] {
                        let operand = lit / 2;
                        if netlist.ands[operand as usize].is_none() {
                            continue; // a constant or an input: already resolved
                        }
                        match state[operand as usize] {
                            DONE => {}
                            VISITING => {
                                return Err(format!(
                                    "AIGER AND gate {} reads variable {}, which depends on it; \
                                     the netlist is cyclic and cannot be simulated combinationally",
                                    var, operand
                                ))
                            }
                            _ => stack.push(operand),
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Turn one resolved AND definition into either a node or a folded
    /// constant. A gate is emitted whenever both operands are real signals —
    /// including `x & x` and `x & ~x`, which exist in the file and are reported
    /// like any other gate. Only literal constants are folded away, which is
    /// what keeps an anchor PI out of everything downstream.
    fn finalize(&mut self, var: u32, netlist: &Netlist) -> Result<(), String> {
        let (rhs0, rhs1) = netlist.ands[var as usize]
            .expect("finalize only runs on variables that an AND gate defines");
        let a = self.lit_value(rhs0).ok_or_else(|| {
            format!(
                "AIGER AND gate {} reads variable {}, which is neither an input nor a defined AND gate",
                var,
                rhs0 / 2
            )
        })?;
        let b = self.lit_value(rhs1).ok_or_else(|| {
            format!(
                "AIGER AND gate {} reads variable {}, which is neither an input nor a defined AND gate",
                var,
                rhs1 / 2
            )
        })?;

        let value = match (a, b) {
            (Value::Const(false), _) | (_, Value::Const(false)) => Value::Const(false),
            (Value::Const(true), other) | (other, Value::Const(true)) => other,
            (Value::Sig { id: ia, inv: na }, Value::Sig { id: ib, inv: nb }) => {
                let support = {
                    let sup_a = self.support_of(ia, &ia);
                    let sup_b = self.support_of(ib, &ib);
                    union_sorted(sup_a, sup_b)
                };
                let level = 1 + self.level(ia).max(self.level(ib));
                self.emit(
                    var,
                    vec![(ia, 0), (ib, 0)],
                    vec![FanoutEntry {
                        input_indices: vec![0, 1],
                        invert: vec![na, nb],
                        op: Op::And,
                    }],
                    support,
                    level,
                );
                Value::Sig {
                    id: var,
                    inv: false,
                }
            }
        };

        self.value[var as usize] = Some(value);
        Ok(())
    }

    fn lit_value(&self, lit: u32) -> Option<Value> {
        if lit <= 1 {
            return Some(Value::Const(lit == 1));
        }
        let base = self.value[(lit / 2) as usize]?;
        Some(if lit % 2 == 1 { base.negate() } else { base })
    }

    /// The PIs a node depends on. `fallback` must hold `id` itself; it is what
    /// a PI's own one-element support borrows from.
    fn support_of<'s>(&'s self, id: u32, fallback: &'s u32) -> &'s [u32] {
        match self.gates.get(&id) {
            Some(gate) => &gate.support,
            None => std::slice::from_ref(fallback),
        }
    }

    fn level(&self, id: u32) -> u32 {
        self.level_of.get(&id).copied().unwrap_or(0) // PIs sit at level 0
    }

    fn emit(
        &mut self,
        id: u32,
        fanin: Vec<(u32, u32)>,
        fanout: Vec<FanoutEntry>,
        support: Vec<u32>,
        level: u32,
    ) {
        let input_map = fanin_joint_map(&fanin, &fanout);
        self.gates.insert(
            id,
            Gate {
                id,
                fanin,
                fanout,
                support,
                input_map,
            },
        );
        self.level_of.insert(id, level);
        self.levels.entry(level).or_default().push(id);
        self.max_level = self.max_level.max(level);
    }

    fn fresh_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn output_node(&mut self, lit: u32, index: usize) -> Result<u32, String> {
        let value = self.lit_value(lit).ok_or_else(|| {
            format!(
                "AIGER output {} reads variable {}, which is neither an input nor a defined AND gate",
                index,
                lit / 2
            )
        })?;
        Ok(match value {
            Value::Sig { id, inv: false } => id,
            Value::Sig { id, inv: true } => self.inverter(id),
            Value::Const(b) => self.constant(b),
        })
    }

    /// `pos` lists node ids and carries no polarity, so a negated output needs
    /// a node of its own. A `-` wire is a bijection: `H(X) = H(Y)`, 0 bits.
    fn inverter(&mut self, src: u32) -> u32 {
        if let Some(&id) = self.inverter_of.get(&src) {
            return id;
        }
        let id = self.fresh_id();
        let support = self.support_of(src, &src).to_vec();
        let level = self.level(src) + 1;
        self.emit(
            id,
            vec![(src, 0)],
            vec![FanoutEntry {
                input_indices: vec![0],
                invert: vec![true],
                op: Op::Wire,
            }],
            support,
            level,
        );
        self.inverter_of.insert(src, id);
        id
    }

    /// A constant output has no driver in the netlist and the schema has no
    /// constant op, so it is lowered exactly as the Verilog front end lowers
    /// `assign po = 1'b0`: `anchor & ~anchor`, or `anchor | ~anchor` for 1. No
    /// output reads the anchor, so the node's joint input is empty and it
    /// reports `H(X) = H(Y) = 0`.
    fn constant(&mut self, value: bool) -> u32 {
        if let Some(id) = self.constant_node[value as usize] {
            return id;
        }
        let id = self.fresh_id();
        let anchor = self.anchor;
        self.emit(
            id,
            vec![(anchor, 0)],
            vec![FanoutEntry {
                input_indices: vec![0, 0],
                invert: vec![false, true],
                op: if value { Op::Or } else { Op::And },
            }],
            vec![anchor],
            1,
        );
        self.constant_node[value as usize] = Some(id);
        id
    }
}

/// Union of two ascending, duplicate-free PI lists, keeping both properties.
fn union_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{simulate, SimMode, SimOptions};
    use crate::circuit::{parse_circuit, parse_circuit_bytes};
    use crate::sim::shared::NodeResult;
    use crate::stats::{local_entropy, total_entropy};

    /// The half adder from the AIGER specification. Note two things it proves
    /// about the ASCII format: `M = 7` while `I + L + A = 5` (variables 4 and 5
    /// are unused), and the AND gates are *not* topologically sorted — the
    /// first one reads variables 6 and 7, defined below it.
    const SPEC_HALF_ADDER: &str = "aag 7 2 0 2 3\n2\n4\n6\n12\n6 13 15\n12 2 4\n14 3 5\n";

    /// The same half adder as `aigtoaig` would write it: inputs are variables
    /// 1..2, gates 3..5 in topological order, and the two operands of each gate
    /// are stored as deltas.
    fn binary_half_adder() -> Vec<u8> {
        let mut data = Vec::from(*b"aig 5 2 0 2 3\n10\n6\n");
        // var3 = y & x        lhs 6:  6-4=2, 4-2=2
        // var4 = ~y & ~x      lhs 8:  8-5=3, 5-3=2
        // var5 = ~var4 & ~var3 lhs 10: 10-9=1, 9-7=2
        data.extend_from_slice(&[2, 2, 3, 2, 1, 2]);
        data
    }

    /// Structural mirror of `binary_half_adder` in the overview schema: same
    /// ids, same fanin order, same polarities.
    const JSON_HALF_ADDER: &str = r#"{"file_name":"half_adder","pis":[1,2],"pos":[5,3],"nodes":[
        {"id":3,"fanin":[[2,0],[1,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]},
        {"id":4,"fanin":[[2,0],[1,0]],"fanout":[{"input":[0,1],"invert":[1,1],"op":"&"}],"level":1,"suport":[1,2]},
        {"id":5,"fanin":[[4,0],[3,0]],"fanout":[{"input":[0,1],"invert":[1,1],"op":"&"}],"level":2,"suport":[1,2]}
    ]}"#;

    /// x·y = 1.188721875540867 bits, twice, plus 0.5 for the XOR node.
    const HALF_ADDER_ENTROPY: f64 = 2.877443751081734;

    fn full(circuit: &Circuit) -> Vec<NodeResult> {
        let mut results = simulate(
            circuit,
            &SimOptions {
                mode: SimMode::Full,
                ..SimOptions::default()
            },
        )
        .expect("simulation failed");
        results.sort_by_key(|r| r.gate_id);
        results
    }

    fn parse(text: &str) -> Circuit {
        parse_aiger(text.as_bytes())
            .unwrap_or_else(|e| panic!("expected a valid AIGER file, got: {}", e))
            .0
    }

    fn parse_err(data: &[u8]) -> String {
        parse_aiger(data).expect_err("expected the AIGER parse to fail")
    }

    #[test]
    fn detects_both_magics() {
        assert!(is_aiger(b"aig 5 2 0 2 3\n"));
        assert!(is_aiger(b"aag 7 2 0 2 3\n"));
        assert!(!is_aiger(br#"{"file_name":"t"}"#));
        assert!(!is_aiger(b"aig"));
    }

    #[test]
    fn binary_aig_matches_the_equivalent_overview_json() {
        let (from_aig, _) = parse_aiger(&binary_half_adder()).unwrap();
        let (from_json, _) = parse_circuit(JSON_HALF_ADDER).unwrap();

        assert_eq!(from_aig.pis, from_json.pis);
        assert_eq!(from_aig.pos, from_json.pos);
        assert_eq!(from_aig.levels, from_json.levels);
        assert_eq!(from_aig.gates.len(), from_json.gates.len());
        for (id, gate) in &from_aig.gates {
            let other = &from_json.gates[id];
            assert_eq!(gate.fanin, other.fanin, "fanin of node {}", id);
            assert_eq!(gate.support, other.support, "suport of node {}", id);
            assert_eq!(
                gate.fanout[0].invert, other.fanout[0].invert,
                "invert of node {}",
                id
            );
        }
        assert_eq!(full(&from_aig), full(&from_json));
    }

    #[test]
    fn ascii_and_binary_encodings_agree() {
        // Same function, different variable numbering and gate order, so the
        // gate ids differ — the energies must not.
        let ascii = parse(SPEC_HALF_ADDER);
        let (binary, _) = parse_aiger(&binary_half_adder()).unwrap();

        assert_eq!(ascii.pis.len(), 2);
        assert_eq!(ascii.gates.len(), 3);
        assert!(
            (total_entropy(&full(&ascii)) - HALF_ADDER_ENTROPY).abs() < 1e-12,
            "got {}",
            total_entropy(&full(&ascii))
        );

        let mut a: Vec<f64> = full(&ascii).iter().map(local_entropy).collect();
        let mut b: Vec<f64> = full(&binary).iter().map(local_entropy).collect();
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{} vs {}", x, y);
        }
    }

    #[test]
    fn symbol_table_and_comments_are_ignored() {
        let annotated = format!("{}i0 x\ni1 y\no0 sum\no1 carry\nc\nhalf adder\n", SPEC_HALF_ADDER);
        let circuit = parse(&annotated);
        assert_eq!(circuit.gates.len(), 3);
        assert!((total_entropy(&full(&circuit)) - HALF_ADDER_ENTROPY).abs() < 1e-12);
    }

    #[test]
    fn crlf_line_endings_parse() {
        let circuit = parse(&SPEC_HALF_ADDER.replace('\n', "\r\n"));
        assert_eq!(circuit.gates.len(), 3);
        assert!((total_entropy(&full(&circuit)) - HALF_ADDER_ENTROPY).abs() < 1e-12);
    }

    #[test]
    fn negated_output_becomes_a_zero_energy_inverter() {
        // po = ~(x & y). Variables own 1..=3, so the inverter takes id 4.
        let circuit = parse("aag 3 2 0 1 1\n2\n4\n7\n6 2 4\n");
        assert_eq!(circuit.pos, vec![4]);
        assert_eq!(circuit.gates.len(), 2);

        let inverter = &circuit.gates[&4];
        assert_eq!(inverter.fanin, vec![(3, 0)]);
        assert_eq!(inverter.fanout[0].op, Op::Wire);
        assert_eq!(inverter.fanout[0].invert, vec![true]);
        assert_eq!(inverter.support, vec![1, 2]);

        let results = full(&circuit);
        let inverter_result = results.iter().find(|r| r.gate_id == 4).unwrap();
        assert_eq!(local_entropy(inverter_result), 0.0);
        // The AND gate alone carries the circuit's entropy.
        assert!((total_entropy(&results) - 1.188_721_875_540_867).abs() < 1e-12);
    }

    #[test]
    fn two_negated_outputs_of_one_signal_share_an_inverter() {
        let circuit = parse("aag 3 2 0 2 1\n2\n4\n7\n7\n6 2 4\n");
        assert_eq!(circuit.pos, vec![4, 4]);
        assert_eq!(circuit.gates.len(), 2);
    }

    #[test]
    fn constant_output_is_lowered_to_a_zero_energy_node() {
        // var2 = x & FALSE folds to the constant, and the output takes it.
        let circuit = parse("aag 2 1 0 1 1\n2\n4\n4 2 0\n");
        assert_eq!(circuit.pos, vec![3], "constant node takes the id past M");
        assert_eq!(circuit.gates.len(), 1, "the folded AND emits no node");

        let constant = &circuit.gates[&3];
        assert_eq!(constant.fanin, vec![(1, 0)]);
        assert_eq!(constant.fanout[0].input_indices, vec![0, 0]);
        assert_eq!(constant.fanout[0].invert, vec![false, true]);
        // Reads nothing: H(X) = H(Y) = 0.
        assert!(constant.input_map.is_empty());

        let results = full(&circuit);
        assert_eq!(results[0].n_inputs, 0);
        assert_eq!(total_entropy(&results), 0.0);
    }

    #[test]
    fn constant_true_output_uses_the_or_lowering() {
        // Output literal 1 is the constant TRUE, with no gate behind it at all.
        let circuit = parse("aag 1 1 0 1 0\n2\n1\n");
        assert_eq!(circuit.gates.len(), 1);
        let constant = &circuit.gates[&2];
        assert_eq!(constant.fanout[0].op, Op::Or);
        assert_eq!(constant.fanout[0].invert, vec![false, true]);
        assert_eq!(total_entropy(&full(&circuit)), 0.0);
    }

    #[test]
    fn constant_operands_are_folded_instead_of_anchored() {
        // var2 = x & TRUE aliases x, so no node is emitted for it and nothing
        // downstream picks up a spurious support entry.
        let circuit = parse("aag 3 1 0 1 2\n2\n6\n4 2 1\n6 4 4\n");
        assert_eq!(circuit.gates.len(), 1);
        assert_eq!(circuit.pos, vec![3]);
        let gate = &circuit.gates[&3];
        assert_eq!(gate.fanin, vec![(1, 0), (1, 0)]);
        assert_eq!(gate.support, vec![1]);
        // Both fanins carry the same signal: H(x, x) = H(x), and the AND of a
        // signal with itself is that signal, so nothing is erased.
        assert_eq!(gate.input_map.len(), 1);
        assert_eq!(total_entropy(&full(&circuit)), 0.0);
    }

    #[test]
    fn gate_that_reads_both_polarities_of_one_signal_is_kept() {
        // `x & ~x` is a real gate in the file, so it becomes a real node — it
        // just reads nothing and costs nothing.
        let circuit = parse("aag 2 1 0 1 1\n2\n4\n4 2 3\n");
        assert_eq!(circuit.gates.len(), 1);
        let gate = &circuit.gates[&2];
        assert_eq!(gate.fanin, vec![(1, 0), (1, 0)]);
        assert_eq!(gate.fanout[0].invert, vec![false, true]);
        assert!(gate.input_map.is_empty());
        assert_eq!(total_entropy(&full(&circuit)), 0.0);
    }

    #[test]
    fn output_straight_off_a_pi_needs_no_node() {
        let circuit = parse("aag 1 1 0 1 0\n2\n2\n");
        assert_eq!(circuit.pos, vec![1]);
        assert!(circuit.gates.is_empty());
    }

    #[test]
    fn levels_and_supports_follow_the_and_chain() {
        // var4 = x & y, var5 = var4 & z: level 1 then 2, support grows.
        let circuit = parse("aag 5 3 0 1 2\n2\n4\n6\n10\n8 2 4\n10 8 6\n");
        assert_eq!(circuit.gates[&4].support, vec![1, 2]);
        assert_eq!(circuit.gates[&5].support, vec![1, 2, 3]);
        assert_eq!(circuit.levels[&1], vec![4]);
        assert_eq!(circuit.levels[&2], vec![5]);
        assert_eq!(circuit.max_level, 2);
    }

    #[test]
    fn dispatches_on_the_file_magic() {
        let (circuit, hash) = parse_circuit_bytes(&binary_half_adder()).unwrap();
        assert_eq!(circuit.gates.len(), 3);
        let (same, same_hash) = parse_aiger(&binary_half_adder()).unwrap();
        assert_eq!(hash, same_hash);
        assert_eq!(circuit.pis, same.pis);

        let (json, _) = parse_circuit_bytes(JSON_HALF_ADDER.as_bytes()).unwrap();
        assert_eq!(json.gates.len(), 3);
    }

    #[test]
    fn rejects_non_utf8_that_is_not_aiger() {
        let err = parse_circuit_bytes(&[0xff, 0xfe, 0x00]).unwrap_err();
        assert!(err.contains("neither an overview JSON"), "got: {}", err);
    }

    #[test]
    fn rejects_sequential_circuits() {
        let err = parse_err(b"aag 3 1 1 1 1\n2\n4 6\n6\n6 2 4\n");
        assert!(err.contains("1 latches"), "got: {}", err);
        assert!(err.contains("comb"), "got: {}", err);
    }

    #[test]
    fn rejects_model_checking_properties() {
        let err = parse_err(b"aig 5 2 0 2 3 1\n10\n6\n");
        assert!(err.contains("bad-state properties"), "got: {}", err);
    }

    #[test]
    fn rejects_malformed_headers() {
        assert!(parse_err(b"aag 7 2 0\n").contains("must list M I L O A"));
        assert!(parse_err(b"aag 7 2 0 2 3 0 0 0 0 0\n").contains("at most 9"));
        assert!(parse_err(b"aag x 2 0 2 3\n").contains("not a 32-bit number"));
        assert!(parse_err(b"aag 0 0 0 0 0\n").contains("0 inputs"));
        // I + L + A must fit under M.
        assert!(parse_err(b"aag 2 2 0 1 3\n2\n4\n2\n").contains("inconsistent"));
        assert!(parse_err(b"aig 99999999999 1 0 0 0\n").contains("not a 32-bit number"));
        assert!(parse_err(b"aig 67108865 1 0 0 0\n").contains("supports up to"));
    }

    #[test]
    fn rejects_truncated_files() {
        // Header promises three gates, six delta bytes; only four are there.
        let mut short = Vec::from(*b"aig 5 2 0 2 3\n10\n6\n");
        short.extend_from_slice(&[2, 2, 3, 2]);
        let err = parse_err(&short);
        assert!(err.contains("at least"), "got: {}", err);

        // Enough bytes to pass the size check, but not a complete varint.
        let mut ragged = Vec::from(*b"aig 5 2 0 2 3\n10\n6\n");
        ragged.extend_from_slice(&[2, 2, 3, 2, 0x81, 0x81]);
        let err = parse_err(&ragged);
        assert!(err.contains("ends inside"), "got: {}", err);

        // Two gates declared, one written; padded past the declared-size check
        // so the failure comes from the reader running out of lines.
        let err = parse_err(b"aag 5 2 0 1 2\n2\n4\n10\n8 2 4      \n");
        assert!(err.contains("AND gate section"), "got: {}", err);
    }

    #[test]
    fn rejects_bad_literals() {
        assert!(parse_err(b"aag 3 1 0 1 1\n3\n6\n6 2 2\n").contains("is negated"));
        assert!(parse_err(b"aag 3 1 0 1 1\n0\n6\n6 2 2\n").contains("is a constant"));
        assert!(parse_err(b"aag 3 1 0 1 1\n2\n6\n7 2 2\n").contains("drives negated literal"));
        assert!(parse_err(b"aag 3 2 0 1 1\n2\n2\n6\n6 2 2\n").contains("an input twice"));
        assert!(parse_err(b"aag 3 1 0 1 2\n2\n6\n4 2 2\n4 2 2\n").contains("more than one AND"));
        assert!(parse_err(b"aag 3 1 0 1 1\n2\n6\n2 2 2\n").contains("both as an input and"));
        assert!(parse_err(b"aag 3 1 0 1 1\n2\n6\n6 2 2 2\n").contains("more than the three"));
        // Padded so the file clears the declared-size check and the parse gets
        // as far as the missing literal.
        assert!(parse_err(b"aag 3 1 0 1 1\n2\n6\n6 2      \n").contains("missing its second input"));
        // Reading a variable no gate defines.
        assert!(parse_err(b"aag 3 1 0 1 1\n2\n6\n6 2 4\n").contains("neither an input nor"));
        assert!(parse_err(b"aag 3 1 0 1 0\n2\n4\n").contains("neither an input nor"));
    }

    #[test]
    fn rejects_out_of_range_binary_deltas() {
        let mut data = Vec::from(*b"aig 4 2 0 1 2\n8\n");
        // First gate: lhs 6, delta0 = 0 would mean rhs0 == lhs.
        data.extend_from_slice(&[0, 0, 1, 1]);
        assert!(parse_err(&data).contains("lhs > rhs0"));

        let mut data = Vec::from(*b"aig 4 2 0 1 2\n8\n");
        // lhs 6, rhs0 = 4, then delta1 = 9 walks past literal 0.
        data.extend_from_slice(&[2, 9, 1, 1]);
        assert!(parse_err(&data).contains("rhs0 >= rhs1"));
    }

    #[test]
    fn rejects_cyclic_ascii_netlists() {
        // var2 = var3 & x, var3 = var2 & x: legal ASCII syntax, no valid order.
        let err = parse_err(b"aag 3 1 0 1 2\n2\n4\n4 6 2\n6 4 2\n");
        assert!(err.contains("cyclic"), "got: {}", err);
    }

    #[test]
    fn out_of_order_ascii_gates_resolve() {
        // The spec's own half adder defines gate 3 before the gates it reads.
        let circuit = parse(SPEC_HALF_ADDER);
        assert_eq!(circuit.levels[&1].len(), 2);
        assert_eq!(circuit.levels[&2], vec![3]);
        assert_eq!(circuit.gates[&3].fanin, vec![(6, 0), (7, 0)]);
    }
}
