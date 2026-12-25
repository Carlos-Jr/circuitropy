//! Objetivo: definir o dominio do circuito e carregar o circuito de entrada.
//! Entradas: caminho de um overview JSON ou de um netlist AIGER (`.aig`/`.aag`).
//! Saidas: `Circuit` indexado por nivel/gate e o hash do arquivo para partials.

use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Bail out of the current function with a formatted parse/validation error.
macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err(format!($($arg)*));
        }
    };
}
pub(crate) use ensure;

#[derive(Deserialize)]
struct CircuitJson {
    #[serde(rename = "file_name")]
    _file_name: String,
    pis: Vec<u32>,
    pos: Vec<u32>,
    nodes: Vec<NodeJson>,
}

#[derive(Deserialize)]
struct NodeJson {
    id: u32,
    fanin: Vec<Vec<u32>>,
    fanout: Vec<FanoutJson>,
    level: u32,
    suport: Vec<u32>,
}

#[derive(Deserialize)]
struct FanoutJson {
    input: Vec<usize>,
    invert: Vec<u32>,
    op: String,
}

/// Largest fanin/fanout count allowed for one gate. A gate's joint histogram
/// has 2^arity entries, so 30 fanins would silently demand an 8 GB allocation;
/// this turns that into a clear error instead. Typical fanins are <= 8.
pub const MAX_GATE_ARITY: usize = 28;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    And,
    Or,
    Xor,
    Majority,
    Wire,
}

impl Op {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "&" => Ok(Self::And),
            "|" => Ok(Self::Or),
            "^" => Ok(Self::Xor),
            "M" => Ok(Self::Majority),
            "-" => Ok(Self::Wire),
            other => Err(format!("unknown op '{}'", other)),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
            Self::Majority => "M",
            Self::Wire => "-",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FanoutEntry {
    pub input_indices: Vec<usize>,
    pub invert: Vec<bool>,
    pub op: Op,
}

#[derive(Clone, Debug)]
pub struct Gate {
    pub id: u32,
    pub fanin: Vec<(u32, u32)>,
    pub fanout: Vec<FanoutEntry>,
    pub support: Vec<u32>,
    /// How the fanin maps onto the gate's input joint. See [`fanin_joint_map`].
    pub input_map: FaninJoint,
}

/// Which signals a gate's input joint distribution is built from.
#[derive(Clone, Debug, Default)]
pub struct FaninJoint {
    /// Fanin positions the joint spans: one per distinct signal the outputs
    /// really read, ascending. Position `signals[b]` is bit `b` of the pattern.
    pub signals: Vec<usize>,
    /// Bit each fanin position reads in the joint pattern, `None` when the
    /// outputs never read that position.
    pub bit_of: Vec<Option<usize>>,
}

impl FaninJoint {
    pub fn len(&self) -> usize {
        self.signals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.signals.is_empty()
    }
}

/// Reduce a gate's fanin to the distinct signals its outputs actually read.
///
/// The input joint must span exactly the information the gate takes in, since
/// its energy is `H(inputs) - H(outputs)`: anything else in the joint is a bit
/// the gate gets charged for erasing without ever having read it. Two things
/// are dropped here.
///
/// *Duplicates*: two fanin positions wired to the same signal carry one bit
/// between them, so only the first is kept — `H(x, x) = H(x)`.
///
/// *Dead operands*: a signal the outputs ignore. Either no output lists it, or
/// the outputs that do cancel it out — `x & ~x`, `x | ~x`, `x ^ x`. This is
/// what makes constant drivers free: `assign po = 1'b0` has no inputs in the
/// netlist, but the schema has no constant op, so the parser lowers it to
/// `anchor & ~anchor`. Every operand is then dead, the joint is empty, and the
/// gate reports `H(in) = H(out) = 0`.
///
/// Exact for every op. Majority is analyzed as the threshold function it is: an
/// operand is read when flipping it can move the weighted sum across the
/// threshold, where its weight is its positive minus its negated repetitions.
/// So `M(a, a, b)` reads `a` alone.
pub fn fanin_joint_map(fanin: &[(u32, u32)], fanout: &[FanoutEntry]) -> FaninJoint {
    // Fanin position → position of the first fanin carrying the same signal.
    let mut signal_of: Vec<usize> = (0..fanin.len()).collect();
    for i in 0..fanin.len() {
        signal_of[i] = (0..=i).find(|&j| fanin[j] == fanin[i]).unwrap();
    }

    let mut live = vec![false; fanin.len()];
    for fo in fanout {
        // Reason over signals, not positions: `x ^ x` cancels whether the
        // repetition comes from the fanout indices or from two fanin slots.
        let operands: Vec<usize> = fo
            .input_indices
            .iter()
            .map(|&idx| signal_of[idx])
            .collect();
        mark_live_signals(fo, &operands, &mut live);
    }

    let signals: Vec<usize> = (0..fanin.len()).filter(|&i| live[i]).collect();
    let mut bit_of = vec![None; fanin.len()];
    for (bit, &pos) in signals.iter().enumerate() {
        bit_of[pos] = Some(bit);
    }
    for i in 0..fanin.len() {
        bit_of[i] = bit_of[signal_of[i]];
    }

    FaninJoint { signals, bit_of }
}

/// Mark the signals one fanout output reads. `operands[k]` is the signal behind
/// literal `k`, already collapsed across duplicate fanin positions.
fn mark_live_signals(fo: &FanoutEntry, operands: &[usize], live: &mut [bool]) {
    let width = live.len();
    match fo.op {
        Op::Wire => live[operands[0]] = true,
        Op::And | Op::Or => {
            // Both polarities of one signal pin the output (`x & ~x` = 0,
            // `x | ~x` = 1), so the output stops reading anything at all.
            let mut seen_true = vec![false; width];
            let mut seen_false = vec![false; width];
            for (k, &sig) in operands.iter().enumerate() {
                if fo.invert[k] {
                    seen_false[sig] = true;
                } else {
                    seen_true[sig] = true;
                }
            }
            if (0..width).any(|i| seen_true[i] && seen_false[i]) {
                return;
            }
            for &sig in operands {
                live[sig] = true;
            }
        }
        Op::Xor => {
            // Repeated operands cancel in pairs whatever their polarity, since
            // (x^a) ^ (x^b) = a^b; only an odd count reaches the output.
            let mut occurrences = vec![0usize; width];
            for &sig in operands {
                occurrences[sig] += 1;
            }
            for (sig, &count) in occurrences.iter().enumerate() {
                if count % 2 == 1 {
                    live[sig] = true;
                }
            }
        }
        Op::Majority => {
            // Output is `sum(literals) >= threshold`. A negated operand
            // contributes `1 - x`, so it splits into a constant 1 and a weight
            // of -1: a signal's own influence is its net weight.
            let threshold = (operands.len() / 2 + 1) as i64;
            let mut weight = vec![0i64; width];
            let mut base = 0i64;
            for (k, &sig) in operands.iter().enumerate() {
                if fo.invert[k] {
                    weight[sig] -= 1;
                    base += 1;
                } else {
                    weight[sig] += 1;
                }
            }
            let lowest: i64 = base + weight.iter().map(|&w| w.min(0)).sum::<i64>();
            let highest: i64 = base + weight.iter().map(|&w| w.max(0)).sum::<i64>();
            if lowest >= threshold || highest < threshold {
                return;
            }
            // With unit weights, a non-constant threshold reads every operand
            // left: the case of every majority without repeated signals.
            let unit_weights = weight.iter().all(|w| w.abs() <= 1);
            for (sig, &w) in weight.iter().enumerate() {
                if w != 0 && (unit_weights || flips_majority(&weight, sig, base, threshold)) {
                    live[sig] = true;
                }
            }
        }
    }
}

/// Whether some assignment of the other signals lets `sig` decide
/// `base + sum(weight * signal) >= threshold`.
fn flips_majority(weight: &[i64], sig: usize, base: i64, threshold: i64) -> bool {
    // `reachable[s]`: the other signals can make the sum `s`. Every negative
    // weight is paid for in `base`, so sums stay between 0 and the literal
    // count, which `2 * threshold` covers.
    let mut reachable = vec![false; 2 * threshold as usize + 1];
    reachable[base as usize] = true;
    for (other, &w) in weight.iter().enumerate() {
        if other == sig || w == 0 {
            continue;
        }
        let before = reachable.clone();
        for (s, _) in before.iter().enumerate().filter(|(_, &was)| was) {
            reachable[(s as i64 + w) as usize] = true;
        }
    }
    let w = weight[sig];
    (0i64..)
        .zip(&reachable)
        .any(|(s, &can)| can && (s >= threshold) != (s + w >= threshold))
}

#[derive(Debug)]
pub struct Circuit {
    pub pis: Vec<u32>,
    pub pos: Vec<u32>,
    pub pi_set: HashSet<u32>,
    pub gates: HashMap<u32, Gate>,
    pub max_level: u32,
    pub levels: BTreeMap<u32, Vec<u32>>,
}

/// Load a circuit from disk in any supported input format: the overview JSON
/// and the AIGER netlists (`.aig` binary, `.aag` ASCII). The format is picked
/// from the file's own leading bytes, not from its extension.
pub fn load_circuit(path: &str) -> Result<(Circuit, u64), String> {
    let data =
        std::fs::read(path).map_err(|e| format!("Cannot read circuit file {}: {}", path, e))?;
    parse_circuit_bytes(&data)
}

/// Parse whichever input format `data` holds. AIGER files announce themselves
/// with an `aig`/`aag` magic in the header line; anything else is read as the
/// overview JSON.
pub fn parse_circuit_bytes(data: &[u8]) -> Result<(Circuit, u64), String> {
    if crate::io::aiger::is_aiger(data) {
        return crate::io::aiger::parse_aiger(data);
    }
    let text = std::str::from_utf8(data).map_err(|_| {
        String::from(
            "Circuit file is neither an overview JSON (not valid UTF-8) nor an AIGER netlist \
             (the header line does not start with `aig` or `aag`)",
        )
    })?;
    parse_circuit(text)
}

pub fn parse_circuit(data: &str) -> Result<(Circuit, u64), String> {
    let circuit_hash = fnv1a_hash(data.as_bytes());
    let cj: CircuitJson = match serde_json::from_str(data) {
        Ok(cj) => cj,
        Err(e) => {
            if looks_like_legacy_schema(data) {
                return Err(format!(
                    "Circuit JSON uses the legacy schema (nodes carry `op` and have no `fanout`). \
                     Regenerate it in the current format, where each node lists `fanout` entries \
                     with `input`/`invert`/`op`. (parse error: {})",
                    e
                ));
            }
            return Err(format!("Invalid JSON: {}", e));
        }
    };

    let pi_set: HashSet<u32> = cj.pis.iter().copied().collect();
    ensure!(
        pi_set.len() == cj.pis.len(),
        "`pis` contains duplicate ids"
    );
    let mut gates: HashMap<u32, Gate> = HashMap::new();
    let mut levels: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut max_level = 0u32;

    for n in cj.nodes {
        ensure!(
            n.level >= 1,
            "Node {}: level {} is invalid; gate levels start at 1",
            n.id,
            n.level
        );
        ensure!(
            !pi_set.contains(&n.id),
            "Node {}: id collides with a PI id",
            n.id
        );

        let mut fanin: Vec<(u32, u32)> = Vec::with_capacity(n.fanin.len());
        for (fi, f) in n.fanin.iter().enumerate() {
            ensure!(
                f.len() == 2,
                "Node {}: fanin[{}] must be a [node_id, output_index] pair",
                n.id,
                fi
            );
            fanin.push((f[0], f[1]));
        }

        let mut fanout: Vec<FanoutEntry> = Vec::with_capacity(n.fanout.len());
        for (fo_idx, fo) in n.fanout.into_iter().enumerate() {
            let op = Op::parse(&fo.op)
                .map_err(|e| format!("Node {}: {} in fanout[{}]", n.id, e, fo_idx))?;
            ensure!(
                fo.invert.iter().all(|&v| v <= 1),
                "Node {} fanout[{}]: invert flags must be 0 or 1",
                n.id,
                fo_idx
            );

            fanout.push(FanoutEntry {
                input_indices: fo.input,
                invert: fo.invert.iter().map(|&v| v != 0).collect(),
                op,
            });
        }

        validate_gate_shape(n.id, fanin.len(), &fanout)?;

        let mut sup = n.suport;
        sup.sort();
        for pair in sup.windows(2) {
            ensure!(
                pair[0] != pair[1],
                "Node {}: `suport` contains duplicate id {}",
                n.id,
                pair[0]
            );
        }
        for &s in &sup {
            ensure!(
                pi_set.contains(&s),
                "Node {}: `suport` entry {} is not a PI",
                n.id,
                s
            );
        }

        let input_map = fanin_joint_map(&fanin, &fanout);
        let previous = gates.insert(
            n.id,
            Gate {
                id: n.id,
                fanin,
                fanout,
                support: sup,
                input_map,
            },
        );
        ensure!(previous.is_none(), "Duplicate node id {}", n.id);

        levels.entry(n.level).or_default().push(n.id);
        if n.level > max_level {
            max_level = n.level;
        }
    }

    let circuit = Circuit {
        pis: cj.pis,
        pos: cj.pos,
        pi_set,
        gates,
        max_level,
        levels,
    };
    validate_circuit(&circuit)?;

    Ok((circuit, circuit_hash))
}

/// Validation of one gate on its own: arities, input indices and the operand
/// count each op takes.
pub(crate) fn validate_gate_shape(
    id: u32,
    n_fanin: usize,
    fanout: &[FanoutEntry],
) -> Result<(), String> {
    ensure!(
        !fanout.is_empty(),
        "Node {}: fanout must have at least one output",
        id
    );
    for (count, what, joint) in [
        (n_fanin, "fanins", "input"),
        (fanout.len(), "fanout outputs", "output"),
    ] {
        ensure!(
            count <= MAX_GATE_ARITY,
            "Node {}: {} {} exceed the maximum gate arity {} ({} joint histogram would need 2^{} entries)",
            id,
            count,
            what,
            MAX_GATE_ARITY,
            joint,
            count
        );
    }

    for (fo_idx, fo) in fanout.iter().enumerate() {
        let n_inputs = fo.input_indices.len();
        ensure!(
            n_inputs > 0,
            "Node {}, fanout[{}]: output must have at least 1 input",
            id,
            fo_idx
        );
        ensure!(
            n_inputs == fo.invert.len(),
            "Node {}, fanout[{}]: input and invert must have same length",
            id,
            fo_idx
        );
        for &idx in &fo.input_indices {
            ensure!(
                idx < n_fanin,
                "Node {}, fanout[{}]: input index {} >= fanin len {}",
                id,
                fo_idx,
                idx,
                n_fanin
            );
        }
        ensure!(
            fo.op != Op::Wire || n_inputs == 1,
            "Node {}, fanout[{}]: Wire requires exactly 1 input",
            id,
            fo_idx
        );
        ensure!(
            fo.op != Op::Majority || n_inputs % 2 == 1,
            "Node {}, fanout[{}]: Majority requires odd number of inputs, got {}",
            id,
            fo_idx,
            n_inputs
        );
    }
    Ok(())
}

/// Cross-node validation: every fanin reference must point at an existing
/// PI or node output, come from a strictly lower level, and be covered by the
/// consumer's `suport`. The support check matters because full mode sizes and
/// reindexes truth tables by `suport`; an undeclared dependency would silently
/// produce wrong counts instead of failing.
///
/// Every front end runs this — the JSON parser and the AIGER reader alike — so
/// a circuit that reaches the simulator is structurally sound whatever file it
/// came from. Nodes are visited level by level, so the reported error is stable
/// across runs even though `gates` is a hash map.
pub(crate) fn validate_circuit(circuit: &Circuit) -> Result<(), String> {
    let mut node_level: HashMap<u32, u32> = HashMap::with_capacity(circuit.gates.len());
    for (&level, ids) in &circuit.levels {
        for &id in ids {
            node_level.insert(id, level);
        }
    }

    for (&level, ids) in &circuit.levels {
        for &id in ids {
            let g = &circuit.gates[&id];
            for (fi, &(src_id, src_out_idx)) in g.fanin.iter().enumerate() {
                if circuit.pi_set.contains(&src_id) {
                    ensure!(
                        src_out_idx == 0,
                        "Node {}: fanin[{}] uses output {} of PI {}; PIs have only output 0",
                        id,
                        fi,
                        src_out_idx,
                        src_id
                    );
                    ensure!(
                        g.support.binary_search(&src_id).is_ok(),
                        "Node {}: fanin[{}] reads PI {} but `suport` {:?} does not contain it",
                        id,
                        fi,
                        src_id,
                        g.support
                    );
                } else if let Some(src_gate) = circuit.gates.get(&src_id) {
                    ensure!(
                        (src_out_idx as usize) < src_gate.fanout.len(),
                        "Node {}: fanin[{}] uses output {} of node {}, which has only {} outputs",
                        id,
                        fi,
                        src_out_idx,
                        src_id,
                        src_gate.fanout.len()
                    );
                    ensure!(
                        node_level[&src_id] < level,
                        "Node {}: fanin[{}] reads node {} at level {}, but node {} is at level {}; fanins must come from strictly lower levels",
                        id,
                        fi,
                        src_id,
                        node_level[&src_id],
                        id,
                        level
                    );
                    ensure!(
                        is_sorted_subset(&src_gate.support, &g.support),
                        "Node {}: `suport` {:?} does not contain the support {:?} of fanin node {}",
                        id,
                        g.support,
                        src_gate.support,
                        src_id
                    );
                } else {
                    return Err(format!(
                        "Node {}: fanin[{}] references unknown id {}",
                        id, fi, src_id
                    ));
                }
            }
        }
    }

    for &po in &circuit.pos {
        ensure!(
            circuit.pi_set.contains(&po) || circuit.gates.contains_key(&po),
            "PO {} references an unknown id",
            po
        );
    }

    Ok(())
}

/// True when sorted slice `a` is a subset of sorted slice `b`.
fn is_sorted_subset(a: &[u32], b: &[u32]) -> bool {
    let mut bi = 0usize;
    for &x in a {
        while bi < b.len() && b[bi] < x {
            bi += 1;
        }
        if bi == b.len() || b[bi] != x {
            return false;
        }
        bi += 1;
    }
    true
}

/// Detect the pre-fanout schema so the parse failure can point at the real
/// cause: legacy nodes carry `op` directly and have no `fanout` array.
fn looks_like_legacy_schema(data: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
        return false;
    };
    let Some(first) = value
        .get("nodes")
        .and_then(|n| n.as_array())
        .and_then(|nodes| nodes.first())
    else {
        return false;
    };
    first.get("op").is_some() && first.get("fanout").is_none()
}

pub(crate) fn fnv1a_hash(data: &[u8]) -> u64 {
    fnv1a_extend(14695981039346656037, data)
}

pub(crate) fn fnv1a_extend(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circuit_json(nodes: &str) -> String {
        format!(
            r#"{{"file_name":"t","pis":[1,2,3],"pos":[10],"nodes":[{}]}}"#,
            nodes
        )
    }

    fn parse_err(json: &str) -> String {
        parse_circuit(json).expect_err("expected parse to fail")
    }

    const AND_NODE: &str = r#"{"id":10,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}"#;

    #[test]
    fn parses_valid_circuit() {
        let (circuit, _) = parse_circuit(&circuit_json(AND_NODE)).unwrap();
        assert_eq!(circuit.gates.len(), 1);
        assert_eq!(circuit.gates[&10].support, vec![1, 2]);
    }

    #[test]
    fn rejects_fanin_to_unknown_id() {
        let node = r#"{"id":10,"fanin":[[99,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("references unknown id 99"), "got: {}", err);
    }

    #[test]
    fn rejects_fanin_output_index_out_of_range() {
        let consumer = r#"{"id":11,"fanin":[[10,1]],"fanout":[{"input":[0],"invert":[0],"op":"-"}],"level":2,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(&format!("{},{}", AND_NODE, consumer)));
        assert!(err.contains("which has only 1 outputs"), "got: {}", err);
    }

    #[test]
    fn rejects_nonzero_output_index_on_pi() {
        let node = r#"{"id":10,"fanin":[[1,1],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("PIs have only output 0"), "got: {}", err);
    }

    #[test]
    fn rejects_fanin_from_same_or_higher_level() {
        let consumer = r#"{"id":11,"fanin":[[10,0]],"fanout":[{"input":[0],"invert":[0],"op":"-"}],"level":1,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(&format!("{},{}", AND_NODE, consumer)));
        assert!(
            err.contains("fanins must come from strictly lower levels"),
            "got: {}",
            err
        );
    }

    #[test]
    fn rejects_suport_missing_a_read_pi() {
        let node = r#"{"id":10,"fanin":[[1,0],[3,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("does not contain it"), "got: {}", err);
    }

    #[test]
    fn rejects_suport_not_covering_fanin_gate_support() {
        // Node 11 consumes node 10 (support [1,2]) but declares suport [2,3]:
        // same length, different variables — the case full mode used to
        // misinterpret silently.
        let consumer = r#"{"id":11,"fanin":[[10,0]],"fanout":[{"input":[0],"invert":[0],"op":"-"}],"level":2,"suport":[2,3]}"#;
        let err = parse_err(&circuit_json(&format!("{},{}", AND_NODE, consumer)));
        assert!(err.contains("does not contain the support"), "got: {}", err);
    }

    #[test]
    fn rejects_suport_entry_that_is_not_a_pi() {
        let consumer = r#"{"id":11,"fanin":[[10,0]],"fanout":[{"input":[0],"invert":[0],"op":"-"}],"level":2,"suport":[1,2,10]}"#;
        let err = parse_err(&circuit_json(&format!("{},{}", AND_NODE, consumer)));
        assert!(err.contains("is not a PI"), "got: {}", err);
    }

    #[test]
    fn rejects_duplicate_node_id() {
        let err = parse_err(&circuit_json(&format!("{},{}", AND_NODE, AND_NODE)));
        assert!(err.contains("Duplicate node id 10"), "got: {}", err);
    }

    #[test]
    fn rejects_node_id_colliding_with_pi() {
        let node = r#"{"id":2,"fanin":[[1,0]],"fanout":[{"input":[0],"invert":[0],"op":"-"}],"level":1,"suport":[1]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("id collides with a PI"), "got: {}", err);
    }

    #[test]
    fn rejects_fanout_with_no_inputs() {
        let node = r#"{"id":10,"fanin":[[1,0],[2,0]],"fanout":[{"input":[],"invert":[],"op":"&"}],"level":1,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("must have at least 1 input"), "got: {}", err);
    }

    #[test]
    fn rejects_unknown_po() {
        let json = format!(
            r#"{{"file_name":"t","pis":[1,2,3],"pos":[99],"nodes":[{}]}}"#,
            AND_NODE
        );
        let err = parse_err(&json);
        assert!(err.contains("PO 99 references an unknown id"), "got: {}", err);
    }

    #[test]
    fn rejects_level_zero() {
        let node = r#"{"id":10,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":0,"suport":[1,2]}"#;
        let err = parse_err(&circuit_json(node));
        assert!(err.contains("gate levels start at 1"), "got: {}", err);
    }

    fn fanout_entry(op: &str, literals: &[(usize, bool)]) -> FanoutEntry {
        FanoutEntry {
            input_indices: literals.iter().map(|&(i, _)| i).collect(),
            invert: literals.iter().map(|&(_, inv)| inv).collect(),
            op: Op::parse(op).unwrap(),
        }
    }

    /// Brute-force reference: fanin `i` is read when some assignment of the
    /// other fanins makes flipping `i` change at least one output.
    fn ref_read_fanin(fanout: &[FanoutEntry], n_fanin: usize) -> Vec<usize> {
        let eval = |fo: &FanoutEntry, assignment: usize| -> bool {
            let bit = |k: usize| ((assignment >> fo.input_indices[k]) & 1 == 1) ^ fo.invert[k];
            let n = fo.input_indices.len();
            match fo.op {
                Op::Wire => bit(0),
                Op::And => (0..n).all(bit),
                Op::Or => (0..n).any(bit),
                Op::Xor => (0..n).filter(|&k| bit(k)).count() % 2 == 1,
                Op::Majority => (0..n).filter(|&k| bit(k)).count() > n / 2,
            }
        };
        (0..n_fanin)
            .filter(|&i| {
                (0..1usize << n_fanin).any(|a| {
                    fanout
                        .iter()
                        .any(|fo| eval(fo, a) != eval(fo, a ^ (1 << i)))
                })
            })
            .collect()
    }

    fn distinct_fanin(n: usize) -> Vec<(u32, u32)> {
        (0..n as u32).map(|i| (i + 100, 0)).collect()
    }

    fn read_signals(fanout: &[FanoutEntry], n_fanin: usize) -> Vec<usize> {
        fanin_joint_map(&distinct_fanin(n_fanin), fanout).signals
    }

    #[test]
    fn joint_map_drops_operands_no_output_reads() {
        // `x & ~x` and `x | ~x` are pinned: the operand is never read. This is
        // how `assign po = 1'b0` / `1'b1` reach the simulator.
        assert!(read_signals(&[fanout_entry("&", &[(0, false), (0, true)])], 1).is_empty());
        assert!(read_signals(&[fanout_entry("|", &[(0, false), (0, true)])], 1).is_empty());
        // XOR cancels in pairs whatever the polarity.
        assert!(read_signals(&[fanout_entry("^", &[(0, false), (0, false)])], 1).is_empty());
        assert!(read_signals(&[fanout_entry("^", &[(0, false), (0, true)])], 1).is_empty());
        // A fanin no output lists is dropped too.
        assert_eq!(read_signals(&[fanout_entry("-", &[(0, false)])], 2), vec![0]);
        // Ordinary gates keep every operand.
        assert_eq!(
            read_signals(&[fanout_entry("&", &[(0, false), (1, true)])], 2),
            vec![0, 1]
        );
        assert_eq!(
            read_signals(&[fanout_entry("M", &[(0, false), (1, false), (2, true)])], 3),
            vec![0, 1, 2]
        );
        // One reading output is enough to keep an operand the others ignore.
        assert_eq!(
            read_signals(
                &[
                    fanout_entry("&", &[(0, false), (0, true)]),
                    fanout_entry("-", &[(1, false)]),
                ],
                2
            ),
            vec![1]
        );
    }

    #[test]
    fn joint_map_collapses_fanins_wired_to_the_same_signal() {
        // Two fanin slots, one wire: they carry one bit, and XOR cancels it.
        let same = vec![(7u32, 0u32), (7, 0)];
        let xor = [fanout_entry("^", &[(0, false), (1, false)])];
        let map = fanin_joint_map(&same, &xor);
        assert!(map.signals.is_empty());
        assert_eq!(map.bit_of, vec![None, None]);

        // AND over the same signal is a buffer: one bit in, one bit out.
        let and = [fanout_entry("&", &[(0, false), (1, false)])];
        let map = fanin_joint_map(&same, &and);
        assert_eq!(map.signals, vec![0]);
        assert_eq!(map.bit_of, vec![Some(0), Some(0)]);

        // ... and with opposite polarities it is pinned to 0.
        let and_not = [fanout_entry("&", &[(0, false), (1, true)])];
        assert!(fanin_joint_map(&same, &and_not).signals.is_empty());
    }

    #[test]
    fn joint_map_weighs_signals_a_majority_repeats() {
        let read = |literals: &[(usize, bool)]| read_signals(&[fanout_entry("M", literals)], 4);
        let (a, b, c, d) = ((0, false), (1, false), (2, false), (3, false));
        let not_a = (0, true);
        // `a` alone reaches the threshold, and without it the others cannot.
        assert_eq!(read(&[a, a, b]), vec![0]);
        assert_eq!(read(&[a, a, a, b, c]), vec![0]);
        assert_eq!(read(&[not_a, not_a, b]), vec![0]);
        // A heavy operand that still leaves the others a say.
        assert_eq!(read(&[a, a, b, c, d]), vec![0, 1, 2, 3]);
        assert_eq!(read(&[not_a, not_a, b, c, d]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn joint_map_matches_brute_force_over_small_fanouts() {
        // Every op, every polarity and every (repeated) operand choice on up to
        // 3 fanins, checked against explicit functional dependence.
        let ops = ["&", "|", "^", "-", "M"];
        for n_fanin in 1..=3usize {
            for op in ops {
                let arities: &[usize] = match op {
                    "-" => &[1],
                    "M" => &[1, 3, 5],
                    _ => &[1, 2, 3],
                };
                for &k in arities {
                    for code in 0..(2 * n_fanin as u32).pow(k as u32) {
                        let mut rest = code;
                        let literals: Vec<(usize, bool)> = (0..k)
                            .map(|_| {
                                let slot = rest % (2 * n_fanin as u32);
                                rest /= 2 * n_fanin as u32;
                                (slot as usize / 2, slot % 2 == 1)
                            })
                            .collect();
                        let fanout = [fanout_entry(op, &literals)];
                        let got = read_signals(&fanout, n_fanin);
                        let want = ref_read_fanin(&fanout, n_fanin);
                        assert_eq!(got, want, "op={} literals={:?}", op, literals);
                    }
                }
            }
        }
    }

    #[test]
    fn reports_legacy_schema() {
        let json = r#"{"file_name":"t","pis":[1],"pos":[2],"nodes":[{"id":2,"op":"&","fanin":[[1,0]],"level":1,"suport":[1]}]}"#;
        let err = parse_err(json);
        assert!(err.contains("legacy schema"), "got: {}", err);
    }
}
