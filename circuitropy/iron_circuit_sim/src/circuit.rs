//! Objetivo: definir o dominio do circuito e carregar o JSON de entrada.
//! Entradas: caminho do arquivo JSON e dados serializados do circuito combinacional.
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

pub fn load_circuit(path: &str) -> Result<(Circuit, u64), String> {
    let data = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read JSON file {}: {}", path, e))?;
    parse_circuit(&data)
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

    for n in &cj.nodes {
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
        for (fo_idx, fo) in n.fanout.iter().enumerate() {
            let op = Op::parse(&fo.op)
                .map_err(|e| format!("Node {}: {} in fanout[{}]", n.id, e, fo_idx))?;

            ensure!(
                !fo.input.is_empty(),
                "Node {}, fanout[{}]: output must have at least 1 input",
                n.id,
                fo_idx
            );

            ensure!(
                fo.input.len() == fo.invert.len(),
                "Node {}, fanout[{}]: input and invert must have same length",
                n.id,
                fo_idx
            );

            for &idx in &fo.input {
                ensure!(
                    idx < fanin.len(),
                    "Node {}, fanout[{}]: input index {} >= fanin len {}",
                    n.id,
                    fo_idx,
                    idx,
                    fanin.len()
                );
            }

            if op == Op::Wire {
                ensure!(
                    fo.input.len() == 1,
                    "Node {}, fanout[{}]: Wire requires exactly 1 input",
                    n.id,
                    fo_idx
                );
            }

            if op == Op::Majority {
                ensure!(
                    fo.input.len() % 2 == 1,
                    "Node {}, fanout[{}]: Majority requires odd number of inputs, got {}",
                    n.id,
                    fo_idx,
                    fo.input.len()
                );
            }

            fanout.push(FanoutEntry {
                input_indices: fo.input.clone(),
                invert: fo.invert.iter().map(|&v| v != 0).collect(),
                op,
            });
        }

        ensure!(
            fanin.len() <= MAX_GATE_ARITY,
            "Node {}: {} fanins exceed the maximum gate arity {} (input joint histogram would need 2^{} entries)",
            n.id,
            fanin.len(),
            MAX_GATE_ARITY,
            fanin.len()
        );
        ensure!(
            fanout.len() <= MAX_GATE_ARITY,
            "Node {}: {} fanout outputs exceed the maximum gate arity {} (output joint histogram would need 2^{} entries)",
            n.id,
            fanout.len(),
            MAX_GATE_ARITY,
            fanout.len()
        );

        let mut sup = n.suport.clone();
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

        let previous = gates.insert(
            n.id,
            Gate {
                id: n.id,
                fanin,
                fanout,
                support: sup,
            },
        );
        ensure!(previous.is_none(), "Duplicate node id {}", n.id);

        levels.entry(n.level).or_default().push(n.id);
        if n.level > max_level {
            max_level = n.level;
        }
    }

    validate_references(&cj, &pi_set, &gates)?;

    Ok((
        Circuit {
            pis: cj.pis,
            pos: cj.pos,
            pi_set,
            gates,
            max_level,
            levels,
        },
        circuit_hash,
    ))
}

/// Cross-node validation: every fanin reference must point at an existing
/// PI or node output, come from a strictly lower level, and be covered by the
/// consumer's declared `suport`. The support check matters because full mode
/// sizes and reindexes truth tables by `suport`; an undeclared dependency
/// would silently produce wrong counts instead of failing.
fn validate_references(
    cj: &CircuitJson,
    pi_set: &HashSet<u32>,
    gates: &HashMap<u32, Gate>,
) -> Result<(), String> {
    let node_level: HashMap<u32, u32> = cj.nodes.iter().map(|n| (n.id, n.level)).collect();

    for n in &cj.nodes {
        let g = &gates[&n.id];
        for (fi, &(src_id, src_out_idx)) in g.fanin.iter().enumerate() {
            if pi_set.contains(&src_id) {
                ensure!(
                    src_out_idx == 0,
                    "Node {}: fanin[{}] uses output {} of PI {}; PIs have only output 0",
                    n.id,
                    fi,
                    src_out_idx,
                    src_id
                );
                ensure!(
                    g.support.binary_search(&src_id).is_ok(),
                    "Node {}: fanin[{}] reads PI {} but `suport` {:?} does not contain it",
                    n.id,
                    fi,
                    src_id,
                    g.support
                );
            } else if let Some(src_gate) = gates.get(&src_id) {
                ensure!(
                    (src_out_idx as usize) < src_gate.fanout.len(),
                    "Node {}: fanin[{}] uses output {} of node {}, which has only {} outputs",
                    n.id,
                    fi,
                    src_out_idx,
                    src_id,
                    src_gate.fanout.len()
                );
                ensure!(
                    node_level[&src_id] < n.level,
                    "Node {}: fanin[{}] reads node {} at level {}, but node {} is at level {}; fanins must come from strictly lower levels",
                    n.id,
                    fi,
                    src_id,
                    node_level[&src_id],
                    n.id,
                    n.level
                );
                ensure!(
                    is_sorted_subset(&src_gate.support, &g.support),
                    "Node {}: `suport` {:?} does not contain the support {:?} of fanin node {}",
                    n.id,
                    g.support,
                    src_gate.support,
                    src_id
                );
            } else {
                return Err(format!(
                    "Node {}: fanin[{}] references unknown id {}",
                    n.id, fi, src_id
                ));
            }
        }
    }

    for &po in &cj.pos {
        ensure!(
            pi_set.contains(&po) || gates.contains_key(&po),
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

fn fnv1a_hash(data: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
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

    #[test]
    fn reports_legacy_schema() {
        let json = r#"{"file_name":"t","pis":[1],"pos":[2],"nodes":[{"id":2,"op":"&","fanin":[[1,0]],"level":1,"suport":[1]}]}"#;
        let err = parse_err(json);
        assert!(err.contains("legacy schema"), "got: {}", err);
    }
}
