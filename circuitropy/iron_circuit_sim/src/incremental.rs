//! Objetivo: oraculo incremental de entropia — TTs globais em cache e
//! re-simulacao restrita ao TFO de cada edicao.
//! Entradas: PIs fixos e uma sequencia de add/replace/remove de gates.
//! Saidas: energia por gate e entropia total, exatas apos cada edicao.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde_json::json;

use crate::circuit::{fanin_joint_map, Circuit, FaninJoint, FanoutEntry, Gate, Op, MAX_GATE_ARITY};
use crate::sim::chunk::{effective_block_size, simulate_chunk};
use crate::sim::shared::{
    eval_output_words, compute_joint_counts, gen_pi_word, last_word_mask_from_total, num_words,
    pushforward_output_joint, NodeResult,
};
use crate::stats::entropy;

/// One global truth table costs 2^n bits and every node output keeps one
/// alive, so the cache targets small-n synthesis. At the cap a signal costs
/// 2 MiB; a 2000-gate circuit stays around 4 GiB.
pub const MAX_INCREMENTAL_PIS: usize = 24;

macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err(format!($($arg)*));
        }
    };
}

struct IncNode {
    fanin: Vec<(u32, u32)>,
    fanout: Vec<FanoutEntry>,
    /// Which signals `input_joint` spans; see `fanin_joint_map`.
    input_map: FaninJoint,
    /// Global truth table (over all PIs) per output.
    output_tts: Vec<Vec<u64>>,
    input_joint: Vec<u64>,
    output_joint: Vec<u64>,
    energy: f64,
}

/// What one edit had to recompute, plus the resulting totals.
#[derive(Debug)]
pub struct EditReport {
    /// Number of gates whose truth tables and histograms were recomputed
    /// (the edited gate plus its transitive fanout).
    pub recomputed: usize,
    /// Energy of the edited gate after the edit (None for removals).
    pub energy: Option<f64>,
    pub total_entropy: f64,
}

/// Incremental entropy oracle.
///
/// Every node output keeps its global truth table (2^n_pis bits) plus the
/// node's joint histograms and energy. An edit recomputes only the edited
/// gate and its transitive fanout — everything else is untouched, and all
/// counts stay exact integers, so the state is always bit-identical to a
/// from-scratch simulation (see `check_consistency`).
pub struct IncrementalCircuit {
    pis: Vec<u32>,
    pi_index: HashMap<u32, u32>,
    pi_tts: Vec<Vec<u64>>,
    pos: Vec<u32>,
    nodes: HashMap<u32, IncNode>,
    /// node id → node ids that read at least one of its outputs.
    consumers: HashMap<u32, HashSet<u32>>,
    n_words: usize,
    total_bits: u64,
}

impl IncrementalCircuit {
    pub fn new(pis: Vec<u32>, pos: Vec<u32>) -> Result<Self, String> {
        ensure!(
            pis.len() <= MAX_INCREMENTAL_PIS,
            "incremental mode keeps a 2^n_pis-bit truth table per signal; {} PIs exceed the cap of {}",
            pis.len(),
            MAX_INCREMENTAL_PIS
        );
        let pi_index: HashMap<u32, u32> = pis
            .iter()
            .enumerate()
            .map(|(j, &id)| (id, j as u32))
            .collect();
        ensure!(pi_index.len() == pis.len(), "`pis` contains duplicate ids");

        let total_bits = 1u64 << pis.len();
        let n_words = num_words(total_bits as usize);
        let last_mask = last_word_mask_from_total(total_bits);
        let pi_tts: Vec<Vec<u64>> = (0..pis.len() as u32)
            .map(|j| {
                let mut words: Vec<u64> = (0..n_words)
                    .map(|w| gen_pi_word(w as u64 * 64, j))
                    .collect();
                if let Some(lw) = words.last_mut() {
                    *lw &= last_mask;
                }
                words
            })
            .collect();

        let mut inc = Self {
            pis,
            pi_index,
            pi_tts,
            pos: Vec::new(),
            nodes: HashMap::new(),
            consumers: HashMap::new(),
            n_words,
            total_bits,
        };
        inc.set_pos(pos)?;
        Ok(inc)
    }

    /// Build the incremental state from an already-validated circuit by
    /// adding its gates in level order.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, String> {
        let mut inc = Self::new(circuit.pis.clone(), Vec::new())?;
        for gate_ids in circuit.levels.values() {
            for gid in gate_ids {
                let g = &circuit.gates[gid];
                inc.add_gate(g.id, g.fanin.clone(), g.fanout.clone())?;
            }
        }
        inc.set_pos(circuit.pos.clone())?;
        Ok(inc)
    }

    pub fn n_pis(&self) -> usize {
        self.pis.len()
    }

    pub fn n_gates(&self) -> usize {
        self.nodes.len()
    }

    pub fn set_pos(&mut self, pos: Vec<u32>) -> Result<(), String> {
        for &po in &pos {
            ensure!(
                self.pi_index.contains_key(&po) || self.nodes.contains_key(&po),
                "PO {} references an unknown id",
                po
            );
        }
        self.pos = pos;
        Ok(())
    }

    pub fn add_gate(
        &mut self,
        id: u32,
        fanin: Vec<(u32, u32)>,
        fanout: Vec<FanoutEntry>,
    ) -> Result<EditReport, String> {
        ensure!(!self.pi_index.contains_key(&id), "Node {}: id collides with a PI id", id);
        ensure!(!self.nodes.contains_key(&id), "Node {} already exists; use replace_gate", id);
        self.validate_gate_def(id, &fanin, &fanout)?;

        let (input_map, output_tts, input_joint, output_joint, energy) =
            self.compute_gate_data(&fanin, &fanout);
        for &(src, _) in &fanin {
            if self.nodes.contains_key(&src) {
                self.consumers.entry(src).or_default().insert(id);
            }
        }
        self.consumers.entry(id).or_default();
        self.nodes.insert(
            id,
            IncNode {
                fanin,
                fanout,
                input_map,
                output_tts,
                input_joint,
                output_joint,
                energy,
            },
        );

        Ok(EditReport {
            recomputed: 1,
            energy: Some(energy),
            total_entropy: self.total_entropy(),
        })
    }

    pub fn replace_gate(
        &mut self,
        id: u32,
        fanin: Vec<(u32, u32)>,
        fanout: Vec<FanoutEntry>,
    ) -> Result<EditReport, String> {
        ensure!(self.nodes.contains_key(&id), "Node {} does not exist; use add_gate", id);
        self.validate_gate_def(id, &fanin, &fanout)?;

        // Consumers must still find every output index they read.
        if let Some(consumers) = self.consumers.get(&id) {
            for &c in consumers {
                for &(src, out_idx) in &self.nodes[&c].fanin {
                    ensure!(
                        src != id || (out_idx as usize) < fanout.len(),
                        "cannot replace node {}: consumer {} reads output {} but the new fanout has only {} outputs",
                        id,
                        c,
                        out_idx,
                        fanout.len()
                    );
                }
            }
        }

        // Cycle check before mutating anything: a new fanin must not depend
        // on this node (downstream edges are unchanged by the edit).
        let dirty = self.transitive_fanout_including(id);
        for &(src, _) in &fanin {
            ensure!(
                !dirty.contains(&src),
                "cannot replace node {}: fanin {} depends on it (would create a cycle)",
                id,
                src
            );
        }

        // Rewire consumer edges and install the new definition.
        let old_fanin = std::mem::take(&mut self.nodes.get_mut(&id).unwrap().fanin);
        for &(src, _) in &old_fanin {
            if let Some(set) = self.consumers.get_mut(&src) {
                set.remove(&id);
            }
        }
        for &(src, _) in &fanin {
            if self.nodes.contains_key(&src) {
                self.consumers.entry(src).or_default().insert(id);
            }
        }
        {
            let node = self.nodes.get_mut(&id).unwrap();
            node.fanin = fanin;
            node.fanout = fanout;
        }

        let recomputed = self.recompute_dirty(&dirty);
        Ok(EditReport {
            recomputed,
            energy: Some(self.nodes[&id].energy),
            total_entropy: self.total_entropy(),
        })
    }

    pub fn remove_gate(&mut self, id: u32) -> Result<EditReport, String> {
        ensure!(self.nodes.contains_key(&id), "Node {} does not exist", id);
        if let Some(consumers) = self.consumers.get(&id) {
            ensure!(
                consumers.is_empty(),
                "cannot remove node {}: it still feeds nodes {:?}",
                id,
                {
                    let mut ids: Vec<u32> = consumers.iter().copied().collect();
                    ids.sort();
                    ids
                }
            );
        }
        ensure!(
            !self.pos.contains(&id),
            "cannot remove node {}: it is a PO (update pos first)",
            id
        );

        let node = self.nodes.remove(&id).unwrap();
        for &(src, _) in &node.fanin {
            if let Some(set) = self.consumers.get_mut(&src) {
                set.remove(&id);
            }
        }
        self.consumers.remove(&id);

        Ok(EditReport {
            recomputed: 0,
            energy: None,
            total_entropy: self.total_entropy(),
        })
    }

    pub fn gate_energy(&self, id: u32) -> Option<f64> {
        self.nodes.get(&id).map(|n| n.energy)
    }

    /// (gate_id, energy) for every gate, sorted by id.
    pub fn energies(&self) -> Vec<(u32, f64)> {
        let mut out: Vec<(u32, f64)> = self.nodes.iter().map(|(&id, n)| (id, n.energy)).collect();
        out.sort_by_key(|&(id, _)| id);
        out
    }

    /// Sum of per-gate energies, accumulated in gate-id order so repeated
    /// queries are bit-identical.
    pub fn total_entropy(&self) -> f64 {
        self.energies().iter().map(|&(_, e)| e).sum()
    }

    pub fn node_result(&self, id: u32) -> Option<NodeResult> {
        self.nodes.get(&id).map(|n| NodeResult {
            gate_id: id,
            n_inputs: n.input_map.len(),
            n_outputs: n.fanout.len(),
            total: self.total_bits,
            input_joint: n.input_joint.clone(),
            output_joint: n.output_joint.clone(),
        })
    }

    /// Overview JSON in the simulator's input schema, with `level` and
    /// `suport` recomputed from the graph; the result parses back through
    /// `parse_circuit`.
    pub fn to_overview(&self, file_name: &str) -> serde_json::Value {
        let levels = self.compute_levels();
        let supports = self.compute_supports();

        let mut ids: Vec<u32> = self.nodes.keys().copied().collect();
        ids.sort();
        let nodes: Vec<serde_json::Value> = ids
            .iter()
            .map(|&id| {
                let n = &self.nodes[&id];
                let fanin: Vec<[u32; 2]> = n.fanin.iter().map(|&(s, o)| [s, o]).collect();
                let fanout: Vec<serde_json::Value> = n
                    .fanout
                    .iter()
                    .map(|fo| {
                        json!({
                            "input": fo.input_indices,
                            "invert": fo.invert.iter().map(|&b| b as u32).collect::<Vec<u32>>(),
                            "op": fo.op.as_str(),
                        })
                    })
                    .collect();
                json!({
                    "id": id,
                    "fanin": fanin,
                    "fanout": fanout,
                    "level": levels[&id],
                    "suport": supports[&id],
                })
            })
            .collect();

        json!({
            "file_name": file_name,
            "pis": self.pis,
            "pos": self.pos,
            "nodes": nodes,
        })
    }

    /// Recompute the whole circuit from scratch in chunk mode and compare
    /// every joint histogram with the cached state — the plan's central
    /// correctness invariant, as exact integer equality.
    pub fn check_consistency(&self) -> Result<(), String> {
        let circuit = self.rebuild_circuit();
        if circuit.gates.is_empty() {
            return Ok(());
        }
        let block = effective_block_size(self.total_bits, None);
        let results = simulate_chunk(&circuit, 0, self.total_bits, block);
        ensure!(
            results.len() == self.nodes.len(),
            "consistency check: {} gates simulated, {} cached",
            results.len(),
            self.nodes.len()
        );
        for r in &results {
            let node = &self.nodes[&r.gate_id];
            ensure!(
                node.input_joint == r.input_joint,
                "consistency check failed: input_joint of gate {} diverges from scratch simulation",
                r.gate_id
            );
            ensure!(
                node.output_joint == r.output_joint,
                "consistency check failed: output_joint of gate {} diverges from scratch simulation",
                r.gate_id
            );
        }
        Ok(())
    }

    // -- internals -----------------------------------------------------

    fn validate_gate_def(
        &self,
        id: u32,
        fanin: &[(u32, u32)],
        fanout: &[FanoutEntry],
    ) -> Result<(), String> {
        ensure!(
            fanin.len() <= MAX_GATE_ARITY,
            "Node {}: {} fanins exceed the maximum gate arity {}",
            id,
            fanin.len(),
            MAX_GATE_ARITY
        );
        ensure!(
            fanout.len() <= MAX_GATE_ARITY,
            "Node {}: {} fanout outputs exceed the maximum gate arity {}",
            id,
            fanout.len(),
            MAX_GATE_ARITY
        );

        for (fi, &(src, out_idx)) in fanin.iter().enumerate() {
            if self.pi_index.contains_key(&src) {
                ensure!(
                    out_idx == 0,
                    "Node {}: fanin[{}] uses output {} of PI {}; PIs have only output 0",
                    id,
                    fi,
                    out_idx,
                    src
                );
            } else if let Some(src_node) = self.nodes.get(&src) {
                // Reading the node being replaced is a self-loop; the cycle
                // check in replace_gate reports it with a clearer message.
                if src != id {
                    ensure!(
                        (out_idx as usize) < src_node.fanout.len(),
                        "Node {}: fanin[{}] uses output {} of node {}, which has only {} outputs",
                        id,
                        fi,
                        out_idx,
                        src,
                        src_node.fanout.len()
                    );
                }
            } else {
                return Err(format!(
                    "Node {}: fanin[{}] references unknown id {}",
                    id, fi, src
                ));
            }
        }

        for (fo_idx, fo) in fanout.iter().enumerate() {
            ensure!(
                !fo.input_indices.is_empty(),
                "Node {}, fanout[{}]: output must have at least 1 input",
                id,
                fo_idx
            );
            ensure!(
                fo.input_indices.len() == fo.invert.len(),
                "Node {}, fanout[{}]: input and invert must have same length",
                id,
                fo_idx
            );
            for &idx in &fo.input_indices {
                ensure!(
                    idx < fanin.len(),
                    "Node {}, fanout[{}]: input index {} >= fanin len {}",
                    id,
                    fo_idx,
                    idx,
                    fanin.len()
                );
            }
            if fo.op == Op::Wire {
                ensure!(
                    fo.input_indices.len() == 1,
                    "Node {}, fanout[{}]: Wire requires exactly 1 input",
                    id,
                    fo_idx
                );
            }
            if fo.op == Op::Majority {
                ensure!(
                    fo.input_indices.len() % 2 == 1,
                    "Node {}, fanout[{}]: Majority requires odd number of inputs, got {}",
                    id,
                    fo_idx,
                    fo.input_indices.len()
                );
            }
        }
        Ok(())
    }

    fn signal_tt(&self, src: u32, out_idx: u32) -> &[u64] {
        if let Some(&j) = self.pi_index.get(&src) {
            &self.pi_tts[j as usize]
        } else {
            &self.nodes[&src].output_tts[out_idx as usize]
        }
    }

    /// Evaluate one gate over the cached global TTs of its fanins.
    fn compute_gate_data(
        &self,
        fanin: &[(u32, u32)],
        fanout: &[FanoutEntry],
    ) -> (FaninJoint, Vec<Vec<u64>>, Vec<u64>, Vec<u64>, f64) {
        let fanin_tts: Vec<&[u64]> = fanin
            .iter()
            .map(|&(src, out_idx)| self.signal_tt(src, out_idx))
            .collect();
        let output_tts: Vec<Vec<u64>> = fanout
            .iter()
            .map(|fo| {
                let inputs: Vec<(&[u64], bool)> = fo
                    .input_indices
                    .iter()
                    .enumerate()
                    .map(|(i, &idx)| (fanin_tts[idx], fo.invert[i]))
                    .collect();
                eval_output_words(&inputs, fo.op, self.total_bits)
            })
            .collect();
        // Only the signals the outputs actually read enter the joint (see
        // fanin_joint_map); a fanin that never reaches an output would
        // otherwise charge the gate for erased bits it never took in.
        let input_map = fanin_joint_map(fanin, fanout);
        let read_tts: Vec<&[u64]> = input_map.signals.iter().map(|&i| fanin_tts[i]).collect();
        let input_joint = compute_joint_counts(&read_tts, self.n_words, self.total_bits);
        let output_joint = pushforward_output_joint(fanout, &input_map, &input_joint);
        let energy = entropy(&input_joint) - entropy(&output_joint);
        (input_map, output_tts, input_joint, output_joint, energy)
    }

    /// BFS over consumer edges, including the starting node.
    fn transitive_fanout_including(&self, id: u32) -> HashSet<u32> {
        let mut seen: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        seen.insert(id);
        queue.push_back(id);
        while let Some(cur) = queue.pop_front() {
            if let Some(consumers) = self.consumers.get(&cur) {
                for &c in consumers {
                    if seen.insert(c) {
                        queue.push_back(c);
                    }
                }
            }
        }
        seen
    }

    /// Recompute every node in `dirty` in topological order (Kahn over the
    /// fanin edges restricted to the dirty set). Returns how many nodes were
    /// recomputed.
    fn recompute_dirty(&mut self, dirty: &HashSet<u32>) -> usize {
        let mut indeg: HashMap<u32, usize> = HashMap::with_capacity(dirty.len());
        for &d in dirty {
            let distinct_dirty_srcs: HashSet<u32> = self.nodes[&d]
                .fanin
                .iter()
                .map(|&(src, _)| src)
                .filter(|src| dirty.contains(src))
                .collect();
            indeg.insert(d, distinct_dirty_srcs.len());
        }

        let mut ready: VecDeque<u32> = indeg
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(&id, _)| id)
            .collect();
        let mut recomputed = 0usize;
        while let Some(id) = ready.pop_front() {
            let fanin = self.nodes[&id].fanin.clone();
            let fanout = self.nodes[&id].fanout.clone();
            let (input_map, output_tts, input_joint, output_joint, energy) =
                self.compute_gate_data(&fanin, &fanout);
            let node = self.nodes.get_mut(&id).unwrap();
            node.input_map = input_map;
            node.output_tts = output_tts;
            node.input_joint = input_joint;
            node.output_joint = output_joint;
            node.energy = energy;
            recomputed += 1;

            if let Some(consumers) = self.consumers.get(&id) {
                for &c in consumers {
                    if let Some(deg) = indeg.get_mut(&c) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.push_back(c);
                        }
                    }
                }
            }
        }
        assert_eq!(
            recomputed,
            dirty.len(),
            "internal invariant: dirty set contains a cycle"
        );
        recomputed
    }

    /// Longest-path level per node (PIs are level 0, gates start at 1).
    fn compute_levels(&self) -> HashMap<u32, u32> {
        let mut memo: HashMap<u32, u32> = HashMap::with_capacity(self.nodes.len());
        // Iterative DFS so deep circuits cannot overflow the stack.
        for &start in self.nodes.keys() {
            let mut stack = vec![start];
            while let Some(&cur) = stack.last() {
                if memo.contains_key(&cur) || self.pi_index.contains_key(&cur) {
                    stack.pop();
                    continue;
                }
                let pending: Vec<u32> = self.nodes[&cur]
                    .fanin
                    .iter()
                    .map(|&(src, _)| src)
                    .filter(|src| {
                        !self.pi_index.contains_key(src) && !memo.contains_key(src)
                    })
                    .collect();
                if pending.is_empty() {
                    let level = 1 + self.nodes[&cur]
                        .fanin
                        .iter()
                        .map(|&(src, _)| memo.get(&src).copied().unwrap_or(0))
                        .max()
                        .unwrap_or(0);
                    memo.insert(cur, level);
                    stack.pop();
                } else {
                    stack.extend(pending);
                }
            }
        }
        memo
    }

    /// PI support per node as sorted id lists, via a bitmask memo.
    fn compute_supports(&self) -> HashMap<u32, Vec<u32>> {
        let mut memo: HashMap<u32, u64> = HashMap::with_capacity(self.nodes.len());
        for &start in self.nodes.keys() {
            let mut stack = vec![start];
            while let Some(&cur) = stack.last() {
                if memo.contains_key(&cur) || self.pi_index.contains_key(&cur) {
                    stack.pop();
                    continue;
                }
                let pending: Vec<u32> = self.nodes[&cur]
                    .fanin
                    .iter()
                    .map(|&(src, _)| src)
                    .filter(|src| {
                        !self.pi_index.contains_key(src) && !memo.contains_key(src)
                    })
                    .collect();
                if pending.is_empty() {
                    let mut mask = 0u64;
                    for &(src, _) in &self.nodes[&cur].fanin {
                        if let Some(&j) = self.pi_index.get(&src) {
                            mask |= 1u64 << j;
                        } else {
                            mask |= memo[&src];
                        }
                    }
                    memo.insert(cur, mask);
                    stack.pop();
                } else {
                    stack.extend(pending);
                }
            }
        }

        memo.into_iter()
            .map(|(id, mask)| {
                let mut sup: Vec<u32> = (0..self.pis.len())
                    .filter(|&j| mask >> j & 1 == 1)
                    .map(|j| self.pis[j])
                    .collect();
                sup.sort();
                (id, sup)
            })
            .collect()
    }

    /// Circuit view of the cached state, for the from-scratch chunk check.
    fn rebuild_circuit(&self) -> Circuit {
        let node_levels = self.compute_levels();
        let mut levels: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut max_level = 0u32;
        for (&id, &level) in &node_levels {
            levels.entry(level).or_default().push(id);
            max_level = max_level.max(level);
        }
        let gates: HashMap<u32, Gate> = self
            .nodes
            .iter()
            .map(|(&id, n)| {
                (
                    id,
                    Gate {
                        id,
                        fanin: n.fanin.clone(),
                        fanout: n.fanout.clone(),
                        support: Vec::new(), // chunk mode never reads it
                        input_map: n.input_map.clone(),
                    },
                )
            })
            .collect();
        Circuit {
            pis: self.pis.clone(),
            pos: self.pos.clone(),
            pi_set: self.pis.iter().copied().collect(),
            gates,
            max_level,
            levels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;

    fn wire(idx: usize, inverted: bool) -> FanoutEntry {
        FanoutEntry {
            input_indices: vec![idx],
            invert: vec![inverted],
            op: Op::Wire,
        }
    }

    fn binary(op: Op) -> FanoutEntry {
        FanoutEntry {
            input_indices: vec![0, 1],
            invert: vec![false, false],
            op,
        }
    }

    #[test]
    fn incremental_build_matches_scratch_simulation() {
        let mut inc = IncrementalCircuit::new(vec![1, 2, 3], vec![]).unwrap();
        // 10 = AND(1,2); 11 = XOR(10, 3); 12 = wire(!11).
        inc.add_gate(10, vec![(1, 0), (2, 0)], vec![binary(Op::And)]).unwrap();
        inc.add_gate(11, vec![(10, 0), (3, 0)], vec![binary(Op::Xor)]).unwrap();
        let report = inc.add_gate(12, vec![(11, 0)], vec![wire(0, true)]).unwrap();
        inc.set_pos(vec![12]).unwrap();

        assert_eq!(report.recomputed, 1);
        // AND over uniform PIs: H(in)=2, H(out)≈0.811 → ≈1.189.
        assert!((inc.gate_energy(10).unwrap() - 1.188_721_875_540_867).abs() < 1e-12);
        // A wire is lossless: energy 0.
        assert!(inc.gate_energy(12).unwrap().abs() < 1e-12);
        inc.check_consistency().unwrap();
    }

    #[test]
    fn replace_recomputes_only_the_tfo_and_stays_exact() {
        let mut inc = IncrementalCircuit::new(vec![1, 2, 3], vec![]).unwrap();
        inc.add_gate(10, vec![(1, 0), (2, 0)], vec![binary(Op::And)]).unwrap();
        inc.add_gate(11, vec![(10, 0), (3, 0)], vec![binary(Op::Xor)]).unwrap();
        inc.add_gate(12, vec![(11, 0)], vec![wire(0, false)]).unwrap();
        inc.add_gate(20, vec![(1, 0), (3, 0)], vec![binary(Op::Or)]).unwrap();

        // Changing 10 → OR dirties 10, 11, 12 but not the unrelated 20.
        let report = inc.replace_gate(10, vec![(1, 0), (2, 0)], vec![binary(Op::Or)]).unwrap();
        assert_eq!(report.recomputed, 3);
        inc.check_consistency().unwrap();

        // A replace at the frontier touches only itself.
        let report = inc.replace_gate(20, vec![(2, 0), (3, 0)], vec![binary(Op::And)]).unwrap();
        assert_eq!(report.recomputed, 1);
        inc.check_consistency().unwrap();
    }

    #[test]
    fn random_edit_sequences_stay_consistent() {
        // Deterministic xorshift, mirrors the other test rigs.
        let mut state = 0x00dd_bea7_5eed_1234u64;
        let mut rng = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let pis: Vec<u32> = (1..=6).collect();
        let mut inc = IncrementalCircuit::new(pis.clone(), vec![]).unwrap();
        let mut ids: Vec<u32> = pis.clone();

        // Random DAG: each gate reads two earlier signals.
        for id in 100..130u32 {
            let a = ids[(rng() as usize) % ids.len()];
            let b = ids[(rng() as usize) % ids.len()];
            let op = [Op::And, Op::Or, Op::Xor][(rng() as usize) % 3];
            inc.add_gate(id, vec![(a, 0), (b, 0)], vec![binary(op)]).unwrap();
            ids.push(id);
        }
        inc.check_consistency().unwrap();

        // Random replaces; the cycle check rejects bad picks, consistency
        // must hold after every accepted edit.
        let mut accepted = 0;
        for _ in 0..40 {
            let id = 100 + (rng() % 30) as u32;
            let a = ids[(rng() as usize) % ids.len()];
            let b = ids[(rng() as usize) % ids.len()];
            let op = [Op::And, Op::Or, Op::Xor][(rng() as usize) % 3];
            if inc.replace_gate(id, vec![(a, 0), (b, 0)], vec![binary(op)]).is_ok() {
                accepted += 1;
                inc.check_consistency().unwrap();
            }
        }
        assert!(accepted > 0, "no random replace was accepted");
    }

    #[test]
    fn rejects_cycles_removals_in_use_and_shrunk_outputs() {
        let mut inc = IncrementalCircuit::new(vec![1, 2], vec![]).unwrap();
        inc.add_gate(10, vec![(1, 0), (2, 0)], vec![binary(Op::And)]).unwrap();
        inc.add_gate(11, vec![(10, 0)], vec![wire(0, false), wire(0, true)]).unwrap();
        inc.add_gate(12, vec![(11, 1)], vec![wire(0, false)]).unwrap();

        // 10 ← 11 would create a cycle (11 depends on 10).
        let err = inc.replace_gate(10, vec![(11, 0), (2, 0)], vec![binary(Op::And)]).unwrap_err();
        assert!(err.contains("cycle"), "got: {}", err);
        // Self-loop.
        let err = inc.replace_gate(10, vec![(10, 0), (2, 0)], vec![binary(Op::And)]).unwrap_err();
        assert!(err.contains("cycle"), "got: {}", err);
        // 11 still feeds 12.
        let err = inc.remove_gate(11).unwrap_err();
        assert!(err.contains("still feeds"), "got: {}", err);
        // 12 reads output 1 of 11; replacing 11 with a single output breaks it.
        let err = inc.replace_gate(11, vec![(10, 0)], vec![wire(0, false)]).unwrap_err();
        assert!(err.contains("only 1 outputs"), "got: {}", err);

        // Removing from the frontier works and updates the totals.
        inc.remove_gate(12).unwrap();
        assert_eq!(inc.n_gates(), 2);
        inc.check_consistency().unwrap();
    }

    #[test]
    fn overview_round_trips_through_the_parser() {
        let mut inc = IncrementalCircuit::new(vec![1, 2, 3], vec![]).unwrap();
        inc.add_gate(10, vec![(1, 0), (2, 0)], vec![binary(Op::And)]).unwrap();
        inc.add_gate(11, vec![(10, 0), (3, 0)], vec![binary(Op::Xor)]).unwrap();
        inc.set_pos(vec![11]).unwrap();

        let overview = inc.to_overview("roundtrip");
        let (circuit, _) = parse_circuit(&overview.to_string()).unwrap();
        assert_eq!(circuit.gates.len(), 2);
        assert_eq!(circuit.gates[&11].support, vec![1, 2, 3]);

        // The reparsed circuit reproduces the same cached counts.
        let rebuilt = IncrementalCircuit::from_circuit(&circuit).unwrap();
        assert_eq!(
            rebuilt.node_result(11).unwrap().input_joint,
            inc.node_result(11).unwrap().input_joint
        );
        assert!((rebuilt.total_entropy() - inc.total_entropy()).abs() < 1e-12);
    }

    #[test]
    fn from_circuit_matches_incremental_adds() {
        let json = r#"{"file_name":"t","pis":[1,2],"pos":[4],"nodes":[
            {"id":3,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]},
            {"id":4,"fanin":[[3,0]],"fanout":[{"input":[0],"invert":[1],"op":"-"}],"level":2,"suport":[1,2]}
        ]}"#;
        let (circuit, _) = parse_circuit(json).unwrap();
        let inc = IncrementalCircuit::from_circuit(&circuit).unwrap();
        assert_eq!(inc.n_gates(), 2);
        inc.check_consistency().unwrap();
        assert!((inc.gate_energy(4).unwrap()).abs() < 1e-12);
    }
}
