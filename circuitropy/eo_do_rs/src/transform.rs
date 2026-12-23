//! Objetivo: aplicar os algoritmos de cadeia de fanout EO/DO ao overview de um circuito.
//! Entradas: `Overview` com PIs, POs e nodes; politica de selecao (EO ou DO).
//! Saidas: `Overview` com a cadeia aplicada, niveis e suporte recalculados.
//!
//! O resultado e identico ao de `optimization_methods/eo_do.py`, a implementacao
//! de referencia em Python; `tests/test_eo_do.py` compara as duas.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use crate::model::{FanoutEntry, Node, Overview, SUPPORTED_OPS, WIRE_OP};

/// Which consumers of a signal join its chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// One consumer per level, and only while the circuit gets no deeper.
    DepthOriented,
    /// Every consumer, whatever that does to the depth.
    EnergyOriented,
}

/// One output of a PI or node: `(id, output index)`.
type SourceRef = (u32, u32);

/// Rewire `overview` so that signals with several consumers are forwarded from
/// one consumer to the next instead of being broadcast.
///
/// On error the overview is left without nodes and must be discarded.
pub fn apply(overview: &mut Overview, policy: Policy) -> Result<(), String> {
    let nodes = std::mem::take(&mut overview.nodes);
    let mut graph = Graph::new(&overview.pis, &overview.pos, nodes)?;
    // The declared depth, not the recomputed one, is the budget.
    let max_depth = match policy {
        Policy::DepthOriented => graph.nodes.iter().map(|n| n.level).max(),
        Policy::EnergyOriented => None,
    };
    let fanouts = graph.consumers_by_source(&overview.pis);
    graph.recompute_levels()?;

    for (source, mut consumers) in fanouts {
        loop {
            let chain = graph.select(&consumers, policy);
            if chain.len() <= 1 || !graph.try_chain(source, &chain, max_depth)? {
                break;
            }
            consumers.retain(|consumer| !chain.contains(consumer));
        }
    }

    graph.recompute_levels()?;
    graph.recompute_support(&overview.pis);
    overview.nodes = graph.nodes;
    Ok(())
}

/// The circuit indexed for rewiring. Nodes are sorted by id and referred to by
/// position, so ordering positions is the same as ordering ids.
struct Graph {
    nodes: Vec<Node>,
    position: HashMap<u32, usize>,
    pis: HashSet<u32>,
    /// Nodes each node reads, without repetition.
    predecessors: Vec<BTreeSet<usize>>,
    /// Nodes that read each node.
    successors: Vec<BTreeSet<usize>>,
    /// Highest level, valid after `recompute_levels`.
    depth: u32,
}

/// What [`Graph::try_chain`] needs to take a chain back.
struct Undo {
    nodes: Vec<(usize, Node)>,
    levels: Vec<(usize, u32)>,
}

impl Graph {
    fn new(pis: &[u32], pos: &[u32], mut nodes: Vec<Node>) -> Result<Self, String> {
        for node in &nodes {
            validate_node(node)?;
        }
        nodes.sort_by_key(|n| n.id);
        if let Some(pair) = nodes.windows(2).find(|pair| pair[0].id == pair[1].id) {
            return Err(format!("Duplicated node id in overview: {}", pair[0].id));
        }
        let position: HashMap<u32, usize> =
            nodes.iter().enumerate().map(|(i, n)| (n.id, i)).collect();
        if let Some(pi) = pis.iter().find(|pi| position.contains_key(pi)) {
            return Err(format!("Primary inputs and nodes share IDs: {}", pi));
        }
        let pis: HashSet<u32> = pis.iter().copied().collect();
        let driven = |id: &u32| pis.contains(id) || position.contains_key(id);
        if let Some(po) = pos.iter().find(|po| !driven(po)) {
            return Err(format!("Overview output id has no source signal: {}", po));
        }

        let mut graph = Self {
            predecessors: vec![BTreeSet::new(); nodes.len()],
            successors: vec![BTreeSet::new(); nodes.len()],
            nodes,
            position,
            pis,
            depth: 0,
        };
        for i in 0..graph.nodes.len() {
            graph.refresh_edges(i)?;
        }
        Ok(graph)
    }

    /// Every signal that may feed a chain with the nodes that read it, deepest
    /// signals first. Wire outputs only forward another signal, so they start no
    /// chain of their own.
    fn consumers_by_source(&self, pis: &[u32]) -> Vec<(SourceRef, Vec<usize>)> {
        let mut consumers: HashMap<SourceRef, Vec<usize>> =
            pis.iter().map(|&pi| ((pi, 0), Vec::new())).collect();
        for node in &self.nodes {
            for (output, fo) in node.fanout.iter().enumerate() {
                if fo.op != WIRE_OP {
                    consumers.insert((node.id, output as u32), Vec::new());
                }
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            for &[src, output] in &node.fanin {
                if let Some(readers) = consumers.get_mut(&(src, output)) {
                    // Nodes are visited in order: a repeat is always the last.
                    if readers.last() != Some(&i) {
                        readers.push(i);
                    }
                }
            }
        }

        let level = |id: u32| self.position.get(&id).map_or(0, |&i| self.nodes[i].level);
        let mut ordered: Vec<_> = consumers.into_iter().collect();
        ordered.sort_by_key(|&((id, output), _)| Reverse((level(id), id, output)));
        ordered
    }

    /// The consumers to chain next, by level and then id.
    fn select(&self, consumers: &[usize], policy: Policy) -> Vec<usize> {
        let mut chain = consumers.to_vec();
        chain.sort_by_key(|&i| (self.nodes[i].level, i));
        if policy == Policy::DepthOriented {
            chain.dedup_by_key(|&mut i| self.nodes[i].level);
        }
        chain
    }

    /// Chain `chain` from `source`, unless that makes the circuit deeper than
    /// `max_depth`. Returns whether the circuit changed.
    fn try_chain(
        &mut self,
        source: SourceRef,
        chain: &[usize],
        max_depth: Option<u32>,
    ) -> Result<bool, String> {
        let saved = match max_depth {
            Some(_) => chain.iter().map(|&i| (i, self.nodes[i].clone())).collect(),
            None => Vec::new(),
        };
        let rewired = self.make_chain(source, chain);
        for &i in &rewired {
            self.refresh_edges(i)?;
        }
        let undo = Undo {
            nodes: saved,
            levels: self.propagate_levels(&rewired),
        };

        // Chaining never lowers a level, so only nodes that moved can set a new
        // depth.
        let moved = undo.levels.iter().map(|&(i, _)| self.nodes[i].level);
        let depth = moved.fold(self.depth, u32::max);
        if max_depth.is_some_and(|max| depth > max) {
            self.restore(undo, &rewired)?;
            return Ok(false);
        }
        self.depth = depth;
        Ok(!rewired.is_empty())
    }

    /// Leave `chain[0]` reading `source` and make every later node read it from
    /// a wire output of the node before. Returns the nodes that were rewired.
    fn make_chain(&mut self, source: SourceRef, chain: &[usize]) -> Vec<usize> {
        let mut rewired = Vec::with_capacity(chain.len());
        // The signal to look for in the current node: the source itself in the
        // first one, the previous node's wire in the others.
        let mut carried = source;
        for (step, &i) in chain.iter().enumerate() {
            let node = &mut self.nodes[i];
            if step > 0 {
                for r in node.fanin.iter_mut().filter(|r| (r[0], r[1]) == source) {
                    *r = [carried.0, carried.1];
                }
                merge_repeated_fanins(node);
                rewired.push(i);
            }
            if step + 1 < chain.len() {
                let input = node
                    .fanin
                    .iter()
                    .position(|r| (r[0], r[1]) == carried)
                    .expect("every chained node reads the source");
                carried = (node.id, wire_output(node, input));
            }
        }
        rewired
    }

    fn restore(&mut self, undo: Undo, rewired: &[usize]) -> Result<(), String> {
        for (i, level) in undo.levels {
            self.nodes[i].level = level;
        }
        // Restored last: the copies also carry the levels from before the chain.
        for (i, node) in undo.nodes {
            self.nodes[i] = node;
        }
        for &i in rewired {
            self.refresh_edges(i)?;
        }
        Ok(())
    }

    /// Bring the dependency edges of node `i` in line with its fanin, checking
    /// that every reference exists.
    fn refresh_edges(&mut self, i: usize) -> Result<(), String> {
        let node = &self.nodes[i];
        let mut current = BTreeSet::new();
        for &[src, output] in &node.fanin {
            if self.pis.contains(&src) {
                if output != 0 {
                    return Err(format!(
                        "Node {} references primary input {} with invalid output index {}",
                        node.id, src, output
                    ));
                }
                continue;
            }
            let &p = self
                .position
                .get(&src)
                .ok_or_else(|| format!("Node {} references unknown fanin id: {}", node.id, src))?;
            let n_outputs = self.nodes[p].fanout.len();
            if output as usize >= n_outputs {
                return Err(format!(
                    "Node {} references node {} output index {}, but that node has only {} outputs",
                    node.id, src, output, n_outputs
                ));
            }
            current.insert(p);
        }

        let previous = std::mem::replace(&mut self.predecessors[i], current);
        for &p in previous.difference(&self.predecessors[i]) {
            self.successors[p].remove(&i);
        }
        for &p in self.predecessors[i].difference(&previous) {
            self.successors[p].insert(i);
        }
        Ok(())
    }

    fn computed_level(&self, i: usize) -> u32 {
        if self.nodes[i].fanin.is_empty() {
            return 0;
        }
        let levels = self.predecessors[i].iter().map(|&p| self.nodes[p].level);
        levels.max().unwrap_or(0) + 1
    }

    /// Update the levels downstream of `start`. Returns the previous level of
    /// every node that moved, each listed once.
    ///
    /// Shallow nodes go first, so most are settled before their consumers look
    /// at them. The order only affects speed: a node is queued again whenever
    /// something it reads moves.
    fn propagate_levels(&mut self, start: &[usize]) -> Vec<(usize, u32)> {
        let mut before: HashMap<usize, u32> = HashMap::new();
        let mut queue: BTreeSet<(u32, usize)> =
            start.iter().map(|&i| (self.nodes[i].level, i)).collect();
        while let Some((level, i)) = queue.pop_first() {
            let new_level = self.computed_level(i);
            if new_level == level {
                continue;
            }
            before.entry(i).or_insert(level);
            self.nodes[i].level = new_level;
            queue.extend(self.successors[i].iter().map(|&s| (self.nodes[s].level, s)));
        }
        before.into_iter().collect()
    }

    /// Node positions with every node after the ones it reads.
    fn topological_order(&self) -> Result<Vec<usize>, String> {
        let mut missing: Vec<usize> = self.predecessors.iter().map(BTreeSet::len).collect();
        let mut ready: BinaryHeap<Reverse<usize>> = (0..missing.len())
            .filter(|&i| missing[i] == 0)
            .map(Reverse)
            .collect();
        let mut order = Vec::with_capacity(missing.len());
        while let Some(Reverse(i)) = ready.pop() {
            order.push(i);
            for &s in &self.successors[i] {
                missing[s] -= 1;
                if missing[s] == 0 {
                    ready.push(Reverse(s));
                }
            }
        }
        if order.len() < missing.len() {
            return Err(String::from("The circuit overview contains a cycle"));
        }
        Ok(order)
    }

    fn recompute_levels(&mut self) -> Result<(), String> {
        for i in self.topological_order()? {
            self.nodes[i].level = self.computed_level(i);
        }
        self.depth = self.nodes.iter().map(|n| n.level).max().unwrap_or(0);
        Ok(())
    }

    /// Recompute `suport`: the PIs each node depends on, sorted by id. Levels
    /// must be up to date.
    fn recompute_support(&mut self, pis: &[u32]) {
        let pis: Vec<u32> = pis.iter().copied().collect::<BTreeSet<u32>>().into_iter().collect();
        let bit_of: HashMap<u32, usize> = pis.iter().enumerate().map(|(b, &pi)| (pi, b)).collect();
        // One bit per PI, one row per node.
        let n_words = pis.len().div_ceil(64);
        let mut masks = vec![0u64; n_words * self.nodes.len()];

        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by_key(|&i| self.nodes[i].level);
        let mut mask = vec![0u64; n_words];
        for i in order {
            mask.fill(0);
            for r in &self.nodes[i].fanin {
                if let Some(&bit) = bit_of.get(&r[0]) {
                    mask[bit / 64] |= 1 << (bit % 64);
                }
            }
            for &p in &self.predecessors[i] {
                for (word, &other) in mask.iter_mut().zip(&masks[p * n_words..]) {
                    *word |= other;
                }
            }
            masks[i * n_words..(i + 1) * n_words].copy_from_slice(&mask);
            self.nodes[i].suport = pis
                .iter()
                .enumerate()
                .filter(|&(bit, _)| mask[bit / 64] >> (bit % 64) & 1 == 1)
                .map(|(_, &pi)| pi)
                .collect();
        }
    }
}

/// Checks that need nothing but the node itself.
fn validate_node(node: &Node) -> Result<(), String> {
    if node.fanout.is_empty() {
        return Err(format!(
            "Node {} field 'fanout' must be a non-empty list",
            node.id
        ));
    }
    for (fo_idx, fo) in node.fanout.iter().enumerate() {
        if fo.input.len() != fo.invert.len() {
            return Err(format!(
                "Node {} fanout[{}] fields 'input' and 'invert' must have the same length",
                node.id, fo_idx
            ));
        }
        if !SUPPORTED_OPS.contains(&fo.op.as_str()) {
            return Err(format!(
                "Unsupported node operator for id {} fanout[{}]: {}",
                node.id, fo_idx, fo.op
            ));
        }
        if let Some(flag) = fo.invert.iter().find(|&&flag| flag > 1) {
            return Err(format!(
                "Node {} fanout[{}] has invalid invert flag: {}",
                node.id, fo_idx, flag
            ));
        }
        if fo.input.iter().any(|&idx| idx >= node.fanin.len()) {
            return Err(format!(
                "Node {} fanout[{}] references invalid fanin index",
                node.id, fo_idx
            ));
        }
    }
    Ok(())
}

/// Index of the output of `node` that forwards fanin `input` unchanged, added
/// if there is none yet.
fn wire_output(node: &mut Node, input: usize) -> u32 {
    let existing = node
        .fanout
        .iter()
        .position(|fo| fo.op == WIRE_OP && fo.input == [input] && fo.invert == [0]);
    let index = existing.unwrap_or_else(|| {
        node.fanout.push(FanoutEntry {
            input: vec![input],
            invert: vec![0],
            op: WIRE_OP.to_string(),
        });
        node.fanout.len() - 1
    });
    index as u32
}

/// Collapse fanin positions that carry the same signal into the first of them.
fn merge_repeated_fanins(node: &mut Node) {
    let mut merged: Vec<[u32; 2]> = Vec::with_capacity(node.fanin.len());
    let new_index: Vec<usize> = node
        .fanin
        .iter()
        .map(|r| {
            merged.iter().position(|kept| kept == r).unwrap_or_else(|| {
                merged.push(*r);
                merged.len() - 1
            })
        })
        .collect();
    if merged.len() == node.fanin.len() {
        return;
    }
    node.fanin = merged;
    for idx in node.fanout.iter_mut().flat_map(|fo| &mut fo.input) {
        *idx = new_index[*idx];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(id: u32, fanin: &[u32], level: u32) -> Node {
        Node {
            id,
            fanin: fanin.iter().map(|&src| [src, 0]).collect(),
            fanout: vec![FanoutEntry {
                input: (0..fanin.len()).collect(),
                invert: vec![0; fanin.len()],
                op: String::from("&"),
            }],
            level,
            suport: Vec::new(),
        }
    }

    fn overview(pis: &[u32], pos: &[u32], nodes: Vec<Node>) -> Overview {
        Overview {
            file_name: String::from("t"),
            pis: pis.to_vec(),
            pos: pos.to_vec(),
            nodes,
        }
    }

    /// PI 0 feeds gates 10, 11 and 12, all on level 1.
    fn broadcast() -> Overview {
        let nodes = vec![gate(10, &[0, 1], 1), gate(11, &[0, 2], 1), gate(12, &[0, 3], 1)];
        overview(&[0, 1, 2, 3], &[10, 11, 12], nodes)
    }

    #[test]
    fn energy_oriented_forwards_the_signal_through_every_consumer() {
        let mut circuit = broadcast();
        apply(&mut circuit, Policy::EnergyOriented).unwrap();

        let fanins: Vec<_> = circuit.nodes.iter().map(|n| n.fanin.clone()).collect();
        assert_eq!(
            fanins,
            [vec![[0, 0], [1, 0]], vec![[10, 1], [2, 0]], vec![[11, 1], [3, 0]]]
        );
        let levels: Vec<u32> = circuit.nodes.iter().map(|n| n.level).collect();
        assert_eq!(levels, [1, 2, 3]);
        assert_eq!(circuit.nodes[2].suport, [0, 1, 2, 3]);
        // The last consumer has nobody to forward the signal to.
        assert_eq!(circuit.nodes[2].fanout.len(), 1);
    }

    #[test]
    fn depth_oriented_never_exceeds_the_original_depth() {
        // One consumer per level: siblings on the same level stay broadcast.
        let mut circuit = broadcast();
        apply(&mut circuit, Policy::DepthOriented).unwrap();
        assert!(circuit.nodes.iter().all(|n| n.level == 1 && n.fanout.len() == 1));

        // PI 0 is read on levels 1 and 2, so it can be forwarded for free.
        let nodes = vec![gate(10, &[0, 1], 1), gate(11, &[10, 0], 2)];
        let mut circuit = overview(&[0, 1], &[11], nodes);
        apply(&mut circuit, Policy::DepthOriented).unwrap();
        assert_eq!(circuit.nodes[1].fanin, [[10, 0], [10, 1]]);
        assert_eq!(circuit.nodes[1].level, 2);
    }

    #[test]
    fn rejected_chains_leave_no_trace() {
        let nodes = vec![
            gate(10, &[0, 1], 1),
            gate(11, &[10, 2], 2),
            gate(12, &[1, 2], 1),
            gate(13, &[12, 11], 3),
        ];
        let mut circuit = overview(&[0, 1, 2], &[13], nodes);
        // The declared depth is the budget. The circuit already exceeds this
        // one, so every chain is refused.
        for node in &mut circuit.nodes {
            node.level = 0;
        }
        let before = circuit.clone();
        apply(&mut circuit, Policy::DepthOriented).unwrap();
        for (new, old) in circuit.nodes.iter().zip(&before.nodes) {
            assert_eq!(new.fanin, old.fanin);
            assert_eq!(new.fanout.len(), old.fanout.len());
        }
        let levels: Vec<u32> = circuit.nodes.iter().map(|n| n.level).collect();
        assert_eq!(levels, [1, 2, 1, 3]);
    }

    #[test]
    fn malformed_gates_are_errors() {
        let broken = |change: fn(&mut Node)| {
            let mut node = gate(10, &[0, 1], 1);
            change(&mut node);
            overview(&[0, 1], &[10], vec![node])
        };
        let cases = [
            (broken(|n| n.fanout.clear()), "non-empty list"),
            (broken(|n| n.fanout[0].invert.truncate(1)), "same length"),
            (broken(|n| n.fanout[0].op = String::from("NAND")), "Unsupported node operator"),
            (broken(|n| n.fanout[0].invert[0] = 2), "invalid invert flag: 2"),
            (broken(|n| n.fanout[0].input[1] = 2), "invalid fanin index"),
            (broken(|n| n.fanin[1] = [0, 1]), "invalid output index 1"),
            (
                overview(&[0], &[], vec![gate(5, &[0], 1), Node {
                    fanin: vec![[5, 3]],
                    ..gate(6, &[0], 2)
                }]),
                "has only 1 outputs",
            ),
        ];
        for (mut circuit, expected) in cases {
            let error = apply(&mut circuit, Policy::EnergyOriented).unwrap_err();
            assert!(error.contains(expected), "got {:?}", error);
        }
    }

    #[test]
    fn malformed_overviews_are_errors() {
        let cases = [
            (overview(&[0], &[10], vec![gate(10, &[7], 1)]), "unknown fanin id: 7"),
            (overview(&[0], &[9], vec![gate(10, &[0], 1)]), "no source signal: 9"),
            (overview(&[0], &[], vec![gate(0, &[0], 1)]), "share IDs: 0"),
            (
                overview(&[0], &[], vec![gate(5, &[0], 1), gate(5, &[0], 1)]),
                "Duplicated node id in overview: 5",
            ),
            (
                overview(&[], &[], vec![gate(5, &[6], 1), gate(6, &[5], 1)]),
                "contains a cycle",
            ),
        ];
        for (mut circuit, expected) in cases {
            let error = apply(&mut circuit, Policy::EnergyOriented).unwrap_err();
            assert!(error.contains(expected), "got {:?}", error);
        }
    }
}
