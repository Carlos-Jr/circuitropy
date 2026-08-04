//! Objetivo: executar a simulacao chunk em blocos verticais paralelos da tabela-verdade.
//! Entradas: `Circuit` inteiro, `start`, `count` e o tamanho de bloco da janela simulada.
//! Saidas: `Vec<NodeResult>` com contagens acumuladas para todas as nodes na faixa.

use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::circuit::Circuit;
use crate::sim::shared::{
    compute_gate_refcounts, compute_joint_counts, eval_output_words, gen_pi_word,
    last_word_mask_from_total, pushforward_output_joint, release_refcount, NodeResult,
};

/// Default number of truth-table vectors per block: at 2^20 vectors one
/// signal occupies 16 KiB, small enough to stay hot in cache across levels.
pub const DEFAULT_BLOCK_VECTORS: u64 = 1 << 20;

/// Auto-tuning never shrinks blocks below this (2 KiB per signal); smaller
/// blocks pay more in per-block setup than they gain in parallelism.
pub const MIN_AUTO_BLOCK_VECTORS: u64 = 1 << 14;

/// Resolve a fanin signal to a word-vector reference.
fn resolve_fanin_sig<'a>(
    src_id: u32,
    src_output_idx: u32,
    pi_sigs: &'a HashMap<u32, Vec<u64>>,
    sig_store: &'a HashMap<u32, Vec<Vec<u64>>>,
) -> &'a [u64] {
    if let Some(pi_sig) = pi_sigs.get(&src_id) {
        debug_assert_eq!(src_output_idx, 0, "PI {} has only output 0", src_id);
        pi_sig.as_slice()
    } else {
        let outputs = sig_store
            .get(&src_id)
            .unwrap_or_else(|| panic!("Signal {} not found in stores", src_id));
        outputs[src_output_idx as usize].as_slice()
    }
}

/// Collect all PIs referenced by any gate fanin.
pub(crate) fn collect_needed_pis(circuit: &Circuit) -> HashSet<u32> {
    let mut needed_pis: HashSet<u32> = HashSet::new();
    for gate in circuit.gates.values() {
        for &(src_id, _) in &gate.fanin {
            if circuit.pi_set.contains(&src_id) {
                needed_pis.insert(src_id);
            }
        }
    }
    needed_pis
}

/// Pick the block size: the requested value when given, otherwise shrink the
/// default until there are at least ~4 blocks per rayon thread (so small
/// runs still feed every core) or the minimum auto block size is reached.
pub fn effective_block_size(count: u64, requested: Option<u64>) -> u64 {
    if let Some(block) = requested {
        return block;
    }
    let target_blocks = rayon::current_num_threads() as u64 * 4;
    let mut block = DEFAULT_BLOCK_VECTORS;
    while block > MIN_AUTO_BLOCK_VECTORS && count.div_ceil(block) < target_blocks {
        block /= 2;
    }
    block
}

/// Mirror the allocation/release pattern of one block simulation to estimate
/// the peak number of simultaneously live signal word-vectors per block
/// (PI signals plus gate output signals). PI signals stay alive for the
/// whole block; gates are processed one at a time and sources are released
/// as soon as their last consumer finishes.
pub fn estimate_peak_live_vectors(circuit: &Circuit) -> usize {
    let refcounts = compute_gate_refcounts(circuit);
    let mut stored_outputs: HashMap<u32, usize> = HashMap::new();
    let mut live = collect_needed_pis(circuit).len();
    let mut peak = live;

    for level in 1..=circuit.max_level {
        let Some(gate_ids) = circuit.levels.get(&level) else {
            continue;
        };

        for gid in gate_ids {
            let g = &circuit.gates[gid];
            live += g.fanout.len();
            peak = peak.max(live);
            stored_outputs.insert(g.id, g.fanout.len());

            for &(src_id, _) in &g.fanin {
                if release_refcount(&refcounts, src_id) {
                    if let Some(n) = stored_outputs.remove(&src_id) {
                        live -= n;
                    }
                }
            }
            if release_refcount(&refcounts, g.id) {
                if let Some(n) = stored_outputs.remove(&g.id) {
                    live -= n;
                }
            }
        }
    }

    peak
}

/// Bytes of one full set of per-gate joint input histograms — the accumulator
/// each worker thread keeps while folding block results. Output histograms are
/// derived once from the merged input histograms and never live per thread.
pub fn input_histogram_bytes(circuit: &Circuit) -> u128 {
    circuit
        .gates
        .values()
        .map(|g| (1u128 << g.input_map.len()) * 8)
        .sum()
}

/// Bytes of the final per-gate joint output histograms, materialized once at
/// the end of the run (pushforward of the merged input histograms).
pub fn output_histogram_bytes(circuit: &Circuit) -> u128 {
    circuit
        .gates
        .values()
        .map(|g| (1u128 << g.fanout.len()) * 8)
        .sum()
}

pub fn simulate_chunk(
    circuit: &Circuit,
    start: u64,
    count: u64,
    block_vectors: u64,
) -> Vec<NodeResult> {
    assert!(count > 0, "count must be > 0");
    assert!(block_vectors > 0, "block size must be > 0");
    assert!(
        circuit.pis.len() <= 64,
        "Only up to 64 PIs supported in chunk mode"
    );
    if circuit.pis.len() < 64 {
        let total = 1u64 << circuit.pis.len();
        assert!(
            start < total && count <= total - start,
            "chunk range [{}, {}+{}) exceeds the 2^{} truth-table vectors; patterns would repeat and be counted multiple times",
            start,
            start,
            count,
            circuit.pis.len()
        );
    }

    let pi_index: HashMap<u32, u32> = circuit
        .pis
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i as u32))
        .collect();
    let needed_pis = collect_needed_pis(circuit);

    let n_blocks = count.div_ceil(block_vectors);

    eprintln!(
        "  Chunk [{}, {}+{}) — {} gates, {} blocks × {} vectors ({} words/block-signal), needed PIs: {}",
        start,
        start,
        count,
        circuit.gates.len(),
        n_blocks,
        block_vectors,
        block_vectors.min(count).div_ceil(64),
        needed_pis.len(),
    );

    let progress_step = (n_blocks / 20).max(1);
    let blocks_done = AtomicU64::new(0);

    // Vertical parallelism: each task simulates the whole circuit over one
    // block; rayon folds block histograms into per-thread accumulators and
    // reduces those into the final result. Histogram sums are u64 additions,
    // so the merged output is deterministic regardless of scheduling.
    let merged = (0..n_blocks)
        .into_par_iter()
        .fold(
            || None::<Vec<NodeResult>>,
            |acc, b| {
                let block_start = start + b * block_vectors;
                let block_count = block_vectors.min(count - b * block_vectors);
                let block_results =
                    simulate_block(circuit, &needed_pis, &pi_index, block_start, block_count);

                let done = blocks_done.fetch_add(1, Ordering::Relaxed) + 1;
                if n_blocks > 1 && done % progress_step == 0 {
                    eprintln!("  blocks {}/{} done", done, n_blocks);
                }

                Some(match acc {
                    None => block_results,
                    Some(mut acc) => {
                        accumulate_results(&mut acc, &block_results);
                        acc
                    }
                })
            },
        )
        .reduce(
            || None,
            |a, b| match (a, b) {
                (None, x) | (x, None) => x,
                (Some(mut a), Some(b)) => {
                    accumulate_results(&mut a, &b);
                    Some(a)
                }
            },
        );

    let mut results = merged.unwrap_or_default();

    // Blocks only count joint input patterns; every output is a deterministic
    // function of the fanin pattern, so the joint output histogram is derived
    // once here from the merged input histogram.
    results.par_iter_mut().for_each(|r| {
        let g = &circuit.gates[&r.gate_id];
        r.output_joint = pushforward_output_joint(&g.fanout, &g.input_map, &r.input_joint);
    });

    results
}

/// Sum `src` histograms into `dst`. Both come from `simulate_block` over the
/// same circuit, so they are sorted by gate_id with identical schemas. Only
/// input histograms exist at this stage (output histograms are derived after
/// the reduce).
fn accumulate_results(dst: &mut [NodeResult], src: &[NodeResult]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        debug_assert_eq!(d.gate_id, s.gate_id);
        d.total += s.total;
        for (x, &y) in d.input_joint.iter_mut().zip(s.input_joint.iter()) {
            *x += y;
        }
    }
}

/// Simulate the whole circuit sequentially over one block of the truth table.
fn simulate_block(
    circuit: &Circuit,
    needed_pis: &HashSet<u32>,
    pi_index: &HashMap<u32, u32>,
    start: u64,
    count: u64,
) -> Vec<NodeResult> {
    let n_words = count.div_ceil(64) as usize;
    let last_mask = last_word_mask_from_total(count);

    // Generate PI signal vectors for this block only.
    let mut pi_sigs: HashMap<u32, Vec<u64>> = HashMap::with_capacity(needed_pis.len());
    for &pi_id in needed_pis {
        let j = pi_index[&pi_id];
        let mut words: Vec<u64> = (0..n_words)
            .map(|w| gen_pi_word(start + w as u64 * 64, j))
            .collect();
        if last_mask != !0u64 {
            if let Some(lw) = words.last_mut() {
                *lw &= last_mask;
            }
        }
        pi_sigs.insert(pi_id, words);
    }

    let refcounts = compute_gate_refcounts(circuit);
    let mut sig_store: HashMap<u32, Vec<Vec<u64>>> = HashMap::new();
    let mut results: Vec<NodeResult> = Vec::with_capacity(circuit.gates.len());

    for level in 1..=circuit.max_level {
        let Some(gate_ids) = circuit.levels.get(&level) else {
            continue;
        };

        for gid in gate_ids {
            let g = &circuit.gates[gid];

            // Resolve all fanin signals.
            let fanin_sigs: Vec<&[u64]> = g
                .fanin
                .iter()
                .map(|&(src_id, src_out_idx)| {
                    resolve_fanin_sig(src_id, src_out_idx, &pi_sigs, &sig_store)
                })
                .collect();

            // Evaluate each fanout entry.
            let output_tts: Vec<Vec<u64>> = g
                .fanout
                .iter()
                .map(|fo| {
                    let inputs: Vec<(&[u64], bool)> = fo
                        .input_indices
                        .iter()
                        .enumerate()
                        .map(|(i, &idx)| (fanin_sigs[idx], fo.invert[i]))
                        .collect();
                    eval_output_words(&inputs, fo.op, count)
                })
                .collect();

            // Only the signals the outputs actually read enter the joint: a
            // fanin the gate never reads is not information it takes in
            // (see fanin_joint_map).
            let input_refs: Vec<&[u64]> =
                g.input_map.signals.iter().map(|&i| fanin_sigs[i]).collect();
            let input_joint = compute_joint_counts(&input_refs, n_words, count);

            results.push(NodeResult {
                gate_id: g.id,
                n_inputs: g.input_map.len(),
                n_outputs: output_tts.len(),
                total: count,
                input_joint,
                // Derived from the merged input histogram after the reduce.
                output_joint: Vec::new(),
            });

            drop(fanin_sigs);
            sig_store.insert(g.id, output_tts);

            for &(src_id, _) in &g.fanin {
                if release_refcount(&refcounts, src_id) {
                    sig_store.remove(&src_id);
                }
            }
            if release_refcount(&refcounts, g.id) {
                sig_store.remove(&g.id);
            }
        }
    }

    results.sort_by_key(|r| r.gate_id);
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{fanin_joint_map, FanoutEntry, Gate, Op};
    use std::collections::BTreeMap;

    fn gate(id: u32, fanin: Vec<(u32, u32)>, fanout: Vec<FanoutEntry>, support: Vec<u32>) -> Gate {
        let input_map = fanin_joint_map(&fanin, &fanout);
        Gate {
            id,
            fanin,
            fanout,
            support,
            input_map,
        }
    }

    /// PIs 1,2 → gate 3 = AND(1,2) at level 1 → gate 4 = wire(3) at level 2.
    fn and_wire_circuit() -> Circuit {
        let gate3 = gate(
            3,
            vec![(1, 0), (2, 0)],
            vec![FanoutEntry {
                input_indices: vec![0, 1],
                invert: vec![false, false],
                op: Op::And,
            }],
            vec![1, 2],
        );
        let gate4 = gate(
            4,
            vec![(3, 0)],
            vec![FanoutEntry {
                input_indices: vec![0],
                invert: vec![false],
                op: Op::Wire,
            }],
            vec![1, 2],
        );

        let mut gates = HashMap::new();
        gates.insert(3, gate3);
        gates.insert(4, gate4);
        let mut levels = BTreeMap::new();
        levels.insert(1, vec![3]);
        levels.insert(2, vec![4]);

        Circuit {
            pis: vec![1, 2],
            pos: vec![4],
            pi_set: [1, 2].into_iter().collect(),
            gates,
            max_level: 2,
            levels,
        }
    }

    #[test]
    fn estimates_peak_live_vectors_for_chained_gates() {
        // Peak at gate 4: 2 PI vectors + gate 3 output (still referenced)
        // + gate 4 output just materialized = 4.
        assert_eq!(estimate_peak_live_vectors(&and_wire_circuit()), 4);
    }

    #[test]
    fn simulates_full_table_of_minimal_circuit() {
        let results = simulate_chunk(&and_wire_circuit(), 0, 4, 4);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].gate_id, 3);
        assert_eq!(results[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(results[0].output_joint, vec![3, 1]);
        assert_eq!(results[1].gate_id, 4);
        assert_eq!(results[1].input_joint, vec![3, 1]);
        assert_eq!(results[1].output_joint, vec![3, 1]);
    }

    #[test]
    fn split_blocks_match_single_block_run() {
        let circuit = and_wire_circuit();
        let single = simulate_chunk(&circuit, 0, 4, 4);
        // Uneven split [0,3) + [3,4) and per-vector blocks must agree.
        assert_eq!(simulate_chunk(&circuit, 0, 4, 3), single);
        assert_eq!(simulate_chunk(&circuit, 0, 4, 1), single);
        // Unaligned start with odd block size.
        let tail = simulate_chunk(&circuit, 1, 3, 3);
        assert_eq!(simulate_chunk(&circuit, 1, 3, 2), tail);
    }

    #[test]
    fn multi_output_gate_output_joint_matches_hand_computed_counts() {
        // Node 3 over PIs 1 (MSB), 2: outputs [AND, wire(PI1), NOT PI2].
        // Truth table rows (PI1, PI2): 00, 01, 10, 11 →
        //   output patterns (AND, PI1, !PI2): 001, 000, 011, 110 → q = 1, 0, 3, 6.
        let gate3 = gate(
            3,
            vec![(1, 0), (2, 0)],
            vec![
                FanoutEntry {
                    input_indices: vec![0, 1],
                    invert: vec![false, false],
                    op: Op::And,
                },
                FanoutEntry {
                    input_indices: vec![0],
                    invert: vec![false],
                    op: Op::Wire,
                },
                FanoutEntry {
                    input_indices: vec![1],
                    invert: vec![true],
                    op: Op::Wire,
                },
            ],
            vec![1, 2],
        );
        let mut gates = HashMap::new();
        gates.insert(3, gate3);
        let mut levels = BTreeMap::new();
        levels.insert(1, vec![3]);
        let circuit = Circuit {
            pis: vec![1, 2],
            pos: vec![3],
            pi_set: [1, 2].into_iter().collect(),
            gates,
            max_level: 1,
            levels,
        };

        let results = simulate_chunk(&circuit, 0, 4, 4);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].n_outputs, 3);
        assert_eq!(results[0].input_joint, vec![1, 1, 1, 1]);
        let mut want = vec![0u64; 8];
        want[1] = 1;
        want[0] = 1;
        want[3] = 1;
        want[6] = 1;
        assert_eq!(results[0].output_joint, want);
        // Split blocks must agree with the single-block run.
        assert_eq!(simulate_chunk(&circuit, 0, 4, 1), results);
    }

    #[test]
    fn effective_block_size_respects_request_and_shrinks_for_small_counts() {
        assert_eq!(effective_block_size(1 << 30, Some(12345)), 12345);
        assert_eq!(effective_block_size(1 << 45, None), DEFAULT_BLOCK_VECTORS);
        let small = effective_block_size(1 << 16, None);
        assert!(small >= MIN_AUTO_BLOCK_VECTORS && small <= DEFAULT_BLOCK_VECTORS);
    }

    #[test]
    #[should_panic(expected = "exceeds the 2^2 truth-table vectors")]
    fn rejects_range_beyond_truth_table() {
        simulate_chunk(&and_wire_circuit(), 0, 8, DEFAULT_BLOCK_VECTORS);
    }
}
