//! Objetivo: executar a simulacao chunk em blocos verticais paralelos da tabela-verdade.
//! Entradas: `Circuit` inteiro, `start`, `count` e o tamanho de bloco da janela simulada.
//! Saidas: `Vec<NodeResult>` com contagens acumuladas para todas as nodes na faixa.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::circuit::Circuit;
use crate::sim::schedule::Schedule;
use crate::sim::shared::{
    add_joint_counts, eval_output_into, gen_pi_word, NodeResult,
};

/// Bounds of the automatic block size, in vectors.
pub const MAX_AUTO_BLOCK_VECTORS: u64 = 1 << 20;
pub const MIN_AUTO_BLOCK_VECTORS: u64 = 1 << 14;

/// Signal storage one thread should keep within, so that a block's live signals
/// stay in the cache closest to its core.
const TARGET_THREAD_BYTES: u64 = 1 << 20;

/// Pick the block size: the requested value when given, otherwise the largest
/// power of two whose live signals fit [`TARGET_THREAD_BYTES`], shrunk until
/// there are at least ~4 blocks per rayon thread so small runs feed every core.
pub fn effective_block_size(count: u64, live_signals: u32, requested: Option<u64>) -> u64 {
    if let Some(block) = requested {
        return block;
    }
    let target_blocks = rayon::current_num_threads() as u64 * 4;
    let mut block = MAX_AUTO_BLOCK_VECTORS;
    while block > MIN_AUTO_BLOCK_VECTORS
        && (block / 8 * u64::from(live_signals) > TARGET_THREAD_BYTES
            || count.div_ceil(block) < target_blocks)
    {
        block /= 2;
    }
    block
}

/// Bytes of one full set of per-gate joint input histograms — the accumulator
/// each worker thread keeps across its blocks. Output histograms are derived
/// once from the merged input histograms and never live per thread.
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

/// Simulate the vectors `[start, start + count)` of the global truth table on
/// the CPU, `block_vectors` at a time.
///
/// Panics when the range is empty or leaves the table; [`crate::api::simulate`]
/// validates it first and reports an error instead.
pub fn simulate_chunk(
    circuit: &Circuit,
    start: u64,
    count: u64,
    block_vectors: u64,
) -> Vec<NodeResult> {
    simulate_schedule(circuit, &Schedule::new(circuit), start, count, block_vectors)
}

/// [`simulate_chunk`] over an already built schedule of `circuit`.
pub(crate) fn simulate_schedule(
    circuit: &Circuit,
    schedule: &Schedule,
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
    if let Some(message) = crate::api::chunk_range_error(circuit.pis.len(), start, count) {
        panic!("{}", message);
    }

    let n_blocks = count.div_ceil(block_vectors);
    let block_words = block_vectors.min(count).div_ceil(64) as usize;
    eprintln!(
        "  Chunk [{}, {}+{}) — {} gates, {} blocks × {} vectors ({} words/block-signal), needed PIs: {}",
        start,
        start,
        count,
        circuit.gates.len(),
        n_blocks,
        block_vectors,
        block_words,
        schedule.pis.len(),
    );

    // Where each gate's bins start in the flat histogram of a worker.
    let mut offsets = Vec::with_capacity(schedule.gates.len());
    let mut n_bins = 0usize;
    for g in &schedule.gates {
        offsets.push(n_bins);
        n_bins += 1usize << g.gate.input_map.len();
    }

    // Vertical parallelism: every worker takes the next free block, runs the
    // whole circuit over it and adds to its own histogram. Counts are integers,
    // so the merged result does not depend on which worker ran which block.
    let progress_step = (n_blocks / 20).max(1);
    let next_block = AtomicU64::new(0);
    let blocks_done = AtomicU64::new(0);
    let work = || {
        let mut worker: Option<Worker> = None;
        loop {
            let b = next_block.fetch_add(1, Ordering::Relaxed);
            if b >= n_blocks {
                return worker.map(|w| w.histogram);
            }
            let offset = b * block_vectors;
            worker
                .get_or_insert_with(|| Worker::new(schedule, block_words, n_bins))
                .run_block(
                    schedule,
                    &offsets,
                    start.wrapping_add(offset),
                    block_vectors.min(count - offset),
                );

            let done = blocks_done.fetch_add(1, Ordering::Relaxed) + 1;
            if n_blocks > 1 && done.is_multiple_of(progress_step) {
                eprintln!("  blocks {}/{} done", done, n_blocks);
            }
        }
    };
    let partials = if n_blocks == 1 {
        vec![work()]
    } else {
        rayon::broadcast(|_| work())
    };
    let merged = partials
        .into_iter()
        .flatten()
        .reduce(|mut total, part| {
            for (t, &p) in total.iter_mut().zip(&part) {
                *t += p;
            }
            total
        })
        .expect("at least one block was simulated");

    // Blocks only count joint input patterns; every output is a deterministic
    // function of the fanin pattern, so the joint output histogram is derived
    // once here from the merged input histogram.
    let mut results: Vec<NodeResult> = schedule
        .gates
        .par_iter()
        .zip(&offsets)
        .map(|(g, &offset)| {
            let bins = 1usize << g.gate.input_map.len();
            NodeResult::from_input_joint(g.gate, count, merged[offset..offset + bins].to_vec())
        })
        .collect();
    results.sort_by_key(|r| r.gate_id);
    results
}

/// One thread's signal storage and histogram, reused across its blocks.
struct Worker {
    /// One word vector per schedule slot.
    slots: Vec<Vec<u64>>,
    /// Joint input counts of every gate, back to back.
    histogram: Vec<u64>,
}

impl Worker {
    fn new(schedule: &Schedule, block_words: usize, n_bins: usize) -> Self {
        Self {
            slots: vec![vec![0u64; block_words]; schedule.n_slots as usize],
            histogram: vec![0u64; n_bins],
        }
    }

    /// Run the whole circuit over the vectors `[start, start + count)`.
    fn run_block(&mut self, schedule: &Schedule, offsets: &[usize], start: u64, count: u64) {
        let n_words = count.div_ceil(64) as usize;
        let slots = &mut self.slots;

        for &(bit, slot) in &schedule.pis {
            for (w, word) in slots[slot as usize][..n_words].iter_mut().enumerate() {
                *word = gen_pi_word(start.wrapping_add(w as u64 * 64), bit);
            }
        }

        for (g, &offset) in schedule.gates.iter().zip(offsets) {
            for (fo, &dst) in g.gate.fanout.iter().zip(&g.dests) {
                // The schedule never gives an output the slot of a signal the
                // gate reads, so taking it out leaves every operand in place.
                let mut out = std::mem::take(&mut slots[dst as usize]);
                with_collected(
                    fo.input_indices.len(),
                    |i| {
                        let source = g.sources[fo.input_indices[i]] as usize;
                        (&slots[source][..n_words], fo.invert[i])
                    },
                    |inputs| eval_output_into(inputs, fo.op, count, &mut out[..n_words]),
                );
                slots[dst as usize] = out;
            }

            // Only the signals the outputs actually read enter the joint: a
            // fanin the gate never reads is not information it takes in
            // (see fanin_joint_map).
            let read = &g.gate.input_map.signals;
            let bins = &mut self.histogram[offset..offset + (1usize << read.len())];
            with_collected(
                read.len(),
                |i| &slots[g.sources[read[i]] as usize][..n_words],
                |signals| add_joint_counts(signals, n_words, count, bins),
            );
        }
    }
}

/// Call `body` with the slice `[item(0), …, item(n - 1)]`, kept on the stack
/// for the arities real gates have: this runs twice per gate and block, often
/// enough for a heap allocation to show.
fn with_collected<T: Copy + Default>(
    n: usize,
    item: impl Fn(usize) -> T,
    body: impl FnOnce(&[T]),
) {
    let mut inline = [T::default(); 8];
    if let Some(items) = inline.get_mut(..n) {
        for (i, slot) in items.iter_mut().enumerate() {
            *slot = item(i);
        }
        body(items);
    } else {
        body(&(0..n).map(item).collect::<Vec<T>>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{fanin_joint_map, FanoutEntry, Gate, Op};
    use std::collections::{BTreeMap, HashMap};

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
    fn chained_gates_need_one_slot_per_live_signal() {
        // Peak at gate 4: 2 PI vectors + gate 3 output (still referenced)
        // + gate 4 output just materialized = 4.
        assert_eq!(Schedule::new(&and_wire_circuit()).n_slots, 4);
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
        assert_eq!(effective_block_size(1 << 30, 10, Some(12345)), 12345);
        assert_eq!(effective_block_size(1 << 45, 8, None), MAX_AUTO_BLOCK_VECTORS);
        // Many live signals: the block shrinks until they fit the cache target.
        assert_eq!(effective_block_size(1 << 45, 256, None), 1 << 15);
        assert_eq!(effective_block_size(1 << 45, 1 << 20, None), MIN_AUTO_BLOCK_VECTORS);
        assert_eq!(effective_block_size(1 << 10, 10, None), MIN_AUTO_BLOCK_VECTORS);
    }

    #[test]
    #[should_panic(expected = "exceeds the truth table")]
    fn rejects_range_beyond_truth_table() {
        simulate_chunk(&and_wire_circuit(), 0, 8, 8);
    }
}
