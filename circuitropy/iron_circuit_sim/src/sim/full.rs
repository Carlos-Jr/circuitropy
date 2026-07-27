//! Objetivo: executar a simulacao full com tabelas-verdade por suporte local.
//! Entradas: `Circuit` completo, sempre considerando todas as gates do circuito.
//! Saidas: `Vec<NodeResult>` com contagens exatas por node no modo full.

use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::circuit::Circuit;
use crate::sim::shared::{
    compute_gate_refcounts, compute_joint_counts, eval_output_words, mask_last_word, num_words,
    pushforward_output_joint, release_refcount, NodeResult, STANDARD_PI_WORDS,
};

#[inline]
fn truth_table_bits(k: usize) -> usize {
    1usize.checked_shl(k as u32).unwrap_or_else(|| {
        panic!(
            "full mode does not support support_len={} on this platform",
            k
        )
    })
}

#[inline]
fn truth_table_total(k: usize) -> u64 {
    1u64.checked_shl(k as u32).unwrap_or_else(|| {
        panic!(
            "full mode does not support support_len={} because total vectors exceed u64",
            k
        )
    })
}

fn gen_pi_tt(pi_id: u32, support: &[u32]) -> Vec<u64> {
    let k = support.len();
    let pos = support
        .iter()
        .position(|&v| v == pi_id)
        .expect("PI not in support");
    let num_bits = truth_table_bits(k);
    let nw = num_words(num_bits);
    let mut tt = vec![0u64; nw];

    if pos < 6 {
        let pattern = STANDARD_PI_WORDS[pos];
        for w in &mut tt {
            *w = pattern;
        }
    } else {
        let words_per_stripe = 1usize << (pos - 6);
        let mut i = 0usize;
        while i < nw {
            i += words_per_stripe;
            let end = (i + words_per_stripe).min(nw);
            for w in &mut tt[i..end] {
                *w = !0u64;
            }
            i = end;
        }
    }

    mask_last_word(&mut tt, k);
    tt
}

/// Make room for one inserted index bit at sub-word position `p` (< 6) and
/// duplicate the old value into both halves, so bit `p` becomes a free
/// variable. One 64-bit word spreads across 128 bits, returned as (low, high).
#[inline]
fn stretch_word(x: u64, p: usize) -> (u64, u64) {
    debug_assert!(p < 6);
    // Masks selecting positions whose index-bit q is 0 (standard Morton masks).
    const KEEP: [u128; 6] = [
        0x5555_5555_5555_5555_5555_5555_5555_5555,
        0x3333_3333_3333_3333_3333_3333_3333_3333,
        0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f,
        0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff,
        0x0000_ffff_0000_ffff_0000_ffff_0000_ffff,
        0x0000_0000_ffff_ffff_0000_0000_ffff_ffff,
    ];
    // Open a gap at index-bit p: every index-bit q >= p moves up by one, top
    // first so the moves never collide.
    let mut y = x as u128;
    for q in (p..6).rev() {
        let keep = KEEP[q];
        y = (y & keep) | ((y & !keep) << (1usize << q));
    }
    // Duplicate the now-empty bit-p positions into their bit-p-set partners.
    y |= y << (1u128 << p);
    (y as u64, (y >> 64) as u64)
}

/// Insert one free (don't-care) variable at support position `p` into a packed
/// truth table over `cur_k` variables, doubling its size. Word-level throughout:
/// O(words) work instead of the O(2^cur_k) bit-by-bit scatter.
fn insert_free_var(cur: &[u64], cur_k: usize, p: usize) -> Vec<u64> {
    let new_bits = truth_table_bits(cur_k + 1);
    let nw = num_words(new_bits);
    let mut out = vec![0u64; nw];

    if new_bits <= 64 {
        // Whole table fits in one word; p < 6 necessarily and the high half is 0.
        out[0] = stretch_word(cur[0], p).0;
    } else if p >= 6 {
        // Word-level: insert the new word-selector bit (p-6), duplicating each
        // old word into both halves of its block of `stride` words.
        let shift = p - 6;
        let stride = 1usize << shift;
        for (w, &word) in cur.iter().enumerate() {
            let new0 = ((w >> shift) << (shift + 1)) | (w & (stride - 1));
            out[new0] = word;
            out[new0 + stride] = word;
        }
    } else {
        // Sub-word insertion: each old word stretches into two new words.
        for (w, &word) in cur.iter().enumerate() {
            let (lo, hi) = stretch_word(word, p);
            out[2 * w] = lo;
            out[2 * w + 1] = hi;
        }
    }

    out
}

fn expand_tt(old_tt: &[u64], old_support: &[u32], new_support: &[u32]) -> Vec<u64> {
    let old_k = old_support.len();
    let new_k = new_support.len();

    // Equal-length supports are only a no-op when they are the *same*
    // variables; a length-only check would silently reinterpret the table
    // over different variables and corrupt every downstream count.
    if old_support == new_support {
        return old_tt.to_vec();
    }
    assert!(
        new_k > old_k,
        "cannot expand truth table from support {:?} to non-superset {:?}",
        old_support,
        new_support
    );

    // Positions in new_support absent from old_support, ascending. Inserting
    // them low-to-high leaves every retained variable at its final position.
    let mut new_only_pos: Vec<usize> = Vec::with_capacity(new_k - old_k);
    {
        let mut oi = 0usize;
        for (ni, &nv) in new_support.iter().enumerate() {
            if oi < old_k && old_support[oi] == nv {
                oi += 1;
            } else {
                new_only_pos.push(ni);
            }
        }
        assert_eq!(
            oi, old_k,
            "cannot expand truth table: support {:?} is not a subset of {:?}",
            old_support, new_support
        );
    }

    let mut cur = old_tt.to_vec();
    let mut cur_k = old_k;
    for &p in &new_only_pos {
        cur = insert_free_var(&cur, cur_k, p);
        cur_k += 1;
    }

    mask_last_word(&mut cur, new_k);
    cur
}

/// Resolve a fanin signal to its truth table over the gate's support
/// (non-inverted). Borrows the stored table when the support already matches,
/// avoiding a megabyte-scale clone; only PI generation or expansion allocates.
fn resolve_fanin_tt<'a>(
    src_id: u32,
    src_output_idx: u32,
    gate_support: &[u32],
    pi_set: &HashSet<u32>,
    tt_store: &'a HashMap<u32, (Vec<u32>, Vec<Vec<u64>>)>,
) -> Cow<'a, [u64]> {
    if pi_set.contains(&src_id) {
        Cow::Owned(gen_pi_tt(src_id, gate_support))
    } else {
        let (src_sup, src_outputs) = &tt_store[&src_id];
        let tt = &src_outputs[src_output_idx as usize];
        if src_sup.as_slice() == gate_support {
            Cow::Borrowed(tt.as_slice())
        } else {
            Cow::Owned(expand_tt(tt, src_sup, gate_support))
        }
    }
}

pub fn process_circuit(circuit: &Circuit) -> Vec<NodeResult> {
    eprintln!(
        "  Full mode will process all {} gates in topological order",
        circuit.gates.len()
    );

    let refcounts = compute_gate_refcounts(circuit);
    let mut tt_store: HashMap<u32, (Vec<u32>, Vec<Vec<u64>>)> = HashMap::new();
    let mut results: Vec<NodeResult> = Vec::new();

    for level in 1..=circuit.max_level {
        let Some(gate_ids) = circuit.levels.get(&level) else {
            continue;
        };

        let gates_here: Vec<_> = gate_ids.iter().map(|id| &circuit.gates[id]).collect();

        // Parallel: compute all gates at this level.
        let computed: Vec<(u32, Vec<u32>, Vec<Vec<u64>>, NodeResult)> = gates_here
            .par_iter()
            .map(|g| {
                let sup = &g.support;
                let total = truth_table_total(sup.len());
                let nw = num_words(truth_table_bits(sup.len()));

                // Resolve all fanin TTs for this gate.
                let fanin_tts: Vec<Cow<[u64]>> = g
                    .fanin
                    .iter()
                    .map(|&(src_id, src_out_idx)| {
                        resolve_fanin_tt(src_id, src_out_idx, sup, &circuit.pi_set, &tt_store)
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
                            .map(|(i, &idx)| (&fanin_tts[idx][..], fo.invert[i]))
                            .collect();
                        eval_output_words(&inputs, fo.op, total)
                    })
                    .collect();

                // Compute the input joint over the signals the outputs actually
                // read; a fanin the gate never reads is not information it
                // takes in, so it must not inflate H(inputs).
                let input_refs: Vec<&[u64]> = g
                    .input_map
                    .signals
                    .iter()
                    .map(|&i| &fanin_tts[i][..])
                    .collect();
                let input_joint = compute_joint_counts(&input_refs, nw, total);

                // Output joint distribution: deterministic pushforward of the
                // input distribution, never counted over the output words.
                let output_joint =
                    pushforward_output_joint(&g.fanout, &g.input_map, &input_joint);

                let result = NodeResult {
                    gate_id: g.id,
                    n_inputs: g.input_map.len(),
                    n_outputs: output_tts.len(),
                    total,
                    input_joint,
                    output_joint,
                };

                (g.id, sup.clone(), output_tts, result)
            })
            .collect();

        // Sequential: store results and manage refcounts.
        for (gid, sup, output_tts, node_result) in computed {
            let g = &circuit.gates[&gid];
            results.push(node_result);
            tt_store.insert(gid, (sup, output_tts));

            for &(src_id, _) in &g.fanin {
                if release_refcount(&refcounts, src_id) {
                    tt_store.remove(&src_id);
                }
            }

            if release_refcount(&refcounts, gid) {
                tt_store.remove(&gid);
            }
        }
    }

    results.sort_by_key(|r| r.gate_id);
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    /// The original bit-by-bit scatter+broadcast expansion, kept as the oracle
    /// for the word-level `expand_tt`.
    fn expand_tt_reference(old_tt: &[u64], old_support: &[u32], new_support: &[u32]) -> Vec<u64> {
        let old_k = old_support.len();
        let new_k = new_support.len();
        if old_k == new_k {
            return old_tt.to_vec();
        }

        let new_bits = truth_table_bits(new_k);
        let nw = num_words(new_bits);
        let mut result = vec![0u64; nw];

        let mut old_to_new: Vec<usize> = Vec::with_capacity(old_k);
        let mut new_only_pos: Vec<usize> = Vec::with_capacity(new_k - old_k);
        {
            let mut oi = 0usize;
            for (ni, &nv) in new_support.iter().enumerate() {
                if oi < old_k && old_support[oi] == nv {
                    old_to_new.push(ni);
                    oi += 1;
                } else {
                    new_only_pos.push(ni);
                }
            }
        }

        let old_size = truth_table_bits(old_k);
        for old_idx in 0..old_size {
            let bit = (old_tt[old_idx / 64] >> (old_idx % 64)) & 1;
            if bit == 1 {
                let mut new_idx = 0usize;
                for (op, &np) in old_to_new.iter().enumerate() {
                    if (old_idx >> op) & 1 == 1 {
                        new_idx |= 1 << np;
                    }
                }
                result[new_idx / 64] |= 1u64 << (new_idx % 64);
            }
        }

        for &p in &new_only_pos {
            if p < 6 {
                let shift = 1u64 << p;
                for w in &mut result {
                    *w |= *w << shift;
                }
            } else {
                let stride = 1usize << (p - 6);
                let mut base = 0usize;
                while base + stride <= nw {
                    for d in 0..stride {
                        let src = result[base + d];
                        let dst = base + stride + d;
                        if dst < nw {
                            result[dst] |= src;
                        }
                    }
                    base += 2 * stride;
                }
            }
        }

        mask_last_word(&mut result, new_k);
        result
    }

    fn random_tt(rng: &mut Rng, k: usize) -> Vec<u64> {
        let nw = num_words(truth_table_bits(k));
        let mut tt: Vec<u64> = (0..nw).map(|_| rng.next()).collect();
        mask_last_word(&mut tt, k);
        tt
    }

    #[test]
    fn expand_tt_matches_reference_for_nested_supports() {
        let mut rng = Rng(0xdead_0042_1357_9bdf);
        // Random old support, random superset new support, for many sizes.
        for new_k in 1..=16usize {
            for old_k in 0..=new_k {
                for _ in 0..8 {
                    // Pick a new_support of distinct, sorted variable ids.
                    let mut new_support: Vec<u32> = Vec::with_capacity(new_k);
                    let mut next = (rng.next() % 5) as u32;
                    for _ in 0..new_k {
                        next += 1 + (rng.next() % 4) as u32;
                        new_support.push(next);
                    }
                    // Pick a sorted subset of size old_k as old_support.
                    let mut old_support: Vec<u32> = new_support.clone();
                    while old_support.len() > old_k {
                        let drop = (rng.next() as usize) % old_support.len();
                        old_support.remove(drop);
                    }

                    let old_tt = random_tt(&mut rng, old_k);
                    let got = expand_tt(&old_tt, &old_support, &new_support);
                    let want = expand_tt_reference(&old_tt, &old_support, &new_support);
                    assert_eq!(
                        got, want,
                        "expand mismatch old_support={:?} new_support={:?}",
                        old_support, new_support
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "non-superset")]
    fn expand_tt_rejects_same_length_different_support() {
        // The case that used to return the table unchanged, silently
        // reinterpreted over different variables.
        let tt = vec![0b1010u64];
        expand_tt(&tt, &[1, 2], &[2, 3]);
    }

    #[test]
    #[should_panic(expected = "is not a subset of")]
    fn expand_tt_rejects_non_subset_support() {
        let tt = vec![0b1010u64];
        expand_tt(&tt, &[1, 5], &[1, 2, 3]);
    }

    #[test]
    fn expand_tt_inserts_low_and_high_positions() {
        // Insert at sub-word (1) and cross-word (8) positions in one expansion.
        let mut rng = Rng(0x0102_0304_0506_0708);
        let old_support = vec![2u32, 5];
        let new_support = vec![1u32, 2, 5, 9, 20];
        let old_tt = random_tt(&mut rng, old_support.len());
        assert_eq!(
            expand_tt(&old_tt, &old_support, &new_support),
            expand_tt_reference(&old_tt, &old_support, &new_support),
        );
    }
}
