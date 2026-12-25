//! Objetivo: fornecer tipos e primitivas compartilhadas entre os modos full e chunk.
//! Entradas: bitsets de sinais, dependencias de gates e contagens brutas.
//! Saidas: `NodeResult`, mascaras de palavras e os kernels de avaliacao e contagem.

use crate::circuit::{FaninJoint, FanoutEntry, Gate, Op};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeResult {
    pub gate_id: u32,
    /// Number of distinct signals the gate's outputs actually read, which is
    /// not `fanin.len()`. See [`crate::circuit::fanin_joint_map`].
    pub n_inputs: usize,
    pub n_outputs: usize,
    pub total: u64,
    /// Joint input distribution: length = 2^n_inputs.
    /// Indexed by big-endian pattern: input_0 is MSB.
    pub input_joint: Vec<u64>,
    /// Joint output distribution: length = 2^n_outputs.
    /// Indexed by big-endian pattern: output_0 is MSB.
    pub output_joint: Vec<u64>,
}

impl NodeResult {
    /// Complete a gate's result from its joint input counts over `total`
    /// vectors; see [`pushforward_output_joint`].
    pub(crate) fn from_input_joint(gate: &Gate, total: u64, input_joint: Vec<u64>) -> Self {
        let output_joint = pushforward_output_joint(&gate.fanout, &gate.input_map, &input_joint);
        Self {
            gate_id: gate.id,
            n_inputs: gate.input_map.len(),
            n_outputs: gate.fanout.len(),
            total,
            input_joint,
            output_joint,
        }
    }
}

#[inline]
pub(crate) fn num_words(num_bits: usize) -> usize {
    num_bits.div_ceil(64)
}

#[inline]
pub(crate) fn mask_last_word(tt: &mut [u64], k: usize) {
    let num_bits = 1usize << k;
    let rem = num_bits % 64;
    if rem != 0 && !tt.is_empty() {
        let last = tt.len() - 1;
        tt[last] &= (1u64 << rem) - 1;
    }
}

#[inline]
pub(crate) fn last_word_mask_from_total(total_bits: u64) -> u64 {
    let rem = (total_bits & 63) as u32;
    if rem == 0 {
        !0u64
    } else {
        (1u64 << rem) - 1
    }
}

/// Standard PI patterns for bit positions 0..5 within a 64-bit word: position
/// `j` toggles every 2^j vectors, so the pattern repeats inside each word.
pub(crate) const STANDARD_PI_WORDS: [u64; 6] = [
    0xAAAA_AAAA_AAAA_AAAA,
    0xCCCC_CCCC_CCCC_CCCC,
    0xF0F0_F0F0_F0F0_F0F0,
    0xFF00_FF00_FF00_FF00,
    0xFFFF_0000_FFFF_0000,
    0xFFFF_FFFF_0000_0000,
];

/// One 64-vector word of PI `j`'s signal, for the window of vectors
/// `[base, base+64)`. Bit `i` of the result is `((base + i) >> j) & 1`.
///
/// `base` need not be 64-aligned: with a non-aligned `--start` or a
/// `--block-size` that is not a multiple of 64, a word can straddle a flip of
/// bit `j`. For `j >= 6` (half-period `2^j >= 64`) that flip happens at most
/// once inside a 64-wide window, so the word is two contiguous runs split there.
#[inline]
pub(crate) fn gen_pi_word(base: u64, j: u32) -> u64 {
    if j >= 6 {
        // Offset within the window where bit j flips (distance to the next
        // multiple of 2^j); clamped to 64 when the whole word stays on one side.
        let block = 1u64 << j;
        let within = base & (block - 1);
        let cross = (block - within).min(64);
        let low_mask = if cross >= 64 {
            !0u64
        } else {
            (1u64 << cross) - 1
        };
        // The low run carries bit j of `base`; the high run is its complement.
        if (base >> j) & 1 == 1 {
            low_mask
        } else {
            !low_mask
        }
    } else {
        let period = 1u32 << (j + 1);
        let phase = (base % period as u64) as u32;
        STANDARD_PI_WORDS[j as usize].rotate_right(phase)
    }
}

/// XOR mask that inverts a word when `inverted`, leaves it untouched otherwise.
#[inline]
fn inv_mask(inverted: bool) -> u64 {
    if inverted {
        !0u64
    } else {
        0u64
    }
}

/// Evaluate a single fanout output over word vectors.
///
/// `input_sigs`: slice of (word_vector, is_inverted) per input to this output.
/// Returns the output word vector.
pub(crate) fn eval_output_words(
    input_sigs: &[(&[u64], bool)],
    op: Op,
    total_bits: u64,
) -> Vec<u64> {
    let mut out = vec![0u64; input_sigs[0].0.len()];
    eval_output_into(input_sigs, op, total_bits, &mut out);
    out
}

/// [`eval_output_words`] into an existing buffer, whose contents are replaced.
///
/// Inversions are folded into the operation with an XOR mask, so no operand is
/// copied or pre-masked. Out-of-range bits in the last word are only masked
/// once on the final result: every op works bit by bit, so garbage beyond the
/// range never reaches a valid position.
pub(crate) fn eval_output_into(
    input_sigs: &[(&[u64], bool)],
    op: Op,
    total_bits: u64,
    out: &mut [u64],
) {
    match op {
        Op::Wire => {
            let (words, inverted) = input_sigs[0];
            let inv = inv_mask(inverted);
            for (o, &v) in out.iter_mut().zip(words) {
                *o = v ^ inv;
            }
        }
        Op::And => fold_words(input_sigs, out, |acc, v| acc & v),
        Op::Or => fold_words(input_sigs, out, |acc, v| acc | v),
        Op::Xor => fold_words(input_sigs, out, |acc, v| acc ^ v),
        Op::Majority => majority_words(input_sigs, out),
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask_from_total(total_bits);
    }
}

/// Fold a binary word op over all inputs, applying each input's inversion
/// inline. The first two inputs are combined in a single pass.
#[inline]
fn fold_words(input_sigs: &[(&[u64], bool)], out: &mut [u64], op: impl Fn(u64, u64) -> u64) {
    let (first, first_inverted) = input_sigs[0];
    let first_inv = inv_mask(first_inverted);
    let Some(&(second, second_inverted)) = input_sigs.get(1) else {
        for (o, &a) in out.iter_mut().zip(first) {
            *o = a ^ first_inv;
        }
        return;
    };
    let second_inv = inv_mask(second_inverted);
    for ((o, &a), &b) in out.iter_mut().zip(first).zip(second) {
        *o = op(a ^ first_inv, b ^ second_inv);
    }
    for &(words, inverted) in &input_sigs[2..] {
        let inv = inv_mask(inverted);
        for (o, &v) in out.iter_mut().zip(words) {
            *o = op(*o, v ^ inv);
        }
    }
}

/// Compute majority output at word level using an adder-tree approach.
///
/// Each word is processed independently with the per-bit sum kept entirely in
/// `u64` registers (`sum_bits[k]` is bit `k` of the population count across the
/// 64 bit positions), so there are no intermediate allocations. Inversions are
/// applied inline via the same XOR mask as the other ops.
fn majority_words(inputs: &[(&[u64], bool)], out: &mut [u64]) {
    let n = inputs.len();
    debug_assert!(n % 2 == 1);

    if let [(a, inv_a), (b, inv_b), (c, inv_c)] = *inputs {
        let (inv_a, inv_b, inv_c) = (inv_mask(inv_a), inv_mask(inv_b), inv_mask(inv_c));
        for (((o, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
            let (a, b, c) = (a ^ inv_a, b ^ inv_b, c ^ inv_c);
            *o = (a & b) | (c & (a | b));
        }
        return;
    }

    let n_sum_bits = usize::BITS as usize - n.leading_zeros() as usize;
    let threshold = n / 2 + 1;
    for (w, slot) in out.iter_mut().enumerate() {
        // Binary counter over the 64 bit positions of this word; only the low
        // n_sum_bits entries are ever touched.
        let mut sum_bits = [0u64; 64];
        for &(words, inverted) in inputs {
            let mut carry = words[w] ^ inv_mask(inverted);
            for sb in sum_bits.iter_mut().take(n_sum_bits) {
                let new_sum = *sb ^ carry;
                carry &= *sb;
                *sb = new_sum;
                if carry == 0 {
                    break;
                }
            }
        }

        // sum >= threshold, evaluated MSB-first per bit position.
        let mut gt = 0u64;
        let mut eq = !0u64;
        for k in (0..n_sum_bits).rev() {
            let bit = sum_bits[k];
            if (threshold >> k) & 1 == 1 {
                eq &= bit;
            } else {
                gt |= eq & bit;
                eq &= !bit;
            }
        }
        *slot = gt | eq;
    }
}

/// Widest joint counted by [`subset_counts`]. That method costs `2^n - 1`
/// popcounts per word but vectorizes, so it beats the scalar mask tree of
/// [`add_tree_joint_counts`] until the number of subsets catches up.
const MAX_SUBSET_SIGNALS: usize = 4;

pub(crate) fn joint_count_scratch_bytes(signals: usize) -> u128 {
    if signals <= MAX_SUBSET_SIGNALS {
        0
    } else {
        (1u128 << signals) * 16
    }
}

/// Compute the joint distribution of a set of signal word-vectors.
///
/// Returns a vector of 2^n counts, where n = signals.len().
pub(crate) fn compute_joint_counts(
    signals: &[&[u64]],
    n_words: usize,
    total_bits: u64,
) -> Vec<u64> {
    let mut counts = vec![0u64; 1usize << signals.len()];
    add_joint_counts(signals, n_words, total_bits, &mut counts);
    counts
}

/// Add the joint distribution of `signals` to the 2^n bins of `counts`.
///
/// Pattern indexing is big-endian: signal\[0\] contributes to MSB.
pub(crate) fn add_joint_counts(
    signals: &[&[u64]],
    n_words: usize,
    total_bits: u64,
    counts: &mut [u64],
) {
    match *signals {
        [] => counts[0] += total_bits,
        [a] => add_subset_joint_counts([a], n_words, total_bits, counts),
        [a, b] => add_subset_joint_counts([a, b], n_words, total_bits, counts),
        [a, b, c] => add_subset_joint_counts([a, b, c], n_words, total_bits, counts),
        [a, b, c, d] => add_subset_joint_counts([a, b, c, d], n_words, total_bits, counts),
        _ => add_tree_joint_counts(signals, n_words, total_bits, counts),
    }
}

/// Joint counts of a narrow gate, by inclusion-exclusion over exact integers.
///
/// First count, for every subset of signals, the vectors where all of them are
/// 1 (`at_least[p]` has the bits of `p` set and the others free). Subtracting
/// the supersets, one signal at a time, leaves the vectors matching `p` exactly.
fn add_subset_joint_counts<const N: usize>(
    signals: [&[u64]; N],
    n_words: usize,
    total_bits: u64,
    counts: &mut [u64],
) {
    let signals = signals.map(|s| &s[..n_words]);
    let mut at_least = [0u64; 1 << MAX_SUBSET_SIGNALS];
    if let Some(last) = n_words.checked_sub(1) {
        subset_counts(signals.map(|s| &s[..last]), !0u64, &mut at_least);
        subset_counts(
            signals.map(|s| &s[last..]),
            last_word_mask_from_total(total_bits),
            &mut at_least,
        );
    }
    at_least[0] = total_bits;

    let exact = &mut at_least[..1 << N];
    for bit in 0..N {
        for p in 0..exact.len() {
            if p & (1 << bit) == 0 {
                exact[p] -= exact[p | (1 << bit)];
            }
        }
    }
    for (count, &n) in counts.iter_mut().zip(exact.iter()) {
        *count += n;
    }
}

/// Add to `at_least[p]` the popcount of the AND of the signals `p` selects, for
/// every non-empty `p`, over words masked by `mask`.
///
/// Dispatches to an AVX2 build of the same loop when the CPU has it, so that
/// portable binaries do not pay for their baseline instruction set here.
#[inline]
fn subset_counts<const N: usize>(signals: [&[u64]; N], mask: u64, at_least: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,popcnt")]
        fn with_avx2<const N: usize>(signals: [&[u64]; N], mask: u64, at_least: &mut [u64]) {
            subset_counts_kernel(signals, mask, at_least)
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
            // SAFETY: both features were just detected on this CPU.
            return unsafe { with_avx2(signals, mask, at_least) };
        }
    }
    subset_counts_kernel(signals, mask, at_least)
}

#[inline(always)]
fn subset_counts_kernel<const N: usize>(signals: [&[u64]; N], mask: u64, at_least: &mut [u64]) {
    let n_words = signals[0].len();
    for (p, slot) in at_least.iter_mut().enumerate().take(1 << N).skip(1) {
        // Bit i of the pattern, counted from the MSB, is signal i.
        let mut selected = [signals[0]; N];
        let mut n_selected = 0;
        for (i, &signal) in signals.iter().enumerate() {
            if (p >> (N - 1 - i)) & 1 == 1 {
                selected[n_selected] = signal;
                n_selected += 1;
            }
        }
        *slot += match selected[..n_selected] {
            [a] => count_ones(n_words, |w| a[w] & mask),
            [a, b] => count_ones(n_words, |w| a[w] & b[w] & mask),
            [a, b, c] => count_ones(n_words, |w| a[w] & b[w] & c[w] & mask),
            [a, b, c, d] => count_ones(n_words, |w| a[w] & b[w] & c[w] & d[w] & mask),
            _ => unreachable!("subset wider than MAX_SUBSET_SIGNALS"),
        };
    }
}

#[inline(always)]
fn count_ones(n_words: usize, word: impl Fn(usize) -> u64) -> u64 {
    (0..n_words).map(|w| u64::from(word(w).count_ones())).sum()
}

/// Joint counts of a wide gate, by mask refinement.
///
/// For each word the 2^n pattern masks are built by a tree refinement: start
/// from the word mask and split it by one signal at a time, so the whole word
/// costs ~2^(n+1) ANDs instead of n·2^n. Two ping-pong buffers sized 2^n are
/// reused across every word.
fn add_tree_joint_counts(
    signals: &[&[u64]],
    n_words: usize,
    total_bits: u64,
    counts: &mut [u64],
) {
    let n_patterns = 1usize << signals.len();
    let last_mask = last_word_mask_from_total(total_bits);

    let mut cur = vec![0u64; n_patterns];
    let mut next = vec![0u64; n_patterns];

    for w in 0..n_words {
        cur[0] = if w + 1 == n_words { last_mask } else { !0u64 };
        let mut len = 1usize;
        // Splitting on signal[0] first keeps it as the MSB of the pattern index.
        for &sig in signals {
            let s = sig[w];
            for j in 0..len {
                let m = cur[j];
                next[2 * j] = m & !s;
                next[2 * j + 1] = m & s;
            }
            len <<= 1;
            std::mem::swap(&mut cur, &mut next);
        }
        for (count, &m) in counts.iter_mut().zip(cur.iter()) {
            *count += u64::from(m.count_ones());
        }
    }
}

/// Derive the joint output distribution from the joint input distribution.
///
/// Every fanout output is a deterministic function of the gate's joint fanin
/// pattern, so the output histogram is the pushforward of the input histogram:
/// map each input pattern to its output pattern and move the count. Cost is
/// O(2^n_live × Σ|fanout inputs|), independent of both the number of simulated
/// vectors and 2^n_outputs (except for the final dense allocation) — counting
/// output patterns over signal words would instead cost O(2^n_outputs) per 64
/// vectors and explodes for many-output nodes.
///
/// `input_joint` spans only the signals the gate reads (see
/// [`crate::circuit::fanin_joint_map`]), so `input_map` says which bit of the
/// pattern each fanin position reads. A dead position is substituted with 0,
/// which is exact precisely because no output reads it.
///
/// Pattern indexing is big-endian on both sides (`input_map.signals[0]` and
/// fanout\[0\] are the MSB), matching `compute_joint_counts` and `NodeResult`.
pub fn pushforward_output_joint(
    fanout: &[FanoutEntry],
    input_map: &FaninJoint,
    input_joint: &[u64],
) -> Vec<u64> {
    debug_assert_eq!(input_joint.len(), 1usize << input_map.len());
    let n_signals = input_map.len();

    let mut out = vec![0u64; 1usize << fanout.len()];
    for (p, &c) in input_joint.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let mut q = 0usize;
        for fo in fanout {
            q = (q << 1) | usize::from(eval_fanout_pattern(fo, p, &input_map.bit_of, n_signals));
        }
        out[q] += c;
    }
    out
}

/// Evaluate one fanout output on a single joint input pattern `p` (big-endian:
/// the first signal of the joint is the MSB). Iterates `input_indices`
/// positionally so repeated indices behave exactly like the word-level kernel
/// (e.g. XOR(x, x) = 0).
fn eval_fanout_pattern(
    fo: &FanoutEntry,
    p: usize,
    bit_of: &[Option<usize>],
    n_signals: usize,
) -> bool {
    let bit = |i: usize| {
        let idx = fo.input_indices[i];
        debug_assert!(idx < bit_of.len());
        let value = match bit_of[idx] {
            Some(b) => (p >> (n_signals - 1 - b)) & 1 == 1,
            None => false,
        };
        value ^ fo.invert[i]
    };
    let n = fo.input_indices.len();
    match fo.op {
        Op::Wire => bit(0),
        Op::And => (0..n).all(bit),
        Op::Or => (0..n).any(bit),
        Op::Xor => (0..n).filter(|&i| bit(i)).count() % 2 == 1,
        Op::Majority => (0..n).filter(|&i| bit(i)).count() > n / 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::fanin_joint_map;

    /// Deterministic xorshift so the differential tests are reproducible.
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
        fn signal(&mut self, n_words: usize) -> Vec<u64> {
            (0..n_words).map(|_| self.next()).collect()
        }
    }

    /// Reference joint-count: the straightforward n·2^n implementation the
    /// optimized kernel replaces.
    fn ref_joint_counts(signals: &[&[u64]], n_words: usize, total_bits: u64) -> Vec<u64> {
        let n = signals.len();
        let n_patterns = 1usize << n;
        let mut counts = vec![0u64; n_patterns];
        if n == 0 {
            counts[0] = total_bits;
            return counts;
        }
        let last_mask = last_word_mask_from_total(total_bits);
        for w in 0..n_words {
            let mask = if w + 1 == n_words { last_mask } else { !0u64 };
            for (p, count) in counts.iter_mut().enumerate() {
                let mut pm = mask;
                for (i, signal) in signals.iter().enumerate() {
                    let bit = (p >> (n - 1 - i)) & 1;
                    if bit == 1 {
                        pm &= signal[w];
                    } else {
                        pm &= !signal[w];
                    }
                }
                *count += u64::from(pm.count_ones());
            }
        }
        counts
    }

    #[test]
    fn joint_counts_match_reference_for_random_signals() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        // n = 1..=10 inputs, with full and partial last words.
        for n in 1..=10usize {
            for &total_bits in &[64u64, 100, 191, 256, 257] {
                let n_words = num_words(total_bits as usize);
                let sigs: Vec<Vec<u64>> = (0..n).map(|_| rng.signal(n_words)).collect();
                let refs: Vec<&[u64]> = sigs.iter().map(|s| s.as_slice()).collect();
                assert_eq!(
                    compute_joint_counts(&refs, n_words, total_bits),
                    ref_joint_counts(&refs, n_words, total_bits),
                    "mismatch for n={}, total_bits={}",
                    n,
                    total_bits
                );
            }
        }
    }

    #[test]
    fn joint_counts_handle_zero_inputs() {
        assert_eq!(compute_joint_counts(&[], 0, 42), vec![42]);
    }

    #[test]
    fn gen_pi_word_matches_bit_by_bit_for_any_base() {
        // Bit i of the word must be ((base + i) >> j) & 1, including when `base`
        // is not 64-aligned and the word straddles a flip of bit j.
        for j in 0..20u32 {
            for &base in &[0u64, 1, 31, 32, 63, 64, 100, 20000, 37000, 50072, (1 << 19) + 7] {
                let word = gen_pi_word(base, j);
                let mut expected = 0u64;
                for i in 0..64u64 {
                    if ((base + i) >> j) & 1 == 1 {
                        expected |= 1u64 << i;
                    }
                }
                assert_eq!(
                    word, expected,
                    "gen_pi_word(base={}, j={}) mismatch",
                    base, j
                );
            }
        }
    }

    /// Reference output eval: prepares inverted, last-word-masked operand copies
    /// and applies the op naively — the version superseded by `eval_output_words`.
    fn ref_eval_output(input_sigs: &[(&[u64], bool)], op: Op, total_bits: u64) -> Vec<u64> {
        let n_words = input_sigs[0].0.len();
        let last_mask = last_word_mask_from_total(total_bits);
        let prepared: Vec<Vec<u64>> = input_sigs
            .iter()
            .map(|&(words, inverted)| {
                let mut w: Vec<u64> = words
                    .iter()
                    .map(|&v| if inverted { !v } else { v })
                    .collect();
                if let Some(lw) = w.last_mut() {
                    *lw &= last_mask;
                }
                w
            })
            .collect();

        let mut out = vec![0u64; n_words];
        match op {
            Op::Wire => out.copy_from_slice(&prepared[0]),
            Op::And | Op::Or | Op::Xor => {
                out.copy_from_slice(&prepared[0]);
                for inp in &prepared[1..] {
                    for (o, &i) in out.iter_mut().zip(inp.iter()) {
                        match op {
                            Op::And => *o &= i,
                            Op::Or => *o |= i,
                            Op::Xor => *o ^= i,
                            _ => unreachable!(),
                        }
                    }
                }
            }
            Op::Majority => {
                let n = prepared.len();
                let n_sum_bits = usize::BITS as usize - n.leading_zeros() as usize;
                let threshold = n / 2 + 1;
                for (j, slot) in out.iter_mut().enumerate() {
                    let mut sum = [0u64; 64];
                    for inp in &prepared {
                        let mut carry = inp[j];
                        for sb in sum.iter_mut().take(n_sum_bits) {
                            let ns = *sb ^ carry;
                            carry &= *sb;
                            *sb = ns;
                        }
                    }
                    let mut gt = 0u64;
                    let mut eq = !0u64;
                    for k in (0..n_sum_bits).rev() {
                        if (threshold >> k) & 1 == 1 {
                            eq &= sum[k];
                        } else {
                            gt |= eq & sum[k];
                            eq &= !sum[k];
                        }
                    }
                    *slot = gt | eq;
                }
            }
        }
        if let Some(lw) = out.last_mut() {
            *lw &= last_mask;
        }
        out
    }

    #[test]
    fn pushforward_matches_word_level_output_counts() {
        // The pushforward must reproduce exactly what counting the evaluated
        // output signals word-by-word produces, for every op, inversions,
        // multi-output nodes and repeated input indices.
        let mut rng = Rng(0x7777_1234_aaaa_5555);
        for &total_bits in &[64u64, 100, 257] {
            let n_words = num_words(total_bits as usize);
            for n_inputs in 1..=5usize {
                let sigs: Vec<Vec<u64>> = (0..n_inputs).map(|_| rng.signal(n_words)).collect();
                let sig_refs: Vec<&[u64]> = sigs.iter().map(|s| s.as_slice()).collect();

                for n_outputs in 0..=4usize {
                    let fanout: Vec<FanoutEntry> = (0..n_outputs)
                        .map(|_| {
                            let op = match rng.next() % 5 {
                                0 => Op::And,
                                1 => Op::Or,
                                2 => Op::Xor,
                                3 => Op::Majority,
                                _ => Op::Wire,
                            };
                            let k = match op {
                                Op::Wire => 1,
                                Op::Majority => [1, 3][rng.next() as usize % 2].min(n_inputs | 1),
                                _ => 1 + rng.next() as usize % (n_inputs + 1),
                            };
                            // Indices sampled with replacement: duplicates on purpose.
                            let input_indices: Vec<usize> =
                                (0..k).map(|_| rng.next() as usize % n_inputs).collect();
                            let invert: Vec<bool> = (0..k).map(|_| rng.next().is_multiple_of(2)).collect();
                            FanoutEntry {
                                input_indices,
                                invert,
                                op,
                            }
                        })
                        .collect();

                    // Old path: evaluate output signals and count their words.
                    let output_tts: Vec<Vec<u64>> = fanout
                        .iter()
                        .map(|fo| {
                            let inputs: Vec<(&[u64], bool)> = fo
                                .input_indices
                                .iter()
                                .enumerate()
                                .map(|(i, &idx)| (sig_refs[idx], fo.invert[i]))
                                .collect();
                            eval_output_words(&inputs, fo.op, total_bits)
                        })
                        .collect();
                    let output_refs: Vec<&[u64]> =
                        output_tts.iter().map(|t| t.as_slice()).collect();
                    let want = compute_joint_counts(&output_refs, n_words, total_bits);

                    // New path: pushforward from the joint of the signals the
                    // gate reads. Dropping an operand no output reads must not
                    // move a single count.
                    let fanin: Vec<(u32, u32)> = (0..n_inputs as u32).map(|i| (i, 0)).collect();
                    let map = fanin_joint_map(&fanin, &fanout);
                    let read_refs: Vec<&[u64]> =
                        map.signals.iter().map(|&i| sig_refs[i]).collect();
                    let input_joint = compute_joint_counts(&read_refs, n_words, total_bits);
                    let got = pushforward_output_joint(&fanout, &map, &input_joint);

                    assert_eq!(
                        got, want,
                        "pushforward mismatch n_inputs={} n_outputs={} read={:?} total_bits={}",
                        n_inputs, n_outputs, map.signals, total_bits
                    );
                }
            }
        }
    }

    #[test]
    fn eval_output_matches_reference_for_random_signals() {
        let mut rng = Rng(0x0f0f_dead_beef_cafe);
        for &total_bits in &[64u64, 100, 191, 256, 257] {
            let n_words = num_words(total_bits as usize);
            // Binary ops with mixed inversions, fanin 1..6.
            for n in 1..=6usize {
                let sigs: Vec<Vec<u64>> = (0..n).map(|_| rng.signal(n_words)).collect();
                let inputs: Vec<(&[u64], bool)> = sigs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_slice(), i % 2 == 0))
                    .collect();
                for op in [Op::And, Op::Or, Op::Xor] {
                    assert_eq!(
                        eval_output_words(&inputs, op, total_bits),
                        ref_eval_output(&inputs, op, total_bits),
                        "op={:?} n={} total_bits={}",
                        op,
                        n,
                        total_bits
                    );
                }
                if n == 1 {
                    assert_eq!(
                        eval_output_words(&inputs, Op::Wire, total_bits),
                        ref_eval_output(&inputs, Op::Wire, total_bits),
                    );
                }
            }
            // Majority needs odd fanin.
            for n in [1usize, 3, 5, 7, 9] {
                let sigs: Vec<Vec<u64>> = (0..n).map(|_| rng.signal(n_words)).collect();
                let inputs: Vec<(&[u64], bool)> = sigs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_slice(), i % 3 == 0))
                    .collect();
                assert_eq!(
                    eval_output_words(&inputs, Op::Majority, total_bits),
                    ref_eval_output(&inputs, Op::Majority, total_bits),
                    "majority n={} total_bits={}",
                    n,
                    total_bits
                );
            }
        }
    }
}
