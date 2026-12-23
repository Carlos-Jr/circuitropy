//! Objetivo: concentrar metricas estatisticas calculadas sobre a simulacao.
//! Entradas: contagens acumuladas por node (`NodeResult`).
//! Saidas: entropia local e entropia total do circuito.

use crate::sim::shared::NodeResult;

/// Shannon entropy, in bits, of the distribution given by `counts`.
pub fn entropy(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / t;
            h -= p * p.log2();
        }
    }
    h
}

/// Sum of the gate energies, added in the order of `results` so the same counts
/// always give the same bits. Every backend returns gates sorted by id.
pub fn total_entropy(results: &[NodeResult]) -> f64 {
    results.iter().map(local_entropy).sum()
}

/// Energy of one gate: `H(inputs) - H(outputs)`, the bits it erases.
pub fn local_entropy(result: &NodeResult) -> f64 {
    entropy(&result.input_joint) - entropy(&result.output_joint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(input_joint: &[u64], output_joint: &[u64]) -> NodeResult {
        NodeResult {
            gate_id: 0,
            n_inputs: input_joint.len().trailing_zeros() as usize,
            n_outputs: output_joint.len().trailing_zeros() as usize,
            total: input_joint.iter().sum(),
            input_joint: input_joint.to_vec(),
            output_joint: output_joint.to_vec(),
        }
    }

    fn assert_bits(got: f64, want: f64) {
        assert!((got - want).abs() < 1e-12, "got {}, want {}", got, want);
    }

    #[test]
    fn entropy_of_known_distributions() {
        assert_bits(entropy(&[5, 5]), 1.0);
        assert_bits(entropy(&[1, 1, 1, 1]), 2.0);
        // Empty patterns add nothing.
        assert_bits(entropy(&[3, 0, 3, 0]), 1.0);
        assert_bits(entropy(&[3, 1]), 0.811_278_124_459_132_8);
        // Only the proportions matter, also for counts past 32 bits.
        assert_bits(entropy(&[3 << 40, 1 << 40]), 0.811_278_124_459_132_8);
    }

    #[test]
    fn a_certain_or_empty_distribution_has_no_entropy() {
        assert_eq!(entropy(&[7]), 0.0);
        assert_eq!(entropy(&[0, 9]), 0.0);
        assert_eq!(entropy(&[]), 0.0);
        assert_eq!(entropy(&[0, 0]), 0.0);
    }

    #[test]
    fn energies_are_the_bits_erased_and_add_up() {
        let and = gate(&[1, 1, 1, 1], &[3, 1]);
        let wire = gate(&[2, 2], &[2, 2]);
        assert_bits(local_entropy(&and), 2.0 - 0.811_278_124_459_132_8);
        assert_eq!(local_entropy(&wire), 0.0);
        assert_eq!(total_entropy(&[and.clone(), wire]), local_entropy(&and));
        assert_eq!(total_entropy(&[]), 0.0);
    }
}
