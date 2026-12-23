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
