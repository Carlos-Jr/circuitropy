//! Objetivo: serializar os resultados em formato texto legivel para inspecao humana.
//! Entradas: quantidade de PIs e `NodeResult` ordenados ou agregados.
//! Saidas: arquivo JSON compacto com contagens por node e distribuicoes joint.

use std::fs::File;
use std::io::{BufWriter, Write};

use crate::sim::shared::NodeResult;

pub fn write_counts_file(
    path: &str,
    n_pis: usize,
    results: &[NodeResult],
) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);

    writeln!(
        w,
        "{{\"format\":\"circuitropy-counts-v2\",\"pis\":{},\"nodes\":[",
        n_pis,
    )?;

    for (idx, r) in results.iter().enumerate() {
        if idx > 0 {
            writeln!(w, ",")?;
        }
        let input_counts =
            serde_json::to_string(&r.input_joint).expect("Vec<u64> is JSON serializable");
        let output_counts =
            serde_json::to_string(&r.output_joint).expect("Vec<u64> is JSON serializable");
        write!(
            w,
            "{{\"gate\":{},\"n_inputs\":{},\"n_outputs\":{},\"total\":{},\"input_patterns_count\":{},\"output_patterns_count\":{}}}",
            r.gate_id,
            r.n_inputs,
            r.n_outputs,
            r.total,
            input_counts,
            output_counts,
        )?;
    }

    writeln!(w, "\n]}}")?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_report_uses_compact_json_arrays() {
        let path = std::env::temp_dir().join(format!(
            "circuitropy_report_{}_{}.json",
            std::process::id(),
            1
        ));
        let results = vec![NodeResult {
            gate_id: 7,
            n_inputs: 2,
            n_outputs: 1,
            total: 8,
            input_joint: vec![2, 3, 2, 1],
            output_joint: vec![5, 3],
        }];

        write_counts_file(path.to_str().unwrap(), 2, &results).unwrap();
        let rendered = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(rendered.contains("\"input_patterns_count\":[2,3,2,1]"));
        assert!(rendered.contains("\"output_patterns_count\":[5,3]"));
        assert!(!rendered.contains("ij00="));
    }
}
