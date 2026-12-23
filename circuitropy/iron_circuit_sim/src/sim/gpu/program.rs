//! Objetivo: compilar o circuito num programa linear que o kernel WGSL interpreta.
//! Entradas: `Circuit` parseado, percorrido na mesma ordem topologica dos modos CPU.
//! Saidas: `GpuProgram` com fluxo de instrucoes, alocacao de slots e mapa de histogramas.

use crate::circuit::{Circuit, Op};
use crate::sim::schedule::Schedule;

// Opcodes, mirrored by `OP_*` in the generated WGSL.
pub const OP_AND: u32 = 0;
pub const OP_OR: u32 = 1;
pub const OP_XOR: u32 = 2;
pub const OP_MAJ: u32 = 3;
pub const OP_WIRE: u32 = 4;

/// The literal count of one fanout output is packed into the high 24 bits of
/// its header word, and the majority adder tree keeps its per-bit sums in a
/// fixed 8-entry array, so a single output may not read more than 255 literals.
/// Real netlists are orders of magnitude below this.
pub const MAX_OUTPUT_LITERALS: usize = 255;

/// Widest joint input distribution the GPU kernel will build. A gate reading
/// `k` signals needs `2^k` histogram bins *and* `2^k` counter updates per block,
/// so past this point the GPU stops being the right tool and the CPU backend
/// (which pays the same `2^k` but with cheap scalar adds) takes over.
pub const MAX_GPU_JOINT_INPUTS: usize = 16;

/// Vector indices reach the kernel as two 32-bit halves.
pub const MAX_GPU_PIS: usize = 64;

fn op_code(op: Op) -> u32 {
    match op {
        Op::And => OP_AND,
        Op::Or => OP_OR,
        Op::Xor => OP_XOR,
        Op::Majority => OP_MAJ,
        Op::Wire => OP_WIRE,
    }
}

/// A circuit lowered to a flat instruction stream.
///
/// Every GPU invocation runs this whole stream for one 128-vector block, so the
/// program encodes the *slots* of the shared [`Schedule`] rather than gate ids:
/// slot `s` of block `w` lives at `sig[s * n_blocks + w]`.
pub struct GpuProgram {
    /// Instruction stream. Per gate, in topological order:
    /// `n_outputs`, then per output `op | (n_literals << 8)`, `dst_slot` and
    /// the literals (`src_slot << 1 | inverted`); then `k`, the `k` slots the
    /// gate's outputs actually read, and the gate's histogram offset.
    ///
    /// Literals carry the source slot rather than a fanin position on purpose:
    /// caching a gate's fanin words in per-invocation storage first was tried
    /// and measured slower, because naga lowers a dynamically indexed private
    /// array to scratch memory instead of registers. Re-reading the signal
    /// buffer hits the GPU's own caches and wins.
    pub code: Vec<u32>,
    /// Number of signal slots, i.e. the peak live signal count.
    pub n_slots: u32,
    /// Flattened `(pi_bit_index, slot)` pairs for every PI some gate reads.
    pub pi_desc: Vec<u32>,
    /// Gate ids in program order.
    pub gate_ids: Vec<u32>,
    /// Where each gate's `2^k` input-histogram bins start.
    pub hist_offsets: Vec<u32>,
    /// Total histogram bins over all gates.
    pub total_bins: u32,
    /// Largest `k` (joint input width) in the circuit.
    pub max_joint_inputs: u32,
}

/// The first reason the GPU kernel cannot run `circuit`, if there is one.
pub fn unsupported(circuit: &Circuit) -> Option<String> {
    if circuit.pis.len() > MAX_GPU_PIS {
        return Some(format!(
            "GPU mode supports up to {} PIs; circuit has {}",
            MAX_GPU_PIS,
            circuit.pis.len()
        ));
    }
    let gates = circuit.levels.values().flatten().map(|id| &circuit.gates[id]);
    for gate in gates {
        let k = gate.input_map.len();
        if k > MAX_GPU_JOINT_INPUTS {
            return Some(format!(
                "Node {}: joint input width {} exceeds the GPU limit of {} ({} histogram bins)",
                gate.id,
                k,
                MAX_GPU_JOINT_INPUTS,
                1u64 << k
            ));
        }
        let widest = gate.fanout.iter().map(|fo| fo.input_indices.len()).max();
        if let Some(literals) = widest.filter(|&n| n > MAX_OUTPUT_LITERALS) {
            return Some(format!(
                "Node {}: a fanout output reads {} literals, above the GPU limit of {}",
                gate.id, literals, MAX_OUTPUT_LITERALS
            ));
        }
    }
    None
}

pub fn compile(circuit: &Circuit) -> Result<GpuProgram, String> {
    if let Some(reason) = unsupported(circuit) {
        return Err(reason);
    }
    let schedule = Schedule::new(circuit);

    let mut code: Vec<u32> = Vec::new();
    let mut gate_ids: Vec<u32> = Vec::with_capacity(schedule.gates.len());
    let mut hist_offsets: Vec<u32> = Vec::with_capacity(schedule.gates.len());
    let mut total_bins: u32 = 0;
    let mut max_joint_inputs: u32 = 0;

    for scheduled in &schedule.gates {
        let gate = scheduled.gate;
        code.push(gate.fanout.len() as u32);
        for (fo, &dst) in gate.fanout.iter().zip(&scheduled.dests) {
            code.push(op_code(fo.op) | ((fo.input_indices.len() as u32) << 8));
            code.push(dst);
            for (&idx, &inverted) in fo.input_indices.iter().zip(&fo.invert) {
                code.push((scheduled.sources[idx] << 1) | u32::from(inverted));
            }
        }

        let k = gate.input_map.len() as u32;
        max_joint_inputs = max_joint_inputs.max(k);
        code.push(k);
        for &pos in &gate.input_map.signals {
            code.push(scheduled.sources[pos]);
        }
        code.push(total_bins);

        gate_ids.push(gate.id);
        hist_offsets.push(total_bins);
        total_bins = total_bins.checked_add(1 << k).ok_or_else(|| {
            format!(
                "Circuit needs more than the {} joint input histogram bins the GPU backend can address",
                u32::MAX
            )
        })?;
    }

    Ok(GpuProgram {
        code,
        n_slots: schedule.n_slots,
        pi_desc: schedule.pis.iter().flat_map(|&(bit, slot)| [bit, slot]).collect(),
        gate_ids,
        hist_offsets,
        total_bins,
        max_joint_inputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;

    const CHAIN: &str = r#"{"file_name":"t","pis":[1,2,3],"pos":[12],"nodes":[
        {"id":10,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]},
        {"id":11,"fanin":[[2,0],[3,0]],"fanout":[{"input":[0,1],"invert":[0,1],"op":"|"}],"level":1,"suport":[2,3]},
        {"id":12,"fanin":[[10,0],[11,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"^"}],"level":2,"suport":[1,2,3]}
    ]}"#;

    #[test]
    fn histogram_layout_is_contiguous_and_sized_by_joint_width() {
        let (circuit, _) = parse_circuit(CHAIN).unwrap();
        let program = compile(&circuit).unwrap();
        assert_eq!(program.gate_ids, vec![10, 11, 12]);
        // Every gate here reads 2 signals → 4 bins each.
        assert_eq!(program.hist_offsets, vec![0, 4, 8]);
        assert_eq!(program.total_bins, 12);
        assert_eq!(program.max_joint_inputs, 2);
    }

    #[test]
    fn destination_slots_never_alias_a_signal_the_gate_still_reads() {
        // Walk the emitted stream the way the kernel does and check the
        // invariant it relies on, plus that the encoding decodes exactly.
        let (circuit, _) = parse_circuit(CHAIN).unwrap();
        let program = compile(&circuit).unwrap();
        let code = &program.code;
        let mut pc = 0usize;
        while pc < code.len() {
            let n_out = code[pc] as usize;
            pc += 1;
            let mut sources: Vec<u32> = Vec::new();
            let mut dests: Vec<u32> = Vec::new();
            for _ in 0..n_out {
                let n_lit = (code[pc] >> 8) as usize;
                pc += 1;
                dests.push(code[pc]);
                pc += 1;
                for _ in 0..n_lit {
                    sources.push(code[pc] >> 1);
                    pc += 1;
                }
            }
            let k = code[pc] as usize;
            pc += 1;
            sources.extend_from_slice(&code[pc..pc + k]);
            pc += k + 1;
            for dst in &dests {
                assert!(
                    !sources.contains(dst),
                    "output slot {} aliases a signal the gate still reads",
                    dst
                );
            }
        }
        assert_eq!(pc, code.len(), "instruction stream did not decode exactly");
    }
}
