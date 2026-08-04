//! Objetivo: compilar o circuito num programa linear que o kernel WGSL interpreta.
//! Entradas: `Circuit` parseado, percorrido na mesma ordem topologica dos modos CPU.
//! Saidas: `GpuProgram` com fluxo de instrucoes, alocacao de slots e mapa de histogramas.

use std::collections::HashMap;

use crate::circuit::{Circuit, Op};
use crate::sim::chunk::collect_needed_pis;
use crate::sim::shared::{compute_gate_refcounts, release_refcount};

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
/// `k` signals needs `2^k` histogram bins *and* `2^k` counter updates per word,
/// so past this point the GPU stops being the right tool and the CPU backend
/// (which pays the same `2^k` but with cheap scalar adds) takes over.
pub const MAX_GPU_JOINT_INPUTS: usize = 16;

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
/// Every GPU invocation runs this whole stream for one 32-vector word, so the
/// program encodes signal *slots* rather than gate ids: slot `s` of word `w`
/// lives at `sig[s * n_words + w]`. Slots are reference-counted and reused
/// exactly like the CPU backends release their signal vectors, which keeps the
/// signal buffer at the circuit's peak live count instead of one entry per gate
/// output.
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

/// Signal slots, allocated on first use and recycled once the last consumer of
/// a signal has been emitted.
#[derive(Default)]
struct SlotAllocator {
    next: u32,
    free: Vec<u32>,
}

impl SlotAllocator {
    fn alloc(&mut self) -> u32 {
        self.free.pop().unwrap_or_else(|| {
            let slot = self.next;
            self.next += 1;
            slot
        })
    }

    fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }
}

pub fn compile(circuit: &Circuit) -> Result<GpuProgram, String> {
    let mut slots = SlotAllocator::default();

    // PI slots are permanent: PIs have no refcount and every block regenerates
    // them analytically at the start of the word.
    let pi_index: HashMap<u32, u32> = circuit
        .pis
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i as u32))
        .collect();
    let mut needed_pis: Vec<u32> = collect_needed_pis(circuit).into_iter().collect();
    needed_pis.sort_unstable();

    let mut pi_desc: Vec<u32> = Vec::with_capacity(needed_pis.len() * 2);
    let mut pi_slot: HashMap<u32, u32> = HashMap::with_capacity(needed_pis.len());
    for pi in needed_pis {
        let slot = slots.alloc();
        pi_slot.insert(pi, slot);
        pi_desc.push(pi_index[&pi]);
        pi_desc.push(slot);
    }

    let refcounts = compute_gate_refcounts(circuit);
    let mut output_slots: HashMap<u32, Vec<u32>> = HashMap::with_capacity(circuit.gates.len());
    let mut code: Vec<u32> = Vec::new();
    let mut gate_ids: Vec<u32> = Vec::with_capacity(circuit.gates.len());
    let mut hist_offsets: Vec<u32> = Vec::with_capacity(circuit.gates.len());
    let mut total_bins: u64 = 0;
    let mut max_joint_inputs: u32 = 0;

    for level in 1..=circuit.max_level {
        let Some(level_gates) = circuit.levels.get(&level) else {
            continue;
        };

        for gid in level_gates {
            let gate = &circuit.gates[gid];

            let fanin_slots: Vec<u32> = gate
                .fanin
                .iter()
                .map(|&(src_id, src_out_idx)| match pi_slot.get(&src_id) {
                    Some(&slot) => slot,
                    None => output_slots[&src_id][src_out_idx as usize],
                })
                .collect();

            // Destination slots are taken *before* the fanin sources are
            // released, so an output never lands on a slot the gate still has
            // to read for its own input histogram.
            let dst_slots: Vec<u32> = (0..gate.fanout.len()).map(|_| slots.alloc()).collect();

            code.push(gate.fanout.len() as u32);
            for (fo, &dst) in gate.fanout.iter().zip(dst_slots.iter()) {
                if fo.input_indices.len() > MAX_OUTPUT_LITERALS {
                    return Err(format!(
                        "Node {}: a fanout output reads {} literals, above the GPU limit of {}",
                        gate.id,
                        fo.input_indices.len(),
                        MAX_OUTPUT_LITERALS
                    ));
                }
                code.push(op_code(fo.op) | ((fo.input_indices.len() as u32) << 8));
                code.push(dst);
                for (i, &idx) in fo.input_indices.iter().enumerate() {
                    code.push((fanin_slots[idx] << 1) | u32::from(fo.invert[i]));
                }
            }

            let k = gate.input_map.len();
            if k > MAX_GPU_JOINT_INPUTS {
                return Err(format!(
                    "Node {}: joint input width {} exceeds the GPU limit of {} ({} histogram bins)",
                    gate.id, k, MAX_GPU_JOINT_INPUTS, 1u64 << k
                ));
            }
            max_joint_inputs = max_joint_inputs.max(k as u32);

            code.push(k as u32);
            for &pos in &gate.input_map.signals {
                code.push(fanin_slots[pos]);
            }
            code.push(u32::try_from(total_bins).map_err(|_| histogram_overflow(total_bins))?);

            gate_ids.push(gate.id);
            hist_offsets.push(total_bins as u32);
            total_bins += 1u64 << k;
            if total_bins > u32::MAX as u64 {
                return Err(histogram_overflow(total_bins));
            }

            output_slots.insert(gate.id, dst_slots);

            for &(src_id, _) in &gate.fanin {
                if release_refcount(&refcounts, src_id) {
                    if let Some(freed) = output_slots.remove(&src_id) {
                        freed.into_iter().for_each(|s| slots.release(s));
                    }
                }
            }
            if release_refcount(&refcounts, gate.id) {
                if let Some(freed) = output_slots.remove(&gate.id) {
                    freed.into_iter().for_each(|s| slots.release(s));
                }
            }
        }
    }

    Ok(GpuProgram {
        code,
        n_slots: slots.next,
        pi_desc,
        gate_ids,
        hist_offsets,
        total_bins: total_bins as u32,
        max_joint_inputs,
    })
}

fn histogram_overflow(bins: u64) -> String {
    format!(
        "Circuit needs {} joint input histogram bins, above the {} the GPU backend can address",
        bins,
        u32::MAX
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;
    use crate::sim::chunk::estimate_peak_live_vectors;

    const CHAIN: &str = r#"{"file_name":"t","pis":[1,2,3],"pos":[12],"nodes":[
        {"id":10,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]},
        {"id":11,"fanin":[[2,0],[3,0]],"fanout":[{"input":[0,1],"invert":[0,1],"op":"|"}],"level":1,"suport":[2,3]},
        {"id":12,"fanin":[[10,0],[11,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"^"}],"level":2,"suport":[1,2,3]}
    ]}"#;

    #[test]
    fn slot_count_matches_the_cpu_peak_live_estimate() {
        // The allocator recycles exactly where the CPU backends drop a signal,
        // so the signal buffer is sized by the same number the chunk memory
        // guard reports.
        let (circuit, _) = parse_circuit(CHAIN).unwrap();
        let program = compile(&circuit).unwrap();
        assert_eq!(program.n_slots as usize, estimate_peak_live_vectors(&circuit));
    }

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
