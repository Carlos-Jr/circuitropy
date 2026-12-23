//! Objetivo: fixar a ordem topologica das gates e a memoria dos sinais de uma varredura.
//! Entradas: `Circuit` parseado.
//! Saidas: `Schedule` com as gates em ordem e um slot reutilizavel por sinal vivo.

use std::collections::{BTreeSet, HashMap};

use crate::circuit::{Circuit, Gate};

/// One gate, with every signal it touches resolved to a slot.
pub struct ScheduledGate<'a> {
    pub gate: &'a Gate,
    /// Slot of each fanin position.
    pub sources: Vec<u32>,
    /// Slot of each fanout output. Never one of `sources`, so a gate can still
    /// read all its inputs after its outputs have been written.
    pub dests: Vec<u32>,
}

/// The order in which a whole-table sweep evaluates a circuit, with signal
/// storage already allocated.
///
/// Both sweeping backends (CPU chunk and GPU) follow it. A slot is recycled as
/// soon as the last gate reading its signal has been emitted, so `n_slots` is
/// the peak number of simultaneously live signals rather than one entry per
/// gate output.
pub struct Schedule<'a> {
    pub gates: Vec<ScheduledGate<'a>>,
    /// `(PI bit index, slot)` of every PI some gate reads. PI slots are never
    /// recycled: they hold for the whole pass over the circuit.
    pub pis: Vec<(u32, u32)>,
    pub n_slots: u32,
}

/// Signal slots, allocated on first use and recycled in LIFO order.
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

    fn release(&mut self, slots: Vec<u32>) {
        self.free.extend(slots);
    }
}

impl<'a> Schedule<'a> {
    pub fn new(circuit: &'a Circuit) -> Self {
        let mut slots = SlotAllocator::default();
        let mut slots_of: HashMap<u32, Vec<u32>> = HashMap::with_capacity(circuit.gates.len());

        let needed_pis: BTreeSet<u32> = circuit
            .gates
            .values()
            .flat_map(|gate| gate.fanin.iter().map(|&(src, _)| src))
            .filter(|src| circuit.pi_set.contains(src))
            .collect();
        let mut pis = Vec::with_capacity(needed_pis.len());
        for (bit, &id) in circuit.pis.iter().enumerate() {
            if needed_pis.contains(&id) {
                let slot = slots.alloc();
                slots_of.insert(id, vec![slot]);
                pis.push((bit as u32, slot));
            }
        }

        let mut pending_reads = pending_reads(circuit);
        let mut gates = Vec::with_capacity(circuit.gates.len());
        for id in circuit.levels.values().flatten() {
            let gate = &circuit.gates[id];
            let sources = gate
                .fanin
                .iter()
                .map(|&(src, output)| slots_of[&src][output as usize])
                .collect();
            // Allocated before the sources are released: see `dests`.
            let dests: Vec<u32> = gate.fanout.iter().map(|_| slots.alloc()).collect();
            slots_of.insert(gate.id, dests.clone());

            let read = gate.fanin.iter().map(|&(src, _)| src);
            for id in read.chain([gate.id]) {
                if last_read(&mut pending_reads, id) {
                    slots.release(slots_of.remove(&id).expect("live signal has slots"));
                }
            }
            gates.push(ScheduledGate {
                gate,
                sources,
                dests,
            });
        }

        Self {
            gates,
            pis,
            n_slots: slots.next,
        }
    }
}

/// How many times each gate's signals still have to be read: once per fanin
/// position that names the gate, plus one released by the gate itself, so that
/// outputs nobody reads are freed too. PIs are not tracked.
pub(crate) fn pending_reads(circuit: &Circuit) -> HashMap<u32, u32> {
    let mut pending: HashMap<u32, u32> = circuit.gates.keys().map(|&id| (id, 1)).collect();
    for gate in circuit.gates.values() {
        for (src, _) in &gate.fanin {
            if let Some(count) = pending.get_mut(src) {
                *count += 1;
            }
        }
    }
    pending
}

/// Record one read of `id`; true when it was the last one and the signal's
/// storage can go. Always false for PIs.
pub(crate) fn last_read(pending: &mut HashMap<u32, u32>, id: u32) -> bool {
    pending.get_mut(&id).is_some_and(|count| {
        *count -= 1;
        *count == 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;

    #[test]
    fn slots_are_recycled_and_never_alias_a_source() {
        // A chain of wires: only the PI and two alternating slots are needed.
        let nodes: Vec<String> = (1..=6)
            .map(|id| {
                format!(
                    r#"{{"id":{id},"fanin":[[{},0]],"fanout":[{{"input":[0],"invert":[0],"op":"-"}}],"level":{id},"suport":[0]}}"#,
                    id - 1
                )
            })
            .collect();
        let json = format!(
            r#"{{"file_name":"t","pis":[0,99],"pos":[6],"nodes":[{}]}}"#,
            nodes.join(",")
        );
        let (circuit, _) = parse_circuit(&json).unwrap();
        let schedule = Schedule::new(&circuit);

        assert_eq!(schedule.n_slots, 3);
        // PI 99 is never read, so it gets no storage.
        assert_eq!(schedule.pis, vec![(0, 0)]);
        for gate in &schedule.gates {
            assert!(gate.dests.iter().all(|dst| !gate.sources.contains(dst)));
        }
    }
}
