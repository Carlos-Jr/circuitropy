//! Objetivo: expor a organizacao modular e a API publica da simulacao.
//! Entradas: comandos parseados da CLI e circuitos lidos de overview JSON ou AIGER.
//! Saidas: funcoes reutilizaveis para executar simulacao, merge, servidor e relatorios.

pub mod api;
pub mod app;
pub mod circuit;
pub mod cli;
mod host_memory;
pub mod incremental;
pub mod io;
pub mod server;
pub mod sim;
pub mod stats;

// Public library surface: parse a circuit from overview JSON text or AIGER
// bytes, simulate it in any mode without touching disk, and turn joint counts
// into entropies.
pub use api::{
    max_support_len, simulate, simulate_with_backend, Backend, SimMode, SimOptions, Simulation,
    AUTO_FULL_MAX_SUPPORT,
};
pub use circuit::{
    fanin_joint_map, load_circuit, parse_circuit, parse_circuit_bytes, Circuit, FaninJoint,
    FanoutEntry, Gate, Op, MAX_GATE_ARITY,
};
pub use incremental::{EditReport, IncrementalCircuit, MAX_INCREMENTAL_PIS};
pub use io::aiger::{is_aiger, parse_aiger};
pub use sim::chunk::simulate_chunk;
pub use sim::full::process_circuit;
#[cfg(feature = "gpu")]
pub use sim::gpu::{devices as gpu_devices, simulate_gpu, GpuInfo};
pub use sim::shared::{pushforward_output_joint, NodeResult};
pub use stats::{entropy, local_entropy, total_entropy};
