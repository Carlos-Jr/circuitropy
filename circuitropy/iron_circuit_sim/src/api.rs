//! Objetivo: expor uma API de simulacao reutilizavel (CLI, servidor e biblioteca).
//! Entradas: `Circuit` parseado e opcoes de modo/faixa/bloco.
//! Saidas: `Vec<NodeResult>` ou erro tipado como `String`, sem process::exit.

use crate::circuit::Circuit;
use crate::host_memory;
use crate::sim::chunk::{
    effective_block_size, input_histogram_bytes, output_histogram_bytes, simulate_schedule,
};
use crate::sim::full::{peak_truth_table_bytes, process_circuit};
use crate::sim::schedule::Schedule;
use crate::sim::shared::{joint_count_scratch_bytes, NodeResult};

/// Automatic modes run full simulation only up to this local support; beyond it
/// a 2^support truth table per signal stops being obviously safe.
pub const AUTO_FULL_MAX_SUPPORT: usize = 25;
#[cfg(feature = "gpu")]
const AUTO_SWEEP_MAX_PIS: usize = 34;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimMode {
    /// Pick the backend expected to finish first, the GPU included.
    Auto,
    /// Like `Auto`, but never on the GPU.
    Cpu,
    Full,
    Chunk,
    /// Same sweep as `Chunk`, executed on the GPU through wgpu.
    Gpu,
}

impl SimMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "full" => Ok(Self::Full),
            "chunk" => Ok(Self::Chunk),
            "gpu" => Ok(Self::Gpu),
            other => Err(format!(
                "Invalid mode: {} (expected auto, cpu, full, chunk, or gpu)",
                other
            )),
        }
    }
}

pub struct SimOptions {
    pub mode: SimMode,
    pub start: Option<u64>,
    pub count: Option<u64>,
    pub block_size: Option<u64>,
    /// Refuse to run when the estimated peak memory exceeds the available
    /// memory (`CIRCUIT_SIM_FORCE_MEM=1` bypasses it either way).
    pub enforce_memory: bool,
}

impl Default for SimOptions {
    fn default() -> Self {
        Self {
            mode: SimMode::Auto,
            start: None,
            count: None,
            block_size: None,
            enforce_memory: true,
        }
    }
}

/// The engine that produced a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Full,
    Chunk,
    Gpu,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Chunk => "chunk",
            Self::Gpu => "gpu",
        }
    }
}

pub struct Simulation {
    pub results: Vec<NodeResult>,
    pub backend: Backend,
    /// The `(start, count)` window of the global truth table that was swept.
    /// `None` in full mode, which works on each gate's own table.
    pub window: Option<(u64, u64)>,
}

/// Simulate the circuit and return per-gate joint counts.
///
/// See [`simulate_with_backend`], which also tells which engine ran.
pub fn simulate(circuit: &Circuit, opts: &SimOptions) -> Result<Vec<NodeResult>, String> {
    simulate_with_backend(circuit, opts).map(|simulation| simulation.results)
}

/// Simulate the circuit with the engine `opts.mode` asks for.
///
/// `Auto` and `Cpu` estimate the work of each engine and take the cheapest;
/// `Auto` includes the GPU and falls back to the CPU if it fails. Whatever they
/// pick, a whole-table run of a circuit whose supports all fit
/// [`AUTO_FULL_MAX_SUPPORT`] returns the counts full mode would.
///
/// Errors are returned as strings; nothing here exits the process.
pub fn simulate_with_backend(circuit: &Circuit, opts: &SimOptions) -> Result<Simulation, String> {
    match opts.mode {
        SimMode::Full => {
            if opts.start.is_some() || opts.count.is_some() || opts.block_size.is_some() {
                return Err(String::from(
                    "start/count/block_size cannot be combined with full mode",
                ));
            }
            run_full(circuit, opts)
        }
        SimMode::Chunk => run_chunk(circuit, opts),
        SimMode::Gpu => run_gpu(circuit, opts),
        SimMode::Auto | SimMode::Cpu => run_cheapest(circuit, opts),
    }
}

fn run_full(circuit: &Circuit, opts: &SimOptions) -> Result<Simulation, String> {
    let max_support = max_support_len(circuit);
    ensure_full_mode_supported(max_support)?;
    enforce_full_memory_budget(circuit, opts.enforce_memory)?;
    Ok(Simulation {
        results: process_circuit(circuit),
        backend: Backend::Full,
        window: None,
    })
}

/// Run the sweep on the GPU. The device sizes its own tiles from the memory it
/// reports, so the host-side memory guard does not apply; `block_size` is a
/// CPU-only knob and is rejected rather than silently ignored.
#[cfg(feature = "gpu")]
fn run_gpu(circuit: &Circuit, opts: &SimOptions) -> Result<Simulation, String> {
    if opts.block_size.is_some() {
        return Err(String::from(
            "block_size is a CPU chunk parameter and cannot be combined with gpu mode; \
             the GPU sizes its tiles from the memory the device reports",
        ));
    }
    let (start, count) = resolve_range(circuit, opts)?;
    Ok(Simulation {
        results: crate::sim::gpu::simulate_gpu(circuit, start, count)?,
        backend: Backend::Gpu,
        window: Some((start, count)),
    })
}

#[cfg(not(feature = "gpu"))]
fn run_gpu(_circuit: &Circuit, _opts: &SimOptions) -> Result<Simulation, String> {
    Err(String::from(
        "This build has no GPU backend: circuit_sim was compiled without the `gpu` feature. \
         Rebuild with `cargo build --release` (the feature is on by default).",
    ))
}

fn run_chunk(circuit: &Circuit, opts: &SimOptions) -> Result<Simulation, String> {
    let (start, count) = resolve_range(circuit, opts)?;
    if opts.block_size == Some(0) {
        return Err(String::from("block size must be greater than zero"));
    }
    let schedule = Schedule::new(circuit);
    let block = effective_block_size(count, schedule.n_slots, opts.block_size);
    enforce_chunk_memory_budget(
        circuit,
        schedule.n_slots as usize,
        block.min(count).div_ceil(64),
        opts.enforce_memory,
    )?;
    Ok(Simulation {
        results: simulate_schedule(circuit, &schedule, start, count, block),
        backend: Backend::Chunk,
        window: Some((start, count)),
    })
}

/// Relative cost of one gate-vector in full mode, taking a chunk sweep as 1:
/// its tables outgrow the cache and have to be expanded between supports.
const FULL_MODE_COST: f64 = 4.0;

/// What the GPU costs before the first vector, in gate-vectors the CPU could
/// have simulated meanwhile: opening the device, once per process, and setting
/// up each run.
#[cfg(feature = "gpu")]
const GPU_OPEN_COST: f64 = 6e9;
#[cfg(feature = "gpu")]
const GPU_RUN_COST: f64 = 5e8;

/// Conservative GPU speedup over a CPU chunk sweep of the same vectors.
#[cfg(feature = "gpu")]
const GPU_SPEEDUP: f64 = 3.0;

/// Run on the engine with the lowest estimated cost, in gate-vectors.
///
/// Full mode visits 2^support vectors per gate and the sweeps visit the same
/// `count` for every gate, so which one wins depends on how local the circuit
/// is. The constants only have to rank the engines: a wrong guess costs time,
/// never precision.
fn run_cheapest(circuit: &Circuit, opts: &SimOptions) -> Result<Simulation, String> {
    let partial = opts.start.is_some() || opts.count.is_some();
    let max_support = max_support_len(circuit);
    if !partial && opts.block_size.is_none() && max_support > AUTO_FULL_MAX_SUPPORT {
        // A support this large makes full mode expensive. Require an explicit
        // choice before sweeping the whole table on the CPU.
        #[cfg(feature = "gpu")]
        if opts.mode == SimMode::Auto
            && circuit.pis.len() <= AUTO_SWEEP_MAX_PIS
            && crate::sim::gpu::program::unsupported(circuit).is_none()
            && crate::sim::gpu::shared().is_ok_and(|device| device.info().is_hardware())
        {
            return run_gpu(circuit, opts);
        }
        return Err(format!(
            concat!(
                "Automatic simulation refused max support {} (limit {}). ",
                "Use mode full, gpu, or chunk explicitly, or provide a sweep range."
            ),
            max_support, AUTO_FULL_MAX_SUPPORT,
        ));
    }
    let full_allowed =
        !partial && opts.block_size.is_none() && max_support <= AUTO_FULL_MAX_SUPPORT;
    let sweep = resolve_range(circuit, opts);
    let sweep_cost = match &sweep {
        Ok((_, count)) => circuit.gates.len() as f64 * *count as f64,
        Err(e) if !full_allowed => return Err(e.clone()),
        Err(_) => f64::INFINITY,
    };
    let full_cost = if full_allowed {
        let vectors = circuit.gates.values().map(|g| (g.support.len() as f64).exp2());
        FULL_MODE_COST * vectors.sum::<f64>()
    } else {
        f64::INFINITY
    };

    let on_gpu = if opts.mode == SimMode::Auto && opts.block_size.is_none() {
        try_gpu(circuit, opts, sweep_cost, full_cost.min(sweep_cost))
    } else {
        None
    };
    let mut simulation = match on_gpu {
        Some(done) => done,
        None if full_cost <= sweep_cost => run_full(circuit, opts)?,
        None => run_chunk(circuit, opts)?,
    };

    if full_allowed && simulation.backend != Backend::Full {
        rescale_to_support(circuit, &mut simulation.results);
    }
    Ok(simulation)
}

/// Run `work`, typically reading the circuit, opening the video card meanwhile
/// when `mode` needs it for certain. `auto` has to see the circuit first.
pub(crate) fn open_gpu_during<T>(mode: SimMode, work: impl FnOnce() -> T) -> T {
    #[cfg(feature = "gpu")]
    if mode == SimMode::Gpu {
        return crate::sim::gpu::open_during(work);
    }
    #[cfg(not(feature = "gpu"))]
    let _ = mode;
    work()
}

/// Run on the GPU if it is expected to win; `None` leaves the run to the CPU.
#[cfg(feature = "gpu")]
fn try_gpu(
    circuit: &Circuit,
    opts: &SimOptions,
    sweep_cost: f64,
    cpu_cost: f64,
) -> Option<Simulation> {
    if !gpu_is_cheaper(circuit, sweep_cost, cpu_cost) {
        return None;
    }
    run_gpu(circuit, opts)
        .inspect_err(|e| eprintln!("  GPU run failed, falling back to the CPU: {}", e))
        .ok()
}

#[cfg(not(feature = "gpu"))]
fn try_gpu(_: &Circuit, _: &SimOptions, _: f64, _: f64) -> Option<Simulation> {
    None
}

/// Whether to hand a run to the GPU, opening the device once it has paid off.
///
/// A closed device is charged against everything the GPU would have saved since
/// the process started, so a server fed many medium-sized circuits ends up
/// opening it even though no single one of them would justify that.
#[cfg(feature = "gpu")]
fn gpu_is_cheaper(circuit: &Circuit, sweep_cost: f64, cpu_cost: f64) -> bool {
    use crate::sim::gpu;
    use std::sync::{Mutex, PoisonError};

    static MISSED_SAVINGS: Mutex<f64> = Mutex::new(0.0);

    let saving = cpu_cost - GPU_RUN_COST - sweep_cost / GPU_SPEEDUP;
    if saving <= 0.0 || gpu::program::unsupported(circuit).is_some() {
        return false;
    }
    if !gpu::is_open() {
        let mut missed = MISSED_SAVINGS.lock().unwrap_or_else(PoisonError::into_inner);
        *missed += saving;
        if *missed < GPU_OPEN_COST {
            return false;
        }
    }
    gpu::shared().is_ok_and(|device| device.info().is_hardware())
}

/// Turn whole-table counts into the counts over each gate's own support, which
/// is what full mode reports. A gate does not depend on the PIs outside its
/// support, so every count is an exact multiple of the scale removed here.
fn rescale_to_support(circuit: &Circuit, results: &mut [NodeResult]) {
    for r in results {
        let free_pis = circuit.pis.len() - circuit.gates[&r.gate_id].support.len();
        r.total >>= free_pis;
        for count in r.input_joint.iter_mut().chain(&mut r.output_joint) {
            debug_assert_eq!(*count >> free_pis << free_pis, *count);
            *count >>= free_pis;
        }
    }
}

/// Resolve and validate the truth-table range a sweep should cover. Shared by
/// the CPU chunk backend and the GPU backend, which enumerate the same vectors.
fn resolve_range(circuit: &Circuit, opts: &SimOptions) -> Result<(u64, u64), String> {
    let start = opts.start.unwrap_or(0);
    let count = match opts.count {
        Some(0) => return Err(String::from("count must be greater than zero")),
        Some(c) => c,
        None => default_chunk_count(circuit.pis.len())?,
    };
    if let Some(message) = chunk_range_error(circuit.pis.len(), start, count) {
        return Err(message);
    }
    Ok((start, count))
}

pub fn max_support_len(circuit: &Circuit) -> usize {
    circuit
        .gates
        .values()
        .map(|gate| gate.support.len())
        .max()
        .unwrap_or(0)
}

/// Reject ranges that fall outside the 2^n_pis truth table; the PI pattern
/// generator wraps around, so out-of-range vectors would silently repeat
/// patterns and corrupt the counts.
pub fn chunk_range_error(n_pis: usize, start: u64, count: u64) -> Option<String> {
    if n_pis > 64 {
        return Some(format!("sweeps support at most 64 PIs; found {}", n_pis));
    }
    if count == 0 {
        return Some(String::from("count must be greater than zero"));
    }

    let total = 1u128 << n_pis;
    if u128::from(start) + u128::from(count) > total {
        return Some(format!(
            "chunk range [{}, {}+{}) exceeds the truth table for {} PIs (2^{} = {} vectors); patterns would repeat and be counted multiple times",
            start, start, count, n_pis, n_pis, total
        ));
    }
    None
}

pub fn default_chunk_count(n_pis: usize) -> Result<u64, String> {
    if n_pis > 63 {
        return Err(format!(
            "chunk mode without an explicit count is only supported for up to 63 PIs; found {}",
            n_pis
        ));
    }
    Ok(1u64 << n_pis)
}

pub fn ensure_full_mode_supported(max_support: usize) -> Result<(), String> {
    let max_supported = ((u64::BITS - 1) as usize).min((usize::BITS - 1) as usize);
    if max_support > max_supported {
        return Err(format!(
            "Full mode does not support max support {} on this platform. Use chunk mode instead.",
            max_support
        ));
    }
    Ok(())
}

fn enforce_full_memory_budget(circuit: &Circuit, enforce_memory: bool) -> Result<(), String> {
    let table_bytes = peak_truth_table_bytes(circuit);
    let histogram_bytes = input_histogram_bytes(circuit) + output_histogram_bytes(circuit);
    let estimated_bytes = table_bytes + histogram_bytes;

    eprintln!(
        "  Estimated full-mode peak memory: {} ({} for truth tables and scratch)",
        format_bytes(estimated_bytes),
        format_bytes(table_bytes)
    );
    enforce_memory_budget(estimated_bytes, enforce_memory, |_| {
        String::from("Use chunk mode to process the truth table in slices.")
    })
}

/// Signal vectors dominate block memory; per-thread input-histogram
/// accumulators and the one-time output histograms are included, other
/// bookkeeping is negligible.
fn enforce_chunk_memory_budget(
    circuit: &Circuit,
    live_signals: usize,
    block_words: u64,
    enforce_memory: bool,
) -> Result<(), String> {
    let threads = rayon::current_num_threads();
    let in_hist_bytes = input_histogram_bytes(circuit);
    let out_hist_bytes = output_histogram_bytes(circuit);
    let scratch_bytes = circuit
        .gates
        .values()
        .map(|gate| joint_count_scratch_bytes(gate.input_map.len()))
        .max()
        .unwrap_or(0);
    let worker_fixed_bytes = in_hist_bytes + scratch_bytes;
    let worker_peak =
        threads as u128 * (live_signals as u128 * u128::from(block_words) * 8 + worker_fixed_bytes);
    let result_peak = 2 * in_hist_bytes + out_hist_bytes;
    let estimated_bytes = worker_peak.max(result_peak);
    eprintln!(
        "  Estimated peak memory: {} ({} threads, {} live vectors, {} words/block, histograms and scratch)",
        format_bytes(estimated_bytes),
        threads,
        live_signals,
        block_words
    );
    enforce_memory_budget(estimated_bytes, enforce_memory, |available| {
        match suggested_max_block(live_signals, threads, worker_fixed_bytes, result_peak, available) {
            Some(block) => format!(
                "The largest power-of-two block size that fits is {}.",
                block
            ),
            None => String::from(
                "Even minimal blocks do not fit; reduce RAYON_NUM_THREADS or use a machine with more memory.",
            ),
        }
    })
}

/// Refuse a run estimated to need more memory than the host has available.
/// `advice` receives the available bytes and says what to change.
fn enforce_memory_budget(
    estimated_bytes: u128,
    enforce_memory: bool,
    advice: impl FnOnce(u64) -> String,
) -> Result<(), String> {
    if !enforce_memory {
        return Ok(());
    }
    // Platforms that do not report available memory skip the check.
    let Some(available) = host_memory::available_bytes() else {
        return Ok(());
    };
    // Chunk dispatchers divide the host budget among simultaneous workers.
    let workers = std::env::var("CIRCUIT_SIM_MEMORY_WORKERS")
        .ok()
        .and_then(|value| value.parse::<std::num::NonZeroU64>().ok())
        .map_or(1, std::num::NonZeroU64::get);
    let available = available / workers;
    if estimated_bytes <= u128::from(available) {
        return Ok(());
    }
    let excess = format!(
        "estimated peak memory {} exceeds available memory {}",
        format_bytes(estimated_bytes),
        format_bytes(u128::from(available))
    );
    if std::env::var_os("CIRCUIT_SIM_FORCE_MEM").is_some() {
        eprintln!("  WARNING: {}; continuing because CIRCUIT_SIM_FORCE_MEM is set", excess);
        return Ok(());
    }
    Err(format!(
        "Not enough memory: {}. {} Set CIRCUIT_SIM_FORCE_MEM=1 to bypass this check.",
        excess,
        advice(available)
    ))
}

/// Largest power-of-two block size whose peak memory fits in
/// `available_bytes`. Each 64-vector word costs 8 bytes per live vector per
/// thread, on top of one input-histogram accumulator per thread and the
/// one-time final output histograms.
fn suggested_max_block(
    peak_vectors: usize,
    threads: usize,
    worker_fixed_bytes: u128,
    result_peak: u128,
    available_bytes: u64,
) -> Option<u64> {
    if peak_vectors == 0 || threads == 0 || result_peak > u128::from(available_bytes) {
        return None;
    }
    let budget = (available_bytes as u128).checked_sub(worker_fixed_bytes * threads as u128)?;
    let max_vectors =
        (budget * 8 / (peak_vectors as u128 * threads as u128)).min(u64::MAX as u128) as u64;
    if max_vectors < 64 {
        return None;
    }
    Some(1u64 << (63 - max_vectors.leading_zeros()))
}

pub fn format_bytes(bytes: u128) -> String {
    const TIB: u128 = 1 << 40;
    const GIB: u128 = 1 << 30;
    const MIB: u128 = 1 << 20;
    if bytes >= TIB {
        format!("{:.2} TiB", bytes as f64 / TIB as f64)
    } else if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{} bytes", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;

    #[test]
    fn chunk_range_within_table_is_accepted() {
        assert!(chunk_range_error(2, 0, 4).is_none());
        assert!(chunk_range_error(2, 3, 1).is_none());
        assert!(chunk_range_error(45, 0, 1u64 << 45).is_none());
        assert!(chunk_range_error(45, (1u64 << 45) - 64, 64).is_none());
    }

    #[test]
    fn chunk_range_beyond_table_is_rejected() {
        assert!(chunk_range_error(2, 0, 5).is_some());
        assert!(chunk_range_error(2, 4, 1).is_some());
        assert!(chunk_range_error(2, 6, 4).is_some());
        assert!(chunk_range_error(45, 1, 1u64 << 45).is_some());
    }

    #[test]
    fn chunk_range_for_64_pis_uses_u64_wraparound() {
        // Ends exactly at 2^64: valid.
        assert!(chunk_range_error(64, u64::MAX - 7, 8).is_none());
        assert!(chunk_range_error(64, u64::MAX - 7, 7).is_none());
        // Past 2^64: rejected.
        assert!(chunk_range_error(64, u64::MAX - 7, 9).is_some());
    }

    #[test]
    fn suggested_max_block_accounts_for_threads_and_floors_to_power_of_two() {
        // 1 GiB × 8 / (497 vectors × 12 threads) ≈ 1.44M vectors → 2^20.
        assert_eq!(suggested_max_block(497, 12, 0, 0, 1 << 30), Some(1 << 20));
        assert_eq!(suggested_max_block(1 << 40, 1, 0, 0, 8), None);
        // Per-thread input-histogram accumulators alone exceed the budget.
        assert_eq!(suggested_max_block(4, 2, 1 << 30, 0, 1 << 30), None);
        // Final output histograms alone exceed the budget.
        assert_eq!(suggested_max_block(4, 2, 0, 1 << 31, 1 << 30), None);
    }

    const TWO_PI_CIRCUIT: &str = r#"{"file_name":"t","pis":[1,2],"pos":[3],"nodes":[
        {"id":3,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}
    ]}"#;

    #[test]
    fn simulate_full_and_chunk_agree_via_api() {
        let (circuit, _) = parse_circuit(TWO_PI_CIRCUIT).unwrap();
        let full = simulate(
            &circuit,
            &SimOptions {
                mode: SimMode::Full,
                ..SimOptions::default()
            },
        )
        .unwrap();
        let chunk = simulate(
            &circuit,
            &SimOptions {
                mode: SimMode::Chunk,
                ..SimOptions::default()
            },
        )
        .unwrap();
        assert_eq!(full, chunk);
        assert_eq!(full[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(full[0].output_joint, vec![3, 1]);
    }

    /// PIs 0..n_pis; an AND of the first two, then an XOR of that with PI 2.
    fn local_circuit(n_pis: u32) -> Circuit {
        let pis: Vec<String> = (0..n_pis).map(|i| i.to_string()).collect();
        let json = format!(
            r#"{{"file_name":"t","pis":[{}],"pos":[101],"nodes":[
                {{"id":100,"fanin":[[0,0],[1,0]],"fanout":[{{"input":[0,1],"invert":[0,1],"op":"&"}}],"level":1,"suport":[0,1]}},
                {{"id":101,"fanin":[[100,0],[2,0]],"fanout":[{{"input":[0,1],"invert":[0,0],"op":"^"}}],"level":2,"suport":[0,1,2]}}
            ]}}"#,
            pis.join(",")
        );
        parse_circuit(&json).unwrap().0
    }

    fn run(circuit: &Circuit, mode: SimMode) -> Simulation {
        let opts = SimOptions {
            mode,
            ..SimOptions::default()
        };
        simulate_with_backend(circuit, &opts).unwrap()
    }

    #[test]
    fn automatic_modes_follow_the_cheapest_engine() {
        // Every support is the whole table: sweeping it is the cheaper way.
        assert_eq!(run(&local_circuit(3), SimMode::Cpu).backend, Backend::Chunk);
        // Tiny supports out of a table far too large to sweep.
        for mode in [SimMode::Auto, SimMode::Cpu] {
            assert_eq!(run(&local_circuit(50), mode).backend, Backend::Full);
            assert_eq!(run(&local_circuit(100), mode).backend, Backend::Full);
        }
    }

    #[test]
    fn whole_table_counts_rescale_to_the_full_mode_ones() {
        let circuit = local_circuit(9);
        let mut swept = run(&circuit, SimMode::Chunk).results;
        let full = run(&circuit, SimMode::Full).results;
        assert_ne!(swept, full);
        rescale_to_support(&circuit, &mut swept);
        assert_eq!(swept, full);
    }

    #[test]
    fn simulate_rejects_bad_ranges_and_mode_combinations() {
        let (circuit, _) = parse_circuit(TWO_PI_CIRCUIT).unwrap();
        let err = simulate(
            &circuit,
            &SimOptions {
                mode: SimMode::Chunk,
                count: Some(5),
                ..SimOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("exceeds the truth table"), "got: {}", err);

        let err = simulate(
            &circuit,
            &SimOptions {
                mode: SimMode::Full,
                count: Some(4),
                ..SimOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("cannot be combined"), "got: {}", err);
    }
}
