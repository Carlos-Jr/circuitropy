//! Objetivo: expor uma API de simulacao reutilizavel (CLI, servidor e biblioteca).
//! Entradas: `Circuit` parseado e opcoes de modo/faixa/bloco.
//! Saidas: `Vec<NodeResult>` ou erro tipado como `String`, sem process::exit.

use crate::circuit::Circuit;
use crate::sim::chunk::{
    effective_block_size, estimate_peak_live_vectors, input_histogram_bytes,
    output_histogram_bytes, simulate_chunk,
};
use crate::sim::full::process_circuit;
use crate::sim::shared::NodeResult;

/// Auto mode runs full simulation only up to this local support; beyond it a
/// 2^support truth table per signal stops being obviously safe.
pub const AUTO_FULL_MAX_SUPPORT: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimMode {
    Auto,
    Full,
    Chunk,
    /// Same sweep as `Chunk`, executed on the GPU through wgpu.
    Gpu,
}

impl SimMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "auto" => Ok(Self::Auto),
            "full" => Ok(Self::Full),
            "chunk" => Ok(Self::Chunk),
            "gpu" => Ok(Self::Gpu),
            other => Err(format!(
                "Invalid mode: {} (expected auto, full, chunk, or gpu)",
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

/// Simulate the circuit and return per-gate joint counts.
///
/// `Auto` picks full when the largest support is at most
/// `AUTO_FULL_MAX_SUPPORT` (and no explicit range was given), otherwise it
/// falls back to a chunk sweep of the whole truth table. Errors are returned
/// as strings; nothing here exits the process.
pub fn simulate(circuit: &Circuit, opts: &SimOptions) -> Result<Vec<NodeResult>, String> {
    let max_support = max_support_len(circuit);
    match opts.mode {
        SimMode::Full => {
            if opts.start.is_some() || opts.count.is_some() || opts.block_size.is_some() {
                return Err(String::from(
                    "start/count/block_size cannot be combined with full mode",
                ));
            }
            simulate_full_checked(circuit, max_support, opts.enforce_memory)
        }
        SimMode::Chunk => simulate_chunk_checked(circuit, opts),
        SimMode::Gpu => simulate_gpu_checked(circuit, opts),
        SimMode::Auto => {
            if opts.start.is_some() || opts.count.is_some() {
                simulate_chunk_checked(circuit, opts)
            } else if max_support <= AUTO_FULL_MAX_SUPPORT {
                simulate_full_checked(circuit, max_support, opts.enforce_memory)
            } else {
                simulate_chunk_checked(circuit, opts)
            }
        }
    }
}

fn simulate_full_checked(
    circuit: &Circuit,
    max_support: usize,
    enforce_memory: bool,
) -> Result<Vec<NodeResult>, String> {
    ensure_full_mode_supported(max_support)?;
    enforce_full_memory_budget(circuit, max_support, enforce_memory)?;
    Ok(process_circuit(circuit))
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

/// Run the sweep on the GPU. The device sizes its own tiles from the memory it
/// reports, so the host-side memory guard does not apply; `block_size` is a
/// CPU-only knob and is rejected rather than silently ignored.
#[cfg(feature = "gpu")]
fn simulate_gpu_checked(circuit: &Circuit, opts: &SimOptions) -> Result<Vec<NodeResult>, String> {
    if opts.block_size.is_some() {
        return Err(String::from(
            "block_size is a CPU chunk parameter and cannot be combined with gpu mode; \
             the GPU sizes its tiles from the memory the device reports",
        ));
    }
    let (start, count) = resolve_range(circuit, opts)?;
    crate::sim::gpu::simulate_gpu(circuit, start, count)
}

#[cfg(not(feature = "gpu"))]
fn simulate_gpu_checked(_circuit: &Circuit, _opts: &SimOptions) -> Result<Vec<NodeResult>, String> {
    Err(String::from(
        "This build has no GPU backend: circuit_sim was compiled without the `gpu` feature. \
         Rebuild with `cargo build --release` (the feature is on by default).",
    ))
}

fn simulate_chunk_checked(circuit: &Circuit, opts: &SimOptions) -> Result<Vec<NodeResult>, String> {
    let (start, count) = resolve_range(circuit, opts)?;
    if opts.block_size == Some(0) {
        return Err(String::from("block size must be greater than zero"));
    }
    let block = effective_block_size(count, opts.block_size);

    let threads = rayon::current_num_threads();
    let peak_vectors = estimate_peak_live_vectors(circuit);
    let in_hist_bytes = input_histogram_bytes(circuit);
    let out_hist_bytes = output_histogram_bytes(circuit);
    let block_words = block.min(count).div_ceil(64);
    let estimated_bytes = threads as u128
        * (peak_vectors as u128 * block_words as u128 * 8 + in_hist_bytes)
        + out_hist_bytes;
    eprintln!(
        "  Estimated peak memory: {} ({} threads × ({} live vectors × {} words/block + input histograms) + final output histograms); independent of total count",
        format_bytes(estimated_bytes),
        threads,
        peak_vectors,
        block_words
    );
    enforce_memory_budget(
        estimated_bytes,
        peak_vectors,
        threads,
        in_hist_bytes,
        out_hist_bytes,
        opts.enforce_memory,
    )?;

    Ok(simulate_chunk(circuit, start, count, block))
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
    if n_pis >= 64 {
        // 2^64 does not fit in u64. Any [start, start+count) that does not
        // overflow u64 lies inside the table; start+count == 2^64 wraps to 0
        // and is also valid (the range ends exactly at the table end).
        if start.checked_add(count).is_none() && start.wrapping_add(count) != 0 {
            return Some(format!(
                "chunk range [{}, {}+{}) overflows the truth table for {} PIs",
                start, start, count, n_pis
            ));
        }
        return None;
    }

    let total = 1u64 << n_pis;
    if start >= total || count > total - start {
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

/// Full mode materializes a truth table of 2^max_support bits per live signal.
/// Estimate the peak the same way chunk mode does (peak live signals × bytes per
/// table) and refuse to OOM, mirroring the chunk memory guard.
fn enforce_full_memory_budget(
    circuit: &Circuit,
    max_support: usize,
    enforce_memory: bool,
) -> Result<(), String> {
    let peak_tables = estimate_peak_live_vectors(circuit) as u128;
    let bytes_per_table = (1u128 << max_support).div_ceil(8);
    let histogram_bytes = input_histogram_bytes(circuit) + output_histogram_bytes(circuit);
    let estimated_bytes = peak_tables * bytes_per_table + histogram_bytes;

    eprintln!(
        "  Estimated full-mode peak memory: {} ({} live truth tables × 2^{} bits + histograms)",
        format_bytes(estimated_bytes),
        peak_tables,
        max_support
    );

    if !enforce_memory {
        return Ok(());
    }
    let Some(available) = available_memory_bytes() else {
        return Ok(());
    };
    if estimated_bytes <= available as u128 {
        return Ok(());
    }
    if std::env::var_os("CIRCUIT_SIM_FORCE_MEM").is_some() {
        eprintln!(
            "  WARNING: estimated full-mode peak memory {} exceeds available memory {}; continuing because CIRCUIT_SIM_FORCE_MEM is set",
            format_bytes(estimated_bytes),
            format_bytes(available as u128)
        );
        return Ok(());
    }

    Err(format!(
        "Estimated full-mode peak memory {} exceeds available memory {}. Use chunk mode to process the truth table in slices. Set CIRCUIT_SIM_FORCE_MEM=1 to bypass this check.",
        format_bytes(estimated_bytes),
        format_bytes(available as u128)
    ))
}

/// Signal vectors dominate block memory; per-thread input-histogram
/// accumulators and the one-time output histograms are included, other
/// bookkeeping is negligible.
fn enforce_memory_budget(
    estimated_bytes: u128,
    peak_vectors: usize,
    threads: usize,
    in_hist_bytes: u128,
    out_hist_bytes: u128,
    enforce_memory: bool,
) -> Result<(), String> {
    if !enforce_memory {
        return Ok(());
    }
    let Some(available) = available_memory_bytes() else {
        return Ok(());
    };
    if estimated_bytes <= available as u128 {
        return Ok(());
    }
    if std::env::var_os("CIRCUIT_SIM_FORCE_MEM").is_some() {
        eprintln!(
            "  WARNING: estimated peak memory {} exceeds available memory {}; continuing because CIRCUIT_SIM_FORCE_MEM is set",
            format_bytes(estimated_bytes),
            format_bytes(available as u128)
        );
        return Ok(());
    }

    let suggestion = match suggested_max_block(
        peak_vectors,
        threads,
        in_hist_bytes,
        out_hist_bytes,
        available,
    ) {
        Some(block) => format!(
            "The largest power-of-two block size that fits is {}.",
            block
        ),
        None => String::from(
            "Even minimal blocks do not fit; reduce RAYON_NUM_THREADS or use a machine with more memory.",
        ),
    };
    Err(format!(
        "Estimated peak memory {} exceeds available memory {}. {} Set CIRCUIT_SIM_FORCE_MEM=1 to bypass this check.",
        format_bytes(estimated_bytes),
        format_bytes(available as u128),
        suggestion
    ))
}

/// Largest power-of-two block size whose peak memory fits in
/// `available_bytes`. Each 64-vector word costs 8 bytes per live vector per
/// thread, on top of one input-histogram accumulator per thread and the
/// one-time final output histograms.
fn suggested_max_block(
    peak_vectors: usize,
    threads: usize,
    in_hist_bytes: u128,
    out_hist_bytes: u128,
    available_bytes: u64,
) -> Option<u64> {
    if peak_vectors == 0 || threads == 0 {
        return None;
    }
    let budget = (available_bytes as u128)
        .checked_sub(in_hist_bytes * threads as u128 + out_hist_bytes)?;
    let max_vectors =
        (budget * 8 / (peak_vectors as u128 * threads as u128)).min(u64::MAX as u128) as u64;
    if max_vectors < 64 {
        return None;
    }
    Some(1u64 << (63 - max_vectors.leading_zeros()))
}

/// MemAvailable from /proc/meminfo, in bytes. Returns None when the file is
/// not readable (non-Linux platforms), in which case the check is skipped.
fn available_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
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
