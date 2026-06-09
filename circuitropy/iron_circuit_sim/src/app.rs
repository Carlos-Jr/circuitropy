//! Objetivo: orquestrar os fluxos de simulacao e merge da aplicacao.
//! Entradas: `Command` parseado, arquivos de circuito/partials e parametros da execucao.
//! Saidas: arquivos de saida, partials binarios opcionais e entropia total impressa.

use std::time::Instant;

use crate::circuit::{load_circuit, Circuit};
use crate::cli::{Command, EnergyArgs, MergeArgs, SimArgs, SimulationMode};
use crate::io::partial_bin::{local_energy_from_partials, merge_partials, write_partial_bin};
use crate::io::report::write_counts_file;
use crate::sim::chunk::{
    effective_block_size, estimate_peak_live_vectors, result_histogram_bytes, simulate_chunk,
};
use crate::sim::full::process_circuit;
use crate::stats::total_entropy;

const AUTO_FULL_MAX_SUPPORT: usize = 25;

enum ExecutionPlan {
    Full,
    Chunk { start: u64, count: u64, block: u64 },
}

pub fn run(command: Command) {
    match command {
        Command::Sim(args) => run_sim(args),
        Command::Merge(args) => run_merge(args),
        Command::Energy(args) => run_energy(args),
    }
}

fn run_sim(args: SimArgs) {
    let t0 = Instant::now();

    eprintln!("Loading circuit from {} ...", args.input);
    let (circuit, circuit_hash) = load_circuit(&args.input);
    let max_support = max_support_len(&circuit);
    eprintln!(
        "  {} PIs, {} POs, {} gates, max level {}, max support {}  (hash={:#018x})",
        circuit.pis.len(),
        circuit.pos.len(),
        circuit.gates.len(),
        circuit.max_level,
        max_support,
        circuit_hash,
    );

    let plan = resolve_execution_plan(&args, &circuit, max_support);

    let results = match plan {
        ExecutionPlan::Full => {
            ensure_full_mode_supported(max_support);
            eprintln!("Full truth-table simulation over the entire circuit ...");
            let results = process_circuit(&circuit);
            eprintln!(
                "Compute done in {:.3}ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
            results
        }
        ExecutionPlan::Chunk { start, count, block } => {
            eprintln!(
                "Chunk simulation over the entire circuit: start={}, count={}, block={} vectors ...",
                start, count, block
            );

            let threads = rayon::current_num_threads();
            let peak_vectors = estimate_peak_live_vectors(&circuit);
            let histogram_bytes = result_histogram_bytes(&circuit);
            let block_words = block.min(count).div_ceil(64);
            let estimated_bytes = threads as u128
                * (peak_vectors as u128 * block_words as u128 * 8 + histogram_bytes);
            eprintln!(
                "  Estimated peak memory: {} ({} threads × ({} live vectors × {} words/block + histograms)); independent of total count",
                format_bytes(estimated_bytes),
                threads,
                peak_vectors,
                block_words
            );
            enforce_memory_budget(estimated_bytes, peak_vectors, threads, histogram_bytes);

            let results = simulate_chunk(&circuit, start, count, block);
            let elapsed_compute = t0.elapsed();

            if let Some(ref bin_path) = args.binary_out {
                eprintln!("Writing binary partial to {} ...", bin_path);
                write_partial_bin(
                    bin_path,
                    circuit_hash,
                    circuit.pis.len() as u32,
                    start,
                    count,
                    &results,
                )
                .expect("Failed to write binary partial");
            }

            eprintln!(
                "Chunk compute done in {:.3}ms",
                elapsed_compute.as_secs_f64() * 1000.0
            );
            results
        }
    };

    let total_entropy = total_entropy(&results);

    eprintln!("Writing state counts to {} ...", args.output);
    write_counts_file(&args.output, circuit.pis.len(), &results).expect("Failed to write output");

    println!(
        "total_circuit_entropy = {:.6} bits  ({} nodes)",
        total_entropy,
        results.len()
    );

    eprintln!("Done — total {:.3}ms", t0.elapsed().as_secs_f64() * 1000.0);
}

fn run_merge(args: MergeArgs) {
    let t0 = Instant::now();

    eprintln!("Merging {} partial files ...", args.partials.len());
    let results = merge_partials(&args.partials);
    let total_entropy = total_entropy(&results);

    eprintln!("Writing merged counts to {} ...", args.output);
    write_counts_file(&args.output, 0, &results).expect("Failed to write merged output");

    println!(
        "total_circuit_entropy = {:.6} bits  ({} nodes)",
        total_entropy,
        results.len()
    );

    eprintln!("Merge done in {:.3}ms", t0.elapsed().as_secs_f64() * 1000.0);
}

fn run_energy(args: EnergyArgs) {
    let Some(local) = local_energy_from_partials(&args.partials, args.gate_id) else {
        eprintln!("energy: gate_id {} not found in partial files", args.gate_id);
        std::process::exit(2);
    };

    if args.json {
        let payload = serde_json::json!({
            "gate_id": local.gate_id,
            "n_inputs": local.n_inputs,
            "n_outputs": local.n_outputs,
            "total": local.total,
            "input_entropy": local.input_entropy,
            "output_entropy": local.output_entropy,
            "energy": local.energy,
            "circuit_hash": format!("{:#018x}", local.circuit_hash),
            "n_pis": local.n_pis,
        });
        println!("{}", payload);
    } else {
        println!("gate_id = {}", local.gate_id);
        println!("n_inputs = {}", local.n_inputs);
        println!("n_outputs = {}", local.n_outputs);
        println!("total = {}", local.total);
        println!("input_entropy = {:.12} bits", local.input_entropy);
        println!("output_entropy = {:.12} bits", local.output_entropy);
        println!("energy = {:.12} bits", local.energy);
        println!("circuit_hash = {:#018x}", local.circuit_hash);
    }
}

fn resolve_execution_plan(args: &SimArgs, circuit: &Circuit, max_support: usize) -> ExecutionPlan {
    match args.mode {
        SimulationMode::Auto => {
            if args.start.is_some() || args.count.is_some() {
                resolve_chunk_plan(args, circuit)
            } else {
                if args.binary_out.is_some() {
                    exit_with_cli_error(
                        "--binary only works with chunk simulation; use --mode chunk or provide --count/--start",
                    );
                }
                if args.block_size.is_some() {
                    exit_with_cli_error(
                        "--block-size only works with chunk simulation; use --mode chunk or provide --count/--start",
                    );
                }
                if max_support <= AUTO_FULL_MAX_SUPPORT {
                    ExecutionPlan::Full
                } else {
                    exit_with_cli_error(&format!(
                        "Auto mode refused full simulation because max support {} exceeds the safe threshold {}. Use --mode full to force full simulation or --mode chunk --count <u64> to process slices.",
                        max_support, AUTO_FULL_MAX_SUPPORT
                    ));
                }
            }
        }
        SimulationMode::Full => {
            if args.start.is_some() || args.count.is_some() {
                exit_with_cli_error("--start and --count cannot be combined with --mode full");
            }
            if args.binary_out.is_some() {
                exit_with_cli_error("--binary only works with chunk simulation");
            }
            if args.block_size.is_some() {
                exit_with_cli_error("--block-size only works with chunk simulation");
            }
            ExecutionPlan::Full
        }
        SimulationMode::Chunk => resolve_chunk_plan(args, circuit),
    }
}

fn resolve_chunk_plan(args: &SimArgs, circuit: &Circuit) -> ExecutionPlan {
    let start = args.start.unwrap_or(0);
    let count = args
        .count
        .unwrap_or_else(|| default_chunk_count(circuit.pis.len()));

    if count == 0 {
        exit_with_cli_error("--count must be greater than zero");
    }

    if let Some(message) = chunk_range_error(circuit.pis.len(), start, count) {
        exit_with_cli_error(&message);
    }

    if args.block_size == Some(0) {
        exit_with_cli_error("--block-size must be greater than zero");
    }
    let block = effective_block_size(count, args.block_size);

    ExecutionPlan::Chunk {
        start,
        count,
        block,
    }
}

/// Reject ranges that fall outside the 2^n_pis truth table; the PI pattern
/// generator wraps around, so out-of-range vectors would silently repeat
/// patterns and corrupt the counts.
fn chunk_range_error(n_pis: usize, start: u64, count: u64) -> Option<String> {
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

/// Signal vectors dominate block memory; per-thread histogram accumulators
/// are included, other bookkeeping is negligible.
fn enforce_memory_budget(
    estimated_bytes: u128,
    peak_vectors: usize,
    threads: usize,
    histogram_bytes: u128,
) {
    let Some(available) = available_memory_bytes() else {
        return;
    };
    if estimated_bytes <= available as u128 {
        return;
    }
    if std::env::var_os("CIRCUIT_SIM_FORCE_MEM").is_some() {
        eprintln!(
            "  WARNING: estimated peak memory {} exceeds available memory {}; continuing because CIRCUIT_SIM_FORCE_MEM is set",
            format_bytes(estimated_bytes),
            format_bytes(available as u128)
        );
        return;
    }

    let suggestion = match suggested_max_block(peak_vectors, threads, histogram_bytes, available) {
        Some(block) => format!(
            "The largest power-of-two --block-size that fits is {}.",
            block
        ),
        None => String::from(
            "Even minimal blocks do not fit; reduce RAYON_NUM_THREADS or use a machine with more memory.",
        ),
    };
    exit_with_cli_error(&format!(
        "Estimated peak memory {} exceeds available memory {}. {} Set CIRCUIT_SIM_FORCE_MEM=1 to bypass this check.",
        format_bytes(estimated_bytes),
        format_bytes(available as u128),
        suggestion
    ));
}

/// Largest power-of-two block size whose peak memory fits in
/// `available_bytes`. Each 64-vector word costs 8 bytes per live vector per
/// thread, on top of one histogram accumulator per thread.
fn suggested_max_block(
    peak_vectors: usize,
    threads: usize,
    histogram_bytes: u128,
    available_bytes: u64,
) -> Option<u64> {
    if peak_vectors == 0 || threads == 0 {
        return None;
    }
    let budget = (available_bytes as u128).checked_sub(histogram_bytes * threads as u128)?;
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

fn format_bytes(bytes: u128) -> String {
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

fn max_support_len(circuit: &Circuit) -> usize {
    circuit
        .gates
        .values()
        .map(|gate| gate.support.len())
        .max()
        .unwrap_or(0)
}

fn ensure_full_mode_supported(max_support: usize) {
    let max_supported = ((u64::BITS - 1) as usize).min((usize::BITS - 1) as usize);
    if max_support > max_supported {
        exit_with_cli_error(&format!(
            "Full mode does not support max support {} on this platform. Use chunk mode instead.",
            max_support
        ));
    }
}

fn default_chunk_count(n_pis: usize) -> u64 {
    if n_pis > 63 {
        exit_with_cli_error(&format!(
            "chunk mode without --count is only supported for up to 63 PIs; found {}",
            n_pis
        ));
    }
    1u64 << n_pis
}

fn exit_with_cli_error(message: &str) -> ! {
    eprintln!("{}", message);
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(suggested_max_block(497, 12, 0, 1 << 30), Some(1 << 20));
        assert_eq!(suggested_max_block(1 << 40, 1, 0, 8), None);
        // Histogram accumulators alone exceed the budget.
        assert_eq!(suggested_max_block(4, 2, 1 << 30, 1 << 30), None);
    }
}
