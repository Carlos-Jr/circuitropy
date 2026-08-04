//! Objetivo: orquestrar os fluxos de simulacao, merge e servidor da aplicacao.
//! Entradas: `Command` parseado, arquivos de circuito/partials e parametros da execucao.
//! Saidas: arquivos de saida, partials binarios opcionais e entropia total impressa.

use std::time::Instant;

use crate::api::{
    self, chunk_range_error, default_chunk_count, ensure_full_mode_supported, max_support_len,
    SimMode, SimOptions, AUTO_FULL_MAX_SUPPORT,
};
use crate::circuit::{load_circuit, Circuit};
use crate::cli::{Command, EnergyArgs, MergeArgs, SimArgs, SimulationMode};
use crate::io::partial_bin::{local_energy_from_partials, merge_partials, write_partial_bin};
use crate::io::report::write_counts_file;
use crate::sim::chunk::effective_block_size;
use crate::stats::total_entropy;

enum ExecutionPlan {
    Full,
    Chunk { start: u64, count: u64, block: u64 },
    Gpu { start: u64, count: u64 },
}

pub fn run(command: Command) {
    match command {
        Command::Sim(args) => run_sim(args),
        Command::Merge(args) => run_merge(args),
        Command::Energy(args) => run_energy(args),
        Command::Serve => crate::server::run_server(),
        Command::Devices => run_devices(),
    }
}

fn run_devices() {
    #[cfg(feature = "gpu")]
    {
        let found = crate::sim::gpu::devices();
        if found.is_empty() {
            println!("No GPU adapter found.");
            return;
        }
        println!("GPU adapters (best candidate first):");
        for (i, info) in found.iter().enumerate() {
            println!("  [{}] {}", i, info);
        }
        println!(
            "\nSet {}=<substring of the name> to pin the adapter used by --mode gpu.",
            crate::sim::gpu::device::DEVICE_ENV
        );
    }
    #[cfg(not(feature = "gpu"))]
    println!("This build has no GPU backend (compiled without the `gpu` feature).");
}

fn run_sim(args: SimArgs) {
    let t0 = Instant::now();

    eprintln!("Loading circuit from {} ...", args.input);
    let (circuit, circuit_hash) =
        load_circuit(&args.input).unwrap_or_else(|e| exit_with_cli_error(&e));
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
            ensure_full_mode_supported(max_support)
                .unwrap_or_else(|e| exit_with_cli_error(&e));
            eprintln!("Full truth-table simulation over the entire circuit ...");
            let results = api::simulate(
                &circuit,
                &SimOptions {
                    mode: SimMode::Full,
                    ..SimOptions::default()
                },
            )
            .unwrap_or_else(|e| exit_with_cli_error(&e));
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

            let results = api::simulate(
                &circuit,
                &SimOptions {
                    mode: SimMode::Chunk,
                    start: Some(start),
                    count: Some(count),
                    block_size: Some(block),
                    enforce_memory: true,
                },
            )
            .unwrap_or_else(|e| exit_with_cli_error(&e));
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
        ExecutionPlan::Gpu { start, count } => {
            eprintln!(
                "GPU simulation over the entire circuit: start={}, count={} vectors ...",
                start, count
            );

            let results = api::simulate(
                &circuit,
                &SimOptions {
                    mode: SimMode::Gpu,
                    start: Some(start),
                    count: Some(count),
                    block_size: None,
                    enforce_memory: true,
                },
            )
            .unwrap_or_else(|e| exit_with_cli_error(&e));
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
                "GPU compute done in {:.3}ms",
                elapsed_compute.as_secs_f64() * 1000.0
            );
            results
        }
    };

    let total_entropy = total_entropy(&results);

    if args.no_report {
        eprintln!("Skipping state-counts report (--no-report)");
    } else {
        eprintln!("Writing state counts to {} ...", args.output);
        write_counts_file(&args.output, circuit.pis.len(), &results)
            .expect("Failed to write output");
    }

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
        SimulationMode::Gpu => {
            if args.block_size.is_some() {
                exit_with_cli_error(
                    "--block-size only works with CPU chunk simulation; the GPU sizes its tiles from the memory the device reports",
                );
            }
            let (start, count) = resolve_sweep_range(args, circuit);
            ExecutionPlan::Gpu { start, count }
        }
    }
}

/// The `[start, start + count)` window a sweep covers, defaulting to the whole
/// truth table. Shared by the CPU chunk plan and the GPU plan.
fn resolve_sweep_range(args: &SimArgs, circuit: &Circuit) -> (u64, u64) {
    let start = args.start.unwrap_or(0);
    let count = match args.count {
        Some(c) => c,
        None => default_chunk_count(circuit.pis.len())
            .unwrap_or_else(|e| exit_with_cli_error(&e)),
    };

    if count == 0 {
        exit_with_cli_error("--count must be greater than zero");
    }

    if let Some(message) = chunk_range_error(circuit.pis.len(), start, count) {
        exit_with_cli_error(&message);
    }

    (start, count)
}

fn resolve_chunk_plan(args: &SimArgs, circuit: &Circuit) -> ExecutionPlan {
    let (start, count) = resolve_sweep_range(args, circuit);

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

fn exit_with_cli_error(message: &str) -> ! {
    eprintln!("{}", message);
    std::process::exit(1);
}
