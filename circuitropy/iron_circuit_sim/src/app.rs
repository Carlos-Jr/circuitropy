//! Objetivo: orquestrar os fluxos de simulacao, merge e servidor da aplicacao.
//! Entradas: `Command` parseado, arquivos de circuito/partials e parametros da execucao.
//! Saidas: arquivos de saida, partials binarios opcionais e entropia total impressa.

use std::time::Instant;

use crate::api::{
    max_support_len, open_gpu_during, simulate_with_backend, Backend, SimMode, SimOptions,
    AUTO_FULL_MAX_SUPPORT,
};
use crate::circuit::{load_circuit, Circuit};
use crate::cli::{Command, EnergyArgs, MergeArgs, SimArgs};
use crate::io::partial_bin::{local_energy_from_partials, merge_partials, write_partial_bin};
use crate::io::report::write_counts_file;
use crate::sim::shared::NodeResult;
use crate::stats::total_entropy;

/// Widest table an automatic mode may sweep on the GPU when the supports are
/// too large for full mode. Beyond it a run takes minutes to days, which should
/// be an explicit choice.
const AUTO_SWEEP_MAX_PIS: usize = 34;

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
    // The error is handled outside, once the device is no longer opening.
    let (circuit, circuit_hash) = open_gpu_during(args.mode, || load_circuit(&args.input))
        .unwrap_or_else(|e| exit_with_cli_error(&e));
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

    check_mode(&args, &circuit, max_support).unwrap_or_else(|e| exit_with_cli_error(&e));

    let simulation = simulate_with_backend(
        &circuit,
        &SimOptions {
            mode: args.mode,
            start: args.start,
            count: args.count,
            block_size: args.block_size,
            enforce_memory: true,
        },
    )
    .unwrap_or_else(|e| exit_with_cli_error(&e));
    // scripts/bench_gpu.py reads these lines.
    let label = match simulation.backend {
        Backend::Full => "Compute",
        Backend::Chunk => "Chunk compute",
        Backend::Gpu => "GPU compute",
    };
    eprintln!("{} done in {:.3}ms", label, elapsed_ms(t0));
    let results = simulation.results;

    if let (Some(path), Some((start, count))) = (&args.binary_out, simulation.window) {
        eprintln!("Writing binary partial to {} ...", path);
        let n_pis = circuit.pis.len() as u32;
        write_partial_bin(path, circuit_hash, n_pis, start, count, &results)
            .unwrap_or_else(|e| exit_with_cli_error(&format!("Cannot write {}: {}", path, e)));
    }

    if args.no_report {
        eprintln!("Skipping state-counts report (--no-report)");
    } else {
        write_report(&args.output, circuit.pis.len(), &results);
    }

    print_summary(&results, simulation.backend.as_str(), args.json);
    eprintln!("Done — total {:.3}ms", elapsed_ms(t0));
}

/// Rules that only make sense on the command line, where an option that has no
/// effect or a run that would never end is most likely a mistake.
fn check_mode(args: &SimArgs, circuit: &Circuit, max_support: usize) -> Result<(), String> {
    let window = args.start.is_some() || args.count.is_some();
    let automatic = matches!(args.mode, SimMode::Auto | SimMode::Cpu);

    if args.mode == SimMode::Full && window {
        return Err(String::from(
            "--start and --count cannot be combined with --mode full",
        ));
    }
    if args.mode == SimMode::Gpu && args.block_size.is_some() {
        return Err(String::from(
            "--block-size only works with CPU chunk simulation; the GPU sizes its tiles from the memory the device reports",
        ));
    }
    if args.mode == SimMode::Full || (automatic && !window) {
        for (option, given) in [
            ("--binary", args.binary_out.is_some()),
            ("--block-size", args.block_size.is_some()),
        ] {
            if given {
                return Err(format!(
                    "{} only works on a sweep; use --mode chunk or provide --count/--start",
                    option
                ));
            }
        }
    }
    if automatic && !window && max_support > AUTO_FULL_MAX_SUPPORT {
        let gpu_can_sweep = args.mode == SimMode::Auto
            && circuit.pis.len() <= AUTO_SWEEP_MAX_PIS
            && gpu_available(circuit);
        if !gpu_can_sweep {
            return Err(format!(
                "Auto mode refused full simulation because max support {} exceeds the safe threshold {}. Use --mode full to force full simulation, --mode gpu to sweep the table on the video card, or --mode chunk --count <u64> to process slices.",
                max_support, AUTO_FULL_MAX_SUPPORT
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn gpu_available(circuit: &Circuit) -> bool {
    use crate::sim::gpu;
    gpu::program::unsupported(circuit).is_none()
        && gpu::shared().is_ok_and(|device| device.info().is_hardware())
}

#[cfg(not(feature = "gpu"))]
fn gpu_available(_circuit: &Circuit) -> bool {
    false
}

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

fn write_report(path: &str, n_pis: usize, results: &[NodeResult]) {
    eprintln!("Writing state counts to {} ...", path);
    write_counts_file(path, n_pis, results)
        .unwrap_or_else(|e| exit_with_cli_error(&format!("Cannot write {}: {}", path, e)));
}

/// The one line on stdout: rounded for people, or JSON in full precision.
fn print_summary(results: &[NodeResult], backend: &str, json: bool) {
    let total = total_entropy(results);
    if json {
        let summary = serde_json::json!({
            "total_entropy": total,
            "n_nodes": results.len(),
            "backend": backend,
        });
        println!("{}", summary);
    } else {
        println!(
            "total_circuit_entropy = {:.6} bits  ({} nodes)",
            total,
            results.len()
        );
    }
}

fn run_merge(args: MergeArgs) {
    let t0 = Instant::now();

    eprintln!("Merging {} partial files ...", args.partials.len());
    let merged = merge_partials(&args.partials);
    write_report(&args.output, merged.n_pis as usize, &merged.results);
    print_summary(&merged.results, "merge", args.json);
    eprintln!("Merge done in {:.3}ms", elapsed_ms(t0));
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

fn exit_with_cli_error(message: &str) -> ! {
    eprintln!("{}", message);
    std::process::exit(1);
}
