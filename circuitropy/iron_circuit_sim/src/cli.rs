//! Objetivo: converter argumentos de linha de comando em comandos tipados.
//! Entradas: `std::env::args()` com parametros de simulacao ou merge.
//! Saidas: `Command`, `SimArgs` ou `MergeArgs` prontos para a camada de aplicacao.

use std::env;

pub enum Command {
    Sim(SimArgs),
    Merge(MergeArgs),
    Energy(EnergyArgs),
    Serve,
    /// List the GPU adapters the build can reach, then exit.
    Devices,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulationMode {
    Auto,
    Full,
    Chunk,
    Gpu,
}

pub struct SimArgs {
    pub input: String,
    pub output: String,
    pub no_report: bool,
    pub binary_out: Option<String>,
    pub mode: SimulationMode,
    pub start: Option<u64>,
    pub count: Option<u64>,
    pub block_size: Option<u64>,
}

pub struct MergeArgs {
    pub partials: Vec<String>,
    pub output: String,
}

pub struct EnergyArgs {
    pub gate_id: u32,
    pub partials: Vec<String>,
    pub json: bool,
}

impl SimulationMode {
    fn parse(raw: &str) -> Self {
        match raw {
            "auto" => Self::Auto,
            "full" => Self::Full,
            "chunk" => Self::Chunk,
            "gpu" => Self::Gpu,
            other => {
                eprintln!(
                    "Invalid value for --mode: {} (expected auto, full, chunk, or gpu)",
                    other
                );
                std::process::exit(1);
            }
        }
    }
}

pub fn parse_args() -> Command {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        eprintln!(
            "Usage:\n  circuit_sim <input.json|.aig|.aag> [-o out.txt] [--no-report] [--mode auto|full|chunk|gpu]\n             \
             [--start <u64>] [--count <u64>] [--block-size <u64>] [--binary <partial.bin>]\n  \
             circuit_sim merge <p1.bin> [p2.bin …] [-o out.txt]\n  \
             circuit_sim energy <gate_id> <p1.bin> [p2.bin …] [--json]\n  \
             circuit_sim devices\n  \
             circuit_sim serve"
        );
        std::process::exit(1);
    }

    if args[1] == "serve" {
        return Command::Serve;
    }

    if args[1] == "devices" {
        return Command::Devices;
    }

    if args[1] == "merge" {
        let mut partials = Vec::new();
        let mut output = String::from("merged.txt");
        let mut i = 2usize;
        while i < args.len() {
            match args[i].as_str() {
                "-o" | "--output" => {
                    i += 1;
                    output = args[i].clone();
                }
                p => partials.push(p.to_string()),
            }
            i += 1;
        }
        if partials.is_empty() {
            eprintln!("merge: no partial files specified");
            std::process::exit(1);
        }
        return Command::Merge(MergeArgs { partials, output });
    }

    if args[1] == "energy" {
        if args.len() < 4 {
            eprintln!("energy: expected <gate_id> and at least one partial file");
            std::process::exit(1);
        }
        let gate_id = args[2]
            .parse::<u32>()
            .expect("energy: <gate_id> must be u32");
        let mut partials = Vec::new();
        let mut json = false;
        let mut i = 3usize;
        while i < args.len() {
            match args[i].as_str() {
                "--json" => json = true,
                p => partials.push(p.to_string()),
            }
            i += 1;
        }
        if partials.is_empty() {
            eprintln!("energy: no partial files specified");
            std::process::exit(1);
        }
        return Command::Energy(EnergyArgs {
            gate_id,
            partials,
            json,
        });
    }

    let input = args[1].clone();
    let mut output = String::from("states.txt");
    let mut no_report = false;
    let mut binary_out: Option<String> = None;
    let mut mode = SimulationMode::Auto;
    let mut start: Option<u64> = None;
    let mut count: Option<u64> = None;
    let mut block_size: Option<u64> = None;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = args[i].clone();
            }
            "--no-report" => {
                no_report = true;
            }
            "--binary" => {
                i += 1;
                binary_out = Some(args[i].clone());
            }
            "--mode" => {
                i += 1;
                mode = SimulationMode::parse(&args[i]);
            }
            "--start" => {
                i += 1;
                start = Some(args[i].parse::<u64>().expect("--start must be u64"));
            }
            "--count" => {
                i += 1;
                count = Some(args[i].parse::<u64>().expect("--count must be u64"));
            }
            "--block-size" => {
                i += 1;
                block_size = Some(
                    args[i]
                        .parse::<u64>()
                        .expect("--block-size must be u64"),
                );
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    Command::Sim(SimArgs {
        input,
        output,
        no_report,
        binary_out,
        mode,
        start,
        count,
        block_size,
    })
}
