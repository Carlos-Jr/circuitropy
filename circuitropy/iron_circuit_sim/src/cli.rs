//! Objetivo: converter argumentos de linha de comando em comandos tipados.
//! Entradas: `std::env::args()` com parametros de simulacao ou merge.
//! Saidas: `Command`, `SimArgs` ou `MergeArgs` prontos para a camada de aplicacao.

use std::str::FromStr;

use crate::api::SimMode;

const USAGE: &str = "\
Usage:
  circuit_sim <input.json|.aig|.aag> [-o out.txt] [--no-report] [--json]
              [--mode auto|cpu|full|chunk|gpu] [--start <u64>] [--count <u64>]
              [--block-size <u64>] [--binary <partial.bin>]
  circuit_sim merge <p1.bin> [p2.bin …] [-o out.txt] [--require-complete] [--json]
  circuit_sim energy <gate_id> <p1.bin> [p2.bin …] [--require-complete] [--json]
  circuit_sim devices
  circuit_sim serve";

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Sim(SimArgs),
    Merge(MergeArgs),
    Energy(EnergyArgs),
    Serve,
    /// List the GPU adapters the build can reach, then exit.
    Devices,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SimArgs {
    pub input: String,
    pub output: String,
    pub no_report: bool,
    /// Print the summary as JSON, with the entropy in full precision.
    pub json: bool,
    pub binary_out: Option<String>,
    pub mode: SimMode,
    pub start: Option<u64>,
    pub count: Option<u64>,
    pub block_size: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct MergeArgs {
    pub partials: Vec<String>,
    pub output: String,
    pub json: bool,
    pub require_complete: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct EnergyArgs {
    pub gate_id: u32,
    pub partials: Vec<String>,
    pub json: bool,
    pub require_complete: bool,
}

/// Parse the process arguments, or print what is wrong with them and exit.
pub fn parse_args() -> Command {
    parse(std::env::args().skip(1)).unwrap_or_else(|message| {
        eprintln!("{}", message);
        std::process::exit(1);
    })
}

/// Parse the arguments that follow the program name.
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let first = args.next().ok_or(USAGE)?;
    match first.as_str() {
        "serve" => Ok(Command::Serve),
        "devices" => Ok(Command::Devices),
        "merge" => parse_merge(args).map(Command::Merge),
        "energy" => parse_energy(args).map(Command::Energy),
        "-h" | "--help" => Err(USAGE.to_string()),
        _ => parse_sim(first, args).map(Command::Sim),
    }
}

fn parse_sim(input: String, mut args: impl Iterator<Item = String>) -> Result<SimArgs, String> {
    let mut sim = SimArgs {
        input,
        output: String::from("states.txt"),
        no_report: false,
        json: false,
        binary_out: None,
        mode: SimMode::Auto,
        start: None,
        count: None,
        block_size: None,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" | "--output" => sim.output = value(&arg, &mut args)?,
            "--no-report" => sim.no_report = true,
            "--json" => sim.json = true,
            "--binary" => sim.binary_out = Some(value(&arg, &mut args)?),
            "--mode" => sim.mode = SimMode::parse(&value(&arg, &mut args)?)?,
            "--start" => sim.start = Some(number(&arg, &value(&arg, &mut args)?)?),
            "--count" => sim.count = Some(number(&arg, &value(&arg, &mut args)?)?),
            "--block-size" => sim.block_size = Some(number(&arg, &value(&arg, &mut args)?)?),
            other => return Err(format!("Unknown argument: {}", other)),
        }
    }
    Ok(sim)
}

fn parse_merge(mut args: impl Iterator<Item = String>) -> Result<MergeArgs, String> {
    let mut merge = MergeArgs {
        partials: Vec::new(),
        output: String::from("merged.txt"),
        json: false,
        require_complete: false,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" | "--output" => merge.output = value(&arg, &mut args)?,
            "--json" => merge.json = true,
            "--require-complete" => merge.require_complete = true,
            _ => merge.partials.push(arg),
        }
    }
    if merge.partials.is_empty() {
        return Err(String::from("merge: no partial files specified"));
    }
    Ok(merge)
}

fn parse_energy(mut args: impl Iterator<Item = String>) -> Result<EnergyArgs, String> {
    let gate_id = value("energy <gate_id>", &mut args)?;
    let mut energy = EnergyArgs {
        gate_id: number("energy <gate_id>", &gate_id)?,
        partials: Vec::new(),
        json: false,
        require_complete: false,
    };
    for arg in args {
        match arg.as_str() {
            "--json" => energy.json = true,
            "--require-complete" => energy.require_complete = true,
            _ => energy.partials.push(arg),
        }
    }
    if energy.partials.is_empty() {
        return Err(String::from("energy: no partial files specified"));
    }
    Ok(energy)
}

fn value(option: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{} requires a value", option))
}

fn number<T: FromStr>(option: &str, raw: &str) -> Result<T, String> {
    raw.parse()
        .map_err(|_| format!("{}: '{}' is not a valid number", option, raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_line(line: &str) -> Result<Command, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn simulation_options_are_read() {
        let command = parse_line("c.json --mode gpu --start 4 --count 8 --json -o x.txt").unwrap();
        let Command::Sim(sim) = command else {
            panic!("expected a simulation");
        };
        assert_eq!(sim.input, "c.json");
        assert_eq!(sim.mode, SimMode::Gpu);
        assert_eq!((sim.start, sim.count, sim.block_size), (Some(4), Some(8), None));
        assert_eq!(sim.output, "x.txt");
        assert!(sim.json && !sim.no_report);
    }

    #[test]
    fn malformed_arguments_are_errors_instead_of_panics() {
        for (line, expected) in [
            ("", "Usage:"),
            ("c.json --count", "--count requires a value"),
            ("c.json --count ten", "'ten' is not a valid number"),
            ("c.json --mode warp", "Invalid mode: warp"),
            ("c.json --frobnicate", "Unknown argument"),
            ("merge -o out.txt", "no partial files"),
            ("energy x p.bin", "'x' is not a valid number"),
            ("energy 3", "no partial files"),
        ] {
            let error = parse_line(line).unwrap_err();
            assert!(error.contains(expected), "{:?} gave {:?}", line, error);
        }
    }
}
