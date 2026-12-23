//! Objetivo: expor os metodos EO/DO como binario CLI para o modulo Python.
//! Entradas: caminho do JSON do overview e selecao da politica (depth_oriented|energy_oriented).
//! Saidas: JSON do overview transformado no caminho fornecido em `-o`, ou em stdout.

use std::fs;
use std::io::{self, Write};
use std::process;

use eo_do_rs::{apply, Overview, Policy};

const USAGE: &str = "Usage:
  eo_do_rs <input.json> --method depth_oriented|energy_oriented [-o <output.json>]
  eo_do_rs - --method depth_oriented|energy_oriented  (reads stdin, writes stdout)";

struct Args {
    /// Path of the overview, or `-` for stdin.
    input: String,
    policy: Policy,
    /// Where to write the result; stdout when absent.
    output: Option<String>,
}

fn parse_policy(raw: &str) -> Result<Policy, String> {
    match raw {
        "depth_oriented" | "DO" | "do" => Ok(Policy::DepthOriented),
        "energy_oriented" | "EO" | "eo" => Ok(Policy::EnergyOriented),
        other => Err(format!(
            "Invalid --method: {} (expected depth_oriented or energy_oriented)",
            other
        )),
    }
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let input = args.next().ok_or("Missing input file")?;
    let mut policy = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("Missing value for {}", flag));
        match flag.as_str() {
            "--method" | "-m" => policy = Some(parse_policy(&value()?)?),
            "-o" | "--output" => output = Some(value()?),
            other => return Err(format!("Unknown argument: {}", other)),
        }
    }
    Ok(Args {
        input,
        policy: policy.ok_or("Missing --method argument")?,
        output,
    })
}

fn run(args: &Args) -> Result<(), String> {
    let raw = if args.input == "-" {
        io::read_to_string(io::stdin())
    } else {
        fs::read_to_string(&args.input)
    }
    .map_err(|e| format!("Cannot read {}: {}", args.input, e))?;

    let mut overview: Overview =
        serde_json::from_str(&raw).map_err(|e| format!("Invalid JSON: {}", e))?;
    apply(&mut overview, args.policy).map_err(|e| format!("Transform error: {}", e))?;
    let payload = serde_json::to_string(&overview)
        .map_err(|e| format!("Failed to serialize overview: {}", e))?;

    match &args.output {
        Some(path) => fs::write(path, payload).map_err(|e| format!("Cannot write {}: {}", path, e)),
        None => io::stdout()
            .write_all(payload.as_bytes())
            .map_err(|e| format!("Cannot write to stdout: {}", e)),
    }
}

fn main() {
    let args = parse_args(std::env::args().skip(1)).unwrap_or_else(|message| {
        eprintln!("{}\n{}", message, USAGE);
        process::exit(2);
    });
    if let Err(message) = run(&args) {
        eprintln!("{}", message);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_or_malformed_input_is_an_error() {
        let path = std::env::temp_dir().join(format!("eo_do_rs_{}.json", std::process::id()));
        let args = Args {
            input: path.to_str().unwrap().to_string(),
            policy: Policy::EnergyOriented,
            output: None,
        };
        assert!(run(&args).unwrap_err().starts_with("Cannot read"));

        for text in [
            "not json",
            r#"{"file_name":"t","pis":[0]}"#,
            r#"{"file_name":"t","pis":[-1],"pos":[],"nodes":[]}"#,
            r#"{"file_name":"t","pis":[],"pos":[],"nodes":[{"id":1,"fanin":[[0]]}]}"#,
        ] {
            fs::write(&path, text).unwrap();
            let error = run(&args).unwrap_err();
            assert!(error.starts_with("Invalid JSON"), "{}: {}", text, error);
        }
        fs::remove_file(&path).unwrap();
    }
}
