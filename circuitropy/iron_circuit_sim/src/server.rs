//! Objetivo: modo servidor JSONL (stdin/stdout) para chamadas repetidas in-process.
//! Entradas: uma requisicao JSON por linha (`ping`, `sim`, `exit`).
//! Saidas: uma resposta JSON por linha; a simulacao nunca derruba o servidor.

use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};

use serde::Deserialize;
use serde_json::json;

use crate::api::{simulate, SimMode, SimOptions};
use crate::circuit::parse_circuit;
use crate::stats::{entropy, local_entropy, total_entropy};

#[derive(Deserialize)]
struct Request {
    cmd: String,
    circuit: Option<serde_json::Value>,
    mode: Option<String>,
    start: Option<u64>,
    count: Option<u64>,
    block_size: Option<u64>,
    #[serde(default)]
    per_gate: bool,
    /// Skip the available-memory guard for this request (same effect as
    /// CIRCUIT_SIM_FORCE_MEM, per request).
    #[serde(default)]
    force_memory: bool,
}

/// Protocol (one JSON object per line, response flushed after every request):
///
///   {"cmd":"ping"}
///     → {"ok":true,"pong":true,"version":"..."}
///   {"cmd":"sim","circuit":{...overview...},"mode":"auto|full|chunk",
///    "start":u64?,"count":u64?,"block_size":u64?,"per_gate":bool?,
///    "force_memory":bool?}
///     → {"ok":true,"total_entropy":f64,"n_nodes":n,
///        "nodes":[{"gate","n_inputs","n_outputs","total",
///                  "input_entropy","output_entropy","energy"}...]?}
///   {"cmd":"exit"}
///     → {"ok":true,"bye":true} and the server stops.
///
/// Any error (parse, validation, memory guard, internal panic) is reported as
/// {"ok":false,"error":"..."} without killing the server.
pub fn run_server() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }

        let (response, should_exit) = handle_line(&line);
        if writeln!(out, "{}", response).and_then(|_| out.flush()).is_err() {
            break;
        }
        if should_exit {
            break;
        }
    }
}

fn handle_line(line: &str) -> (serde_json::Value, bool) {
    let request: Request = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            return (
                json!({"ok": false, "error": format!("invalid request JSON: {}", e)}),
                false,
            )
        }
    };

    match request.cmd.as_str() {
        "ping" => (
            json!({"ok": true, "pong": true, "version": env!("CARGO_PKG_VERSION")}),
            false,
        ),
        "exit" => (json!({"ok": true, "bye": true}), true),
        "sim" => (handle_sim(&request), false),
        other => (
            json!({"ok": false, "error": format!("unknown cmd '{}'", other)}),
            false,
        ),
    }
}

fn handle_sim(request: &Request) -> serde_json::Value {
    let Some(circuit_value) = &request.circuit else {
        return json!({"ok": false, "error": "sim requires a `circuit` field"});
    };
    let circuit_text = circuit_value.to_string();
    let (circuit, _hash) = match parse_circuit(&circuit_text) {
        Ok(parsed) => parsed,
        Err(e) => return json!({"ok": false, "error": e}),
    };

    let mode = match request.mode.as_deref() {
        None => SimMode::Auto,
        Some(raw) => match SimMode::parse(raw) {
            Ok(m) => m,
            Err(e) => return json!({"ok": false, "error": e}),
        },
    };
    let opts = SimOptions {
        mode,
        start: request.start,
        count: request.count,
        block_size: request.block_size,
        enforce_memory: !request.force_memory,
    };

    // Internal invariants still panic; convert that into an error response so
    // one bad request cannot kill a long-lived server.
    let outcome = catch_unwind(AssertUnwindSafe(|| simulate(&circuit, &opts)));
    let results = match outcome {
        Ok(Ok(results)) => results,
        Ok(Err(e)) => return json!({"ok": false, "error": e}),
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("internal panic");
            return json!({"ok": false, "error": format!("internal error: {}", message)});
        }
    };

    let mut response = json!({
        "ok": true,
        "total_entropy": total_entropy(&results),
        "n_nodes": results.len(),
        "n_pis": circuit.pis.len(),
    });
    if request.per_gate {
        let nodes: Vec<serde_json::Value> = results
            .iter()
            .map(|r| {
                let input_entropy = entropy(&r.input_joint);
                let output_entropy = entropy(&r.output_joint);
                json!({
                    "gate": r.gate_id,
                    "n_inputs": r.n_inputs,
                    "n_outputs": r.n_outputs,
                    "total": r.total,
                    "input_entropy": input_entropy,
                    "output_entropy": output_entropy,
                    "energy": local_entropy(r),
                })
            })
            .collect();
        response["nodes"] = serde_json::Value::Array(nodes);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_PI_CIRCUIT: &str = r#"{"file_name":"t","pis":[1,2],"pos":[3],"nodes":[{"id":3,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}]}"#;

    #[test]
    fn ping_and_exit_round_trip() {
        let (resp, exit) = handle_line(r#"{"cmd":"ping"}"#);
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["pong"], true);
        assert!(!exit);

        let (resp, exit) = handle_line(r#"{"cmd":"exit"}"#);
        assert_eq!(resp["ok"], true);
        assert!(exit);
    }

    #[test]
    fn sim_returns_total_and_per_gate_energies() {
        let request = format!(
            r#"{{"cmd":"sim","circuit":{},"mode":"full","per_gate":true}}"#,
            TWO_PI_CIRCUIT
        );
        let (resp, _) = handle_line(&request);
        assert_eq!(resp["ok"], true, "got: {}", resp);
        assert_eq!(resp["n_nodes"], 1);
        // AND over 2 uniform PIs: H(in)=2, H(out)=H(1/4)≈0.811 → energy≈1.189.
        let energy = resp["nodes"][0]["energy"].as_f64().unwrap();
        assert!((energy - 1.188_721_875_540_867).abs() < 1e-12);
        let total = resp["total_entropy"].as_f64().unwrap();
        assert!((total - energy).abs() < 1e-12);
    }

    #[test]
    fn sim_reports_validation_errors_without_dying() {
        let bad = r#"{"cmd":"sim","circuit":{"file_name":"t","pis":[1],"pos":[9],"nodes":[]}}"#;
        let (resp, exit) = handle_line(bad);
        assert_eq!(resp["ok"], false);
        assert!(!exit);
        assert!(
            resp["error"].as_str().unwrap().contains("PO 9"),
            "got: {}",
            resp
        );
    }

    #[test]
    fn malformed_request_line_is_an_error_response() {
        let (resp, exit) = handle_line("not json at all");
        assert_eq!(resp["ok"], false);
        assert!(!exit);
    }
}
