//! Objetivo: modo servidor JSONL (stdin/stdout) para chamadas repetidas in-process.
//! Entradas: uma requisicao JSON por linha (`ping`, `sim`, `inc_*`, `exit`).
//! Saidas: uma resposta JSON por linha; a simulacao nunca derruba o servidor.

use std::any::Any;
use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use serde::Deserialize;
use serde_json::json;
use serde_json::value::RawValue;

use crate::api::{open_gpu_during, simulate_with_backend, SimMode, SimOptions};
use crate::circuit::{load_circuit, parse_circuit, Circuit, FanoutEntry, Op};
use crate::incremental::IncrementalCircuit;
use crate::stats::{entropy, local_entropy, total_entropy};

#[derive(Deserialize)]
struct Request {
    cmd: String,
    /// Kept as the raw text of the field, which `parse_circuit` reads directly.
    circuit: Option<Box<RawValue>>,
    /// Path to a circuit file, as an alternative to the inline `circuit`. This
    /// is how an AIGER netlist reaches the server: `.aig` is binary, so it
    /// cannot travel inside a JSONL field.
    circuit_file: Option<String>,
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
    // Incremental-session fields.
    pis: Option<Vec<u32>>,
    pos: Option<Vec<u32>>,
    id: Option<u32>,
    fanin: Option<Vec<Vec<u32>>>,
    fanout: Option<Vec<FanoutSpec>>,
    file_name: Option<String>,
}

#[derive(Deserialize)]
struct FanoutSpec {
    input: Vec<usize>,
    invert: Vec<u32>,
    op: String,
}

/// Protocol (one JSON object per line, response flushed after every request):
///
///   {"cmd":"ping"}
///     → {"ok":true,"pong":true,"version":"..."}
///   {"cmd":"sim","circuit":{...overview...},"mode":"auto|cpu|full|chunk|gpu",
///    "start":u64?,"count":u64?,"block_size":u64?,"per_gate":bool?,
///    "force_memory":bool?}
///     → {"ok":true,"total_entropy":f64,"n_nodes":n,"n_pis":n,
///        "backend":"full|chunk|gpu",
///        "nodes":[{"gate","n_inputs","n_outputs","total",
///                  "input_entropy","output_entropy","energy"}...]?}
///   {"cmd":"exit"}
///     → {"ok":true,"bye":true} and the server stops.
///
/// `sim` and `inc_load` take the circuit either inline in `circuit` or as a
/// path in `circuit_file`, which also accepts `.aig`/`.aag` netlists.
///
/// An incremental session (`inc_init`/`inc_load`, then `inc_add`/
/// `inc_replace`/`inc_remove`/`inc_set_pos` edits and `inc_total`/
/// `inc_energy`/`inc_energies`/`inc_check`/`inc_overview` queries) keeps one
/// `IncrementalCircuit` alive between requests: each edit re-simulates only
/// the edited gate and its transitive fanout over cached global truth tables.
///
/// Any error (parse, validation, memory guard, internal panic) is reported as
/// {"ok":false,"error":"..."} without killing the server.
pub fn run_server() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session: Option<IncrementalCircuit> = None;

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }

        let (response, should_exit) = handle_line(&line, &mut session);
        if writeln!(out, "{}", response).and_then(|_| out.flush()).is_err() {
            break;
        }
        if should_exit {
            break;
        }
    }
}

fn handle_line(line: &str, session: &mut Option<IncrementalCircuit>) -> (serde_json::Value, bool) {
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
        "overview" => (handle_overview(&request), false),
        cmd if cmd.starts_with("inc_") => (handle_incremental(cmd, &request, session), false),
        other => (
            json!({"ok": false, "error": format!("unknown cmd '{}'", other)}),
            false,
        ),
    }
}

/// Export the parsed graph without running a simulation or a synthesis pass.
fn handle_overview(request: &Request) -> serde_json::Value {
    let circuit = match request_circuit(request, "overview") {
        Ok(circuit) => circuit,
        Err(error) => return json!({"ok": false, "error": error}),
    };
    let file_name = request
        .circuit_file
        .as_deref()
        .and_then(|path| Path::new(path).file_name())
        .map_or_else(|| "circuit".into(), |name| name.to_string_lossy());
    let nodes: Vec<_> = circuit
        .levels
        .iter()
        .flat_map(|(&level, ids)| {
            ids.iter().map({
                let gates = &circuit.gates;
                move |id| {
                    let gate = &gates[id];
                    let fanout: Vec<_> = gate.fanout.iter().map(|fo| json!({
                    "input": fo.input_indices,
                    "invert": fo.invert.iter().map(|&flag| u8::from(flag)).collect::<Vec<_>>(),
                    "op": fo.op.as_str(),
                })).collect();
                    json!({
                        "id": id, "fanin": gate.fanin, "fanout": fanout,
                        "level": level, "suport": gate.support,
                    })
                }
            })
        })
        .collect();
    json!({
        "ok": true,
        "circuit": {"file_name": file_name, "pis": circuit.pis, "pos": circuit.pos, "nodes": nodes},
    })
}

/// Resolve the circuit a request refers to: inline overview JSON in `circuit`,
/// or a path in `circuit_file` (overview JSON or AIGER, detected from the
/// file's own bytes).
fn request_circuit(request: &Request, cmd: &str) -> Result<Circuit, String> {
    match (&request.circuit, &request.circuit_file) {
        (Some(value), None) => parse_circuit(value.get()).map(|(circuit, _)| circuit),
        (None, Some(path)) => load_circuit(path).map(|(circuit, _)| circuit),
        (Some(_), Some(_)) => Err(format!(
            "{} accepts either `circuit` or `circuit_file`, not both",
            cmd
        )),
        (None, None) => Err(format!(
            "{} requires a `circuit` (inline overview JSON) or `circuit_file` (path to a .json, \
             .aig or .aag netlist) field",
            cmd
        )),
    }
}

fn handle_sim(request: &Request) -> serde_json::Value {
    // Parsed first to know whether the device can open while the circuit is
    // read; a circuit error is still reported ahead of a mode error.
    let mode = request
        .mode
        .as_deref()
        .map_or(Ok(SimMode::Auto), SimMode::parse);
    let early_mode = *mode.as_ref().unwrap_or(&SimMode::Auto);

    let circuit = match open_gpu_during(early_mode, || request_circuit(request, "sim")) {
        Ok(circuit) => circuit,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    let mode = match mode {
        Ok(mode) => mode,
        Err(e) => return json!({"ok": false, "error": e}),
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
    let outcome = catch_unwind(AssertUnwindSafe(|| simulate_with_backend(&circuit, &opts)));
    let simulation = match outcome {
        Ok(Ok(simulation)) => simulation,
        Ok(Err(e)) => return json!({"ok": false, "error": e}),
        Err(payload) => {
            let message = panic_message(payload.as_ref());
            return json!({"ok": false, "error": format!("internal error: {}", message)});
        }
    };
    let results = simulation.results;

    let mut response = json!({
        "ok": true,
        "total_entropy": total_entropy(&results),
        "n_nodes": results.len(),
        "n_pis": circuit.pis.len(),
        "backend": simulation.backend.as_str(),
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

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("internal panic")
}

/// Incremental commands share one session slot. A panic mid-edit could leave
/// the cached truth tables inconsistent, so on panic the session is discarded
/// instead of being served in an unknown state.
fn handle_incremental(
    cmd: &str,
    request: &Request,
    session: &mut Option<IncrementalCircuit>,
) -> serde_json::Value {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        incremental_dispatch(cmd, request, session)
    }));
    match outcome {
        Ok(response) => response,
        Err(payload) => {
            let message = panic_message(payload.as_ref());
            *session = None;
            json!({
                "ok": false,
                "error": format!("internal error: {}; incremental session discarded", message),
            })
        }
    }
}

fn incremental_dispatch(
    cmd: &str,
    request: &Request,
    session: &mut Option<IncrementalCircuit>,
) -> serde_json::Value {
    match cmd {
        "inc_init" => {
            let Some(pis) = request.pis.clone() else {
                return json!({"ok": false, "error": "inc_init requires a `pis` field"});
            };
            match IncrementalCircuit::new(pis, request.pos.clone().unwrap_or_default()) {
                Ok(inc) => {
                    let response = json!({
                        "ok": true, "n_pis": inc.n_pis(), "n_gates": 0, "total_entropy": 0.0,
                    });
                    *session = Some(inc);
                    response
                }
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "inc_load" => {
            let loaded = request_circuit(request, "inc_load")
                .and_then(|circuit| IncrementalCircuit::from_circuit(&circuit));
            match loaded {
                Ok(inc) => {
                    let response = json!({
                        "ok": true,
                        "n_pis": inc.n_pis(),
                        "n_gates": inc.n_gates(),
                        "total_entropy": inc.total_entropy(),
                    });
                    *session = Some(inc);
                    response
                }
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        _ => {
            let Some(inc) = session.as_mut() else {
                return json!({
                    "ok": false,
                    "error": "no incremental session; send inc_init or inc_load first",
                });
            };
            incremental_edit_or_query(cmd, request, inc)
        }
    }
}

fn incremental_edit_or_query(
    cmd: &str,
    request: &Request,
    inc: &mut IncrementalCircuit,
) -> serde_json::Value {
    let require_id = || -> Result<u32, String> {
        request.id.ok_or_else(|| format!("{} requires an `id` field", cmd))
    };

    let result: Result<serde_json::Value, String> = (|| match cmd {
        "inc_add" | "inc_replace" => {
            let id = require_id()?;
            let fanin = parse_fanin(request)?;
            let fanout = parse_fanout(request)?;
            let report = if cmd == "inc_add" {
                inc.add_gate(id, fanin, fanout)?
            } else {
                inc.replace_gate(id, fanin, fanout)?
            };
            Ok(json!({
                "ok": true,
                "energy": report.energy,
                "recomputed": report.recomputed,
                "total_entropy": report.total_entropy,
                "n_gates": inc.n_gates(),
            }))
        }
        "inc_remove" => {
            let report = inc.remove_gate(require_id()?)?;
            Ok(json!({
                "ok": true,
                "total_entropy": report.total_entropy,
                "n_gates": inc.n_gates(),
            }))
        }
        "inc_set_pos" => {
            let pos = request
                .pos
                .clone()
                .ok_or("inc_set_pos requires a `pos` field")?;
            inc.set_pos(pos)?;
            Ok(json!({"ok": true}))
        }
        "inc_total" => Ok(json!({
            "ok": true,
            "total_entropy": inc.total_entropy(),
            "n_gates": inc.n_gates(),
        })),
        "inc_energy" => {
            let id = require_id()?;
            let energy = inc
                .gate_energy(id)
                .ok_or_else(|| format!("gate {} not found", id))?;
            Ok(json!({"ok": true, "energy": energy}))
        }
        "inc_energies" => {
            let nodes: Vec<serde_json::Value> = inc
                .energies()
                .iter()
                .map(|&(id, e)| json!({"gate": id, "energy": e}))
                .collect();
            Ok(json!({
                "ok": true,
                "total_entropy": inc.total_entropy(),
                "nodes": nodes,
            }))
        }
        "inc_check" => {
            inc.check_consistency()?;
            Ok(json!({"ok": true, "consistent": true}))
        }
        "inc_overview" => {
            let name = request.file_name.as_deref().unwrap_or("incremental");
            Ok(json!({"ok": true, "circuit": inc.to_overview(name)}))
        }
        other => Err(format!("unknown cmd '{}'", other)),
    })();

    match result {
        Ok(response) => response,
        Err(e) => json!({"ok": false, "error": e}),
    }
}

/// Fanin pairs come as `[[src, out_idx], ...]`; a bare `[src]` means output 0.
fn parse_fanin(request: &Request) -> Result<Vec<(u32, u32)>, String> {
    let raw = request
        .fanin
        .as_ref()
        .ok_or("edit requires a `fanin` field")?;
    raw.iter()
        .enumerate()
        .map(|(i, pair)| match pair.as_slice() {
            [src] => Ok((*src, 0)),
            [src, out_idx] => Ok((*src, *out_idx)),
            _ => Err(format!(
                "fanin[{}] must be [node_id] or [node_id, output_index]",
                i
            )),
        })
        .collect()
}

/// Fanout specs mirror the overview schema; an omitted/empty `invert` means
/// no inversion on any input.
fn parse_fanout(request: &Request) -> Result<Vec<FanoutEntry>, String> {
    let raw = request
        .fanout
        .as_ref()
        .ok_or("edit requires a `fanout` field")?;
    raw.iter()
        .enumerate()
        .map(|(i, spec)| {
            let op = Op::parse(&spec.op).map_err(|e| format!("fanout[{}]: {}", i, e))?;
            if spec.invert.iter().any(|&v| v > 1) {
                return Err(format!("fanout[{}]: invert flags must be 0 or 1", i));
            }
            let invert = if spec.invert.is_empty() {
                vec![false; spec.input.len()]
            } else {
                spec.invert.iter().map(|&v| v != 0).collect()
            };
            Ok(FanoutEntry {
                input_indices: spec.input.clone(),
                invert,
                op,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_PI_CIRCUIT: &str = r#"{"file_name":"t","pis":[1,2],"pos":[3],"nodes":[{"id":3,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[1,2]}]}"#;

    fn one_shot(line: &str) -> (serde_json::Value, bool) {
        let mut session = None;
        handle_line(line, &mut session)
    }

    #[test]
    fn ping_and_exit_round_trip() {
        let (resp, exit) = one_shot(r#"{"cmd":"ping"}"#);
        assert_eq!(resp["ok"], true);
        assert_eq!(resp["pong"], true);
        assert!(!exit);

        let (resp, exit) = one_shot(r#"{"cmd":"exit"}"#);
        assert_eq!(resp["ok"], true);
        assert!(exit);
    }

    #[test]
    fn sim_returns_total_and_per_gate_energies() {
        let request = format!(
            r#"{{"cmd":"sim","circuit":{},"mode":"full","per_gate":true}}"#,
            TWO_PI_CIRCUIT
        );
        let (resp, _) = one_shot(&request);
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
        let (resp, exit) = one_shot(bad);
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
        let (resp, exit) = one_shot("not json at all");
        assert_eq!(resp["ok"], false);
        assert!(!exit);
    }

    #[test]
    fn incremental_session_flow() {
        let mut session = None;

        // Queries before a session exist are a friendly error.
        let (resp, _) = handle_line(r#"{"cmd":"inc_total"}"#, &mut session);
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("no incremental session"));

        let (resp, _) = handle_line(r#"{"cmd":"inc_init","pis":[1,2,3]}"#, &mut session);
        assert_eq!(resp["ok"], true, "got: {}", resp);

        // 10 = AND(1,2): invert omitted defaults to no inversion.
        let (resp, _) = handle_line(
            r#"{"cmd":"inc_add","id":10,"fanin":[[1],[2]],"fanout":[{"input":[0,1],"invert":[],"op":"&"}]}"#,
            &mut session,
        );
        assert_eq!(resp["ok"], true, "got: {}", resp);
        assert_eq!(resp["recomputed"], 1);
        let e_and = resp["energy"].as_f64().unwrap();
        assert!((e_and - 1.188_721_875_540_867).abs() < 1e-12);

        // 11 = XOR(10, 3), then flip 10 to OR: TFO recompute of 2 gates.
        let (resp, _) = handle_line(
            r#"{"cmd":"inc_add","id":11,"fanin":[[10,0],[3,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"^"}]}"#,
            &mut session,
        );
        assert_eq!(resp["ok"], true, "got: {}", resp);
        let (resp, _) = handle_line(
            r#"{"cmd":"inc_replace","id":10,"fanin":[[1],[2]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"|"}]}"#,
            &mut session,
        );
        assert_eq!(resp["ok"], true, "got: {}", resp);
        assert_eq!(resp["recomputed"], 2);

        let (resp, _) = handle_line(r#"{"cmd":"inc_check"}"#, &mut session);
        assert_eq!(resp["consistent"], true, "got: {}", resp);

        // The exported overview reparses and re-simulates to the same total.
        let (resp, _) = handle_line(r#"{"cmd":"inc_overview"}"#, &mut session);
        assert_eq!(resp["ok"], true);
        let (total_resp, _) = handle_line(r#"{"cmd":"inc_total"}"#, &mut session);
        let sim_request = format!(r#"{{"cmd":"sim","circuit":{},"mode":"full"}}"#, resp["circuit"]);
        let (sim_resp, _) = handle_line(&sim_request, &mut session);
        assert_eq!(sim_resp["ok"], true, "got: {}", sim_resp);
        let inc_total = total_resp["total_entropy"].as_f64().unwrap();
        let sim_total = sim_resp["total_entropy"].as_f64().unwrap();
        assert!((inc_total - sim_total).abs() < 1e-9);

        // A rejected edit leaves the session usable.
        let (resp, _) = handle_line(
            r#"{"cmd":"inc_replace","id":10,"fanin":[[11,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}]}"#,
            &mut session,
        );
        assert_eq!(resp["ok"], false);
        assert!(resp["error"].as_str().unwrap().contains("cycle"));
        let (resp, _) = handle_line(r#"{"cmd":"inc_check"}"#, &mut session);
        assert_eq!(resp["consistent"], true);
    }
}
