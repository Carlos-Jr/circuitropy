//! Objetivo: ler, escrever e combinar arquivos parciais binarios da simulacao chunk.
//! Entradas: `NodeResult`, metadados do circuito e caminhos de arquivos `.bin`.
//! Saidas: partials compactos versionados e resultados agregados validados.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Error, ErrorKind, Read, Write};

use lz4_flex::block::{compress_prepend_size, decompress_size_prepended};

use crate::circuit::MAX_GATE_ARITY;
use crate::sim::shared::NodeResult;
use crate::stats::{entropy, local_entropy};

const MAGIC: &[u8; 4] = b"CSIM";
const VERSION: u8 = 5;
const HEADER_FLAGS: u8 = 0;

const CODEC_RAW: u8 = 0;
const CODEC_LZ4: u8 = 1;

const HIST_ZERO_RUN: u8 = 0;
const HIST_REPEAT_RUN: u8 = 1;
const HIST_LITERAL_RUN: u8 = 2;

pub struct LocalEnergy {
    pub gate_id: u32,
    pub n_inputs: usize,
    pub n_outputs: usize,
    pub total: u64,
    pub input_entropy: f64,
    pub output_entropy: f64,
    pub energy: f64,
    pub circuit_hash: u64,
    pub n_pis: u32,
}

/// Binary format v5:
///
/// Header, little-endian:
///   magic(4)="CSIM" + version(1)=5 + flags(1) + n_pis(4) + start(8)
///   + count(8) + circuit_hash(8) + n_records(4)
///
/// Each record stores compact metadata followed by a payload:
///   codec(var u8) + gate_id(LEB128) + n_inputs(LEB128) + n_outputs(LEB128)
///   + raw_payload_len(LEB128) + stored_payload_len(LEB128) + payload bytes
///
/// The raw payload contains `input_joint` then `output_joint`. Histogram values
/// are encoded as LEB128 counts with zero/repeat/literal runs. If LZ4 makes the
/// raw payload smaller, the writer stores the LZ4 block for that record.
pub fn write_partial_bin(
    path: &str,
    circuit_hash: u64,
    n_pis: u32,
    start: u64,
    count: u64,
    results: &[NodeResult],
) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);

    w.write_all(MAGIC)?;
    w.write_all(&[VERSION, HEADER_FLAGS])?;
    w.write_all(&n_pis.to_le_bytes())?;
    w.write_all(&start.to_le_bytes())?;
    w.write_all(&count.to_le_bytes())?;
    w.write_all(&circuit_hash.to_le_bytes())?;
    w.write_all(&(results.len() as u32).to_le_bytes())?;

    for r in results {
        let raw_payload = encode_record_payload(r);
        let compressed_payload = compress_prepend_size(&raw_payload);
        let (codec, stored_payload) = if compressed_payload.len() < raw_payload.len() {
            (CODEC_LZ4, compressed_payload)
        } else {
            (CODEC_RAW, raw_payload.clone())
        };

        w.write_all(&[codec])?;
        write_varint(&mut w, r.gate_id as u64)?;
        write_varint(&mut w, r.n_inputs as u64)?;
        write_varint(&mut w, r.n_outputs as u64)?;
        write_varint(&mut w, raw_payload.len() as u64)?;
        write_varint(&mut w, stored_payload.len() as u64)?;
        w.write_all(&stored_payload)?;
    }

    w.flush()
}

fn encode_record_payload(result: &NodeResult) -> Vec<u8> {
    let mut out = Vec::new();
    encode_histogram(&result.input_joint, &mut out);
    encode_histogram(&result.output_joint, &mut out);
    out
}

fn encode_histogram(counts: &[u64], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i < counts.len() {
        let repeated = same_run_len(counts, i);
        if counts[i] == 0 && repeated >= 2 {
            out.push(HIST_ZERO_RUN);
            write_varint_vec(out, repeated as u64);
            i += repeated;
            continue;
        }
        if repeated >= 2 {
            out.push(HIST_REPEAT_RUN);
            write_varint_vec(out, repeated as u64);
            write_varint_vec(out, counts[i]);
            i += repeated;
            continue;
        }

        let start = i;
        i += 1;
        while i < counts.len() {
            let repeated = same_run_len(counts, i);
            if repeated >= 2 {
                break;
            }
            i += 1;
        }
        out.push(HIST_LITERAL_RUN);
        write_varint_vec(out, (i - start) as u64);
        for &value in &counts[start..i] {
            write_varint_vec(out, value);
        }
    }
}

fn same_run_len(values: &[u64], start: usize) -> usize {
    let value = values[start];
    let mut end = start + 1;
    while end < values.len() && values[end] == value {
        end += 1;
    }
    end - start
}

fn decode_record_payload(
    payload: &[u8],
    n_inputs: usize,
    n_outputs: usize,
) -> io::Result<(Vec<u64>, Vec<u64>)> {
    let mut r = ByteReader::new(payload);
    let input_len = checked_histogram_len(n_inputs, "n_inputs")?;
    let output_len = checked_histogram_len(n_outputs, "n_outputs")?;
    let input_joint = decode_histogram(&mut r, input_len)?;
    let output_joint = decode_histogram(&mut r, output_len)?;
    if !r.is_empty() {
        return Err(invalid_data("record payload has trailing bytes"));
    }
    Ok((input_joint, output_joint))
}

fn checked_histogram_len(bits: usize, field: &str) -> io::Result<usize> {
    if bits > MAX_GATE_ARITY {
        return Err(invalid_data(format!(
            "{}={} exceeds the maximum gate arity {}; histogram would need 2^{} entries",
            field, bits, MAX_GATE_ARITY, bits
        )));
    }
    Ok(1usize << bits)
}

fn decode_histogram(r: &mut ByteReader<'_>, expected_len: usize) -> io::Result<Vec<u64>> {
    let mut out = Vec::with_capacity(expected_len);
    while out.len() < expected_len {
        let tag = r.u8()?;
        let run_len = r.varint_usize("histogram run length")?;
        if run_len == 0 {
            return Err(invalid_data("histogram run length cannot be zero"));
        }
        if out.len() + run_len > expected_len {
            return Err(invalid_data("histogram run exceeds expected length"));
        }

        match tag {
            HIST_ZERO_RUN => {
                out.resize(out.len() + run_len, 0);
            }
            HIST_REPEAT_RUN => {
                let value = r.varint()?;
                out.resize(out.len() + run_len, value);
            }
            HIST_LITERAL_RUN => {
                for _ in 0..run_len {
                    out.push(r.varint()?);
                }
            }
            other => {
                return Err(invalid_data(format!("unknown histogram tag {}", other)));
            }
        }
    }
    Ok(out)
}

/// Fully decode a partial file into its records. Header compatibility/overlap
/// is validated separately by `validate_partial_headers`; this only re-reads the
/// header fields it needs to set each record's `total`.
fn read_partial_bin(path: &str) -> std::io::Result<Vec<NodeResult>> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let mut r = ByteReader::new(&data);

    let magic = r.take(4)?;
    if magic != MAGIC.as_slice() {
        return Err(invalid_data("invalid magic; not a CSIM partial file"));
    }

    let version = r.u8()?;
    if version != VERSION {
        return Err(invalid_data(format!(
            "unsupported CSIM version {} (expected {})",
            version, VERSION
        )));
    }
    let _flags = r.u8()?;

    let _n_pis = r.u32le()?;
    let _start = r.u64le()?;
    let count = r.u64le()?;
    let _circuit_hash = r.u64le()?;
    let n_records = r.u32le()? as usize;

    let mut records = Vec::with_capacity(n_records);
    for _ in 0..n_records {
        let codec = r.u8()?;
        let gate_id = r.varint_u32("gate_id")?;
        let n_inputs = r.varint_usize("n_inputs")?;
        let n_outputs = r.varint_usize("n_outputs")?;
        let raw_len = r.varint_usize("raw payload length")?;
        let stored_len = r.varint_usize("stored payload length")?;
        let stored_payload = r.take(stored_len)?;

        let payload = match codec {
            CODEC_RAW => stored_payload.to_vec(),
            CODEC_LZ4 => decompress_size_prepended(stored_payload)
                .map_err(|e| invalid_data(format!("invalid LZ4 payload: {}", e)))?,
            other => return Err(invalid_data(format!("unknown record codec {}", other))),
        };

        if payload.len() != raw_len {
            return Err(invalid_data(format!(
                "payload length mismatch: decoded {}, expected {}",
                payload.len(),
                raw_len
            )));
        }

        let (input_joint, output_joint) =
            decode_record_payload(&payload, n_inputs, n_outputs)?;
        records.push(NodeResult {
            gate_id,
            n_inputs,
            n_outputs,
            total: count,
            input_joint,
            output_joint,
        });
    }

    if !r.is_empty() {
        return Err(invalid_data("partial file has trailing bytes"));
    }

    Ok(records)
}

/// Accumulate partials one file at a time so the merge never holds more than a
/// single decoded `PartialData` in memory (besides the running accumulator),
/// which matters for the 45-bit flow with thousands of partials.
pub fn merge_partials(paths: &[String]) -> Vec<NodeResult> {
    let validation = validate_partial_headers(paths);
    let mut acc: HashMap<u32, NodeResult> = HashMap::new();
    let mut expected_schema: Option<Vec<RecordSchema>> = None;

    for &i in &validation.order {
        let records = read_partial_bin(&paths[i]).expect("Cannot read partial file");

        // Validate this file's schema against the first one while accumulating.
        let schema = record_schema(&records);
        match &expected_schema {
            None => expected_schema = Some(schema),
            Some(first) => assert_eq!(
                &schema, first,
                "record schema mismatch in partial files"
            ),
        }

        for r in records {
            let e = acc.entry(r.gate_id).or_insert_with(|| NodeResult {
                gate_id: r.gate_id,
                n_inputs: r.n_inputs,
                n_outputs: r.n_outputs,
                total: 0,
                input_joint: vec![0u64; r.input_joint.len()],
                output_joint: vec![0u64; r.output_joint.len()],
            });
            for (dst, &src) in e.input_joint.iter_mut().zip(r.input_joint.iter()) {
                *dst += src;
            }
            for (dst, &src) in e.output_joint.iter_mut().zip(r.output_joint.iter()) {
                *dst += src;
            }
        }
        // `pd` is dropped here, releasing its memory before the next file.
    }

    let mut results: Vec<NodeResult> = acc.into_values().collect();
    for r in &mut results {
        r.total = validation.total_count;
    }
    results.sort_by_key(|r| r.gate_id);

    if let Some(expected) = expected_schema {
        assert_eq!(
            record_schema(&results),
            expected,
            "merged record schema mismatch"
        );
    }

    eprintln!(
        "Merged {} partial files — {} nodes, total vectors: {}",
        paths.len(),
        results.len(),
        validation.total_count
    );

    results
}

pub fn local_energy_from_partials(paths: &[String], gate_id: u32) -> Option<LocalEnergy> {
    let validation = validate_partial_headers(paths);
    let mut acc: Option<NodeResult> = None;

    for &i in &validation.order {
        // Skip every non-target record without decompressing or decoding it.
        let Some(result) =
            read_partial_record(&paths[i], gate_id).expect("Cannot read partial file")
        else {
            continue;
        };

        let e = acc.get_or_insert_with(|| NodeResult {
            gate_id: result.gate_id,
            n_inputs: result.n_inputs,
            n_outputs: result.n_outputs,
            total: 0,
            input_joint: vec![0u64; result.input_joint.len()],
            output_joint: vec![0u64; result.output_joint.len()],
        });
        for (dst, &src) in e.input_joint.iter_mut().zip(result.input_joint.iter()) {
            *dst += src;
        }
        for (dst, &src) in e.output_joint.iter_mut().zip(result.output_joint.iter()) {
            *dst += src;
        }
    }

    let mut result = acc?;
    result.total = validation.total_count;
    let input_entropy = entropy(&result.input_joint);
    let output_entropy = entropy(&result.output_joint);
    let energy = local_entropy(&result);

    Some(LocalEnergy {
        gate_id: result.gate_id,
        n_inputs: result.n_inputs,
        n_outputs: result.n_outputs,
        total: result.total,
        input_entropy,
        output_entropy,
        energy,
        circuit_hash: validation.circuit_hash,
        n_pis: validation.n_pis,
    })
}

struct PartialHeader {
    circuit_hash: u64,
    n_pis: u32,
    start: u64,
    count: u64,
}

struct HeaderValidation {
    /// Indices into `paths`, sorted by `start`.
    order: Vec<usize>,
    circuit_hash: u64,
    n_pis: u32,
    total_count: u64,
}

/// Read only the fixed header of a partial file (the first 34 bytes, up to and
/// including `circuit_hash`), without touching any record payload.
fn read_partial_header(path: &str) -> io::Result<PartialHeader> {
    let mut buf = [0u8; 34];
    File::open(path)?.read_exact(&mut buf)?;
    let mut r = ByteReader::new(&buf);

    let magic = r.take(4)?;
    if magic != MAGIC.as_slice() {
        return Err(invalid_data("invalid magic; not a CSIM partial file"));
    }
    let version = r.u8()?;
    if version != VERSION {
        return Err(invalid_data(format!(
            "unsupported CSIM version {} (expected {})",
            version, VERSION
        )));
    }
    let _flags = r.u8()?;
    let n_pis = r.u32le()?;
    let start = r.u64le()?;
    let count = r.u64le()?;
    let circuit_hash = r.u64le()?;

    Ok(PartialHeader {
        circuit_hash,
        n_pis,
        start,
        count,
    })
}

/// First pass: read just the headers, confirm the partials are compatible and
/// their ranges do not overlap, and report the order (by `start`) plus totals.
fn validate_partial_headers(paths: &[String]) -> HeaderValidation {
    assert!(!paths.is_empty(), "No partial files to merge");

    let headers: Vec<PartialHeader> = paths
        .iter()
        .map(|p| read_partial_header(p).expect("Cannot read partial header"))
        .collect();

    let circuit_hash = headers[0].circuit_hash;
    let n_pis = headers[0].n_pis;

    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&i| headers[i].start);

    let mut total_count: u64 = 0;
    let mut next_free_start: Option<u64> = None;
    for &i in &order {
        let h = &headers[i];
        assert_eq!(
            h.circuit_hash, circuit_hash,
            "circuit_hash mismatch; partial files are from different circuits"
        );
        assert_eq!(h.n_pis, n_pis, "n_pis mismatch in partial files");
        assert!(h.count > 0, "partial file with count=0 is invalid");

        if let Some(prev_end) = next_free_start {
            assert!(
                h.start >= prev_end,
                "partial files overlap; previous end: {}, next start: {}",
                prev_end,
                h.start
            );
        }
        next_free_start = Some(
            h.start
                .checked_add(h.count)
                .expect("partial range overflows u64"),
        );
        total_count = total_count
            .checked_add(h.count)
            .expect("total vector count overflows u64");
    }

    HeaderValidation {
        order,
        circuit_hash,
        n_pis,
        total_count,
    }
}

/// Read a single record for `gate_id`, advancing past every other record's
/// payload without decompressing or decoding it. Only the header and per-record
/// metadata are validated on this path (full schema validation is relaxed since
/// non-target records are never decoded).
fn read_partial_record(path: &str, gate_id: u32) -> io::Result<Option<NodeResult>> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let mut r = ByteReader::new(&data);

    let magic = r.take(4)?;
    if magic != MAGIC.as_slice() {
        return Err(invalid_data("invalid magic; not a CSIM partial file"));
    }
    let version = r.u8()?;
    if version != VERSION {
        return Err(invalid_data(format!(
            "unsupported CSIM version {} (expected {})",
            version, VERSION
        )));
    }
    let _flags = r.u8()?;
    let _n_pis = r.u32le()?;
    let _start = r.u64le()?;
    let count = r.u64le()?;
    let _circuit_hash = r.u64le()?;
    let n_records = r.u32le()? as usize;

    for _ in 0..n_records {
        let codec = r.u8()?;
        let rec_gate = r.varint_u32("gate_id")?;
        let n_inputs = r.varint_usize("n_inputs")?;
        let n_outputs = r.varint_usize("n_outputs")?;
        let raw_len = r.varint_usize("raw payload length")?;
        let stored_len = r.varint_usize("stored payload length")?;

        if rec_gate != gate_id {
            r.take(stored_len)?; // skip payload, no decompress/decode
            continue;
        }

        let stored_payload = r.take(stored_len)?;
        let payload = match codec {
            CODEC_RAW => stored_payload.to_vec(),
            CODEC_LZ4 => decompress_size_prepended(stored_payload)
                .map_err(|e| invalid_data(format!("invalid LZ4 payload: {}", e)))?,
            other => return Err(invalid_data(format!("unknown record codec {}", other))),
        };
        if payload.len() != raw_len {
            return Err(invalid_data(format!(
                "payload length mismatch: decoded {}, expected {}",
                payload.len(),
                raw_len
            )));
        }

        let (input_joint, output_joint) = decode_record_payload(&payload, n_inputs, n_outputs)?;
        return Ok(Some(NodeResult {
            gate_id: rec_gate,
            n_inputs,
            n_outputs,
            total: count,
            input_joint,
            output_joint,
        }));
    }

    Ok(None)
}

#[derive(Debug, PartialEq, Eq)]
struct RecordSchema {
    gate_id: u32,
    n_inputs: usize,
    n_outputs: usize,
    input_len: usize,
    output_len: usize,
}

fn record_schema(records: &[NodeResult]) -> Vec<RecordSchema> {
    let mut schema: Vec<RecordSchema> = records
        .iter()
        .map(|r| RecordSchema {
            gate_id: r.gate_id,
            n_inputs: r.n_inputs,
            n_outputs: r.n_outputs,
            input_len: r.input_joint.len(),
            output_len: r.output_joint.len(),
        })
        .collect();
    schema.sort_by_key(|s| s.gate_id);
    schema
}

fn write_varint<W: Write>(w: &mut W, value: u64) -> io::Result<()> {
    let mut buf = [0u8; 10];
    let len = encode_varint(value, &mut buf);
    w.write_all(&buf[..len])
}

fn write_varint_vec(out: &mut Vec<u8>, value: u64) {
    let mut buf = [0u8; 10];
    let len = encode_varint(value, &mut buf);
    out.extend_from_slice(&buf[..len]);
}

fn encode_varint(mut value: u64, buf: &mut [u8; 10]) -> usize {
    let mut i = 0usize;
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        buf[i] = byte;
        i += 1;
        if value == 0 {
            return i;
        }
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.data.len()
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid_data("partial offset overflow"))?;
        if end > self.data.len() {
            return Err(Error::new(
                ErrorKind::UnexpectedEof,
                "unexpected end of partial file",
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32le(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64le(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut value = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let byte = self.u8()?;
            value |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
        Err(invalid_data("varint exceeds u64"))
    }

    fn varint_u32(&mut self, field: &str) -> io::Result<u32> {
        let value = self.varint()?;
        u32::try_from(value).map_err(|_| invalid_data(format!("{} exceeds u32", field)))
    }

    fn varint_usize(&mut self, field: &str) -> io::Result<usize> {
        let value = self.varint()?;
        usize::try_from(value).map_err(|_| invalid_data(format!("{} exceeds usize", field)))
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn partial_path(label: &str) -> String {
        std::env::temp_dir()
            .join(format!(
                "circuitropy_{}_{}_{}.bin",
                label,
                std::process::id(),
                unique_suffix()
            ))
            .to_string_lossy()
            .into_owned()
    }

    fn unique_suffix() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    }

    fn and_gate_result(
        gate_id: u32,
        total: u64,
        input_joint: Vec<u64>,
        output_joint: Vec<u64>,
    ) -> NodeResult {
        NodeResult {
            gate_id,
            n_inputs: 2,
            n_outputs: 1,
            total,
            input_joint,
            output_joint,
        }
    }

    fn legacy_v4_size(results: &[NodeResult]) -> usize {
        38 + results
            .iter()
            .map(|r| 8 + (r.input_joint.len() + r.output_joint.len()) * 8)
            .sum::<usize>()
    }

    #[test]
    fn writes_and_reads_v5_partial_records() {
        let path = partial_path("roundtrip");
        let results = vec![and_gate_result(2, 4, vec![1, 1, 1, 1], vec![3, 1])];

        write_partial_bin(&path, 0xabc, 2, 0, 4, &results).unwrap();
        let header = read_partial_header(&path).unwrap();
        let records = read_partial_bin(&path).unwrap();
        // The record-skipping reader returns the same record for the target gate.
        let one = read_partial_record(&path, 2).unwrap().unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(header.circuit_hash, 0xabc);
        assert_eq!(header.n_pis, 2);
        assert_eq!(header.start, 0);
        assert_eq!(header.count, 4);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].gate_id, 2);
        assert_eq!(records[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(records[0].output_joint, vec![3, 1]);
        assert_eq!(one.input_joint, vec![1, 1, 1, 1]);
        assert_eq!(one.output_joint, vec![3, 1]);
    }

    #[test]
    fn merge_preserves_entropy_semantics() {
        let p1 = partial_path("merge_a");
        let p2 = partial_path("merge_b");
        let r1 = vec![and_gate_result(2, 2, vec![1, 1, 0, 0], vec![1, 1])];
        let r2 = vec![and_gate_result(2, 2, vec![0, 0, 1, 1], vec![2, 0])];

        write_partial_bin(&p1, 0xabc, 2, 0, 2, &r1).unwrap();
        write_partial_bin(&p2, 0xabc, 2, 2, 2, &r2).unwrap();
        let paths = vec![p1.clone(), p2.clone()];

        let merged = merge_partials(&paths);
        let local = local_energy_from_partials(&paths, 2).unwrap();
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);

        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(merged[0].output_joint, vec![3, 1]);
        assert_eq!(merged[0].total, 4);
        assert!((local.energy - local_entropy(&merged[0])).abs() < 1e-12);
        assert!((local.energy - (2.0 - entropy(&[3, 1]))).abs() < 1e-12);
    }

    #[test]
    fn streaming_merge_sums_three_partials_in_range_order() {
        // Three multi-gate partials covering [0,2)+[2,2)+[4,2), written out of
        // start order to exercise the header sort.
        let paths: Vec<String> = ["s_c", "s_a", "s_b"]
            .iter()
            .map(|l| partial_path(l))
            .collect();
        let mk = |a: u64, b: u64, c: u64, d: u64| {
            vec![
                and_gate_result(2, 2, vec![a, b, 0, 0], vec![a + b, 0]),
                and_gate_result(7, 2, vec![0, 0, c, d], vec![0, c + d]),
            ]
        };
        write_partial_bin(&paths[0], 0x55, 3, 4, 2, &mk(1, 1, 1, 1)).unwrap();
        write_partial_bin(&paths[1], 0x55, 3, 0, 2, &mk(2, 0, 0, 2)).unwrap();
        write_partial_bin(&paths[2], 0x55, 3, 2, 2, &mk(0, 2, 2, 0)).unwrap();

        let merged = merge_partials(&paths);
        // Energy via the record-skipping path must agree with the merged record.
        let e2 = local_energy_from_partials(&paths, 2).unwrap();
        let e7 = local_energy_from_partials(&paths, 7).unwrap();
        for p in &paths {
            let _ = std::fs::remove_file(p);
        }

        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].gate_id, 2);
        assert_eq!(merged[0].input_joint, vec![3, 3, 0, 0]);
        assert_eq!(merged[0].total, 6);
        assert_eq!(merged[1].gate_id, 7);
        assert_eq!(merged[1].input_joint, vec![0, 0, 3, 3]);
        assert!((e2.energy - local_entropy(&merged[0])).abs() < 1e-12);
        assert!((e7.energy - local_entropy(&merged[1])).abs() < 1e-12);
        assert_eq!(e2.total, 6);
    }

    #[test]
    fn record_skip_returns_none_for_absent_gate() {
        let path = partial_path("skip");
        let results = vec![
            and_gate_result(2, 4, vec![1, 1, 1, 1], vec![3, 1]),
            and_gate_result(9, 4, vec![2, 0, 2, 0], vec![2, 2]),
        ];
        write_partial_bin(&path, 0xabc, 2, 0, 4, &results).unwrap();
        let hit = read_partial_record(&path, 9).unwrap();
        let miss = read_partial_record(&path, 123).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(miss.is_none());
        let hit = hit.unwrap();
        assert_eq!(hit.gate_id, 9);
        assert_eq!(hit.output_joint, vec![2, 2]);
    }

    #[test]
    fn sparse_histograms_are_smaller_than_v4_raw_layout() {
        let path = partial_path("sparse");
        let mut results = Vec::new();
        for gate_id in 0..128u32 {
            let mut input_joint = vec![0u64; 256];
            input_joint[(gate_id as usize) % 256] = 16;
            let mut output_joint = vec![0u64; 4];
            output_joint[(gate_id as usize) % 4] = 16;
            results.push(NodeResult {
                gate_id,
                n_inputs: 8,
                n_outputs: 2,
                total: 16,
                input_joint,
                output_joint,
            });
        }

        let old_size = legacy_v4_size(&results);
        write_partial_bin(&path, 0xabc, 8, 0, 16, &results).unwrap();
        let new_size = std::fs::metadata(&path).unwrap().len() as usize;
        let _ = std::fs::remove_file(&path);

        assert!(
            new_size < old_size / 4,
            "expected sparse v5 partial to be much smaller than v4 raw layout; old={}, new={}",
            old_size,
            new_size
        );
    }
}
