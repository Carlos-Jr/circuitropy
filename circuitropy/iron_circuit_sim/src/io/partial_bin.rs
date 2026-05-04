//! Objetivo: ler, escrever e combinar arquivos parciais binarios da simulacao chunk.
//! Entradas: `NodeResult`, metadados do circuito e caminhos de arquivos `.bin`.
//! Saidas: partials compactos versionados e resultados agregados validados.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Error, ErrorKind, Read, Write};

use lz4_flex::block::{compress_prepend_size, decompress_size_prepended};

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

struct PartialData {
    circuit_hash: u64,
    n_pis: u32,
    start: u64,
    count: u64,
    records: Vec<NodeResult>,
}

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
    if bits >= usize::BITS as usize {
        return Err(invalid_data(format!(
            "{}={} is too large for this platform",
            field, bits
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

fn read_partial_bin(path: &str) -> std::io::Result<PartialData> {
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

    let n_pis = r.u32le()?;
    let start = r.u64le()?;
    let count = r.u64le()?;
    let circuit_hash = r.u64le()?;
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

    Ok(PartialData {
        circuit_hash,
        n_pis,
        start,
        count,
        records,
    })
}

pub fn merge_partials(paths: &[String]) -> Vec<NodeResult> {
    let (all_data, _circuit_hash, _n_pis, expected_schema) = read_validated_partials(paths);
    let mut acc: HashMap<u32, NodeResult> = HashMap::new();
    let mut total_count: u64 = 0;

    for pd in all_data {
        total_count = total_count
            .checked_add(pd.count)
            .expect("total vector count overflows u64");

        for r in pd.records {
            let e = acc.entry(r.gate_id).or_insert(NodeResult {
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
    }

    let mut results: Vec<NodeResult> = acc.into_values().collect();
    for r in &mut results {
        r.total = total_count;
    }
    results.sort_by_key(|r| r.gate_id);

    assert_eq!(
        record_schema(&results),
        expected_schema,
        "merged record schema mismatch"
    );

    eprintln!(
        "Merged {} partial files — {} nodes, total vectors: {}",
        paths.len(),
        results.len(),
        total_count
    );

    results
}

pub fn local_energy_from_partials(paths: &[String], gate_id: u32) -> Option<LocalEnergy> {
    let (all_data, circuit_hash, n_pis, _expected_schema) = read_validated_partials(paths);
    let mut acc: Option<NodeResult> = None;
    let mut total_count: u64 = 0;

    for pd in all_data {
        total_count = total_count
            .checked_add(pd.count)
            .expect("total vector count overflows u64");
        let Some(result) = pd.records.into_iter().find(|r| r.gate_id == gate_id) else {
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
    result.total = total_count;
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
        circuit_hash,
        n_pis,
    })
}

fn read_validated_partials(paths: &[String]) -> (Vec<PartialData>, u64, u32, Vec<RecordSchema>) {
    assert!(!paths.is_empty(), "No partial files to merge");

    let first = read_partial_bin(&paths[0]).expect("Cannot read partial file");
    let circuit_hash = first.circuit_hash;
    let n_pis = first.n_pis;
    let expected_schema = record_schema(&first.records);

    let mut all_data: Vec<PartialData> = std::iter::once(Ok(first))
        .chain(paths[1..].iter().map(|p| read_partial_bin(p)))
        .map(|r| r.expect("Cannot read partial file"))
        .collect();
    all_data.sort_by_key(|pd| pd.start);

    let mut next_free_start: Option<u64> = None;
    for pd in &all_data {
        assert_eq!(
            pd.circuit_hash, circuit_hash,
            "circuit_hash mismatch; partial files are from different circuits"
        );
        assert_eq!(pd.n_pis, n_pis, "n_pis mismatch in partial files");
        assert_eq!(
            record_schema(&pd.records),
            expected_schema,
            "record schema mismatch in partial files"
        );
        assert!(pd.count > 0, "partial file with count=0 is invalid");

        if let Some(prev_end) = next_free_start {
            assert!(
                pd.start >= prev_end,
                "partial files overlap; previous end: {}, next start: {}",
                prev_end,
                pd.start
            );
        }
        next_free_start = Some(
            pd.start
                .checked_add(pd.count)
                .expect("partial range overflows u64"),
        );
    }

    (all_data, circuit_hash, n_pis, expected_schema)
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
        let partial = read_partial_bin(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(partial.circuit_hash, 0xabc);
        assert_eq!(partial.n_pis, 2);
        assert_eq!(partial.start, 0);
        assert_eq!(partial.count, 4);
        assert_eq!(partial.records.len(), 1);
        assert_eq!(partial.records[0].gate_id, 2);
        assert_eq!(partial.records[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(partial.records[0].output_joint, vec![3, 1]);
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
