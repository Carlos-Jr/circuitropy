//! Objetivo: ler, escrever e combinar arquivos parciais binarios da simulacao chunk.
//! Entradas: `NodeResult`, metadados do circuito e caminhos de arquivos `.bin`.
//! Saidas: partials compactos versionados e resultados agregados validados.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufWriter, Error, ErrorKind, Read, Write};

use lz4_flex::block::{compress_prepend_size, decompress_size_prepended};

use crate::circuit::{fnv1a_extend, fnv1a_hash, MAX_GATE_ARITY};
use crate::sim::shared::NodeResult;
use crate::stats::{entropy, local_entropy};

const MAGIC: &[u8; 4] = b"CSIM";
const LEGACY_VERSION: u8 = 5;
const VERSION: u8 = 6;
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

/// Binary format v6:
///
/// Header, little-endian:
///   magic(4)="CSIM" + version(1)=6 + flags(1) + n_pis(4) + start(8)
///   + count(8) + circuit_hash(8) + n_records(4)
///
/// Each record stores compact metadata followed by a payload:
///   codec(var u8) + gate_id(LEB128) + n_inputs(LEB128) + n_outputs(LEB128)
///   + raw_payload_len(LEB128) + stored_payload_len(LEB128) + payload bytes
///
/// The file ends with an 8-byte checksum of the preceding bytes. Version 5
/// has the same record layout and no checksum.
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

    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend(MAGIC);
    header.extend([VERSION, HEADER_FLAGS]);
    header.extend(n_pis.to_le_bytes());
    header.extend(start.to_le_bytes());
    header.extend(count.to_le_bytes());
    header.extend(circuit_hash.to_le_bytes());
    header.extend((results.len() as u32).to_le_bytes());
    w.write_all(&header)?;
    let mut checksum = fnv1a_hash(&header);
    let mut record_header = Vec::with_capacity(51);

    for r in results {
        let raw_payload = encode_record_payload(r);
        let raw_len = raw_payload.len();
        let compressed_payload = compress_prepend_size(&raw_payload);
        let (codec, stored_payload) = if compressed_payload.len() < raw_len {
            (CODEC_LZ4, compressed_payload)
        } else {
            (CODEC_RAW, raw_payload)
        };

        record_header.clear();
        record_header.push(codec);
        write_varint_vec(&mut record_header, r.gate_id as u64);
        write_varint_vec(&mut record_header, r.n_inputs as u64);
        write_varint_vec(&mut record_header, r.n_outputs as u64);
        write_varint_vec(&mut record_header, raw_len as u64);
        write_varint_vec(&mut record_header, stored_payload.len() as u64);
        w.write_all(&record_header)?;
        w.write_all(&stored_payload)?;
        checksum = fnv1a_extend(fnv1a_extend(checksum, &record_header), &stored_payload);
    }

    w.write_all(&checksum.to_le_bytes())?;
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
        if run_len > expected_len - out.len() {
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

/// Bytes of the fixed header, up to and including `n_records`.
const HEADER_LEN: usize = 38;

#[derive(PartialEq, Eq)]
struct PartialHeader {
    version: u8,
    circuit_hash: u64,
    n_pis: u32,
    start: u64,
    count: u64,
    n_records: u32,
}

fn read_header(r: &mut ByteReader<'_>) -> io::Result<PartialHeader> {
    if r.take(4)? != MAGIC.as_slice() {
        return Err(invalid_data("invalid magic; not a CSIM partial file"));
    }
    let version = r.u8()?;
    if version != VERSION && version != LEGACY_VERSION {
        return Err(invalid_data(format!(
            "unsupported CSIM version {} (supported: {} and {})",
            version, LEGACY_VERSION, VERSION
        )));
    }
    if r.u8()? != HEADER_FLAGS {
        return Err(invalid_data("unsupported CSIM header flags"));
    }

    // Struct fields are evaluated in the order written: the file's order.
    Ok(PartialHeader {
        version,
        n_pis: r.u32le()?,
        start: r.u64le()?,
        count: r.u64le()?,
        circuit_hash: r.u64le()?,
        n_records: r.u32le()?,
    })
}

fn read_record_bytes<'a>(data: &'a [u8], expected: &PartialHeader) -> io::Result<ByteReader<'a>> {
    let mut reader = ByteReader::new(data);
    if read_header(&mut reader)? != *expected {
        return Err(invalid_data("partial header changed while reading"));
    }
    if expected.version == VERSION {
        let (body, checksum) = data
            .split_last_chunk::<8>()
            .filter(|(body, _)| body.len() >= HEADER_LEN)
            .ok_or_else(|| invalid_data("partial checksum is missing"))?;
        if fnv1a_hash(body) != u64::from_le_bytes(*checksum) {
            return Err(invalid_data("partial checksum mismatch"));
        }
        reader.data = body;
    }
    Ok(reader)
}

/// Read only the fixed header of a partial file, without touching any record.
fn read_partial_header(path: &str) -> io::Result<PartialHeader> {
    let mut buf = [0u8; HEADER_LEN];
    File::open(path)?.read_exact(&mut buf)?;
    read_header(&mut ByteReader::new(&buf))
}

/// A record as stored: metadata plus the payload, still encoded.
struct StoredRecord<'a> {
    codec: u8,
    gate_id: u32,
    n_inputs: usize,
    n_outputs: usize,
    raw_len: usize,
    payload: &'a [u8],
}

impl<'a> StoredRecord<'a> {
    fn read(r: &mut ByteReader<'a>) -> io::Result<Self> {
        let codec = r.u8()?;
        let gate_id = r.varint_u32("gate_id")?;
        let n_inputs = r.varint_usize("n_inputs")?;
        let n_outputs = r.varint_usize("n_outputs")?;
        let raw_len = r.varint_usize("raw payload length")?;
        let stored_len = r.varint_usize("stored payload length")?;
        Ok(Self {
            codec,
            gate_id,
            n_inputs,
            n_outputs,
            raw_len,
            payload: r.take(stored_len)?,
        })
    }

    fn decode(&self, total: u64) -> io::Result<NodeResult> {
        let payload = match self.codec {
            CODEC_RAW => Cow::Borrowed(self.payload),
            CODEC_LZ4 => decompress_size_prepended(self.payload)
                .map(Cow::Owned)
                .map_err(|e| invalid_data(format!("invalid LZ4 payload: {}", e)))?,
            other => return Err(invalid_data(format!("unknown record codec {}", other))),
        };
        if payload.len() != self.raw_len {
            return Err(invalid_data(format!(
                "payload length mismatch: decoded {}, expected {}",
                payload.len(),
                self.raw_len
            )));
        }
        let (input_joint, output_joint) =
            decode_record_payload(&payload, self.n_inputs, self.n_outputs)?;
        for (kind, counts) in [("input", &input_joint), ("output", &output_joint)] {
            let sum = counts.iter().try_fold(0u64, |sum, &n| sum.checked_add(n));
            if sum != Some(total) {
                return Err(invalid_data(format!(
                    "gate {}: {} histogram counts do not sum to {}",
                    self.gate_id, kind, total
                )));
            }
        }
        Ok(NodeResult {
            gate_id: self.gate_id,
            n_inputs: self.n_inputs,
            n_outputs: self.n_outputs,
            total,
            input_joint,
            output_joint,
        })
    }
}

/// Decode one file at a time and attach its path to any read error.
fn with_records<T>(
    path: &str,
    header: &PartialHeader,
    read: impl FnOnce(&mut ByteReader<'_>) -> io::Result<T>,
) -> io::Result<T> {
    let result = (|| {
        let data = std::fs::read(path)?;
        let mut reader = read_record_bytes(&data, header)?;
        let output = read(&mut reader)?;
        if !reader.is_empty() {
            return Err(invalid_data("partial file has trailing bytes"));
        }
        Ok(output)
    })();
    result.map_err(|e: io::Error| Error::new(e.kind(), format!("{}: {}", path, e)))
}

fn read_partial_bin(path: &str, header: &PartialHeader) -> io::Result<Vec<NodeResult>> {
    with_records(path, header, |r| {
        let mut records = (0..header.n_records)
            .map(|_| StoredRecord::read(r)?.decode(header.count))
            .collect::<io::Result<Vec<_>>>()?;
        records.sort_by_key(|r| r.gate_id);
        if let Some(pair) = records.windows(2).find(|w| w[0].gate_id == w[1].gate_id) {
            return Err(invalid_data(format!("duplicate gate {}", pair[0].gate_id)));
        }
        Ok(records)
    })
}

/// Scan all record headers to detect repeated gate ids without decoding the
/// histograms of unrelated gates.
fn read_partial_record(
    path: &str,
    header: &PartialHeader,
    gate_id: u32,
) -> io::Result<Option<NodeResult>> {
    with_records(path, header, |r| {
        let mut result = None;
        for _ in 0..header.n_records {
            let record = StoredRecord::read(r)?;
            if record.gate_id == gate_id {
                if result.is_some() {
                    return Err(invalid_data(format!("duplicate gate {}", gate_id)));
                }
                result = Some(record.decode(header.count)?);
            }
        }
        Ok(result)
    })
}

fn record_shape(r: &NodeResult) -> (u32, usize, usize) {
    (r.gate_id, r.n_inputs, r.n_outputs)
}

/// The caller checks both shapes. Every bin is bounded by its record's total,
/// and the sum of all record totals was checked when resolving the coverage.
fn add_counts(dst: &mut NodeResult, src: &NodeResult) {
    dst.total += src.total;
    for (d, &s) in dst.input_joint.iter_mut().zip(&src.input_joint) {
        *d += s;
    }
    for (d, &s) in dst.output_joint.iter_mut().zip(&src.output_joint) {
        *d += s;
    }
}

/// The sum of a set of partial files.
pub struct MergedPartials {
    pub results: Vec<NodeResult>,
    pub n_pis: u32,
}

#[derive(Debug, serde::Serialize)]
pub struct PartialCoverage {
    pub n_pis: u32,
    pub total_vectors: u64,
    pub complete: bool,
    #[serde(skip)]
    pub circuit_hash: u64,
    /// Sorted (start, count) pairs.
    pub ranges: Vec<(u64, u64)>,
}

/// Accumulate decoded histograms one file at a time. Malformed files and
/// incompatible records are returned as errors with no aggregate result.
pub fn try_merge_partials(paths: &[String]) -> io::Result<(MergedPartials, PartialCoverage)> {
    let validation = validate_partial_headers(paths)?;
    let mut merged: Option<Vec<NodeResult>> = None;
    for &i in &validation.order {
        let records = read_partial_bin(&paths[i], &validation.headers[i])?;
        match &mut merged {
            None => merged = Some(records),
            Some(merged) => {
                if !merged
                    .iter()
                    .map(record_shape)
                    .eq(records.iter().map(record_shape))
                {
                    return Err(invalid_data(format!(
                        "{}: record schema mismatch in partial files",
                        paths[i]
                    )));
                }
                for (dst, src) in merged.iter_mut().zip(&records) {
                    add_counts(dst, src);
                }
            }
        }
    }
    Ok((
        MergedPartials {
            results: merged.unwrap_or_default(),
            n_pis: validation.coverage.n_pis,
        },
        validation.coverage,
    ))
}

/// Legacy convenience wrapper. Use [`try_merge_partials`] to handle read errors.
pub fn merge_partials(paths: &[String]) -> MergedPartials {
    try_merge_partials(paths).expect("cannot merge partials").0
}

/// Query a gate from all supplied slices. An absent gate is only reported as
/// missing when it is absent from every file.
pub fn try_local_energy_from_partials(
    paths: &[String],
    gate_id: u32,
) -> io::Result<(Option<LocalEnergy>, PartialCoverage)> {
    let validation = validate_partial_headers(paths)?;
    let mut merged: Option<NodeResult> = None;
    let mut missing = 0;
    for &i in &validation.order {
        let record = read_partial_record(&paths[i], &validation.headers[i], gate_id)?;
        match (&mut merged, record) {
            (Some(merged), Some(record)) => {
                if record_shape(merged) != record_shape(&record) {
                    return Err(invalid_data(format!(
                        "{}: record schema mismatch for gate {}",
                        paths[i], gate_id
                    )));
                }
                add_counts(merged, &record);
            }
            (None, Some(record)) => merged = Some(record),
            (_, None) => missing += 1,
        }
    }

    if merged.is_some() && missing != 0 {
        return Err(invalid_data(format!(
            "gate {} absent from {} of {} partial files",
            gate_id,
            missing,
            paths.len()
        )));
    }

    let coverage = validation.coverage;
    let local = merged.map(|result| LocalEnergy {
        gate_id: result.gate_id,
        n_inputs: result.n_inputs,
        n_outputs: result.n_outputs,
        total: result.total,
        input_entropy: entropy(&result.input_joint),
        output_entropy: entropy(&result.output_joint),
        energy: local_entropy(&result),
        circuit_hash: coverage.circuit_hash,
        n_pis: coverage.n_pis,
    });
    Ok((local, coverage))
}

/// Legacy convenience wrapper. Use [`try_local_energy_from_partials`] to handle read errors.
pub fn local_energy_from_partials(paths: &[String], gate_id: u32) -> Option<LocalEnergy> {
    try_local_energy_from_partials(paths, gate_id)
        .expect("cannot read local energy from partials")
        .0
}

struct HeaderValidation {
    headers: Vec<PartialHeader>,
    /// Indices into both paths and headers, sorted by start.
    order: Vec<usize>,
    coverage: PartialCoverage,
}

fn validate_partial_headers(paths: &[String]) -> io::Result<HeaderValidation> {
    let headers: Vec<PartialHeader> = paths
        .iter()
        .map(|p| read_partial_header(p).map_err(|e| Error::new(e.kind(), format!("{}: {}", p, e))))
        .collect::<io::Result<_>>()?;
    let first = headers
        .first()
        .ok_or_else(|| invalid_data("no partial files"))?;
    let n_pis = first.n_pis;
    if n_pis > 64 {
        return Err(invalid_data("partials support at most 64 primary inputs"));
    }

    let mut order: Vec<usize> = (0..headers.len()).collect();
    order.sort_by_key(|&i| headers[i].start);
    let mut total_vectors = 0u64;
    let mut previous_end = 0u128;
    let mut contiguous = true;
    let table_end = 1u128 << n_pis;
    let mut ranges = Vec::with_capacity(order.len());
    for &i in &order {
        let h = &headers[i];
        let path = &paths[i];
        if h.circuit_hash != first.circuit_hash || h.n_pis != n_pis {
            return Err(invalid_data(format!(
                "{}: partial files are from different circuits",
                path
            )));
        }
        let start = u128::from(h.start);
        let end = start + u128::from(h.count);
        if h.count == 0 || end > table_end {
            return Err(invalid_data(format!(
                "{}: partial range is outside the truth table or empty",
                path
            )));
        }
        if start < previous_end {
            return Err(invalid_data(format!("{}: partial files overlap", path)));
        }
        contiguous &= start == previous_end;
        previous_end = end;
        total_vectors = total_vectors
            .checked_add(h.count)
            .ok_or_else(|| invalid_data("total vector count exceeds u64"))?;
        ranges.push((h.start, h.count));
    }
    let circuit_hash = first.circuit_hash;
    Ok(HeaderValidation {
        headers,
        order,
        coverage: PartialCoverage {
            n_pis,
            total_vectors,
            complete: contiguous && previous_end == table_end,
            circuit_hash,
            ranges,
        },
    })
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
            if shift == 63 && byte > 1 {
                return Err(invalid_data("varint exceeds u64"));
            }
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
    fn writes_and_reads_partial_records() {
        let path = partial_path("roundtrip");
        let results = vec![and_gate_result(2, 4, vec![1, 1, 1, 1], vec![3, 1])];

        write_partial_bin(&path, 0xabc, 2, 0, 4, &results).unwrap();
        let header = read_partial_header(&path).unwrap();
        let records = read_partial_bin(&path, &header).unwrap();
        // The record-skipping reader returns the same record for the target gate.
        let one = read_partial_record(&path, &header, 2).unwrap().unwrap();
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

        let merged = merge_partials(&paths).results;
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

        let merged = merge_partials(&paths).results;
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
        let header = read_partial_header(&path).unwrap();
        let hit = read_partial_record(&path, &header, 9).unwrap();
        let miss = read_partial_record(&path, &header, 123).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(miss.is_none());
        let hit = hit.unwrap();
        assert_eq!(hit.gate_id, 9);
        assert_eq!(hit.output_joint, vec![2, 2]);
    }

    #[test]
    fn validates_counts_and_requires_the_gate_in_each_partial() {
        let paths = vec![
            partial_path("validation_first"),
            partial_path("validation_second"),
        ];
        let first = and_gate_result(2, 2, vec![1, 1, 0, 0], vec![2, 0]);
        write_partial_bin(&paths[0], 0xabc, 2, 0, 2, &[first]).unwrap();
        let bad = and_gate_result(2, 2, vec![0, 0, 1, 3], vec![1, 1]);
        write_partial_bin(&paths[1], 0xabc, 2, 2, 2, &[bad]).unwrap();
        assert!(try_merge_partials(&paths)
            .err()
            .unwrap()
            .to_string()
            .contains("histogram"));
        assert!(try_local_energy_from_partials(&paths, 2)
            .err()
            .unwrap()
            .to_string()
            .contains("histogram"));

        let other = and_gate_result(3, 2, vec![0, 0, 1, 1], vec![1, 1]);
        write_partial_bin(&paths[1], 0xabc, 2, 2, 2, &[other]).unwrap();
        assert!(try_local_energy_from_partials(&paths, 2)
            .err()
            .unwrap()
            .to_string()
            .contains("absent from 1"));
        assert!(try_local_energy_from_partials(&paths, 99)
            .unwrap()
            .0
            .is_none());
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn reads_legacy_partials_and_checks_new_partials_for_corruption() {
        let path = partial_path("checksum");
        let gate = and_gate_result(2, 4, vec![1, 1, 1, 1], vec![3, 1]);
        write_partial_bin(&path, 0xabc, 2, 0, 4, &[gate]).unwrap();
        let paths = std::slice::from_ref(&path);
        assert!(try_merge_partials(paths).unwrap().1.complete);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER_LEN] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(try_merge_partials(paths)
            .err()
            .unwrap()
            .to_string()
            .contains("checksum"));
        assert!(try_local_energy_from_partials(paths, 2)
            .err()
            .unwrap()
            .to_string()
            .contains("checksum"));

        bytes[HEADER_LEN] ^= 1;
        bytes[4] = LEGACY_VERSION;
        bytes.truncate(bytes.len() - 8);
        std::fs::write(&path, &bytes).unwrap();
        assert!(try_merge_partials(paths).unwrap().1.complete);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn coverage_distinguishes_a_subset_ending_at_two_to_the_64() {
        let path = partial_path("end_of_table");
        let gate = and_gate_result(2, 2, vec![0, 0, 1, 1], vec![1, 1]);
        write_partial_bin(&path, 0xabc, 64, u64::MAX - 1, 2, &[gate]).unwrap();
        let paths = std::slice::from_ref(&path);
        let coverage = try_merge_partials(paths).unwrap().1;
        assert!(!coverage.complete);
        assert_eq!(coverage.ranges, vec![(u64::MAX - 1, 2)]);
        assert_eq!(
            try_local_energy_from_partials(paths, 2)
                .unwrap()
                .0
                .unwrap()
                .total,
            2
        );
        std::fs::remove_file(path).unwrap();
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
            "expected sparse partial to be much smaller than v4 raw layout; old={}, new={}",
            old_size,
            new_size
        );
    }
}
