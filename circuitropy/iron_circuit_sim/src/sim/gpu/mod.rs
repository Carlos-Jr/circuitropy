//! Objetivo: executar a simulacao inteira na placa de video, em paralelo por palavra de 32 vetores.
//! Entradas: `Circuit` parseado e a faixa `[start, start + count)` da tabela-verdade.
//! Saidas: `Vec<NodeResult>` identico ao produzido pelos modos CPU, ordenado por gate_id.
//!
//! # Como o paralelismo e organizado
//!
//! O kernel bit-paralelo da CPU ja processa 64 vetores por palavra, e cada
//! palavra e independente das outras: todo operador (`&`, `|`, `^`, maioria,
//! inversao) atua bit a bit. A GPU explora exatamente essa independencia — uma
//! invocacao por palavra de 32 vetores, o circuito inteiro rodado
//! sequencialmente dentro dela, sem barreira alguma entre gates. Onde a CPU tem
//! dezenas de threads, a GPU tem dezenas de milhares.
//!
//! A faixa pedida e cortada em *tiles* dimensionados pela memoria que o device
//! informa ter livre; os histogramas se acumulam na GPU entre tiles e sao
//! trazidos para a CPU antes que qualquer contador de 32 bits possa estourar.

pub mod device;
pub mod program;
pub mod shader;

use std::time::Instant;

pub use device::{GpuContext, GpuInfo};

use crate::api::format_bytes;
use crate::circuit::Circuit;
use crate::sim::shared::{pushforward_output_joint, NodeResult};

/// Vectors packed into one GPU word. WGSL has no 64-bit integer in its core
/// feature set, so the GPU kernel is 32 lanes wide where the CPU is 64.
const VECTORS_PER_WORD: u64 = 32;

/// Cap on the words of a single tile. `run_word` computes the word's first
/// vector as `w * 32` in 32-bit arithmetic, so `w` must stay below 2^27; the
/// cap also bounds a tile at 2^31 vectors, keeping every u32 histogram bin
/// below its overflow point within one accumulation window.
const MAX_TILE_WORDS: u64 = 1 << 26;

/// Vectors that may accumulate into the device-side u32 histograms before they
/// are drained into the host's u64 accumulators. A bin can never count more
/// than one vector each, so staying at or below `u32::MAX` cannot wrap.
const MAX_VECTORS_PER_FLUSH: u64 = u32::MAX as u64;

/// Overrides the automatic tile size, in vectors. Useful when the card is
/// shared with a desktop session that needs the memory back, and to exercise
/// the multi-tile path in tests.
pub const TILE_ENV: &str = "CIRCUIT_SIM_GPU_TILE";

/// Report every adapter wgpu can reach, best candidate first.
pub fn devices() -> Vec<GpuInfo> {
    device::enumerate()
}

/// Simulate `[start, start + count)` of the truth table on the GPU.
///
/// The result is bit-identical to `simulate_chunk` over the same range: the
/// counts are integers, every vector is visited exactly once, and the joint
/// output histograms are derived by the same pushforward.
///
/// Opening a device costs on the order of a hundred milliseconds, so a caller
/// simulating repeatedly should hold a [`GpuSimulator`] instead.
pub fn simulate_gpu(circuit: &Circuit, start: u64, count: u64) -> Result<Vec<NodeResult>, String> {
    GpuSimulator::open()?.simulate(circuit, start, count)
}

/// An opened GPU, reusable across simulations.
pub struct GpuSimulator {
    ctx: GpuContext,
    tile_vectors: Option<u64>,
}

impl GpuSimulator {
    /// Pick and open the best available adapter. Honours
    /// [`device::DEVICE_ENV`] and [`TILE_ENV`].
    pub fn open() -> Result<Self, String> {
        let tile_vectors = tile_vectors_from_env()?;
        let ctx = device::open()?;
        eprintln!("  GPU: {}", ctx.info);
        Ok(Self { ctx, tile_vectors })
    }

    pub fn info(&self) -> &GpuInfo {
        &self.ctx.info
    }

    /// Cap the vectors held on the device at once. `None` restores the
    /// automatic size derived from the memory the device reports free.
    pub fn set_tile_vectors(&mut self, tile_vectors: Option<u64>) {
        self.tile_vectors = tile_vectors;
    }

    pub fn simulate(
        &self,
        circuit: &Circuit,
        start: u64,
        count: u64,
    ) -> Result<Vec<NodeResult>, String> {
        assert!(count > 0, "count must be > 0");
        if circuit.gates.is_empty() {
            return Ok(Vec::new());
        }
        if circuit.pis.len() > 64 {
            return Err(format!(
                "GPU mode supports up to 64 PIs; circuit has {}",
                circuit.pis.len()
            ));
        }

        let program = program::compile(circuit)?;
        let run = GpuRun::new(&self.ctx, &program, count, self.tile_vectors)?;
        let counts = run.execute(start, count)?;

        // The kernel only ever counts joint *input* patterns; every output is a
        // deterministic function of the fanin pattern, so the output histogram
        // is the pushforward of the merged input histogram — same as chunk mode.
        let mut results: Vec<NodeResult> = program
            .gate_ids
            .iter()
            .zip(program.hist_offsets.iter())
            .map(|(&gate_id, &offset)| {
                let gate = &circuit.gates[&gate_id];
                let k = gate.input_map.len();
                let offset = offset as usize;
                let input_joint = counts[offset..offset + (1usize << k)].to_vec();
                let output_joint =
                    pushforward_output_joint(&gate.fanout, &gate.input_map, &input_joint);
                NodeResult {
                    gate_id,
                    n_inputs: k,
                    n_outputs: gate.fanout.len(),
                    total: count,
                    input_joint,
                    output_joint,
                }
            })
            .collect();

        results.sort_by_key(|r| r.gate_id);
        Ok(results)
    }
}

/// Everything the device needs to run one circuit: pipeline, buffers and the
/// tile geometry derived from the reported memory.
struct GpuRun<'a> {
    ctx: &'a GpuContext,
    program: &'a program::GpuProgram,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    hist: wgpu::Buffer,
    staging: wgpu::Buffer,
    tile_words: u64,
}

impl<'a> GpuRun<'a> {
    fn new(
        ctx: &'a GpuContext,
        program: &'a program::GpuProgram,
        count: u64,
        tile_vectors: Option<u64>,
    ) -> Result<Self, String> {
        let info = &ctx.info;
        let device = &ctx.device;

        let bytes_per_word = (program.n_slots as u64) * 4;
        let budget = info.signal_budget_bytes();
        // Words past the device's dispatch limit are picked up by the kernel's
        // grid-stride loop, so memory is the only bound on tile size — except
        // that a tile never has to be wider than the whole requested sweep.
        let mut tile_words = (budget / bytes_per_word)
            .min(MAX_TILE_WORDS)
            .min(count.div_ceil(VECTORS_PER_WORD));
        if let Some(requested) = tile_vectors {
            tile_words = tile_words.min(requested.div_ceil(VECTORS_PER_WORD).max(1));
        }
        if tile_words == 0 {
            return Err(format!(
                "One truth-table word needs {} of signal storage on the GPU, above the {} budget \
                 available; this circuit's peak live signal count ({}) is too high for this device.",
                format_bytes(bytes_per_word as u128),
                format_bytes(budget as u128),
                program.n_slots
            ));
        }
        let mode = shader::histogram_mode(program, info.max_compute_workgroup_storage_size);
        let source = shader::generate(program, mode);

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("circuit_sim_kernel"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("circuit_sim_kernel"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU kernel rejected by the driver: {}", error));
        }

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let code = storage_buffer(device, &ctx.queue, "code", &program.code);
        // A circuit whose gates read no PI at all (every output constant) still
        // needs a non-empty binding.
        let pi_desc = storage_buffer(
            device,
            &ctx.queue,
            "pi_desc",
            if program.pi_desc.is_empty() {
                &[0u32][..]
            } else {
                &program.pi_desc[..]
            },
        );
        let sig = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("signals"),
            size: tile_words * bytes_per_word,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hist_bytes = (program.total_bins as u64) * 4;
        let hist = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("histograms"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("histograms_readback"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("circuit_sim_bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding(0, &params),
                binding(1, &code),
                binding(2, &pi_desc),
                binding(3, &sig),
                binding(4, &hist),
            ],
        });

        eprintln!(
            "  GPU plan: {} gates, {} signal slots, {} histogram bins ({} accumulation), \
             tile {} vectors ({} of signal storage)",
            program.gate_ids.len(),
            program.n_slots,
            program.total_bins,
            match mode {
                shader::HistogramMode::Workgroup => "workgroup-local",
                shader::HistogramMode::Global => "global",
            },
            tile_words * VECTORS_PER_WORD,
            format_bytes((tile_words * bytes_per_word) as u128),
        );

        Ok(Self {
            ctx,
            program,
            pipeline,
            bind_group,
            params,
            hist,
            staging,
            tile_words,
        })
    }

    /// Sweep the range tile by tile, returning the merged u64 bin counts.
    fn execute(&self, start: u64, count: u64) -> Result<Vec<u64>, String> {
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        let mut totals = vec![0u64; self.program.total_bins as usize];
        let tile_vectors = self.tile_words * VECTORS_PER_WORD;
        let n_tiles = count.div_ceil(tile_vectors);
        eprintln!(
            "  GPU sweep [{}, {}+{}) in {} tile(s)",
            start, start, count, n_tiles
        );

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t0 = Instant::now();
        let progress_step = (n_tiles / 20).max(1);
        let mut pending_vectors = 0u64;
        let mut done = 0u64;

        for tile in 0..n_tiles {
            let offset = tile * tile_vectors;
            let tile_count = tile_vectors.min(count - offset);
            let base = start.wrapping_add(offset);
            let n_words = tile_count.div_ceil(VECTORS_PER_WORD);

            // Params: n_words, base_lo, base_hi, last_mask, n_pi, code_len.
            let params = [
                n_words as u32,
                base as u32,
                (base >> 32) as u32,
                last_word_mask(tile_count),
                (self.program.pi_desc.len() / 2) as u32,
                self.program.code.len() as u32,
            ];
            queue.write_buffer(&self.params, 0, bytes_of(&params));

            let groups = n_words
                .div_ceil(shader::WORKGROUP_SIZE as u64)
                .min(self.ctx.info.max_compute_workgroups_per_dimension as u64)
                as u32;

            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("circuit_sim_tile"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            queue.submit(Some(encoder.finish()));

            pending_vectors += tile_count;
            done += 1;
            // Device bins are u32; drain them before they can wrap.
            if pending_vectors + tile_vectors > MAX_VECTORS_PER_FLUSH || tile + 1 == n_tiles {
                self.drain_histograms(&mut totals)?;
                pending_vectors = 0;
            }
            if n_tiles > 1 && done % progress_step == 0 {
                eprintln!("  tiles {}/{} done", done, n_tiles);
            }
        }

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU reported an error during simulation: {}", error));
        }
        eprintln!(
            "  GPU kernel time {:.3}ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(totals)
    }

    /// Copy the device histograms into `totals` and reset them to zero.
    fn drain_histograms(&self, totals: &mut [u64]) -> Result<(), String> {
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&self.hist, 0, &self.staging, 0, self.staging.size());
        encoder.clear_buffer(&self.hist, 0, None);
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        self.staging
            .map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = tx.send(result);
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU wait failed: {}", e))?;
        rx.recv()
            .map_err(|_| String::from("GPU readback callback never fired"))?
            .map_err(|e| format!("GPU histogram readback failed: {}", e))?;

        {
            let view = self
                .staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| format!("GPU histogram mapping failed: {}", e))?;
            for (total, chunk) in totals.iter_mut().zip(view.chunks_exact(4)) {
                *total += u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64;
            }
        }
        self.staging.unmap();
        Ok(())
    }
}

/// Valid lanes of a tile's last word. The CPU kernel's equivalent works on
/// 64-lane words; the GPU's are 32 lanes wide, so it needs its own.
fn last_word_mask(tile_count: u64) -> u32 {
    let rem = (tile_count & 31) as u32;
    if rem == 0 {
        !0u32
    } else {
        (1u32 << rem) - 1
    }
}

/// Tile size requested through [`TILE_ENV`].
fn tile_vectors_from_env() -> Result<Option<u64>, String> {
    let Some(raw) = std::env::var_os(TILE_ENV) else {
        return Ok(None);
    };
    let raw = raw.to_string_lossy().trim().to_string();
    let vectors: u64 = raw
        .parse()
        .map_err(|_| format!("{}='{}' is not a vector count", TILE_ENV, raw))?;
    if vectors == 0 {
        return Err(format!("{} must be greater than zero", TILE_ENV));
    }
    Ok(Some(vectors))
}

fn storage_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u32],
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (data.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes_of(data));
    buffer
}

fn binding(index: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding: index,
        resource: buffer.as_entire_binding(),
    }
}

/// Reinterpret a `u32` slice as bytes. `u32` has no padding and no invalid bit
/// patterns, and the destination is a plain byte buffer, so this is a pure
/// reinterpretation of the same allocation.
fn bytes_of(data: &[u32]) -> &[u8] {
    // SAFETY: `u32` is `Copy` with no padding; the result borrows `data` and is
    // 4× longer, which is exactly the size of the original allocation.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::parse_circuit;
    use crate::sim::chunk::simulate_chunk;

    /// Deterministic xorshift, so a failure is always reproducible.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// A random combinational circuit exercising every op, both polarities,
    /// multi-output nodes, repeated fanins and dead operands.
    fn random_circuit(rng: &mut Rng, n_pis: usize, n_levels: usize) -> String {
        let pis: Vec<u32> = (0..n_pis as u32).collect();
        // (signal id, output index, support) of everything already produced.
        let mut available: Vec<(u32, u32, Vec<u32>)> =
            pis.iter().map(|&p| (p, 0, vec![p])).collect();
        let mut nodes: Vec<String> = Vec::new();
        let mut next_id = n_pis as u32;

        for level in 1..=n_levels {
            let visible = available.len();
            let mut produced: Vec<(u32, u32, Vec<u32>)> = Vec::new();
            for _ in 0..1 + rng.below(3) {
                let n_fanin = 1 + rng.below(4);
                // Sampling with replacement is deliberate: two fanins wired to
                // the same signal must collapse into one joint bit.
                let picks: Vec<usize> = (0..n_fanin).map(|_| rng.below(visible)).collect();
                let fanin: Vec<String> = picks
                    .iter()
                    .map(|&i| format!("[{},{}]", available[i].0, available[i].1))
                    .collect();
                let mut support: Vec<u32> = picks
                    .iter()
                    .flat_map(|&i| available[i].2.iter().copied())
                    .collect();
                support.sort_unstable();
                support.dedup();

                let n_outputs = 1 + rng.below(3);
                let mut fanout: Vec<String> = Vec::new();
                for _ in 0..n_outputs {
                    let op = ["&", "|", "^", "M", "-"][rng.below(5)];
                    let n_lit = match op {
                        "-" => 1,
                        // Majority needs an odd literal count.
                        "M" => [1, 3, 5][rng.below(3)],
                        _ => 1 + rng.below(4),
                    };
                    let inputs: Vec<String> = (0..n_lit)
                        .map(|_| rng.below(n_fanin).to_string())
                        .collect();
                    let invert: Vec<String> =
                        (0..n_lit).map(|_| rng.below(2).to_string()).collect();
                    fanout.push(format!(
                        r#"{{"input":[{}],"invert":[{}],"op":"{}"}}"#,
                        inputs.join(","),
                        invert.join(","),
                        op
                    ));
                }

                nodes.push(format!(
                    r#"{{"id":{},"fanin":[{}],"fanout":[{}],"level":{},"suport":[{}]}}"#,
                    next_id,
                    fanin.join(","),
                    fanout.join(","),
                    level,
                    support
                        .iter()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ));
                for out in 0..n_outputs as u32 {
                    produced.push((next_id, out, support.clone()));
                }
                next_id += 1;
            }
            available.extend(produced);
        }

        format!(
            r#"{{"file_name":"random","pis":[{}],"pos":[{}],"nodes":[{}]}}"#,
            pis.iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(","),
            next_id - 1,
            nodes.join(",")
        )
    }

    /// Open a GPU or explain why the differential test cannot run. Machines
    /// without a usable adapter (CI containers, headless builders) skip rather
    /// than fail — the CPU backends are still covered by their own tests.
    fn simulator() -> Option<GpuSimulator> {
        match GpuSimulator::open() {
            Ok(sim) => Some(sim),
            Err(e) => {
                eprintln!("skipping GPU differential test: {}", e);
                None
            }
        }
    }

    #[test]
    fn gpu_matches_cpu_on_random_circuits() {
        let Some(gpu) = simulator() else { return };
        let mut rng = Rng(0x51ed_2701_a55a_9e13);

        for case in 0..24 {
            let n_pis = 3 + rng.below(6);
            let n_levels = 1 + rng.below(4);
            let json = random_circuit(&mut rng, n_pis, n_levels);
            let (circuit, _) = parse_circuit(&json)
                .unwrap_or_else(|e| panic!("generated circuit {} is invalid: {}\n{}", case, e, json));
            let count = 1u64 << n_pis;

            let want = simulate_chunk(&circuit, 0, count, count);
            let got = gpu.simulate(&circuit, 0, count).unwrap();
            assert_eq!(got, want, "case {} mismatch on circuit {}", case, json);
        }
    }

    #[test]
    fn gpu_matches_cpu_on_unaligned_ranges_and_tiles() {
        let Some(mut gpu) = simulator() else { return };
        let mut rng = Rng(0x0bad_c0de_1234_5678);
        // 12 PIs = 4096 vectors, so a 100-vector tile forces a multi-tile sweep
        // with partial words at both ends.
        let json = random_circuit(&mut rng, 12, 4);
        let (circuit, _) = parse_circuit(&json).unwrap();

        for &(start, count) in &[
            (0u64, 4096u64),
            (0, 31),
            (5, 37),
            (63, 1),
            (1000, 3096),
            (4095, 1),
        ] {
            let want = simulate_chunk(&circuit, start, count, count);
            for tile in [None, Some(32), Some(100), Some(1024)] {
                gpu.set_tile_vectors(tile);
                let got = gpu.simulate(&circuit, start, count).unwrap();
                assert_eq!(
                    got, want,
                    "range [{}, {}+{}) with tile {:?} diverged",
                    start, start, count, tile
                );
            }
        }
    }

    #[test]
    fn gpu_matches_cpu_for_pi_indices_past_32_bits() {
        // The PI word generator splits at 32 bits; a circuit reading high PIs
        // over a far-away range is the only thing that exercises that branch.
        let Some(gpu) = simulator() else { return };
        let node = |id: u32, a: u32, b: u32, level: u32| {
            format!(
                r#"{{"id":{},"fanin":[[{},0],[{},0]],"fanout":[{{"input":[0,1],"invert":[0,1],"op":"^"}},{{"input":[0,1],"invert":[0,0],"op":"&"}}],"level":{},"suport":[{},{}]}}"#,
                id,
                a,
                b,
                level,
                a.min(b),
                a.max(b)
            )
        };
        let pis: Vec<String> = (0..40u32).map(|i| i.to_string()).collect();
        let json = format!(
            r#"{{"file_name":"wide","pis":[{}],"pos":[100],"nodes":[{},{},{}]}}"#,
            pis.join(","),
            node(100, 0, 39, 1),
            node(101, 5, 31, 1),
            node(102, 32, 33, 1),
        );
        let (circuit, _) = parse_circuit(&json).unwrap();

        for &(start, count) in &[
            (0u64, 1000u64),
            (1u64 << 35, 500),
            ((1u64 << 39) - 250, 500),
            ((1u64 << 32) - 40, 80),
        ] {
            let want = simulate_chunk(&circuit, start, count, count);
            let got = gpu.simulate(&circuit, start, count).unwrap();
            assert_eq!(got, want, "range [{}, {}+{}) diverged", start, start, count);
        }
    }

    #[test]
    fn gpu_matches_full_mode_on_the_half_adder() {
        // The circuit worked out by hand in the README, as an end-to-end anchor
        // against a backend that is not chunk mode.
        let Some(gpu) = simulator() else { return };
        let json = r#"{"file_name":"half_adder","pis":[0,1],"pos":[5,6],"nodes":[
            {"id":2,"fanin":[[0,0],[1,0]],"fanout":[{"input":[0,1],"invert":[0,0],"op":"&"}],"level":1,"suport":[0,1]},
            {"id":3,"fanin":[[0,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,1],"op":"&"}],"level":2,"suport":[0,1]},
            {"id":4,"fanin":[[1,0],[2,0]],"fanout":[{"input":[0,1],"invert":[0,1],"op":"&"}],"level":2,"suport":[0,1]},
            {"id":5,"fanin":[[3,0],[4,0]],"fanout":[{"input":[0,1],"invert":[1,1],"op":"&"}],"level":3,"suport":[0,1]},
            {"id":6,"fanin":[[4,0],[1,0]],"fanout":[{"input":[0,1],"invert":[1,0],"op":"&"}],"level":3,"suport":[0,1]}
        ]}"#;
        let (circuit, _) = parse_circuit(json).unwrap();
        let got = gpu.simulate(&circuit, 0, 4).unwrap();

        assert_eq!(got, crate::sim::full::process_circuit(&circuit));
        assert_eq!(got[0].input_joint, vec![1, 1, 1, 1]);
        assert_eq!(got[0].output_joint, vec![3, 1]);
        assert_eq!(got[1].input_joint, vec![2, 0, 1, 1]);
        assert!((crate::stats::total_entropy(&got) - 3.754888).abs() < 1e-6);
    }
}
