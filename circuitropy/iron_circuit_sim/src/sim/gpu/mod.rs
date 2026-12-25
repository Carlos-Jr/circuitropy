//! Objetivo: executar a simulacao inteira na placa de video, em paralelo por bloco de 128 vetores.
//! Entradas: `Circuit` parseado e a faixa `[start, start + count)` da tabela-verdade.
//! Saidas: `Vec<NodeResult>` identico ao produzido pelos modos CPU, ordenado por gate_id.
//!
//! # Como o paralelismo e organizado
//!
//! O kernel bit-paralelo da CPU ja processa 64 vetores por palavra, e cada
//! palavra e independente das outras: todo operador (`&`, `|`, `^`, maioria,
//! inversao) atua bit a bit. A GPU explora exatamente essa independencia — uma
//! invocacao por bloco de 128 vetores (quatro palavras de 32 bits), o circuito
//! inteiro rodado sequencialmente dentro dela, sem barreira alguma entre gates.
//! Onde a CPU tem dezenas de threads, a GPU tem dezenas de milhares.
//!
//! A faixa pedida e cortada em *tiles* pequenos o bastante para a cache da
//! placa e para a memoria que ela informa ter livre; os histogramas se acumulam
//! na GPU entre tiles e sao trazidos para a CPU antes que qualquer contador de
//! 32 bits possa estourar.

pub mod device;
pub mod program;
pub mod shader;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

pub use device::{GpuContext, GpuInfo};

use crate::api::format_bytes;
use crate::circuit::Circuit;
use crate::sim::shared::NodeResult;

/// Vectors one GPU invocation simulates at once: a `vec4<u32>` block. WGSL has
/// no 64-bit integer in its core feature set, hence four 32-lane words where
/// the CPU kernel uses 64-lane ones.
const VECTORS_PER_BLOCK: u64 = 32 * shader::WORDS_PER_BLOCK as u64;

/// Storage of one block of one signal.
const BYTES_PER_BLOCK: u64 = 4 * shader::WORDS_PER_BLOCK as u64;

/// Cap on the blocks of a single tile. `run_block` computes the block's first
/// vector as `w * 128` in 32-bit arithmetic, so `w` must stay below 2^25; the
/// cap also bounds a tile at 2^31 vectors, keeping every u32 histogram bin
/// below its overflow point within one accumulation window.
const MAX_TILE_BLOCKS: u64 = 1 << 24;

/// Vectors that may accumulate into the device-side u32 histograms before they
/// are drained into the host's u64 accumulators. A bin can never count more
/// than one vector each, so staying at or below `u32::MAX` cannot wrap.
const MAX_VECTORS_PER_FLUSH: u64 = u32::MAX as u64;

/// Vectors per tile unless [`TILE_ENV`] says otherwise. A tile this size keeps
/// tens of thousands of invocations busy; larger ones only spill the signals
/// out of the card's cache.
const DEFAULT_TILE_VECTORS: u64 = 1 << 22;

/// Tiles queued on the device before the host waits for the oldest one, so that
/// a long sweep reports real progress and does not pile up command buffers.
const MAX_TILES_IN_FLIGHT: usize = 4;

/// Overrides the tile size, in vectors. The memory the device reports still
/// caps it.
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
/// Runs on the device returned by [`shared`], so only the first call of the
/// process pays for opening it.
pub fn simulate_gpu(circuit: &Circuit, start: u64, count: u64) -> Result<Vec<NodeResult>, String> {
    if let Some(message) = crate::api::chunk_range_error(circuit.pis.len(), start, count) {
        return Err(message);
    }
    if let Some(reason) = program::unsupported(circuit) {
        return Err(reason);
    }
    let result = shared()?.simulate(circuit, start, count);
    if result.is_err() {
        // The device may have been lost; the next call opens a new one.
        *lock_shared() = SharedDevice::Closed;
    }
    result
}

/// The GPU this process keeps open between simulations.
enum SharedDevice {
    Closed,
    Open(Arc<GpuSimulator>),
    Unavailable(String),
}

static SHARED_DEVICE: Mutex<SharedDevice> = Mutex::new(SharedDevice::Closed);

fn lock_shared() -> std::sync::MutexGuard<'static, SharedDevice> {
    SHARED_DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The process-wide simulator, opened on first use. A failure to open is
/// remembered too, so machines without a GPU probe for one only once.
pub fn shared() -> Result<Arc<GpuSimulator>, String> {
    let mut device = lock_shared();
    if let SharedDevice::Closed = *device {
        *device = match GpuSimulator::open() {
            Ok(gpu) => SharedDevice::Open(Arc::new(gpu)),
            Err(e) => SharedDevice::Unavailable(e),
        };
    }
    match &*device {
        SharedDevice::Open(gpu) => Ok(Arc::clone(gpu)),
        SharedDevice::Unavailable(e) => Err(e.clone()),
        SharedDevice::Closed => unreachable!("the device was just opened"),
    }
}

/// Run `work` while the [`shared`] device opens on another thread, for callers
/// that will need the device whatever `work` yields.
///
/// The thread is joined before returning, so the process cannot exit in the
/// middle of a driver load. A failure to open is left for [`shared`] to report.
pub fn open_during<T>(work: impl FnOnce() -> T) -> T {
    let closed = matches!(*lock_shared(), SharedDevice::Closed);
    if !closed {
        return work();
    }
    std::thread::scope(|scope| {
        let opening = scope.spawn(|| {
            let _ = shared();
        });
        let done = work();
        // A panic while opening resurfaces when the simulation calls `shared`,
        // where the server catches it.
        let _ = opening.join();
        done
    })
}

/// Whether [`shared`] would return without opening a device.
pub fn is_open() -> bool {
    matches!(*lock_shared(), SharedDevice::Open(_))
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

    /// Set the vectors held on the device at once. `None` restores the default.
    pub fn set_tile_vectors(&mut self, tile_vectors: Option<u64>) {
        self.tile_vectors = tile_vectors;
    }

    pub fn simulate(
        &self,
        circuit: &Circuit,
        start: u64,
        count: u64,
    ) -> Result<Vec<NodeResult>, String> {
        if let Some(message) = crate::api::chunk_range_error(circuit.pis.len(), start, count) {
            return Err(message);
        }
        if circuit.gates.is_empty() {
            return Ok(Vec::new());
        }

        let program = program::compile(circuit)?;
        let run = GpuRun::new(&self.ctx, &program, count, self.tile_vectors)?;
        let counts = run.execute(start, count)?;

        // The kernel only counts joint *input* patterns; the output histogram
        // is derived from them, same as chunk mode.
        let mut results = Vec::with_capacity(program.gate_ids.len());
        for (gate_id, &offset) in program.gate_ids.iter().zip(&program.hist_offsets) {
            let gate = &circuit.gates[gate_id];
            let offset = offset as usize;
            let input_joint = counts[offset..offset + (1usize << gate.input_map.len())].to_vec();
            // Every vector lands in exactly one pattern. A sum that is off means
            // the device dropped work, and no result is better than a wrong one.
            let counted: u64 = input_joint.iter().sum();
            if counted != count {
                return Err(format!(
                    "GPU returned inconsistent counts: gate {} saw {} of {} vectors",
                    gate_id, counted, count
                ));
            }
            results.push(NodeResult::from_input_joint(gate, count, input_joint));
        }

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
    tile_blocks: u64,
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

        let bytes_per_block = (program.n_slots as u64) * BYTES_PER_BLOCK;
        let budget = info.signal_budget_bytes();
        // Blocks past the device's dispatch limit are picked up by the kernel's
        // grid-stride loop, so they do not bound the tile size.
        let tile_blocks = tile_vectors
            .unwrap_or(DEFAULT_TILE_VECTORS)
            .div_ceil(VECTORS_PER_BLOCK)
            .min(budget / bytes_per_block)
            .min(MAX_TILE_BLOCKS)
            .min(count.div_ceil(VECTORS_PER_BLOCK));
        if tile_blocks == 0 {
            return Err(format!(
                "One 128-vector block needs {} of signal storage on the GPU, above the {} budget \
                 available; this circuit's peak live signal count ({}) is too high for this device.",
                format_bytes(bytes_per_block as u128),
                format_bytes(budget as u128),
                program.n_slots
            ));
        }
        let source = shader::generate(program);

        let memory_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        // A failure in the backend's compiler is not a validation error.
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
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
        let internal = pollster::block_on(internal_scope.pop());
        let invalid = pollster::block_on(scope.pop());
        if let Some(error) = internal.or(invalid) {
            drop(pollster::block_on(memory_scope.pop()));
            return Err(format!("GPU kernel rejected by the driver: {}", error));
        }

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 48,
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
            size: tile_blocks * bytes_per_block,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hist_bytes = u64::from(program.total_bins) * 4;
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

        if let Some(error) = pollster::block_on(memory_scope.pop()) {
            return Err(format!("Not enough memory on the GPU: {}", error));
        }

        eprintln!(
            "  GPU plan: {} gates, {} signal slots, {} histogram bins, tile {} vectors \
             ({} of signal storage)",
            program.gate_ids.len(),
            program.n_slots,
            program.total_bins,
            tile_blocks * VECTORS_PER_BLOCK,
            format_bytes((tile_blocks * bytes_per_block) as u128),
        );

        Ok(Self {
            ctx,
            program,
            pipeline,
            bind_group,
            params,
            hist,
            staging,
            tile_blocks,
        })
    }

    /// Sweep the range tile by tile, returning the merged u64 bin counts.
    fn execute(&self, start: u64, count: u64) -> Result<Vec<u64>, String> {
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        let mut totals = vec![0u64; self.program.total_bins as usize];
        let tile_vectors = self.tile_blocks * VECTORS_PER_BLOCK;
        let n_tiles = count.div_ceil(tile_vectors);
        eprintln!(
            "  GPU sweep [{}, {}+{}) in {} tile(s)",
            start, start, count, n_tiles
        );

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t0 = Instant::now();
        let progress_step = (n_tiles / 20).max(1);
        let mut pending_vectors = 0u64;
        let mut in_flight = VecDeque::with_capacity(MAX_TILES_IN_FLIGHT + 1);

        for tile in 0..n_tiles {
            let offset = tile * tile_vectors;
            let tile_count = tile_vectors.min(count - offset);
            let base = start.wrapping_add(offset);
            let n_blocks = tile_count.div_ceil(VECTORS_PER_BLOCK);

            // Mirrors the WGSL `Params` struct, tail padding included.
            let mask = last_block_mask(tile_count);
            let params = [
                mask[0],
                mask[1],
                mask[2],
                mask[3],
                n_blocks as u32,
                base as u32,
                (base >> 32) as u32,
                (self.program.pi_desc.len() / 2) as u32,
                self.program.code.len() as u32,
                0,
                0,
                0,
            ];
            queue.write_buffer(&self.params, 0, bytes_of(&params));

            let groups = n_blocks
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
            in_flight.push_back(queue.submit(Some(encoder.finish())));
            if in_flight.len() > MAX_TILES_IN_FLIGHT {
                device
                    .poll(wgpu::PollType::Wait {
                        submission_index: in_flight.pop_front(),
                        timeout: None,
                    })
                    .map_err(|e| format!("GPU wait failed: {}", e))?;
            }

            pending_vectors += tile_count;
            let done = tile + 1;
            // Device bins are u32; drain them before they can wrap.
            if pending_vectors + tile_vectors > MAX_VECTORS_PER_FLUSH || done == n_tiles {
                self.drain_histograms(&mut totals)?;
                pending_vectors = 0;
            }
            if n_tiles > 1 && done.is_multiple_of(progress_step) {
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
            for (total, &bin) in totals.iter_mut().zip(view.as_chunks::<4>().0) {
                *total += u64::from(u32::from_le_bytes(bin));
            }
        }
        self.staging.unmap();
        Ok(())
    }
}

/// Valid lanes of a tile's last block, one mask per 32-bit word. Words wholly
/// past the end of the tile are zero, so nothing they hold is ever counted.
fn last_block_mask(tile_count: u64) -> [u32; shader::WORDS_PER_BLOCK as usize] {
    let valid = match tile_count % VECTORS_PER_BLOCK {
        0 => VECTORS_PER_BLOCK,
        rem => rem,
    };
    std::array::from_fn(|word| {
        let in_word = valid.saturating_sub(32 * word as u64).min(32);
        ((1u64 << in_word) - 1) as u32
    })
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
    use std::sync::MutexGuard;

    /// Held by every test that opens a device: several devices opened and
    /// dropped at once crash Microsoft's software adapter on DX12.
    static ONE_DEVICE: Mutex<()> = Mutex::new(());

    fn lock_device() -> MutexGuard<'static, ()> {
        ONE_DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
    }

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
    /// With `CIRCUIT_SIM_REQUIRE_GPU` set, a missing adapter fails the test
    /// instead, so a run that is meant to cover the GPU cannot pass without it.
    ///
    /// Bind the guard first, so that the device is dropped before it.
    fn simulator() -> Option<(MutexGuard<'static, ()>, GpuSimulator)> {
        let guard = lock_device();
        match GpuSimulator::open() {
            Ok(sim) => Some((guard, sim)),
            Err(e) => {
                if std::env::var_os("CIRCUIT_SIM_REQUIRE_GPU").is_some() {
                    panic!("CIRCUIT_SIM_REQUIRE_GPU is set but no GPU opened: {}", e);
                }
                eprintln!("skipping GPU differential test: {}", e);
                None
            }
        }
    }

    #[test]
    fn open_during_returns_what_the_work_yields() {
        let _guard = lock_device();
        assert_eq!(open_during(|| 42), 42);
        // The second call finds the device settled and spawns nothing.
        assert_eq!(open_during(|| "again"), "again");
        // Do not leave the shared device open next to the other tests' ones.
        *lock_shared() = SharedDevice::Closed;
    }

    #[test]
    fn gpu_matches_cpu_on_random_circuits() {
        let Some((_guard, gpu)) = simulator() else { return };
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
        let Some((_guard, mut gpu)) = simulator() else { return };
        let mut rng = Rng(0x0bad_c0de_1234_5678);
        // 12 PIs = 4096 vectors, so a 300-vector tile (3 blocks) forces a
        // multi-tile sweep ending in a partial block.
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
            for tile in [None, Some(1), Some(300), Some(1024)] {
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
        let Some((_guard, gpu)) = simulator() else { return };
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
    fn gpu_matches_cpu_for_every_joint_width() {
        // The kernel is generated per width: each tree size, then the wide path.
        let Some((_guard, gpu)) = simulator() else { return };
        let pis: Vec<String> = (0..9u32).map(|i| i.to_string()).collect();

        for k in 0..=8u32 {
            // `x & ~x` reads nothing, one literal is an inverter.
            let (fanin, literals, invert) = match k {
                0 => (vec![0], vec![0, 0], vec![0, 1]),
                1 => (vec![0], vec![0], vec![1]),
                _ => ((0..k).collect(), (0..k).collect(), vec![0; k as usize]),
            };
            let op = if k == 1 { "-" } else { "&" };
            let wires: Vec<[u32; 2]> = fanin.iter().map(|&pi: &u32| [pi, 0]).collect();
            let json = format!(
                r#"{{"file_name":"width","pis":[{}],"pos":[100],"nodes":[{{"id":100,"fanin":{:?},"fanout":[{{"input":{:?},"invert":{:?},"op":"{}"}}],"level":1,"suport":{:?}}}]}}"#,
                pis.join(","),
                wires,
                literals,
                invert,
                op,
                fanin
            );
            let (circuit, _) = parse_circuit(&json).unwrap();
            assert_eq!(program::compile(&circuit).unwrap().max_joint_inputs, k);

            let want = simulate_chunk(&circuit, 0, 512, 512);
            let got = gpu.simulate(&circuit, 0, 512).unwrap();
            assert_eq!(got, want, "joint width {} diverged", k);
        }
    }

    #[test]
    fn gpu_matches_full_mode_on_the_half_adder() {
        // The circuit worked out by hand in the README, as an end-to-end anchor
        // against a backend that is not chunk mode.
        let Some((_guard, gpu)) = simulator() else { return };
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
#[test]
fn public_gpu_api_rejects_out_of_range_work_before_opening_device() {
    let (circuit, _) =
        crate::circuit::parse_circuit(r#"{"file_name":"range","pis":[0,1],"pos":[],"nodes":[]}"#)
            .unwrap();
    for (start, count) in [(0, 0), (0, 5), (4, 1)] {
        assert!(simulate_gpu(&circuit, start, count).is_err());
    }
}
