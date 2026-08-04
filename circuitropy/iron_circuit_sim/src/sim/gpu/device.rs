//! Objetivo: descobrir a placa de video disponivel e quanta memoria ela oferece.
//! Entradas: adaptadores wgpu enumerados em tempo de execucao e sondas do sistema operacional.
//! Saidas: `GpuContext` com device/queue prontos e `GpuInfo` descrevendo a placa escolhida.

use std::fmt;

/// Environment variable that pins the adapter selection to an adapter whose
/// name contains the given (case-insensitive) substring.
pub const DEVICE_ENV: &str = "CIRCUIT_SIM_GPU_DEVICE";

/// Fraction of the memory the device reports as free that the simulator is
/// willing to fill with signal storage. The rest is left for the driver, the
/// desktop compositor and the histogram/program buffers.
const MEMORY_BUDGET_NUMERATOR: u64 = 3;
const MEMORY_BUDGET_DENOMINATOR: u64 = 4;

/// What was found about one adapter. Cheap to build: no device is created.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub vendor: u32,
    pub device: u32,
    /// Total memory of the device, when the platform can report it.
    pub total_memory: Option<u64>,
    /// Memory not currently allocated by other clients, when reportable.
    pub free_memory: Option<u64>,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_workgroups_per_dimension: u32,
}

impl GpuInfo {
    /// Bytes the simulator is allowed to hand to a single storage buffer.
    ///
    /// A binding can never exceed the two wgpu limits, so those are hard caps.
    /// The memory probe only ever lowers the budget further; when the platform
    /// cannot report memory the wgpu limits stand on their own, which is the
    /// conservative choice (they are usually well below total VRAM).
    pub fn signal_budget_bytes(&self) -> u64 {
        let mut budget = self
            .max_buffer_size
            .min(self.max_storage_buffer_binding_size)
            // The kernel addresses the signal buffer with a u32 element index,
            // so it cannot reach past 4 Gi words however large the device is.
            .min(u32::MAX as u64 * 4);
        if let Some(free) = self.free_memory {
            let share = free / MEMORY_BUDGET_DENOMINATOR * MEMORY_BUDGET_NUMERATOR;
            budget = budget.min(share);
        }
        budget
    }

    /// Rank used to pick a device automatically: a discrete GPU beats an
    /// integrated one, and a software rasterizer is the last resort (it is
    /// slower than this crate's own CPU backend).
    fn rank(&self) -> u8 {
        match self.device_type.as_str() {
            "DiscreteGpu" => 0,
            "IntegratedGpu" => 1,
            "VirtualGpu" => 2,
            "Other" => 3,
            _ => 4,
        }
    }
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{} · {} · {}]",
            self.name, self.backend, self.device_type, self.driver
        )?;
        match (self.total_memory, self.free_memory) {
            (Some(total), Some(free)) => write!(
                f,
                ", memory {} free of {}",
                crate::api::format_bytes(free as u128),
                crate::api::format_bytes(total as u128)
            )?,
            (Some(total), None) => {
                write!(f, ", memory {}", crate::api::format_bytes(total as u128))?
            }
            _ => write!(f, ", memory unreported")?,
        }
        write!(
            f,
            ", max buffer {}",
            crate::api::format_bytes(self.max_buffer_size as u128)
        )
    }
}

/// An opened GPU: adapter description plus the device/queue pair used to
/// submit work. Dropping it releases the device.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: GpuInfo,
}

fn describe(adapter: &wgpu::Adapter) -> GpuInfo {
    let info = adapter.get_info();
    let limits = adapter.limits();
    let (total_memory, free_memory) = probe_memory(&info);
    GpuInfo {
        name: info.name.clone(),
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: if info.driver_info.is_empty() {
            info.driver.clone()
        } else {
            format!("{} {}", info.driver, info.driver_info)
        },
        vendor: info.vendor,
        device: info.device,
        total_memory,
        free_memory,
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
    }
}

fn new_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// Every adapter wgpu can reach, best candidate first.
pub fn enumerate() -> Vec<GpuInfo> {
    let instance = new_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    let mut found: Vec<GpuInfo> = adapters.iter().map(describe).collect();
    found.sort_by_key(|g| g.rank());
    found
}

/// Open the best available adapter, or the one named by `CIRCUIT_SIM_GPU_DEVICE`.
pub fn open() -> Result<GpuContext, String> {
    let instance = new_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        return Err(String::from(
            "No GPU adapter found. wgpu could not reach a Vulkan, Metal, DX12 or GL device; \
             check that a GPU driver is installed.",
        ));
    }

    let wanted = std::env::var(DEVICE_ENV).ok().filter(|s| !s.is_empty());
    let mut candidates: Vec<(GpuInfo, &wgpu::Adapter)> =
        adapters.iter().map(|a| (describe(a), a)).collect();
    if let Some(ref want) = wanted {
        let needle = want.to_lowercase();
        candidates.retain(|(info, _)| info.name.to_lowercase().contains(&needle));
        if candidates.is_empty() {
            let names: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
            return Err(format!(
                "{}='{}' matches no adapter. Available: {}",
                DEVICE_ENV,
                want,
                names.join(", ")
            ));
        }
    }
    candidates.sort_by_key(|(info, _)| info.rank());

    let (info, adapter) = candidates.into_iter().next().expect("candidates non-empty");

    // Ask for exactly what the adapter offers: the wgpu defaults cap storage
    // buffers at 128 MiB, which would force needlessly small tiles.
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("circuit_sim"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|e| format!("Could not open GPU device '{}': {}", info.name, e))?;

    // Turn validation/OOM errors into a process-visible message instead of a
    // silent wrong result; the simulation itself checks its own invariants.
    device.on_uncaptured_error(std::sync::Arc::new(|e| {
        eprintln!("  GPU error: {}", e);
    }));

    Ok(GpuContext {
        device,
        queue,
        info,
    })
}

/// Ask the operating system how much memory the adapter has, as (total, free).
///
/// wgpu exposes no memory query, so this is a best-effort platform probe: the
/// amdgpu/i915 DRM nodes on Linux, `nvidia-smi` for the proprietary NVIDIA
/// stack, and host RAM for devices that have none of their own. Returning
/// `None` is always safe — the caller then sizes tiles from the wgpu limits
/// alone.
fn probe_memory(info: &wgpu::AdapterInfo) -> (Option<u64>, Option<u64>) {
    if let Some(pair) = probe_drm_vram(info.vendor, info.device) {
        return (Some(pair.0), Some(pair.1));
    }
    if info.vendor == VENDOR_NVIDIA {
        if let Some(pair) = probe_nvidia_smi() {
            return (Some(pair.0), Some(pair.1));
        }
    }
    match info.device_type {
        // Integrated parts and software rasterizers carve their working set out
        // of host RAM, so that is the honest number to budget against.
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu => {
            (host_memory_total(), host_memory_available())
        }
        _ => (None, None),
    }
}

const VENDOR_NVIDIA: u32 = 0x10de;

/// amdgpu (and other DRM drivers that implement it) expose VRAM accounting
/// under the card's sysfs node. The card is matched to the adapter by its PCI
/// vendor/device ids, so a multi-GPU box reports the right one.
fn probe_drm_vram(vendor: u32, device: u32) -> Option<(u64, u64)> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Only the card nodes carry a `device` link; skip connectors (card0-DP-1).
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        if read_hex_id(&dev_dir.join("vendor")) != Some(vendor)
            || read_hex_id(&dev_dir.join("device")) != Some(device)
        {
            continue;
        }
        let total = read_u64(&dev_dir.join("mem_info_vram_total"))?;
        let used = read_u64(&dev_dir.join("mem_info_vram_used")).unwrap_or(0);
        return Some((total, total.saturating_sub(used)));
    }
    None
}

fn read_hex_id(path: &std::path::Path) -> Option<u32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let raw = raw.trim();
    let hex = raw.strip_prefix("0x").unwrap_or(raw);
    u32::from_str_radix(hex, 16).ok()
}

fn read_u64(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn probe_nvidia_smi() -> Option<(u64, u64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let (total, used) = line.split_once(',')?;
    let total: u64 = total.trim().parse::<u64>().ok()? * 1024 * 1024;
    let used: u64 = used.trim().parse::<u64>().ok()? * 1024 * 1024;
    Some((total, total.saturating_sub(used)))
}

fn meminfo_field(field: &str) -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn host_memory_total() -> Option<u64> {
    meminfo_field("MemTotal:")
}

fn host_memory_available() -> Option<u64> {
    meminfo_field("MemAvailable:")
}
