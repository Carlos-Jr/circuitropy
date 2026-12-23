//! Objetivo: descobrir a placa de video disponivel e quanta memoria ela oferece.
//! Entradas: adaptadores wgpu enumerados em tempo de execucao e sondas do sistema operacional.
//! Saidas: `GpuContext` com device/queue prontos e `GpuInfo` descrevendo a placa escolhida.

use std::fmt;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::BYTES_PER_BLOCK;
use crate::host_memory;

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
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub vendor: u32,
    pub device: u32,
    /// Total memory of the device, when the platform can report it.
    pub total_memory: Option<u64>,
    /// Memory not currently allocated by other clients, when reportable.
    pub free_memory: Option<u64>,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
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
            // so it cannot reach past 4 Gi elements however large the device is.
            .min(u64::from(u32::MAX) * BYTES_PER_BLOCK);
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
        match self.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        }
    }

    /// False for a software rasterizer, which runs the kernel on the host CPU.
    pub fn is_hardware(&self) -> bool {
        self.device_type != wgpu::DeviceType::Cpu
    }
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{} · {:?} · {}]",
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
        device_type: info.device_type,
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
        max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
    }
}

/// Backends in the order they are tried. GL is a compatibility fallback that
/// only repeats the adapters Vulkan, Metal or DX12 already expose, and bringing
/// it up is slow, so it is left alone when the first group has a GPU.
const BACKEND_GROUPS: [wgpu::Backends; 2] =
    [wgpu::Backends::PRIMARY, wgpu::Backends::SECONDARY];

/// Tells the Vulkan loader which driver manifests to load, as comma-separated
/// globs on their file names. Loaders too old to know it ignore it.
const LOADER_SELECT_ENV: &str = "VK_LOADER_DRIVERS_SELECT";

/// Loader variables that already choose the drivers. When the user set any of
/// them their choice stands and nothing is filtered here.
const LOADER_USER_ENVS: [&str; 5] = [
    LOADER_SELECT_ENV,
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "VK_ADD_DRIVER_FILES",
];

/// Held while an instance is created, so that no thread sees the loader filter
/// another one set for itself.
static INSTANCE_LOCK: Mutex<()> = Mutex::new(());

fn lock_instance() -> MutexGuard<'static, ()> {
    INSTANCE_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Manifest globs for the drivers of the cards in this machine. The loader
/// otherwise loads the driver of every vendor installed, which is a good part
/// of the cost of opening the GPU. `None` when unsure, so nothing is hidden.
fn driver_filter() -> Option<String> {
    {
        let _lock = lock_instance();
        if LOADER_USER_ENVS
            .iter()
            .any(|v| std::env::var_os(v).is_some())
        {
            return None;
        }
    }
    let drivers = present_drivers()?;
    globs_for(drivers.iter().map(String::as_str))
}

/// Kernel driver of every display device, or `None` if any cannot be told.
///
/// Both views are needed: a headless NVIDIA card has no DRM node unless
/// nvidia-drm is loaded, and a GPU that is not on PCI only shows up in DRM.
fn present_drivers() -> Option<Vec<String>> {
    let mut drivers = Vec::new();
    for entry in std::fs::read_dir("/sys/bus/pci/devices").ok()? {
        let device = entry.ok()?.path();
        let class = std::fs::read_to_string(device.join("class")).ok()?;
        if class.starts_with("0x03") {
            drivers.push(driver_name(&device)?);
        }
    }
    for entry in std::fs::read_dir("/sys/class/drm").ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        if is_card_node(&name.to_string_lossy()) {
            drivers.push(driver_name(&entry.path().join("device"))?);
        }
    }
    Some(drivers)
}

fn driver_name(device: &Path) -> Option<String> {
    let link = std::fs::read_link(device.join("driver")).ok()?;
    Some(link.file_name()?.to_str()?.to_string())
}

/// `card0` is a card; `card0-DP-1` is one of its connectors.
fn is_card_node(name: &str) -> bool {
    name.starts_with("card") && !name.contains('-')
}

/// Manifest globs covering these kernel drivers. `None` when there are none or
/// any of them is not known.
fn globs_for<'a>(drivers: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let mut globs: Vec<&str> = Vec::new();
    for driver in drivers {
        let glob = match driver {
            // Mesa RADV, AMDVLK and AMDGPU-PRO.
            "amdgpu" => "radeon*,amd*",
            "i915" | "xe" => "intel*",
            "nvidia" => "nvidia*",
            "nouveau" => "nouveau*",
            _ => return None,
        };
        if !globs.contains(&glob) {
            globs.push(glob);
        }
    }
    (!globs.is_empty()).then(|| globs.join(","))
}

/// The loader filter, in the environment for as long as this value lives.
struct DriverFilter;

impl DriverFilter {
    fn set(globs: &str) -> Self {
        std::env::set_var(LOADER_SELECT_ENV, globs);
        Self
    }
}

impl Drop for DriverFilter {
    fn drop(&mut self) {
        std::env::remove_var(LOADER_SELECT_ENV);
    }
}

fn adapters(backends: wgpu::Backends, filter: Option<&str>) -> Vec<wgpu::Adapter> {
    // Declared in this order so the filter is removed before the lock is freed.
    let _lock = lock_instance();
    let _filter = filter.map(DriverFilter::set);
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    descriptor.backends &= backends;
    let instance = wgpu::Instance::new(descriptor);
    pollster::block_on(instance.enumerate_adapters(backends))
}

/// Every adapter wgpu can reach, best candidate first.
pub fn enumerate() -> Vec<GpuInfo> {
    let mut found: Vec<GpuInfo> = adapters(wgpu::Backends::all(), None)
        .iter()
        .map(describe)
        .collect();
    found.sort_by_key(GpuInfo::rank);
    found
}

/// The best adapter of `backends` whose name contains `needle`. The names of
/// the others are added to `rejected`.
fn best_adapter(
    backends: wgpu::Backends,
    filter: Option<&str>,
    needle: Option<&str>,
    rejected: &mut Vec<String>,
) -> Option<(GpuInfo, wgpu::Adapter)> {
    let mut candidates: Vec<(GpuInfo, wgpu::Adapter)> = Vec::new();
    for adapter in adapters(backends, filter) {
        let info = describe(&adapter);
        match needle {
            Some(needle) if !info.name.to_lowercase().contains(needle) => rejected.push(info.name),
            _ => candidates.push((info, adapter)),
        }
    }
    candidates.into_iter().min_by_key(|(info, _)| info.rank())
}

/// The best adapter available, or the best one whose name contains
/// `CIRCUIT_SIM_GPU_DEVICE`. A software rasterizer is only picked when no
/// hardware adapter qualifies.
fn select_adapter() -> Result<(GpuInfo, wgpu::Adapter), String> {
    let wanted = std::env::var(DEVICE_ENV).ok().filter(|s| !s.is_empty());
    let needle = wanted.as_ref().map(|name| name.to_lowercase());

    // First with only the drivers of the cards present, which opens sooner.
    // A hardware match found this way is taken as is; anything else is left to
    // the unfiltered search.
    if let Some(filter) = driver_filter() {
        let found = best_adapter(
            wgpu::Backends::PRIMARY,
            Some(&filter),
            needle.as_deref(),
            &mut Vec::new(),
        );
        if let Some(best) = found.filter(|(info, _)| info.is_hardware()) {
            return Ok(best);
        }
    }

    let mut rejected: Vec<String> = Vec::new();
    let mut software = None;
    for backends in BACKEND_GROUPS {
        if let Some(best) = best_adapter(backends, None, needle.as_deref(), &mut rejected) {
            if best.0.is_hardware() {
                return Ok(best);
            }
            software.get_or_insert(best);
        }
    }

    software.ok_or_else(|| match wanted {
        Some(want) if !rejected.is_empty() => format!(
            "{}='{}' matches no adapter. Available: {}",
            DEVICE_ENV,
            want,
            rejected.join(", ")
        ),
        _ => String::from(
            "No GPU adapter found. wgpu could not reach a Vulkan, Metal, DX12 or GL device; \
             check that a GPU driver is installed.",
        ),
    })
}

/// Open the adapter chosen by [`select_adapter`].
pub fn open() -> Result<GpuContext, String> {
    let (info, adapter) = select_adapter()?;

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
            (host_memory::total_bytes(), host_memory::available_bytes())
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
        // Only the card nodes carry a `device` link.
        if !is_card_node(&name) {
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

#[cfg(test)]
mod tests {
    use super::globs_for;

    #[test]
    fn driver_globs_cover_every_card_present() {
        assert_eq!(globs_for(["amdgpu"]).as_deref(), Some("radeon*,amd*"));
        assert_eq!(
            globs_for(["amdgpu", "nvidia"]).as_deref(),
            Some("radeon*,amd*,nvidia*")
        );
        assert_eq!(globs_for(["i915", "xe", "i915"]).as_deref(), Some("intel*"));
        assert_eq!(globs_for(["nouveau"]).as_deref(), Some("nouveau*"));
    }

    #[test]
    fn nothing_is_filtered_when_unsure() {
        assert_eq!(globs_for(["amdgpu", "vfio-pci"]), None);
        assert_eq!(globs_for([]), None);
    }
}
