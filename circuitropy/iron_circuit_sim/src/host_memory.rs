//! Objetivo: consultar a memoria RAM do host.
//! Entradas: `/proc/meminfo`.
//! Saidas: bytes totais e disponiveis, ou `None` fora do Linux.

/// Memory the kernel estimates can be allocated without swapping.
pub fn available_bytes() -> Option<u64> {
    meminfo_field("MemAvailable:")
}

#[cfg(feature = "gpu")]
pub fn total_bytes() -> Option<u64> {
    meminfo_field("MemTotal:")
}

fn meminfo_field(field: &str) -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let value = meminfo.lines().find_map(|line| line.strip_prefix(field))?;
    let kib: u64 = value.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib * 1024)
}
