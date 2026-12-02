//! System memory accounting and OOM guards.
//!
//! On this APU both the Vulkan device-local heap and the host-visible heap are
//! backed by the same 29 GiB of RAM.  A full model copy is therefore a
//! system-wide allocation, not an isolated GPU allocation.  These helpers let
//! the loader refuse a model before it pushes the machine into the OOM killer.

use anyhow::{bail, Result};
use std::fs;

#[derive(Debug, Clone, Copy, Default)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    pub free: u64,
    pub cached: u64,
    pub swap_free: u64,
}

pub fn meminfo() -> MemInfo {
    let mut info = MemInfo::default();
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return info;
    };
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            * 1024;
        match key {
            "MemTotal" => info.total = value,
            "MemAvailable" => info.available = value,
            "MemFree" => info.free = value,
            "Cached" => info.cached = value,
            "SwapFree" => info.swap_free = value,
            _ => {}
        }
    }
    info
}

/// Keep at least this much memory free for the compositor, the shell, the
/// driver and the kernel.  A 29 GiB machine gets a 2.5 GiB floor; smaller
/// machines keep a proportional floor.
pub fn reserve_bytes() -> u64 {
    if let Some(mb) = std::env::var("FLASHMOE_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        return mb << 20;
    }
    let total = meminfo().total;
    let scaled = total / 16;
    scaled.clamp(1 << 30, 2 << 30)
}

/// Refuse allocations that would leave the machine without headroom.
pub fn check_available(need: u64, label: &str) -> Result<()> {
    let info = meminfo();
    let reserve = reserve_bytes();
    if info.total == 0 {
        // /proc/meminfo is unavailable (non-Linux); do not block the loader.
        return Ok(());
    }
    if info.available < need.saturating_add(reserve) {
        bail!(
            "not enough RAM for {label}: need {:.1} GiB + {:.1} GiB reserve, available {:.1} GiB. \
             Close other models/apps or use a smaller quantization.",
            need as f64 / (1u64 << 30) as f64,
            reserve as f64 / (1u64 << 30) as f64,
            info.available as f64 / (1u64 << 30) as f64,
        );
    }
    Ok(())
}

/// Cheap guard used while the loader is already copying tensors.
pub fn below_floor(floor: u64, label: &str) -> Result<()> {
    let info = meminfo();
    if info.total == 0 {
        return Ok(());
    }
    if info.available < floor {
        bail!(
            "aborting {label}: only {:.1} GiB RAM available (floor {:.1} GiB). \
             The loader stopped before the OOM killer did.",
            info.available as f64 / (1u64 << 30) as f64,
            floor as f64 / (1u64 << 30) as f64,
        );
    }
    Ok(())
}

pub fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}
