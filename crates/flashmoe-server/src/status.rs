use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct Status {
    pub engine: &'static str,
    pub version: &'static str,
    pub engine_ready: bool,
    pub loaded_model: Option<String>,
    pub uptime_s: u64,
    pub ram: Ram,
    pub gpu: Gpu,
    pub cpu: Cpu,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ram {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_percent: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gpu {
    pub busy_percent: Option<u32>,
    pub sclk_mhz: Option<u32>,
    pub temp_c: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Cpu {
    pub load1: Option<f64>,
}

pub fn collect(loaded_model: Option<String>, started: Instant, engine_ready: bool) -> Status {
    Status {
        engine: "flashmoe-core",
        version: env!("CARGO_PKG_VERSION"),
        engine_ready,
        loaded_model,
        uptime_s: started.elapsed().as_secs(),
        ram: ram(),
        gpu: Gpu {
            busy_percent: gpu_busy(),
            sclk_mhz: gpu_sclk(),
            temp_c: gpu_temp(),
        },
        cpu: Cpu {
            load1: load1(),
        },
    }
}

fn ram() -> Ram {
    let info = flashmoe_core::mem::meminfo();
    let used_percent = if info.total > 0 {
        (info.total - info.available) as f64 * 100.0 / info.total as f64
    } else {
        0.0
    };
    Ram {
        total_bytes: info.total,
        available_bytes: info.available,
        used_percent,
    }
}

fn load1() -> Option<f64> {
    let text = fs::read_to_string("/proc/loadavg").ok()?;
    text.split_whitespace().next()?.parse().ok()
}

fn gpu_busy() -> Option<u32> {
    for card in drm_cards() {
        if let Ok(text) = fs::read_to_string(card.join("device/gpu_busy_percent")) {
            if let Ok(value) = text.trim().parse() {
                return Some(value);
            }
        }
    }
    None
}

fn gpu_sclk() -> Option<u32> {
    for card in drm_cards() {
        let Ok(text) = fs::read_to_string(card.join("device/pp_dpm_sclk")) else {
            continue;
        };
        for line in text.lines() {
            if !line.trim_end().ends_with('*') {
                continue;
            }
            let value = line.split(':').nth(1)?.trim();
            let digits: String = value.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(mhz) = digits.parse() {
                return Some(mhz);
            }
        }
    }
    None
}

fn gpu_temp() -> Option<f64> {
    for card in drm_cards() {
        let hwmon = card.join("device/hwmon");
        let Ok(entries) = fs::read_dir(hwmon) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(text) = fs::read_to_string(entry.path().join("temp1_input")) else {
                continue;
            };
            if let Ok(millidegrees) = text.trim().parse::<f64>() {
                return Some((millidegrees / 1000.0 * 10.0).round() / 10.0);
            }
        }
    }
    None
}

fn drm_cards() -> Vec<PathBuf> {
    let mut cards = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return cards;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("card") && !name.contains('-') {
            cards.push(entry.path());
        }
    }
    cards.sort();
    cards
}
