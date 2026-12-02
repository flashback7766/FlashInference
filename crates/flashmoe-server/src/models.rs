use flashmoe_core::gguf::{self, GgufFile};
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub path: String,
    pub file_name: String,
    pub format: &'static str,
    pub arch: String,
    pub quant: String,
    pub size_bytes: u64,
    pub params_b: f64,
    pub context_length: u32,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_expert_used: u32,
    pub vision: bool,
    pub reasoning: bool,
    pub reasoning_efforts: Vec<String>,
    pub mmproj: Option<String>,
    pub draft: Option<String>,
    pub loaded: bool,
}

pub fn scan_models(root: &Path) -> Vec<ModelInfo> {
    let mut files = Vec::new();
    walk(root, 0, &mut files);
    files.sort();

    let mut models = Vec::new();
    for path in files {
        match read_model(&path) {
            Ok(Some(model)) => models.push(model),
            Ok(None) => {}
            Err(error) => eprintln!("skip {}: {error:#}", path.display()),
        }
    }
    models.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(models.len());
    for model in &models {
        *seen.entry(model.id.clone()).or_default() += 1;
    }
    for model in &mut models {
        if seen.get(&model.id).copied().unwrap_or(0) > 1 {
            let short = format!("{:08x}", fnv1a(model.path.as_bytes()) as u32);
            model.id = format!("{}-{short}", model.id);
        }
    }
    models
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            walk(&path, depth + 1, out);
        } else if file_type.is_file()
            && path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

fn read_model(path: &Path) -> anyhow::Result<Option<ModelInfo>> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let lower_name = file_name.to_ascii_lowercase();
    if lower_name.starts_with("mmproj") || lower_name.starts_with("mtp-") {
        return Ok(None);
    }

    let file = GgufFile::open(path)?;
    let arch = file
        .get_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    // DSpine / EAGLE-3 drafters are companions, not chat models.
    if arch == "dflash" || arch == "eagle3" || file_name.to_ascii_lowercase().contains("dspine") {
        return Ok(None);
    }
    let prefix = format!("{arch}.");
    let get = |key: &str| file.get_u64(&format!("{prefix}{key}")).unwrap_or(0);
    let mut context_length = get("context_length").min(u32::MAX as u64) as u32;
    if arch == "aced" {
        context_length = 16_384;
    }
    let n_layers = get("block_count").min(u32::MAX as u64) as u32;
    let n_experts = get("expert_count").min(u32::MAX as u64) as u32;
    let n_expert_used = get("expert_used_count").min(u32::MAX as u64) as u32;

    let name = file
        .get_str("general.name")
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().to_string())
                .unwrap_or_else(|| file_name.clone())
        });
    let params: u64 = file.tensors.iter().map(|tensor| tensor.n_elements).sum();
    let size_bytes = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    let quant = quant_from_name(&file_name)
        .or_else(|| dominant_type(&file))
        .unwrap_or("unknown")
        .to_string();
    let mmproj = companion(path, "mmproj");
    let draft = draft_for(path);
    let chat_tpl = file.get_str("tokenizer.chat_template");
    let mut reasoning_efforts = if arch == "aced" {
        vec![
            "none".to_string(),
            "low".to_string(),
            "medium".to_string(),
            "high".to_string(),
            "max".to_string(),
        ]
    } else {
        chat_tpl.map(extract_reasoning_efforts).unwrap_or_default()
    };
    let reasoning = arch == "aced"
        || !reasoning_efforts.is_empty()
        || chat_tpl.is_some_and(|tpl| {
            tpl.contains("<think>")
                || tpl.contains("enable_thinking")
                || tpl.contains("reasoning_effort")
        })
        || lower_name.contains("qwen3")
        || lower_name.contains("ornith")
        || lower_name.contains("qwq")
        || lower_name.contains("think");
    if reasoning && reasoning_efforts.is_empty() {
        reasoning_efforts = vec!["off".to_string(), "on".to_string()];
    }
    let raw_id = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| name.clone());
    let id: String = raw_id
        .chars()
        .map(|ch| if ch == '/' || ch == '\\' || ch.is_control() { '-' } else { ch })
        .collect();

    Ok(Some(ModelInfo {
        id,
        name,
        path: path.to_string_lossy().to_string(),
        file_name,
        format: "gguf",
        arch,
        quant,
        size_bytes,
        params_b: (params as f64 / 1e9 * 100.0).round() / 100.0,
        context_length,
        n_layers,
        n_experts,
        n_expert_used,
        vision: mmproj.is_some(),
        reasoning,
        reasoning_efforts,
        mmproj,
        draft,
        loaded: false,
    }))
}

fn companion(path: &Path, prefix: &str) -> Option<String> {
    let dir = path.parent()?;
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.starts_with(prefix) && name.ends_with(".gguf") {
            return Some(entry.path().to_string_lossy().to_string());
        }
    }
    None
}

fn draft_for(path: &Path) -> Option<String> {
    let parent = path.parent()?;
    let root = parent.parent()?;
    let draft_dir = root.join("DSpine");
    let entries = fs::read_dir(draft_dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.ends_with(".gguf") {
            return Some(entry.path().to_string_lossy().to_string());
        }
    }
    None
}

fn dominant_type(file: &GgufFile) -> Option<&'static str> {
    let mut bytes: HashMap<u32, u64> = HashMap::new();
    for tensor in &file.tensors {
        *bytes.entry(tensor.ty).or_default() += tensor.n_bytes;
    }
    bytes
        .into_iter()
        .max_by_key(|(_, size)| *size)
        .map(|(ty, _)| gguf::type_name(ty))
}

fn quant_from_name(file_name: &str) -> Option<&'static str> {
    const TYPES: &[&str] = &[
        "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M",
        "Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_0", "Q3_K", "Q2_K", "BF16", "F16",
    ];
    let upper = file_name.to_ascii_uppercase();
    TYPES.iter().copied().find(|ty| upper.contains(ty))
}

fn extract_reasoning_efforts(tpl: &str) -> Vec<String> {
    if !tpl.contains("reasoning_effort") {
        return Vec::new();
    }
    const LEVELS: &[&str] = &["none", "minimal", "low", "medium", "high"];
    let mut out = Vec::new();
    for &lvl in LEVELS {
        let sq = format!("'{lvl}'");
        let dq = format!("\"{lvl}\"");
        if tpl.contains(&sq) || tpl.contains(&dq) {
            out.push(lvl.to_string());
        }
    }
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 1469598103934665603u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}
