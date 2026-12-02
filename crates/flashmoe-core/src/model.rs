use crate::gguf::GgufFile;
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub arch: String,
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub n_ff_shared: u32,
    pub n_ctx_train: u32,
    pub full_attention_interval: u32,
    pub n_full: u32,
    pub n_linear: u32,
    pub ssm_state: u32,
    pub ssm_groups: u32,
    pub ssm_inner: u32,
    pub ssm_conv: u32,
    pub rms_eps: f32,
    pub rope_dim: u32,
    pub rope_base: f32,
    pub nextn_layers: u32,
}

impl QwenConfig {
    pub fn parse(file: &GgufFile) -> Result<Self> {
        let arch = file
            .get_str("general.architecture")
            .unwrap_or("qwen35moe")
            .to_string();
        let prefix = format!("{arch}.");

        let get = |key: &str| -> Result<u64> {
            let full = format!("{prefix}{key}");
            file.get_u64(&full)
                .ok_or_else(|| anyhow::anyhow!("missing metadata '{full}'"))
        };
        let get32 = |key: &str| -> Result<u32> {
            let value = get(key)?;
            u32::try_from(value).with_context(|| format!("{prefix}{key} = {value} does not fit u32"))
        };
        let opt32 = |key: &str, default: u32| -> u32 {
            file.get_u64(&format!("{prefix}{key}"))
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(default)
        };

        let mut n_full = 0u32;
        let mut n_linear = 0u32;
        for t in &file.tensors {
            if t.name.ends_with(".attn_q.weight") {
                n_full += 1;
            } else if t.name.ends_with(".attn_qkv.weight") {
                n_linear += 1;
            }
        }

        Ok(Self {
            arch,
            n_layer: get32("block_count")?,
            n_embd: get32("embedding_length")?,
            n_head: get32("attention.head_count")?,
            n_head_kv: get32("attention.head_count_kv")?,
            key_length: get32("attention.key_length")?,
            value_length: get32("attention.value_length")?,
            n_expert: get32("expert_count")?,
            n_expert_used: get32("expert_used_count")?,
            n_ff_exp: get32("expert_feed_forward_length")?,
            n_ff_shared: opt32("expert_shared_feed_forward_length", 0),
            n_ctx_train: get32("context_length")?,
            full_attention_interval: opt32("full_attention_interval", 0),
            n_full,
            n_linear,
            ssm_state: opt32("ssm.state_size", 0),
            ssm_groups: opt32("ssm.group_count", 0),
            ssm_inner: opt32("ssm.inner_size", 0),
            ssm_conv: opt32("ssm.conv_kernel", 0),
            rms_eps: file
                .get(&format!("{prefix}attention.layer_norm_rms_epsilon"))
                .and_then(crate::gguf::Value::as_f64)
                .unwrap_or(1e-6) as f32,
            rope_dim: opt32("rope.dimension_count", 64),
            rope_base: file
                .get(&format!("{prefix}rope.freq_base"))
                .and_then(crate::gguf::Value::as_f64)
                .unwrap_or(1e7) as f32,
            nextn_layers: opt32("nextn_predict_layers", 0),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Active {
    Full,
    ExpertFraction,
    EmbeddingRow,
}

#[derive(Debug, Clone)]
pub struct Category {
    pub name: &'static str,
    pub bytes: u64,
    pub active: u64,
}

#[derive(Debug, Clone)]
pub struct Budget {
    pub total_bytes: u64,
    pub params: u64,
    pub active_bytes: u64,
    pub kv_bytes: u64,
    pub categories: Vec<Category>,
}

pub fn compute_budget(
    file: &GgufFile,
    cfg: &QwenConfig,
    ctx: u32,
    kv_k_bits: f64,
    kv_v_bits: f64,
) -> Result<Budget> {
    if cfg.n_expert == 0 {
        bail!("expert_count is zero");
    }

    let mut categories: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut params = 0u64;

    for t in &file.tensors {
        total_bytes += t.n_bytes;
        params += t.n_elements;

        let (name, kind) = classify(&t.name);
        let active = match kind {
            Active::Full => t.n_bytes,
            Active::ExpertFraction => {
                (t.n_bytes as u128 * cfg.n_expert_used as u128 / cfg.n_expert as u128) as u64
            }
            Active::EmbeddingRow => {
                let rows = t.n_rows();
                if rows > 0 { t.n_bytes / rows } else { 0 }
            }
        };

        let entry = categories.entry(name).or_insert((0, 0));
        entry.0 += t.n_bytes;
        entry.1 += active;
    }

    let active_bytes = categories.values().map(|(_, active)| *active).sum();
    let kv_bytes = (cfg.n_full as f64
        * ctx as f64
        * cfg.n_head_kv as f64
        * (cfg.key_length as f64 * kv_k_bits + cfg.value_length as f64 * kv_v_bits)
        / 8.0)
        .round() as u64;

    let mut categories: Vec<Category> = categories
        .into_iter()
        .map(|(name, (bytes, active))| Category { name, bytes, active })
        .collect();
    categories.sort_by(|a, b| b.active.cmp(&a.active));

    Ok(Budget {
        total_bytes,
        params,
        active_bytes,
        kv_bytes,
        categories,
    })
}

fn classify(name: &str) -> (&'static str, Active) {
    if name == "output.weight" {
        ("lm_head", Active::Full)
    } else if name == "token_embd.weight" {
        ("token embedding", Active::EmbeddingRow)
    } else if name.contains("_exps") {
        ("routed experts", Active::ExpertFraction)
    } else if name.contains("_shexp") {
        ("shared expert", Active::Full)
    } else if name.contains("ffn_gate_inp") {
        ("router", Active::Full)
    } else if name.contains("attn_qkv")
        || name.contains("attn_gate")
        || name.contains("ssm_")
    {
        ("linear attention", Active::Full)
    } else if name.contains("attn_q")
        || name.contains("attn_k")
        || name.contains("attn_v")
        || name.contains("attn_output")
    {
        ("full attention", Active::Full)
    } else {
        ("other", Active::Full)
    }
}

pub fn print_report(
    file: &GgufFile,
    cfg: &QwenConfig,
    budget: &Budget,
    ctx: u32,
    kv_k_bits: f64,
    kv_v_bits: f64,
) {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
    let bpw = if budget.params > 0 {
        budget.total_bytes as f64 * 8.0 / budget.params as f64
    } else {
        0.0
    };
    let vocab = file
        .find_tensor("token_embd.weight")
        .map_or(0, |t| t.dims[1]);

    println!("file:      {}", file.path.display());
    if let Some(name) = file.get_str("general.name") {
        println!("name:      {name}");
    }
    println!("arch:      {} (GGUF v{})", cfg.arch, file.version);
    println!(
        "layers:    {} ({} full attention, {} linear)",
        cfg.n_layer, cfg.n_full, cfg.n_linear
    );
    if cfg.n_full + cfg.n_linear != cfg.n_layer {
        println!(
            "warning:   full + linear = {}, block_count = {}",
            cfg.n_full + cfg.n_linear,
            cfg.n_layer
        );
    }
    if cfg.n_full > 0 && cfg.full_attention_interval > 0 {
        println!(
            "attention: one full layer every {}, {} full, {} linear",
            cfg.full_attention_interval, cfg.n_full, cfg.n_linear
        );
    }
    println!(
        "experts:   {} total, top-{}, ff {} / shared {}",
        cfg.n_expert, cfg.n_expert_used, cfg.n_ff_exp, cfg.n_ff_shared
    );
    println!(
        "hidden:    {}, heads {}/{} (GQA), head dim {}/{}",
        cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.key_length, cfg.value_length
    );
    if cfg.ssm_state > 0 {
        println!(
            "ssm:       state {}, groups {}, inner {}, conv {}",
            cfg.ssm_state, cfg.ssm_groups, cfg.ssm_inner, cfg.ssm_conv
        );
    }
    println!(
        "context:   {} trained, vocab {}",
        cfg.n_ctx_train, vocab
    );
    println!(
        "tensors:   {}, {:.2} GiB, {:.2} B params, {:.3} bpw",
        file.tensors.len(),
        gib(budget.total_bytes),
        budget.params as f64 / 1e9,
        bpw
    );
    println!();

    println!("per-token weight traffic:");
    let active = budget.active_bytes as f64;
    for category in &budget.categories {
        if category.active == 0 {
            continue;
        }
        let share = if active > 0.0 {
            category.active as f64 * 100.0 / active
        } else {
            0.0
        };
        println!(
            "  {:<18} {:>9.1} MiB  {:>5.1}%",
            category.name,
            mib(category.active),
            share
        );
    }
    println!(
        "  {:<18} {:>9.1} MiB",
        "active total",
        mib(budget.active_bytes)
    );
    println!();

    println!(
        "KV cache @ {}: {:.1} MiB (K {:.1} bit / V {:.1} bit)",
        ctx,
        mib(budget.kv_bytes),
        kv_k_bits,
        kv_v_bits
    );
    let with_kv = budget.active_bytes + budget.kv_bytes;
    println!("decode ceiling (DDR5-4800, effective bandwidth):");
    for bandwidth in [55.0f64, 60.0, 65.0] {
        let weights_only = bandwidth * 1e9 / budget.active_bytes as f64;
        let total = bandwidth * 1e9 / with_kv as f64;
        println!(
            "  {:>2.0} GB/s: {:>5.1} t/s with KV, {:>5.1} t/s weights only",
            bandwidth, total, weights_only
        );
    }
}
