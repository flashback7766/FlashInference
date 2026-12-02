//! ACED (FlashCED v1 & ACED v2 / FlashLM-1.5B-A0.3B) CPU engine: config, GGUF loader,
//! stateful incremental session (KDA v2 + conv4, single/dual Global-KV with Q8_0/Q4_0 cache,
//! Causal Residual Bridge, SWA ring-buffer, Null-Sink, Log-N, Suffix-Only Prefill),
//! and parallel AVX2/FMA row-sharded GEMV/GEMM.

use crate::gemv::{
    axpy_f32_slices, dequant_row_into, dot_f32_slices, gemm_quant_into, gemv_quant_into,
    quantize_row_q4_0, quantize_row_q8_0,
};
use crate::gguf::{GgufFile, TensorInfo, Value};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheQuant {
    F32,
    Q8_0,
    Q4_0,
    /// Asymmetric CQAT layout: Q8_0 keys, Q4_0 values.
    Q8kQ4v,
}

#[derive(Debug, Clone)]
pub struct AcedConfig {
    pub name: String,
    pub is_v2: bool,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kda_heads: usize,
    pub kda_head_dim: usize,
    pub kda_dim: usize,
    pub enc_layers: usize,
    pub enc_ffn: usize,
    pub kda_period: usize,
    pub dec_layers: usize,
    pub dec_swa_layers: Vec<usize>,
    pub cross_high_start: usize,
    pub cross_high_end: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub exp_ffn: usize,
    pub shared_ffn: usize,
    pub kv_low_dim: usize,
    pub kv_high_dim: usize,
    pub kv_low_layer: usize,
    pub kv_global_dim: usize,
    pub kv_global_heads: usize,
    pub kv_global_nope_heads: usize,
    pub swa_window: usize,
    pub context_length: usize,
    pub train_seq_len: usize,
    pub rope_theta: f32,
    pub imrope_sections: [usize; 3],
    pub rms_eps: f32,
    pub aux_enc_weight: f32,
    pub expert_bias_lr: f32,
    pub kda_decay_max: f32,
    pub use_kda: bool,
    pub use_kda_conv4: bool,
    pub use_kda_out_gate: bool,
    pub use_residual_bridge: bool,
    pub use_causal_le_cross: bool,
    pub use_cross_k_norm: bool,
    pub use_null_sink: bool,
    pub use_log_n: bool,
    pub use_kv_ste: bool,
}

fn parse_bool(v: Option<&Value>) -> Option<bool> {
    v.and_then(|v| match v {
        Value::Bool(b) => Some(*b),
        Value::U8(b) => Some(*b != 0),
        Value::U32(b) => Some(*b != 0),
        _ => None,
    })
}

fn parse_usize_list(file: &GgufFile, key: &str) -> Vec<usize> {
    match file.get(key) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                Value::U8(x) => Some(*x as usize),
                Value::I8(x) if *x >= 0 => Some(*x as usize),
                Value::U16(x) => Some(*x as usize),
                Value::I16(x) if *x >= 0 => Some(*x as usize),
                Value::U32(x) => Some(*x as usize),
                Value::I32(x) if *x >= 0 => Some(*x as usize),
                Value::U64(x) => Some(*x as usize),
                Value::I64(x) if *x >= 0 => Some(*x as usize),
                _ => None,
            })
            .collect(),
        Some(Value::String(s)) => std::str::from_utf8(s)
            .map(|st| {
                st.split(',')
                    .filter_map(|p| p.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

impl AcedConfig {
    pub fn parse(file: &GgufFile) -> Result<Self> {
        let arch = file
            .get_str("general.architecture")
            .ok_or_else(|| anyhow!("missing general.architecture"))?;
        if arch != "aced" && arch != "aced2" {
            bail!("not an ACED GGUF: general.architecture = '{arch}'");
        }
        let req = |key: &str| -> Result<usize> {
            file.get_u64(key)
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("missing metadata '{key}'"))
        };
        let opt = |key: &str| file.get_u64(key).map(|v| v as usize);

        let is_v2 = arch == "aced2"
            || opt("aced.version") == Some(2)
            || opt("aced.global_kv.dim").is_some();

        let d_model = req("aced.embedding_length")?;
        let n_heads = req("aced.attention.head_count")?;
        if n_heads == 0 || d_model % n_heads != 0 {
            bail!("d_model {d_model} is not divisible by head count {n_heads}");
        }
        let head_dim = opt("aced.attention.key_length").unwrap_or(d_model / n_heads);
        if head_dim * n_heads != d_model {
            bail!("head_dim {head_dim} * heads {n_heads} != d_model {d_model}");
        }
        let dec_layers = req("aced.decoder.block_count")?;
        let enc_layers = req("aced.encoder.block_count")?;

        let (kv_low_dim, kv_high_dim, kv_low_layer, kv_global_dim, kv_global_nope_heads) = if is_v2 {
            let gdim = req("aced.global_kv.dim")?;
            if gdim == 0 || gdim % head_dim != 0 {
                bail!("aced.global_kv.dim {gdim} is not a positive multiple of head_dim {head_dim}");
            }
            let nope = opt("aced.global_kv.nope_head_count").unwrap_or(0);
            if nope > gdim / head_dim {
                bail!("aced.global_kv.nope_head_count {nope} exceeds global_kv_heads {}", gdim / head_dim);
            }
            (0, 0, 0, gdim, nope)
        } else {
            let low = req("aced.global_kv.low_dim")?;
            let high = req("aced.global_kv.high_dim")?;
            for (name, dim) in [("low", low), ("high", high)] {
                if dim % head_dim != 0 || dim == 0 {
                    bail!("global KV {name} dim {dim} is not a multiple of head_dim {head_dim}");
                }
            }
            let low_layer = req("aced.global_kv.low_layer")?;
            if low_layer >= enc_layers {
                bail!(
                    "aced.global_kv.low_layer {low_layer} is outside the encoder ({enc_layers} layers)"
                );
            }
            (low, high, low_layer, 0, 0)
        };

        let mut kda_head_dim = opt("aced.kda.head_length").unwrap_or(head_dim);
        let kda_heads = opt("aced.kda.head_count").unwrap_or(n_heads);
        let mut kda_dim = kda_heads * kda_head_dim;
        if let Some(ti) = file.find_tensor("enc.0.kda_q.weight") {
            let real_dim = (ti.n_elements as usize) / d_model;
            if real_dim > 0 && real_dim != kda_dim && real_dim % kda_heads == 0 {
                kda_dim = real_dim;
                kda_head_dim = real_dim / kda_heads;
            }
        }

        let mut dec_swa_layers = parse_usize_list(file, "aced.decoder.swa_layers");
        if dec_swa_layers.is_empty() {
            if let Some(mask) = opt("aced.decoder.swa_mask") {
                for i in 0..dec_layers.min(64) {
                    if (mask & (1 << i)) != 0 {
                        dec_swa_layers.push(i);
                    }
                }
            }
        }

        let half = head_dim / 2;
        let raw_sec = parse_usize_list(file, "aced.rope.imrope_sections");
        let imrope_sections = if raw_sec.len() == 3 && raw_sec.iter().sum::<usize>() == half {
            [raw_sec[0], raw_sec[1], raw_sec[2]]
        } else if half == 32 {
            [11, 11, 10]
        } else {
            let s0 = (half * 11 / 32).max(1);
            let s1 = (half * 11 / 32).max(1);
            let s2 = half.saturating_sub(s0 + s1);
            [s0, s1, s2]
        };

        let cfg = Self {
            name: file
                .get_str("general.name")
                .unwrap_or(if is_v2 { "ACED-v2" } else { "ACED" })
                .to_string(),
            is_v2,
            vocab_size: req("aced.vocab_size")?,
            d_model,
            n_heads,
            n_kv_heads: req("aced.attention.head_count_kv")?,
            head_dim,
            kda_heads,
            kda_head_dim,
            kda_dim,
            enc_layers,
            enc_ffn: req("aced.encoder.feed_forward_length")?,
            kda_period: opt("aced.encoder.kda_period").unwrap_or(4),
            dec_layers,
            dec_swa_layers,
            cross_high_start: opt("aced.decoder.cross_high_start").unwrap_or(dec_layers / 3),
            cross_high_end: opt("aced.decoder.cross_high_end").unwrap_or(dec_layers.saturating_sub(3)),
            n_experts: req("aced.expert_count")?,
            top_k: req("aced.expert_used_count")?,
            exp_ffn: req("aced.expert_feed_forward_length")?,
            shared_ffn: req("aced.expert_shared_feed_forward_length")?,
            kv_low_dim,
            kv_high_dim,
            kv_low_layer,
            kv_global_dim,
            kv_global_heads: if is_v2 { kv_global_dim / head_dim } else { 0 },
            kv_global_nope_heads,
            swa_window: req("aced.attention.sliding_window")?,
            context_length: opt("aced.context_length").unwrap_or(4096),
            train_seq_len: opt("aced.train_seq_len").unwrap_or(4096),
            rope_theta: file
                .get("aced.rope.freq_base")
                .and_then(|v| v.as_f64())
                .unwrap_or(10_000_000.0) as f32,
            imrope_sections,
            rms_eps: file
                .get("aced.attention.layer_norm_rms_epsilon")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6) as f32,
            aux_enc_weight: file
                .get("aced.aux_enc_weight")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.1) as f32,
            expert_bias_lr: file
                .get("aced.expert_bias_lr")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-3) as f32,
            kda_decay_max: file
                .get("aced.kda_decay_max")
                .and_then(|v| v.as_f64())
                .unwrap_or(if is_v2 { -1e-6 } else { -1e-4 }) as f32,
            use_kda: parse_bool(file.get("aced.use_kda")).unwrap_or(is_v2),
            use_kda_conv4: parse_bool(file.get("aced.use_kda_conv4")).unwrap_or(is_v2),
            use_kda_out_gate: parse_bool(file.get("aced.use_kda_out_gate")).unwrap_or(is_v2),
            use_residual_bridge: parse_bool(file.get("aced.use_residual_bridge")).unwrap_or(is_v2),
            use_causal_le_cross: parse_bool(file.get("aced.use_causal_le_cross")).unwrap_or(is_v2),
            use_cross_k_norm: parse_bool(file.get("aced.use_cross_k_norm")).unwrap_or(is_v2),
            use_null_sink: parse_bool(file.get("aced.use_null_sink")).unwrap_or(is_v2),
            use_log_n: parse_bool(file.get("aced.use_log_n")).unwrap_or(is_v2),
            use_kv_ste: parse_bool(file.get("aced.use_kv_ste")).unwrap_or(false),
        };

        if cfg.kda_period == 0 {
            bail!("aced.encoder.kda_period must be positive");
        }
        if cfg.top_k == 0 || cfg.top_k > cfg.n_experts {
            bail!("top_k {} is invalid for {} experts", cfg.top_k, cfg.n_experts);
        }
        if cfg.n_heads % cfg.n_kv_heads != 0 {
            bail!(
                "head count {} is not a multiple of KV head count {}",
                cfg.n_heads,
                cfg.n_kv_heads
            );
        }
        if cfg.swa_window == 0 {
            bail!("aced.attention.sliding_window must be positive");
        }
        Ok(cfg)
    }

    pub fn enc_is_kda(&self, i: usize) -> bool {
        if self.is_v2 {
            self.use_kda && ((i % self.kda_period) != self.kda_period - 1) && (i + 1 != self.enc_layers)
        } else {
            self.use_kda && (i % self.kda_period) != self.kda_period - 1
        }
    }

    pub fn enc_use_rope(&self, i: usize) -> bool {
        if self.is_v2 {
            true
        } else {
            i + 1 != self.enc_layers
        }
    }

    pub fn enc_swa(&self, i: usize) -> Option<usize> {
        if self.is_v2 {
            Some(self.swa_window)
        } else if i + 1 == self.enc_layers {
            None
        } else {
            Some(self.swa_window)
        }
    }

    pub fn dec_is_cross(&self, i: usize) -> bool {
        if self.is_v2 {
            !self.dec_swa_layers.contains(&i)
        } else {
            i % 2 == 1
        }
    }

    pub fn dec_uses_high(&self, i: usize) -> bool {
        if self.is_v2 {
            false
        } else {
            i >= self.cross_high_start && i < self.cross_high_end
        }
    }

    pub fn kv_heads(&self, dim: usize) -> usize {
        dim / self.head_dim
    }

    pub fn rot_kv_heads_global(&self) -> usize {
        self.kv_global_heads.saturating_sub(self.kv_global_nope_heads)
    }

    pub fn rot_q_heads_global(&self) -> usize {
        if self.kv_global_heads == 0 {
            return 0;
        }
        (self.n_heads / self.kv_global_heads) * self.rot_kv_heads_global()
    }
}

pub struct AcedModel {
    pub file: GgufFile,
    pub cfg: AcedConfig,
    index: HashMap<String, usize>,
}

/// Cached small 1D/2D vectors (norms, router biases, KDA parameters) so incremental decode
/// doesn't re-read and dequantize them on every token.
struct EncLayerCache {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    kda_dt_bias: Option<Vec<f32>>,
    kda_a_log: Option<Vec<f32>>,
    kda_qkv_conv: Option<Vec<f32>>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
}

struct DecLayerCache {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    exp_bias: Vec<f32>,
    cross_q_norm: Option<Vec<f32>>,
    cross_k_norm: Option<Vec<f32>>,
    cross_null_sink: Option<Vec<f32>>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    has_shared_gate: bool,
}

/// Ring-buffer KV cache for SWA (bounded `swa_window * kv_dim`) or unbounded when `cap == 0`.
struct SwaRingCache {
    cap: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl SwaRingCache {
    fn new(cap: usize, kv_dim: usize) -> Self {
        let init_len = if cap > 0 { cap * kv_dim } else { 0 };
        Self {
            cap,
            kv_dim,
            k: vec![0.0f32; init_len],
            v: vec![0.0f32; init_len],
        }
    }

    fn clear(&mut self) {
        if self.cap > 0 {
            self.k.fill(0.0);
            self.v.fill(0.0);
        } else {
            self.k.clear();
            self.v.clear();
        }
    }

    #[inline]
    fn append_token(&mut self, pos: usize, k_tok: &[f32], v_tok: &[f32]) {
        if self.cap > 0 {
            let slot = (pos % self.cap) * self.kv_dim;
            self.k[slot..slot + self.kv_dim].copy_from_slice(k_tok);
            self.v[slot..slot + self.kv_dim].copy_from_slice(v_tok);
        } else {
            let need = (pos + 1) * self.kv_dim;
            if self.k.len() < need {
                self.k.resize(need, 0.0);
                self.v.resize(need, 0.0);
            }
            let slot = pos * self.kv_dim;
            self.k[slot..slot + self.kv_dim].copy_from_slice(k_tok);
            self.v[slot..slot + self.kv_dim].copy_from_slice(v_tok);
        }
    }

    #[inline]
    fn get_token(&self, pos: usize) -> (&[f32], &[f32]) {
        let slot = if self.cap > 0 {
            (pos % self.cap) * self.kv_dim
        } else {
            pos * self.kv_dim
        };
        (&self.k[slot..slot + self.kv_dim], &self.v[slot..slot + self.kv_dim])
    }
}

/// Global KV cache supporting F32, Q8_0 (34B/32), and Q4_0 (18B/32) per-token storage.
struct GlobalKvCache {
    quant: KvCacheQuant,
    kv_dim: usize,
    f32_data: Vec<f32>,
    q_data: Vec<u8>,
}

impl GlobalKvCache {
    fn new(quant: KvCacheQuant, kv_dim: usize) -> Self {
        Self {
            quant,
            kv_dim,
            f32_data: Vec::new(),
            q_data: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.f32_data.clear();
        self.q_data.clear();
    }

    fn row_bytes(&self) -> usize {
        match self.quant {
            KvCacheQuant::F32 | KvCacheQuant::Q8kQ4v => self.kv_dim * 4,
            KvCacheQuant::Q8_0 => (self.kv_dim / 32) * 34,
            KvCacheQuant::Q4_0 => (self.kv_dim / 32) * 18,
        }
    }

    fn append_tokens(&mut self, data: &[f32], t: usize) -> Result<()> {
        match self.quant {
            KvCacheQuant::F32 | KvCacheQuant::Q8kQ4v => {
                self.f32_data.extend_from_slice(data);
            }
            KvCacheQuant::Q8_0 => {
                let rb = self.row_bytes();
                let start = self.q_data.len();
                self.q_data.resize(start + t * rb, 0);
                for ti in 0..t {
                    quantize_row_q8_0(
                        &data[ti * self.kv_dim..(ti + 1) * self.kv_dim],
                        &mut self.q_data[start + ti * rb..start + (ti + 1) * rb],
                    )?;
                }
            }
            KvCacheQuant::Q4_0 => {
                let rb = self.row_bytes();
                let start = self.q_data.len();
                self.q_data.resize(start + t * rb, 0);
                for ti in 0..t {
                    quantize_row_q4_0(
                        &data[ti * self.kv_dim..(ti + 1) * self.kv_dim],
                        &mut self.q_data[start + ti * rb..start + (ti + 1) * rb],
                    )?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn dequant_head_into(&self, pos: usize, kh: usize, head_dim: usize, out: &mut [f32]) -> Result<()> {
        match self.quant {
            KvCacheQuant::F32 | KvCacheQuant::Q8kQ4v => {
                let off = pos * self.kv_dim + kh * head_dim;
                out.copy_from_slice(&self.f32_data[off..off + head_dim]);
                Ok(())
            }
            KvCacheQuant::Q8_0 => {
                let rb = self.row_bytes();
                let head_bytes = (head_dim / 32) * 34;
                let off = pos * rb + kh * head_bytes;
                dequant_row_into(8, &self.q_data[off..off + head_bytes], out)
            }
            KvCacheQuant::Q4_0 => {
                let rb = self.row_bytes();
                let head_bytes = (head_dim / 32) * 18;
                let off = pos * rb + kh * head_bytes;
                dequant_row_into(2, &self.q_data[off..off + head_bytes], out)
            }
        }
    }
}

/// Preallocated scratch buffers to eliminate per-token heap allocations during CPU decode.
struct CpuScratch {
    emb: Vec<f32>,
    h: Vec<f32>,
    dh: Vec<f32>,
    xn: Vec<f32>,
    kv_low_src: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    out_gate: Vec<f32>,
    attn_ctx: Vec<f32>,
    attn_scores: Vec<f32>,
    ffn_gu: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_out: Vec<f32>,
    kv_tmp: Vec<f32>,
    k_low_new: Vec<f32>,
    v_low_new: Vec<f32>,
    k_high_new: Vec<f32>,
    v_high_new: Vec<f32>,
    router: Vec<f32>,
    shexp_gate: Vec<f32>,
    moe_ye: Vec<f32>,
    moe_biased: Vec<(f32, usize)>,
    kda_decay: Vec<f32>,
    kda_kv_mem: Vec<f32>,
    kda_delta: Vec<f32>,
    cross_k_tmp: Vec<f32>,
    cross_v_tmp: Vec<f32>,
    moe_buckets: Vec<Vec<(usize, f32)>>,
    moe_x_batch: Vec<f32>,
    moe_out_batch: Vec<f32>,
    logits: Vec<f32>,
}

impl CpuScratch {
    fn new(cfg: &AcedConfig) -> Self {
        let d = cfg.d_model;
        let qd = cfg.n_heads * cfg.head_dim;
        let max_q = qd.max(cfg.kda_dim);
        let max_ffn = cfg.enc_ffn.max(cfg.exp_ffn).max(cfg.shared_ffn);
        let max_kv_proj = 2 * cfg.kv_low_dim.max(cfg.kv_high_dim).max(cfg.kv_global_dim);
        Self {
            emb: vec![0.0; d],
            h: vec![0.0; d],
            dh: vec![0.0; d],
            xn: vec![0.0; d],
            kv_low_src: vec![0.0; d],
            q: vec![0.0; max_q],
            k: vec![0.0; max_q],
            v: vec![0.0; max_q],
            g: vec![0.0; max_q],
            beta: vec![0.0; cfg.kda_heads.max(cfg.n_heads)],
            out_gate: vec![0.0; cfg.kda_dim],
            attn_ctx: vec![0.0; max_q],
            attn_scores: Vec::with_capacity(cfg.context_length.min(4096)),
            ffn_gu: vec![0.0; 2 * max_ffn],
            ffn_act: vec![0.0; max_ffn],
            ffn_out: vec![0.0; d],
            kv_tmp: vec![0.0; max_kv_proj],
            k_low_new: vec![0.0; cfg.kv_low_dim.max(cfg.kv_global_dim)],
            v_low_new: vec![0.0; cfg.kv_low_dim.max(cfg.kv_global_dim)],
            k_high_new: vec![0.0; cfg.kv_high_dim],
            v_high_new: vec![0.0; cfg.kv_high_dim],
            router: vec![0.0; cfg.n_experts],
            shexp_gate: vec![0.0; 1],
            moe_ye: vec![0.0; d],
            moe_biased: vec![(0.0, 0); cfg.n_experts],
            kda_decay: vec![0.0; cfg.kda_head_dim],
            kda_kv_mem: vec![0.0; cfg.kda_head_dim],
            kda_delta: vec![0.0; cfg.kda_head_dim],
            cross_k_tmp: Vec::new(),
            cross_v_tmp: Vec::new(),
            moe_buckets: vec![Vec::new(); cfg.n_experts.max(1)],
            moe_x_batch: Vec::new(),
            moe_out_batch: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

/// Incremental CPU state for ACED v1 & v2: keeps KDA recurrent + conv4 states,
/// Encoder SWA ring-buffer KV, Global KV (F32 / Q8_0 / Q4_0), and Decoder SWA-512 ring-buffer KV.
pub struct AcedSession {
    pub model: AcedModel,
    pub pos: usize,
    enc_norm: Vec<f32>,
    dec_norm: Vec<f32>,
    emb_norm: Option<Vec<f32>>,
    bridge_emb_alpha: f32,
    enc_caches: Vec<EncLayerCache>,
    dec_caches: Vec<DecLayerCache>,
    /// Per-encoder-layer KDA recurrent state `[kda_heads * kda_head_dim * kda_head_dim]`.
    enc_kda_states: Vec<Option<Vec<f32>>>,
    /// Per-encoder-layer KDA conv4 state `[3 * kda_dim * 3]`.
    enc_kda_conv_states: Vec<Option<Vec<f32>>>,
    /// Per-encoder-layer Self-Attn ring-buffer KV cache.
    enc_attn_kv: Vec<Option<SwaRingCache>>,
    /// v1 Global KV_low (post-RoPE K_low, V_low).
    global_k_low: GlobalKvCache,
    global_v_low: GlobalKvCache,
    /// v1 Global KV_high (NoPE K_high, V_high).
    global_k_high: GlobalKvCache,
    global_v_high: GlobalKvCache,
    /// v2 Unified Global KV (pre-k_norm, pre-IMRoPE; quantized Q8_0/Q4_0 or F32).
    global_k: GlobalKvCache,
    global_v: GlobalKvCache,
    /// Per-decoder-layer Self-Attn ring-buffer KV cache (post-RoPE).
    dec_attn_kv: Vec<Option<SwaRingCache>>,
    scratch: CpuScratch,
}

impl AcedModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = GgufFile::open(path)?;
        let cfg = AcedConfig::parse(&file)
            .with_context(|| format!("parse ACED config from {}", path.display()))?;
        let mut index = HashMap::with_capacity(file.tensors.len());
        for (i, t) in file.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        let model = Self { file, cfg, index };
        model.check_core_tensors()?;
        Ok(model)
    }

    fn check_core_tensors(&self) -> Result<()> {
        for name in [
            "token_embd.weight",
            "output.weight",
            "enc_norm.weight",
            "dec_norm.weight",
        ] {
            self.t(name)?;
        }
        if self.cfg.is_v2 {
            self.t("kv_global_proj.weight")?;
            if self.cfg.use_residual_bridge {
                self.t("bridge_proj.weight")?;
                self.t("emb_norm.weight")?;
                self.t("bridge_emb_alpha")?;
            }
        } else {
            self.t("kv_low_proj.weight")?;
            self.t("kv_high_proj.weight")?;
        }
        Ok(())
    }

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub(crate) fn t(&self, name: &str) -> Result<&TensorInfo> {
        let idx = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}'"))?;
        Ok(&self.file.tensors[*idx])
    }

    pub(crate) fn vec(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.t(name)?;
        let n = ti.n_elements as usize;
        let mut out = vec![0.0f32; n];
        dequant_row_into(ti.ty, self.file.tensor_bytes(ti), &mut out)
            .with_context(|| format!("dequantize '{name}'"))?;
        Ok(out)
    }

    fn row_bytes(ti: &TensorInfo) -> usize {
        let n_in = ti.dims[0] as usize;
        let rows = (ti.n_elements as usize) / n_in;
        ti.n_bytes as usize / rows
    }

    /// Dense `[t, n_in] @ W^T`, where W has GGUF dims `[n_in, n_out]`.
    fn linear(&self, name: &str, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let ti = self.t(name)?;
        let n_out = ti.dims[1] as usize;
        let mut out = vec![0.0f32; t * n_out];
        self.linear_into(name, x, t, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation dense `[t, n_in] @ W^T` into preallocated `out` (`out.len() == t * n_out`).
    fn linear_into(&self, name: &str, x: &[f32], t: usize, out: &mut [f32]) -> Result<()> {
        let ti = self.t(name)?;
        let n_in = ti.dims[0] as usize;
        let n_out = ti.dims[1] as usize;
        if x.len() != t * n_in {
            bail!(
                "'{name}': input has {} values, expected {} (t={t}, n_in={n_in})",
                x.len(),
                t * n_in
            );
        }
        self.linear_rows_into(name, 0, n_out, x, t, n_in, out)
    }

    /// Linear over a contiguous row range (used for packed 3D expert tensors).
    fn linear_rows(
        &self,
        name: &str,
        row_start: usize,
        n_rows: usize,
        x: &[f32],
        t: usize,
        n_in: usize,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; t * n_rows];
        self.linear_rows_into(name, row_start, n_rows, x, t, n_in, &mut out)?;
        Ok(out)
    }

    fn linear_rows_into(
        &self,
        name: &str,
        row_start: usize,
        n_rows: usize,
        x: &[f32],
        t: usize,
        n_in: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let ti = self.t(name)?;
        if ti.dims[0] as usize != n_in {
            bail!("'{name}': dim0 {} != input width {n_in}", ti.dims[0]);
        }
        let total_rows = (ti.n_elements as usize) / n_in;
        if row_start + n_rows > total_rows {
            bail!(
                "'{name}': rows {}..{} exceed {total_rows}",
                row_start,
                row_start + n_rows
            );
        }
        let row_bytes = Self::row_bytes(ti);
        let bytes = self.file.tensor_bytes(ti);
        if t == 1 {
            gemv_quant_into(ti.ty, bytes, row_bytes, row_start, n_rows, n_in, x, out)
                .with_context(|| format!("gemv '{name}'"))
        } else {
            gemm_quant_into(ti.ty, bytes, row_bytes, row_start, n_rows, n_in, x, t, out)
                .with_context(|| format!("gemm '{name}'"))
        }
    }

    pub(crate) fn embed(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; tokens.len() * self.cfg.d_model];
        self.embed_into(tokens, &mut out)?;
        Ok(out)
    }

    pub(crate) fn embed_into(&self, tokens: &[usize], out: &mut [f32]) -> Result<()> {
        let ti = self.t("token_embd.weight")?;
        let d = self.cfg.d_model;
        if ti.dims[0] as usize != d {
            bail!("token_embd.weight: dim0 {} != d_model {d}", ti.dims[0]);
        }
        if out.len() != tokens.len() * d {
            bail!("embed_into output len mismatch");
        }
        let vocab = ti.dims[1] as usize;
        let row_bytes = Self::row_bytes(ti);
        let bytes = self.file.tensor_bytes(ti);
        for (i, &tok) in tokens.iter().enumerate() {
            if tok >= vocab {
                bail!("token id {tok} is outside the vocabulary (size {vocab})");
            }
            let src = &bytes[tok * row_bytes..(tok + 1) * row_bytes];
            dequant_row_into(ti.ty, src, &mut out[i * d..(i + 1) * d])
                .with_context(|| format!("dequantize embedding row {tok}"))?;
        }
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], weight: &str, t: usize) -> Result<Vec<f32>> {
        let w = self.vec(weight)?;
        let d = w.len();
        if x.len() != t * d {
            bail!("'{weight}': input has {} values, expected {}", x.len(), t * d);
        }
        let eps = self.cfg.rms_eps;
        let mut out = vec![0.0f32; x.len()];
        for ti in 0..t {
            let xr = &x[ti * d..(ti + 1) * d];
            let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let scale = 1.0 / (ms + eps).sqrt();
            for i in 0..d {
                out[ti * d + i] = xr[i] * scale * w[i];
            }
        }
        Ok(out)
    }

    fn swiglu(&self, gate_up: &str, down: &str, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        let gu = self.linear(gate_up, x, t)?;
        let n2 = gu.len() / t;
        let f = n2 / 2;
        let mut act = vec![0.0f32; t * f];
        for ti in 0..t {
            let row = &gu[ti * n2..(ti + 1) * n2];
            for i in 0..f {
                let g = row[i];
                let u = row[f + i];
                act[ti * f + i] = silu(g) * u;
            }
        }
        let out = self.linear(down, &act, t)?;
        debug_assert_eq!(out.len(), t * d);
        Ok(out)
    }

    fn self_attn(
        &self,
        names: &AttnNames,
        x: &[f32],
        t: usize,
        use_rope: bool,
        swa: Option<usize>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let rep = nh / nkv;

        let mut q = self.linear(&names.q, x, t)?;
        let mut k = self.linear(&names.k, x, t)?;
        let v = self.linear(&names.v, x, t)?;
        let gate_raw = self.linear(&names.g, x, t)?;

        let qw = self.vec(&names.q_norm)?;
        let kw = self.vec(&names.k_norm)?;
        for ti in 0..t {
            for h in 0..nh {
                let base = ti * qd + h * hd;
                rmsnorm_slice(&mut q[base..base + hd], &qw, cfg.rms_eps);
            }
            for h in 0..nkv {
                let base = ti * kvd + h * hd;
                rmsnorm_slice(&mut k[base..base + hd], &kw, cfg.rms_eps);
            }
        }

        if use_rope {
            let (cos, sin) = rope_cache(t, hd, cfg.rope_theta);
            apply_rope(&mut q, t, nh, hd, &cos, &sin);
            apply_rope(&mut k, t, nkv, hd, &cos, &sin);
        }

        let mut ctx = vec![0.0f32; t * qd];
        let window = swa.unwrap_or(t.max(1));
        for h in 0..nh {
            let kh = h / rep;
            for i in 0..t {
                let j0 = i.saturating_sub(window.saturating_sub(1));
                let mut scores = Vec::with_capacity(i - j0 + 1);
                for j in j0..=i {
                    let mut acc = 0.0f32;
                    for e in 0..hd {
                        acc += q[i * qd + h * hd + e] * k[j * kvd + kh * hd + e];
                    }
                    scores.push(acc / (hd as f32).sqrt());
                }
                softmax_in_place(&mut scores);
                let out = &mut ctx[i * qd + h * hd..i * qd + (h + 1) * hd];
                for (o, &s) in scores.iter().enumerate() {
                    let j = j0 + o;
                    for e in 0..hd {
                        out[e] += s * v[j * kvd + kh * hd + e];
                    }
                }
            }
        }

        for ti in 0..t {
            for i in 0..qd {
                let g = sigmoid(gate_raw[ti * qd + i]);
                ctx[ti * qd + i] *= g;
            }
        }
        let out = self.linear(&names.o, &ctx, t)?;
        debug_assert_eq!(out.len(), t * d);
        Ok(out)
    }

    fn kda(&self, names: &KdaNames, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let hd = cfg.kda_head_dim;
        let nh = cfg.kda_heads;
        let qd = cfg.kda_dim;

        let mut q = self.linear(&names.q, x, t)?;
        let mut k = self.linear(&names.k, x, t)?;
        let mut v = self.linear(&names.v, x, t)?;
        let g_raw = self.linear(&names.g, x, t)?;
        let beta_raw = self.linear(&names.beta, x, t)?;
        let dt = self.vec(&names.dt_bias)?;
        let a_log = self.vec(&names.a_log)?;

        if dt.len() != qd || a_log.len() != qd {
            bail!("KDA dt_bias/a_log must have {qd} values");
        }
        if beta_raw.len() != t * nh {
            bail!("KDA beta has {} values, expected {}", beta_raw.len(), t * nh);
        }

        if let Some(conv_name) = &names.qkv_conv {
            if cfg.use_kda_conv4 && self.has_tensor(conv_name) {
                let conv_w = self.vec(conv_name)?;
                let mut conv_state = vec![0.0f32; 3 * qd * 3];
                apply_kda_conv4_silu(&mut q, &mut k, &mut v, &conv_w, &mut conv_state, t, qd);
            }
        }

        for ti in 0..t {
            for h in 0..nh {
                l2_normalize_slice(&mut q[ti * qd + h * hd..ti * qd + (h + 1) * hd]);
                l2_normalize_slice(&mut k[ti * qd + h * hd..ti * qd + (h + 1) * hd]);
            }
        }

        let kda_scale = if cfg.is_v2 { (hd as f32).sqrt().recip() } else { 1.0 };
        let mut out = vec![0.0f32; t * qd];
        let mut state = vec![0.0f32; nh * hd * hd];
        let mut decay = vec![0.0f32; hd];
        let mut kv_mem = vec![0.0f32; hd];
        let mut delta = vec![0.0f32; hd];

        for ti in 0..t {
            for h in 0..nh {
                let base = h * hd;
                for e in 0..hd {
                    let idx = ti * qd + base + e;
                    let gate = -softplus(g_raw[idx] + dt[base + e])
                        * (a_log[base + e].clamp(-10.0, 4.0)).exp();
                    let gate = gate.clamp(-15.0, cfg.kda_decay_max);
                    decay[e] = if cfg.is_v2 {
                        gate.exp()
                    } else {
                        gate.clamp(-10.0, 0.0).exp()
                    };
                }
                let beta = sigmoid(beta_raw[ti * nh + h]);
                let s = &mut state[h * hd * hd..(h + 1) * hd * hd];
                for a in 0..hd {
                    let dcy = decay[a];
                    for b in 0..hd {
                        s[a * hd + b] *= dcy;
                    }
                }
                kv_mem.fill(0.0);
                for a in 0..hd {
                    axpy_f32_slices(&mut kv_mem, k[ti * qd + base + a], &s[a * hd..(a + 1) * hd]);
                }
                for b in 0..hd {
                    delta[b] = (v[ti * qd + base + b] - kv_mem[b]) * beta;
                }
                for a in 0..hd {
                    axpy_f32_slices(&mut s[a * hd..(a + 1) * hd], k[ti * qd + base + a], &delta);
                }
                let out_h = &mut out[ti * qd + base..ti * qd + base + hd];
                for a in 0..hd {
                    axpy_f32_slices(out_h, q[ti * qd + base + a] * kda_scale, &s[a * hd..(a + 1) * hd]);
                }
            }
        }

        if let Some(og_name) = &names.out_gate {
            if cfg.use_kda_out_gate && self.has_tensor(og_name) {
                let og = self.linear(og_name, x, t)?;
                for (o, &g) in out.iter_mut().zip(og.iter()) {
                    *o *= sigmoid(g);
                }
            }
        }

        let out = self.linear(&names.o, &out, t)?;
        debug_assert_eq!(out.len(), t * d);
        Ok(out)
    }

    fn cross_attn(
        &self,
        names: &CrossNames,
        x: &[f32],
        t: usize,
        k_lat: &[f32],
        v_lat: &[f32],
        use_rope: bool,
        rot_q_heads: usize,
        rot_kv_heads: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let qd = nh * hd;
        let nkv = k_lat.len() / (t * hd);
        if k_lat.len() != t * nkv * hd || v_lat.len() != k_lat.len() {
            bail!("cross KV shape mismatch: t={t}, head_dim={hd}, len={}", k_lat.len());
        }
        let rep = nh / nkv;

        let mut q = self.linear(&names.q, x, t)?;
        let gate_raw = self.linear(&names.g, x, t)?;
        let qw = self.vec(&names.q_norm)?;
        for ti in 0..t {
            for h in 0..nh {
                let base = ti * qd + h * hd;
                rmsnorm_slice(&mut q[base..base + hd], &qw, cfg.rms_eps);
            }
        }
        let mut k = k_lat.to_vec();
        if let Some(kn_name) = &names.k_norm {
            if cfg.use_cross_k_norm && self.has_tensor(kn_name) {
                let kw = self.vec(kn_name)?;
                for ti in 0..t {
                    for h in 0..nkv {
                        let base = ti * nkv * hd + h * hd;
                        rmsnorm_slice(&mut k[base..base + hd], &kw, cfg.rms_eps);
                    }
                }
            }
        }
        if use_rope && rot_kv_heads > 0 {
            let (cos, sin) = rope_cache(t, hd, cfg.rope_theta);
            apply_rope_partial(&mut q, t, nh, rot_q_heads, hd, &cos, &sin);
            apply_rope_partial(&mut k, t, nkv, rot_kv_heads, hd, &cos, &sin);
        }

        let null_sink = if cfg.use_null_sink {
            if let Some(ns_name) = &names.null_sink {
                if self.has_tensor(ns_name) {
                    Some(self.vec(ns_name)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let base_scale = (hd as f32).sqrt().recip();

        let mut ctx = vec![0.0f32; t * qd];
        for h in 0..nh {
            let kh = h / rep;
            for i in 0..t {
                let j_end = if cfg.use_causal_le_cross {
                    i + 1
                } else if i == 0 {
                    1
                } else {
                    i
                };
                let scale = if cfg.use_log_n && j_end > cfg.train_seq_len {
                    base_scale * ((j_end as f32).ln() / (cfg.train_seq_len as f32).ln()).max(1.0)
                } else {
                    base_scale
                };
                let mut scores = Vec::with_capacity(j_end);
                let qi = &q[i * qd + h * hd..i * qd + (h + 1) * hd];
                for j in 0..j_end {
                    let kj = &k[j * nkv * hd + kh * hd..j * nkv * hd + (kh + 1) * hd];
                    scores.push(dot_f32_slices(qi, kj) * scale);
                }
                let lse = softmax_in_place_lse(&mut scores);
                let out = &mut ctx[i * qd + h * hd..i * qd + (h + 1) * hd];
                for (o, &s) in scores.iter().enumerate() {
                    axpy_f32_slices(out, s, &v_lat[o * nkv * hd + kh * hd..o * nkv * hd + (kh + 1) * hd]);
                }
                if let Some(ns) = &null_sink {
                    let sink_scale = sigmoid(lse - ns[h]);
                    for v in out.iter_mut() {
                        *v *= sink_scale;
                    }
                }
            }
        }

        for ti in 0..t {
            for i in 0..qd {
                ctx[ti * qd + i] *= sigmoid(gate_raw[ti * qd + i]);
            }
        }
        let out = self.linear(&names.o, &ctx, t)?;
        debug_assert_eq!(out.len(), t * cfg.d_model);
        Ok(out)
    }

    fn moe(&self, prefix: &str, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let e_count = cfg.n_experts;
        let f = cfg.exp_ffn;

        let router = self.linear(&format!("{prefix}.ffn_gate_inp.weight"), x, t)?;
        let bias = self.vec(&format!("{prefix}.ffn_exp_bias"))?;
        if bias.len() != e_count {
            bail!("'{prefix}.ffn_exp_bias' has {} values, expected {e_count}", bias.len());
        }

        let mut out = self.swiglu(
            &format!("{prefix}.ffn_gate_up_shexp.weight"),
            &format!("{prefix}.ffn_down_shexp.weight"),
            x,
            t,
        )?;
        let sg_name = if self.has_tensor(&format!("{prefix}.ffn_gate_shexp.weight")) {
            Some(format!("{prefix}.ffn_gate_shexp.weight"))
        } else if self.has_tensor(&format!("{prefix}.ffn_gate_inp_shexp.weight")) {
            Some(format!("{prefix}.ffn_gate_inp_shexp.weight"))
        } else {
            None
        };
        if let Some(ref sgn) = sg_name {
            let sg = self.linear(sgn, x, t)?;
            for ti in 0..t {
                let s = sigmoid(sg[ti]);
                for i in 0..d {
                    out[ti * d + i] *= s;
                }
            }
        }

        let gu_name = format!("{prefix}.ffn_gate_up_exps.weight");
        let down_name = format!("{prefix}.ffn_down_exps.weight");
        let gu_ti = self.t(&gu_name)?;
        let down_ti = self.t(&down_name)?;
        if gu_ti.dims[0] as usize != d
            || gu_ti.dims[1] as usize != 2 * f
            || gu_ti.dims[2] as usize != e_count
        {
            bail!("'{gu_name}' dims {:?} do not match [d, 2*exp_ffn, experts]", &gu_ti.dims[..gu_ti.n_dims as usize]);
        }
        if down_ti.dims[0] as usize != f
            || down_ti.dims[1] as usize != d
            || down_ti.dims[2] as usize != e_count
        {
            bail!("'{down_name}' dims {:?} do not match [exp_ffn, d, experts]", &down_ti.dims[..down_ti.n_dims as usize]);
        }

        for ti in 0..t {
            let mut biased: Vec<(f32, usize)> = (0..e_count)
                .map(|e| (sigmoid(router[ti * e_count + e]) + bias[e], e))
                .collect();
            biased.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let sel = &biased[..cfg.top_k];
            let sum: f32 = sel.iter().map(|&(_, e)| sigmoid(router[ti * e_count + e])).sum();
            let denom = sum.max(1e-6);

            let xr = &x[ti * d..(ti + 1) * d];
            for &(_, e) in sel {
                let w = sigmoid(router[ti * e_count + e]) / denom;
                let gu = self.linear_rows(&gu_name, e * 2 * f, 2 * f, xr, 1, d)?;
                let mut act = vec![0.0f32; f];
                for i in 0..f {
                    act[i] = silu(gu[i]) * gu[f + i];
                }
                let ye = self.linear_rows(&down_name, e * d, d, &act, 1, f)?;
                axpy_f32_slices(&mut out[ti * d..(ti + 1) * d], w, &ye);
            }
        }
        Ok(out)
    }

    fn enc_block(&self, i: usize, x: &[f32], t: usize) -> Result<Vec<f32>> {
        let p = format!("enc.{i}");
        let mut h = x.to_vec();
        let xn = self.rmsnorm(x, &format!("{p}.attn_norm.weight"), t)?;
        let a = if self.cfg.enc_is_kda(i) {
            self.kda(
                &KdaNames {
                    q: format!("{p}.kda_q.weight"),
                    k: format!("{p}.kda_k.weight"),
                    v: format!("{p}.kda_v.weight"),
                    g: format!("{p}.kda_g.weight"),
                    o: format!("{p}.kda_o.weight"),
                    beta: format!("{p}.kda_beta.weight"),
                    a_log: format!("{p}.kda_a_log"),
                    dt_bias: format!("{p}.kda_dt_bias"),
                    qkv_conv: if self.cfg.use_kda_conv4 {
                        Some(format!("{p}.kda_qkv_conv.weight"))
                    } else {
                        None
                    },
                    out_gate: if self.cfg.use_kda_out_gate {
                        Some(format!("{p}.kda_out_gate.weight"))
                    } else {
                        None
                    },
                },
                &xn,
                t,
            )?
        } else {
            self.self_attn(
                &AttnNames {
                    q: format!("{p}.attn_q.weight"),
                    k: format!("{p}.attn_k.weight"),
                    v: format!("{p}.attn_v.weight"),
                    o: format!("{p}.attn_o.weight"),
                    g: format!("{p}.attn_g.weight"),
                    q_norm: format!("{p}.attn_q_norm.weight"),
                    k_norm: format!("{p}.attn_k_norm.weight"),
                },
                &xn,
                t,
                self.cfg.enc_use_rope(i),
                self.cfg.enc_swa(i),
            )?
        };
        add_in_place(&mut h, &a);
        let xn2 = self.rmsnorm(&h, &format!("{p}.ffn_norm.weight"), t)?;
        let ffn = self.swiglu(
            &format!("{p}.ffn_gate_up.weight"),
            &format!("{p}.ffn_down.weight"),
            &xn2,
            t,
        )?;
        add_in_place(&mut h, &ffn);
        Ok(h)
    }

    fn dec_block(
        &self,
        i: usize,
        x: &[f32],
        t: usize,
        k_low: &[f32],
        v_low: &[f32],
        k_high: &[f32],
        v_high: &[f32],
    ) -> Result<Vec<f32>> {
        let p = format!("dec.{i}");
        let mut h = x.to_vec();
        let xn = self.rmsnorm(x, &format!("{p}.attn_norm.weight"), t)?;
        let a = if self.cfg.dec_is_cross(i) {
            if self.cfg.is_v2 {
                let rot_q = self.cfg.rot_q_heads_global();
                let rot_kv = self.cfg.rot_kv_heads_global();
                self.cross_attn(
                    &CrossNames {
                        q: format!("{p}.cross_q.weight"),
                        g: format!("{p}.cross_g.weight"),
                        o: format!("{p}.cross_o.weight"),
                        q_norm: format!("{p}.cross_q_norm.weight"),
                        k_norm: if self.cfg.use_cross_k_norm {
                            Some(format!("{p}.cross_k_norm.weight"))
                        } else {
                            None
                        },
                        null_sink: if self.cfg.use_null_sink {
                            Some(format!("{p}.cross_null_sink"))
                        } else {
                            None
                        },
                    },
                    &xn,
                    t,
                    k_low,
                    v_low,
                    rot_kv > 0,
                    rot_q,
                    rot_kv,
                )?
            } else {
                let high = self.cfg.dec_uses_high(i);
                let kl = if high { k_high } else { k_low };
                let vl = if high { v_high } else { v_low };
                let nkv = kl.len() / (t * self.cfg.head_dim);
                self.cross_attn(
                    &CrossNames {
                        q: format!("{p}.cross_q.weight"),
                        g: format!("{p}.cross_g.weight"),
                        o: format!("{p}.cross_o.weight"),
                        q_norm: format!("{p}.cross_q_norm.weight"),
                        k_norm: None,
                        null_sink: None,
                    },
                    &xn,
                    t,
                    kl,
                    vl,
                    !high,
                    if high { 0 } else { self.cfg.n_heads },
                    if high { 0 } else { nkv },
                )?
            }
        } else {
            self.self_attn(
                &AttnNames {
                    q: format!("{p}.attn_q.weight"),
                    k: format!("{p}.attn_k.weight"),
                    v: format!("{p}.attn_v.weight"),
                    o: format!("{p}.attn_o.weight"),
                    g: format!("{p}.attn_g.weight"),
                    q_norm: format!("{p}.attn_q_norm.weight"),
                    k_norm: format!("{p}.attn_k_norm.weight"),
                },
                &xn,
                t,
                true,
                Some(self.cfg.swa_window),
            )?
        };
        add_in_place(&mut h, &a);
        let xn2 = self.rmsnorm(&h, &format!("{p}.ffn_norm.weight"), t)?;
        let ffn = self.moe(&p, &xn2, t)?;
        add_in_place(&mut h, &ffn);
        Ok(h)
    }

    /// Full prefill forward. Returns logits `[tokens, vocab]`.
    pub fn forward(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty token sequence");
        }
        if tokens.len() > self.cfg.context_length {
            bail!(
                "sequence of {} tokens exceeds the model context length {}",
                tokens.len(),
                self.cfg.context_length
            );
        }
        let t = tokens.len();
        let cfg = &self.cfg;

        let emb = self.embed(tokens)?;
        let mut h = emb.clone();
        let mut kv_low_src: Option<Vec<f32>> = None;
        for i in 0..cfg.enc_layers {
            h = self.enc_block(i, &h, t)?;
            if !cfg.is_v2 && i == cfg.kv_low_layer {
                kv_low_src = Some(h.clone());
            }
        }
        let enc_out = self.rmsnorm(&h, "enc_norm.weight", t)?;

        let (k_low, v_low, k_high, v_high, mut dh) = if cfg.is_v2 {
            let glob = self.linear("kv_global_proj.weight", &enc_out, t)?;
            let (k_g, v_g) = split_half(&glob, t, cfg.kv_global_dim)?;
            let dh = if cfg.use_residual_bridge {
                let mut br = self.linear("bridge_proj.weight", &enc_out, t)?;
                let en = self.rmsnorm(&emb, "emb_norm.weight", t)?;
                let alpha = self.vec("bridge_emb_alpha")?[0];
                axpy_f32_slices(&mut br, alpha, &en);
                br
            } else {
                emb
            };
            (k_g, v_g, Vec::new(), Vec::new(), dh)
        } else {
            let kv_low_src = kv_low_src
                .ok_or_else(|| anyhow!("encoder never produced kv_low source (layer {})", cfg.kv_low_layer))?;
            let low = self.linear("kv_low_proj.weight", &kv_low_src, t)?;
            let (mut k_low, mut v_low) = split_half(&low, t, cfg.kv_low_dim)?;
            let high = self.linear("kv_high_proj.weight", &enc_out, t)?;
            let (mut k_high, mut v_high) = split_half(&high, t, cfg.kv_high_dim)?;
            if cfg.use_kv_ste {
                fake_quant_sym(&mut k_low, 127.0);
                fake_quant_sym(&mut v_low, 7.0);
                fake_quant_sym(&mut k_high, 127.0);
                fake_quant_sym(&mut v_high, 7.0);
            }
            (k_low, v_low, k_high, v_high, emb)
        };

        for i in 0..cfg.dec_layers {
            dh = self.dec_block(i, &dh, t, &k_low, &v_low, &k_high, &v_high)?;
        }
        let dn = self.rmsnorm(&dh, "dec_norm.weight", t)?;
        let logits = self.linear("output.weight", &dn, t)?;
        debug_assert_eq!(logits.len(), t * cfg.vocab_size);
        Ok(logits)
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.file.tensors.iter().map(|t| t.n_bytes).sum()
    }
}

impl AcedSession {
    pub fn new(model: AcedModel) -> Result<Self> {
        let quant = if model.cfg.is_v2 && model.cfg.head_dim % 32 == 0 {
            KvCacheQuant::Q8kQ4v
        } else if model.cfg.is_v2 {
            KvCacheQuant::Q8_0
        } else {
            KvCacheQuant::F32
        };
        Self::new_with_kv_quant(model, quant)
    }

    pub fn new_with_kv_quant(model: AcedModel, kv_quant: KvCacheQuant) -> Result<Self> {
        crate::gemv::configure_cpu_threads(None);
        let cfg = &model.cfg;
        let enc_norm = model.vec("enc_norm.weight")?;
        let dec_norm = model.vec("dec_norm.weight")?;
        let emb_norm = if cfg.is_v2 && cfg.use_residual_bridge {
            Some(model.vec("emb_norm.weight")?)
        } else {
            None
        };
        let bridge_emb_alpha = if cfg.is_v2 && cfg.use_residual_bridge {
            model.vec("bridge_emb_alpha")?[0]
        } else {
            0.0
        };

        let mut enc_caches = Vec::with_capacity(cfg.enc_layers);
        let mut enc_kda_states = Vec::with_capacity(cfg.enc_layers);
        let mut enc_kda_conv_states = Vec::with_capacity(cfg.enc_layers);
        let mut enc_attn_kv = Vec::with_capacity(cfg.enc_layers);
        let kda_state_len = cfg.kda_heads * cfg.kda_head_dim * cfg.kda_head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        for i in 0..cfg.enc_layers {
            let p = format!("enc.{i}");
            let attn_norm = model.vec(&format!("{p}.attn_norm.weight"))?;
            let ffn_norm = model.vec(&format!("{p}.ffn_norm.weight"))?;
            if cfg.enc_is_kda(i) {
                let dt = model.vec(&format!("{p}.kda_dt_bias"))?;
                let a_log = model.vec(&format!("{p}.kda_a_log"))?;
                let conv_name = format!("{p}.kda_qkv_conv.weight");
                let kda_qkv_conv = if cfg.use_kda_conv4 && model.has_tensor(&conv_name) {
                    enc_kda_conv_states.push(Some(vec![0.0f32; 3 * cfg.kda_dim * 3]));
                    Some(model.vec(&conv_name)?)
                } else {
                    enc_kda_conv_states.push(None);
                    None
                };
                enc_caches.push(EncLayerCache {
                    attn_norm,
                    ffn_norm,
                    kda_dt_bias: Some(dt),
                    kda_a_log: Some(a_log),
                    kda_qkv_conv,
                    attn_q_norm: None,
                    attn_k_norm: None,
                });
                enc_kda_states.push(Some(vec![0.0f32; kda_state_len]));
                enc_attn_kv.push(None);
            } else {
                let qn = model.vec(&format!("{p}.attn_q_norm.weight"))?;
                let kn = model.vec(&format!("{p}.attn_k_norm.weight"))?;
                enc_caches.push(EncLayerCache {
                    attn_norm,
                    ffn_norm,
                    kda_dt_bias: None,
                    kda_a_log: None,
                    kda_qkv_conv: None,
                    attn_q_norm: Some(qn),
                    attn_k_norm: Some(kn),
                });
                enc_kda_states.push(None);
                enc_kda_conv_states.push(None);
                let cap = cfg.enc_swa(i).unwrap_or(0);
                enc_attn_kv.push(Some(SwaRingCache::new(cap, kv_dim)));
            }
        }

        let mut dec_caches = Vec::with_capacity(cfg.dec_layers);
        let mut dec_attn_kv = Vec::with_capacity(cfg.dec_layers);
        for i in 0..cfg.dec_layers {
            let p = format!("dec.{i}");
            let attn_norm = model.vec(&format!("{p}.attn_norm.weight"))?;
            let ffn_norm = model.vec(&format!("{p}.ffn_norm.weight"))?;
            let exp_bias = model.vec(&format!("{p}.ffn_exp_bias"))?;
            let sg_name_opt = if model.has_tensor(&format!("{p}.ffn_gate_shexp.weight")) {
                Some(format!("{p}.ffn_gate_shexp.weight"))
            } else if model.has_tensor(&format!("{p}.ffn_gate_inp_shexp.weight")) {
                Some(format!("{p}.ffn_gate_inp_shexp.weight"))
            } else {
                None
            };
            let has_shared_gate = sg_name_opt.is_some();
            if cfg.dec_is_cross(i) {
                let qn = model.vec(&format!("{p}.cross_q_norm.weight"))?;
                let kn_name = format!("{p}.cross_k_norm.weight");
                let cross_k_norm = if cfg.use_cross_k_norm && model.has_tensor(&kn_name) {
                    Some(model.vec(&kn_name)?)
                } else {
                    None
                };
                let ns_name = format!("{p}.cross_null_sink");
                let cross_null_sink = if cfg.use_null_sink && model.has_tensor(&ns_name) {
                    Some(model.vec(&ns_name)?)
                } else {
                    None
                };
                dec_caches.push(DecLayerCache {
                    attn_norm,
                    ffn_norm,
                    exp_bias,
                    cross_q_norm: Some(qn),
                    cross_k_norm,
                    cross_null_sink,
                    attn_q_norm: None,
                    attn_k_norm: None,
                    has_shared_gate,
                });
                dec_attn_kv.push(None);
            } else {
                let qn = model.vec(&format!("{p}.attn_q_norm.weight"))?;
                let kn = model.vec(&format!("{p}.attn_k_norm.weight"))?;
                dec_caches.push(DecLayerCache {
                    attn_norm,
                    ffn_norm,
                    exp_bias,
                    cross_q_norm: None,
                    cross_k_norm: None,
                    cross_null_sink: None,
                    attn_q_norm: Some(qn),
                    attn_k_norm: Some(kn),
                    has_shared_gate,
                });
                dec_attn_kv.push(Some(SwaRingCache::new(cfg.swa_window, kv_dim)));
            }
        }

        let scratch = CpuScratch::new(cfg);
        let global_k_low = GlobalKvCache::new(KvCacheQuant::F32, cfg.kv_low_dim);
        let global_v_low = GlobalKvCache::new(KvCacheQuant::F32, cfg.kv_low_dim);
        let global_k_high = GlobalKvCache::new(KvCacheQuant::F32, cfg.kv_high_dim);
        let global_v_high = GlobalKvCache::new(KvCacheQuant::F32, cfg.kv_high_dim);
        let (k_quant, v_quant) = match kv_quant {
            KvCacheQuant::Q8kQ4v => (KvCacheQuant::Q8_0, KvCacheQuant::Q4_0),
            other => (other, other),
        };
        let global_k = GlobalKvCache::new(k_quant, cfg.kv_global_dim);
        let global_v = GlobalKvCache::new(v_quant, cfg.kv_global_dim);

        Ok(Self {
            model,
            pos: 0,
            enc_norm,
            dec_norm,
            emb_norm,
            bridge_emb_alpha,
            enc_caches,
            dec_caches,
            enc_kda_states,
            enc_kda_conv_states,
            enc_attn_kv,
            global_k_low,
            global_v_low,
            global_k_high,
            global_v_high,
            global_k,
            global_v,
            dec_attn_kv,
            scratch,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for st in self.enc_kda_states.iter_mut().flatten() {
            st.fill(0.0);
        }
        for st in self.enc_kda_conv_states.iter_mut().flatten() {
            st.fill(0.0);
        }
        for kv in self.enc_attn_kv.iter_mut().flatten() {
            kv.clear();
        }
        for kv in self.dec_attn_kv.iter_mut().flatten() {
            kv.clear();
        }
        self.global_k_low.clear();
        self.global_v_low.clear();
        self.global_k_high.clear();
        self.global_v_high.clear();
        self.global_k.clear();
        self.global_v.clear();
    }

    pub(crate) fn debug_kda_state(&self, layer: usize) -> &[f32] {
        self.enc_kda_states[layer].as_deref().unwrap_or(&[])
    }

    pub(crate) fn debug_global_k_low(&self) -> &[f32] {
        &self.global_k_low.f32_data
    }

    pub(crate) fn debug_global_v_low(&self) -> &[f32] {
        &self.global_v_low.f32_data
    }

    pub(crate) fn debug_global_k_high(&self) -> &[f32] {
        &self.global_k_high.f32_data
    }

    pub(crate) fn debug_global_v_high(&self) -> &[f32] {
        &self.global_v_high.f32_data
    }

    /// Incremental forward over `tokens` starting at `self.pos`.
    /// Returns logits `[tokens.len(), vocab_size]` and advances `self.pos`.
    pub fn forward_batch(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        self.forward_batch_internal(tokens, false)
    }

    fn forward_batch_internal(&mut self, tokens: &[usize], suffix_only: bool) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty token sequence");
        }
        let cfg = &self.model.cfg;
        let t = tokens.len();
        let pos0 = self.pos;
        if pos0 + t > cfg.context_length {
            bail!(
                "sequence pos {} + {} exceeds context length {}",
                pos0,
                t,
                cfg.context_length
            );
        }

        let d = cfg.d_model;
        let sc = &mut self.scratch;
        if sc.emb.len() < t * d {
            sc.emb.resize(t * d, 0.0);
            sc.h.resize(t * d, 0.0);
            sc.dh.resize(t * d, 0.0);
            sc.xn.resize(t * d, 0.0);
            sc.kv_low_src.resize(t * d, 0.0);
        }

        self.model.embed_into(tokens, &mut sc.emb[..t * d])?;
        sc.h[..t * d].copy_from_slice(&sc.emb[..t * d]);

        for i in 0..cfg.enc_layers {
            let p = format!("enc.{i}");
            rmsnorm_with_w_into(&sc.h[..t * d], &self.enc_caches[i].attn_norm, t, cfg.rms_eps, &mut sc.xn[..t * d])?;
            if cfg.enc_is_kda(i) {
                let dt = self.enc_caches[i].kda_dt_bias.as_ref().unwrap();
                let a_log = self.enc_caches[i].kda_a_log.as_ref().unwrap();
                let conv_w = self.enc_caches[i].kda_qkv_conv.as_deref();
                let state = self.enc_kda_states[i].as_mut().unwrap();
                let conv_state = self.enc_kda_conv_states[i].as_mut().map(|v| v.as_mut_slice());
                kda_cached_into(
                    &self.model,
                    &KdaNames {
                        q: format!("{p}.kda_q.weight"),
                        k: format!("{p}.kda_k.weight"),
                        v: format!("{p}.kda_v.weight"),
                        g: format!("{p}.kda_g.weight"),
                        o: format!("{p}.kda_o.weight"),
                        beta: format!("{p}.kda_beta.weight"),
                        a_log: format!("{p}.kda_a_log"),
                        dt_bias: format!("{p}.kda_dt_bias"),
                        qkv_conv: None,
                        out_gate: if cfg.use_kda_out_gate {
                            Some(format!("{p}.kda_out_gate.weight"))
                        } else {
                            None
                        },
                    },
                    t,
                    dt,
                    a_log,
                    conv_w,
                    state,
                    conv_state,
                    sc,
                )?;
            } else {
                let qw = self.enc_caches[i].attn_q_norm.as_ref().unwrap();
                let kw = self.enc_caches[i].attn_k_norm.as_ref().unwrap();
                let kv_cache = self.enc_attn_kv[i].as_mut().unwrap();
                self_attn_cached_into(
                    &self.model,
                    &AttnNames {
                        q: format!("{p}.attn_q.weight"),
                        k: format!("{p}.attn_k.weight"),
                        v: format!("{p}.attn_v.weight"),
                        o: format!("{p}.attn_o.weight"),
                        g: format!("{p}.attn_g.weight"),
                        q_norm: format!("{p}.attn_q_norm.weight"),
                        k_norm: format!("{p}.attn_k_norm.weight"),
                    },
                    pos0,
                    t,
                    qw,
                    kw,
                    cfg.enc_use_rope(i),
                    cfg.enc_swa(i),
                    kv_cache,
                    sc,
                )?;
            }
            add_in_place(&mut sc.h[..t * d], &sc.ffn_out[..t * d]);
            rmsnorm_with_w_into(&sc.h[..t * d], &self.enc_caches[i].ffn_norm, t, cfg.rms_eps, &mut sc.xn[..t * d])?;
            swiglu_into(
                &self.model,
                &format!("{p}.ffn_gate_up.weight"),
                &format!("{p}.ffn_down.weight"),
                t,
                cfg.enc_ffn,
                sc,
            )?;
            add_in_place(&mut sc.h[..t * d], &sc.ffn_out[..t * d]);
            if !cfg.is_v2 && i == cfg.kv_low_layer {
                sc.kv_low_src[..t * d].copy_from_slice(&sc.h[..t * d]);
            }
        }

        rmsnorm_with_w_into(&sc.h[..t * d], &self.enc_norm, t, cfg.rms_eps, &mut sc.xn[..t * d])?;

        let (cos_new, sin_new) = rope_range(pos0, t, cfg.head_dim, cfg.rope_theta);
        if cfg.is_v2 {
            let gdim = cfg.kv_global_dim;
            if sc.kv_tmp.len() < t * 2 * gdim {
                sc.kv_tmp.resize(t * 2 * gdim, 0.0);
                sc.k_low_new.resize(t * gdim, 0.0);
                sc.v_low_new.resize(t * gdim, 0.0);
            }
            self.model.linear_into("kv_global_proj.weight", &sc.xn[..t * d], t, &mut sc.kv_tmp[..t * 2 * gdim])?;
            split_half_into(&sc.kv_tmp[..t * 2 * gdim], t, gdim, &mut sc.k_low_new[..t * gdim], &mut sc.v_low_new[..t * gdim])?;
            self.global_k.append_tokens(&sc.k_low_new[..t * gdim], t)?;
            self.global_v.append_tokens(&sc.v_low_new[..t * gdim], t)?;
        } else {
            let ldim = cfg.kv_low_dim;
            let hdim = cfg.kv_high_dim;
            let max_kv = t * 2 * ldim.max(hdim);
            if sc.kv_tmp.len() < max_kv {
                sc.kv_tmp.resize(max_kv, 0.0);
                sc.k_low_new.resize(t * ldim, 0.0);
                sc.v_low_new.resize(t * ldim, 0.0);
                sc.k_high_new.resize(t * hdim, 0.0);
                sc.v_high_new.resize(t * hdim, 0.0);
            }
            self.model.linear_into("kv_low_proj.weight", &sc.kv_low_src[..t * d], t, &mut sc.kv_tmp[..t * 2 * ldim])?;
            split_half_into(&sc.kv_tmp[..t * 2 * ldim], t, ldim, &mut sc.k_low_new[..t * ldim], &mut sc.v_low_new[..t * ldim])?;
            self.model.linear_into("kv_high_proj.weight", &sc.xn[..t * d], t, &mut sc.kv_tmp[..t * 2 * hdim])?;
            split_half_into(&sc.kv_tmp[..t * 2 * hdim], t, hdim, &mut sc.k_high_new[..t * hdim], &mut sc.v_high_new[..t * hdim])?;
            if cfg.use_kv_ste {
                fake_quant_sym(&mut sc.k_low_new[..t * ldim], 127.0);
                fake_quant_sym(&mut sc.v_low_new[..t * ldim], 7.0);
                fake_quant_sym(&mut sc.k_high_new[..t * hdim], 127.0);
                fake_quant_sym(&mut sc.v_high_new[..t * hdim], 7.0);
            }
            let low_heads = cfg.kv_heads(ldim);
            apply_rope(&mut sc.k_low_new[..t * ldim], t, low_heads, cfg.head_dim, &cos_new, &sin_new);
            self.global_k_low.append_tokens(&sc.k_low_new[..t * ldim], t)?;
            self.global_v_low.append_tokens(&sc.v_low_new[..t * ldim], t)?;
            self.global_k_high.append_tokens(&sc.k_high_new[..t * hdim], t)?;
            self.global_v_high.append_tokens(&sc.v_high_new[..t * hdim], t)?;
        }

        // Suffix-Only Prefill for ACED v2: when prefilling (t > 1) and only the last token's logits
        // are needed, decoder layers only need the last `min(t, swa_window)` tokens (or 1 if no SWA).
        let (dec_start, dec_t) = if suffix_only && cfg.is_v2 && t > 1 {
            let s_len = if cfg.dec_swa_layers.is_empty() {
                1
            } else {
                t.min(cfg.swa_window)
            };
            (t - s_len, s_len)
        } else {
            (0, t)
        };
        let dec_pos0 = pos0 + dec_start;

        if cfg.is_v2 && cfg.use_residual_bridge {
            let enc_suf = &sc.xn[dec_start * d..t * d];
            let emb_suf = &sc.emb[dec_start * d..t * d];
            self.model.linear_into("bridge_proj.weight", enc_suf, dec_t, &mut sc.dh[..dec_t * d])?;
            let en_w = self.emb_norm.as_ref().unwrap();
            rmsnorm_with_w_into(emb_suf, en_w, dec_t, cfg.rms_eps, &mut sc.h[..dec_t * d])?;
            axpy_f32_slices(&mut sc.dh[..dec_t * d], self.bridge_emb_alpha, &sc.h[..dec_t * d]);
        } else {
            sc.dh[..dec_t * d].copy_from_slice(&sc.emb[dec_start * d..t * d]);
        }

        let half = cfg.head_dim / 2;
        let cos_dec = &cos_new[dec_start * half..t * half];
        let sin_dec = &sin_new[dec_start * half..t * half];

        for i in 0..cfg.dec_layers {
            let p = format!("dec.{i}");
            rmsnorm_with_w_into(&sc.dh[..dec_t * d], &self.dec_caches[i].attn_norm, dec_t, cfg.rms_eps, &mut sc.xn[..dec_t * d])?;
            if cfg.dec_is_cross(i) {
                let qw = self.dec_caches[i].cross_q_norm.as_ref().unwrap();
                let kw = self.dec_caches[i].cross_k_norm.as_deref();
                let ns = self.dec_caches[i].cross_null_sink.as_deref();
                if cfg.is_v2 {
                    cross_attn_cached_into(
                        &self.model,
                        &CrossNames {
                            q: format!("{p}.cross_q.weight"),
                            g: format!("{p}.cross_g.weight"),
                            o: format!("{p}.cross_o.weight"),
                            q_norm: format!("{p}.cross_q_norm.weight"),
                            k_norm: None,
                            null_sink: None,
                        },
                        dec_pos0,
                        dec_t,
                        qw,
                        kw,
                        ns,
                        &self.global_k,
                        &self.global_v,
                        cfg.rot_q_heads_global(),
                        cfg.rot_kv_heads_global(),
                        true,
                        cos_dec,
                        sin_dec,
                        sc,
                    )?;
                } else {
                    let high = cfg.dec_uses_high(i);
                    let k_cache = if high { &self.global_k_high } else { &self.global_k_low };
                    let v_cache = if high { &self.global_v_high } else { &self.global_v_low };
                    let nkv = k_cache.kv_dim / cfg.head_dim;
                    cross_attn_cached_into(
                        &self.model,
                        &CrossNames {
                            q: format!("{p}.cross_q.weight"),
                            g: format!("{p}.cross_g.weight"),
                            o: format!("{p}.cross_o.weight"),
                            q_norm: format!("{p}.cross_q_norm.weight"),
                            k_norm: None,
                            null_sink: None,
                        },
                        dec_pos0,
                        dec_t,
                        qw,
                        None,
                        None,
                        k_cache,
                        v_cache,
                        if high { 0 } else { cfg.n_heads },
                        if high { 0 } else { nkv },
                        false,
                        cos_dec,
                        sin_dec,
                        sc,
                    )?;
                }
            } else {
                let qw = self.dec_caches[i].attn_q_norm.as_ref().unwrap();
                let kw = self.dec_caches[i].attn_k_norm.as_ref().unwrap();
                let kv_cache = self.dec_attn_kv[i].as_mut().unwrap();
                self_attn_cached_into(
                    &self.model,
                    &AttnNames {
                        q: format!("{p}.attn_q.weight"),
                        k: format!("{p}.attn_k.weight"),
                        v: format!("{p}.attn_v.weight"),
                        o: format!("{p}.attn_o.weight"),
                        g: format!("{p}.attn_g.weight"),
                        q_norm: format!("{p}.attn_q_norm.weight"),
                        k_norm: format!("{p}.attn_k_norm.weight"),
                    },
                    dec_pos0,
                    dec_t,
                    qw,
                    kw,
                    true,
                    Some(cfg.swa_window),
                    kv_cache,
                    sc,
                )?;
            }
            add_in_place(&mut sc.dh[..dec_t * d], &sc.ffn_out[..dec_t * d]);
            rmsnorm_with_w_into(&sc.dh[..dec_t * d], &self.dec_caches[i].ffn_norm, dec_t, cfg.rms_eps, &mut sc.xn[..dec_t * d])?;
            moe_cached_into(
                &self.model,
                &p,
                dec_t,
                &self.dec_caches[i].exp_bias,
                self.dec_caches[i].has_shared_gate,
                sc,
            )?;
            add_in_place(&mut sc.dh[..dec_t * d], &sc.ffn_out[..dec_t * d]);
        }

        self.pos = pos0 + t;
        let out_t = if suffix_only { 1 } else { dec_t };
        let dn_off = if suffix_only { (dec_t - 1) * d } else { 0 };
        rmsnorm_with_w_into(&sc.dh[dn_off..dec_t * d], &self.dec_norm, out_t, cfg.rms_eps, &mut sc.xn[..out_t * d])?;
        let vocab = cfg.vocab_size;
        if sc.logits.len() < out_t * vocab {
            sc.logits.resize(out_t * vocab, 0.0);
        }
        self.model.linear_into("output.weight", &sc.xn[..out_t * d], out_t, &mut sc.logits[..out_t * vocab])?;
        Ok(sc.logits[..out_t * vocab].to_vec())
    }

    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        let logits = self.forward_batch_internal(tokens, true)?;
        let vocab = self.model.cfg.vocab_size;
        if logits.len() == vocab {
            return Ok(logits);
        }
        let t = tokens.len();
        Ok(logits[(t - 1) * vocab..t * vocab].to_vec())
    }

    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        self.forward_batch_internal(&[token], false)
    }
}

/// Compare incremental `AcedSession` (prefill split + step) against full `AcedModel::forward`.
pub fn verify_session_parity(path: &Path, tokens: &[usize]) -> Result<f32> {
    if tokens.len() < 2 {
        bail!("need at least 2 tokens for parity check");
    }
    let oracle_model = AcedModel::open(path)?;
    let oracle_logits = oracle_model.forward(tokens)?;
    let vocab = oracle_model.cfg.vocab_size;

    let mut sess = AcedSession::new_with_kv_quant(oracle_model, KvCacheQuant::F32)?;
    let split = tokens.len() / 2;
    let mut sess_logits = sess.forward_batch(&tokens[..split])?;
    for &tok in &tokens[split..] {
        let step_l = sess.step(tok)?;
        sess_logits.extend_from_slice(&step_l);
    }

    let mut max_diff = 0.0f32;
    for (&a, &b) in oracle_logits.iter().zip(sess_logits.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    let last_o = &oracle_logits[(tokens.len() - 1) * vocab..];
    let last_s = &sess_logits[(tokens.len() - 1) * vocab..];
    let arg_o = last_o.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0);
    let arg_s = last_s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0);
    if arg_o != arg_s {
        bail!("top-1 mismatch between oracle ({arg_o:?}) and incremental session ({arg_s:?}), max_diff={max_diff}");
    }
    Ok(max_diff)
}

pub fn sample_top_k(logits: &[f32], temp: f32, top_k: usize, rng: &mut u64) -> usize {
    if temp <= 0.0 || top_k <= 1 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let mut pairs: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &v)| (v / temp, i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.truncate(top_k.min(pairs.len()));
    let max_v = pairs[0].0;
    let mut probs: Vec<f32> = pairs.iter().map(|&(v, _)| (v - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum::<f32>().max(1e-30);
    for p in &mut probs {
        *p /= sum;
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let u = ((*rng >> 11) as f64 / (1u64 << 53) as f64) as f32;
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u <= cdf {
            return pairs[i].1;
        }
    }
    pairs[0].1
}

fn rmsnorm_with_w_into(x: &[f32], w: &[f32], t: usize, eps: f32, out: &mut [f32]) -> Result<()> {
    let d = w.len();
    if x.len() != t * d || out.len() != t * d {
        bail!("rmsnorm input/output len mismatch");
    }
    for ti in 0..t {
        let xr = &x[ti * d..(ti + 1) * d];
        let ms = dot_f32_slices(xr, xr) / d as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        let dst = &mut out[ti * d..(ti + 1) * d];
        for i in 0..d {
            dst[i] = xr[i] * scale * w[i];
        }
    }
    Ok(())
}

fn swiglu_into(
    model: &AcedModel,
    gate_up: &str,
    down: &str,
    t: usize,
    f: usize,
    sc: &mut CpuScratch,
) -> Result<()> {
    let d = model.cfg.d_model;
    let x = &sc.xn[..t * d];
    if sc.ffn_gu.len() < t * 2 * f {
        sc.ffn_gu.resize(t * 2 * f, 0.0);
        sc.ffn_act.resize(t * f, 0.0);
    }
    if sc.ffn_out.len() < t * d {
        sc.ffn_out.resize(t * d, 0.0);
    }
    model.linear_into(gate_up, x, t, &mut sc.ffn_gu[..t * 2 * f])?;
    for ti in 0..t {
        let row = &sc.ffn_gu[ti * 2 * f..(ti + 1) * 2 * f];
        let act = &mut sc.ffn_act[ti * f..(ti + 1) * f];
        for i in 0..f {
            act[i] = silu(row[i]) * row[f + i];
        }
    }
    model.linear_into(down, &sc.ffn_act[..t * f], t, &mut sc.ffn_out[..t * d])
}

#[allow(clippy::too_many_arguments)]
fn self_attn_cached_into(
    model: &AcedModel,
    names: &AttnNames,
    pos0: usize,
    t: usize,
    qw: &[f32],
    kw: &[f32],
    use_rope: bool,
    swa: Option<usize>,
    kv_cache: &mut SwaRingCache,
    sc: &mut CpuScratch,
) -> Result<()> {
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let x = &sc.xn[..t * d];
    let hd = cfg.head_dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let rep = nh / nkv;

    if sc.q.len() < t * qd {
        sc.q.resize(t * qd, 0.0);
        sc.k.resize(t * qd, 0.0);
        sc.v.resize(t * qd, 0.0);
        sc.g.resize(t * qd, 0.0);
        sc.attn_ctx.resize(t * qd, 0.0);
    }
    if sc.ffn_out.len() < t * d {
        sc.ffn_out.resize(t * d, 0.0);
    }

    model.linear_into(&names.q, x, t, &mut sc.q[..t * qd])?;
    model.linear_into(&names.k, x, t, &mut sc.k[..t * kvd])?;
    model.linear_into(&names.v, x, t, &mut sc.v[..t * kvd])?;
    model.linear_into(&names.g, x, t, &mut sc.g[..t * qd])?;

    for ti in 0..t {
        for h in 0..nh {
            let base = ti * qd + h * hd;
            rmsnorm_slice(&mut sc.q[base..base + hd], qw, cfg.rms_eps);
        }
        for h in 0..nkv {
            let base = ti * kvd + h * hd;
            rmsnorm_slice(&mut sc.k[base..base + hd], kw, cfg.rms_eps);
        }
    }
    if use_rope {
        let (cos, sin) = rope_range(pos0, t, hd, cfg.rope_theta);
        apply_rope(&mut sc.q[..t * qd], t, nh, hd, &cos, &sin);
        apply_rope(&mut sc.k[..t * kvd], t, nkv, hd, &cos, &sin);
    }

    let total_t = pos0 + t;
    let window = swa.unwrap_or(total_t.max(1));
    let scale = (hd as f32).sqrt().recip();
    sc.attn_ctx[..t * qd].fill(0.0);
    for h in 0..nh {
        let kh = h / rep;
        for ti in 0..t {
            let abs_i = pos0 + ti;
            let j0 = abs_i.saturating_sub(window.saturating_sub(1));
            sc.attn_scores.clear();
            let qi = &sc.q[ti * qd + h * hd..ti * qd + (h + 1) * hd];
            for j in j0..=abs_i {
                let k_tok = if j >= pos0 {
                    &sc.k[(j - pos0) * kvd..(j - pos0 + 1) * kvd]
                } else {
                    kv_cache.get_token(j).0
                };
                sc.attn_scores.push(dot_f32_slices(qi, &k_tok[kh * hd..(kh + 1) * hd]) * scale);
            }
            softmax_in_place(&mut sc.attn_scores);
            let out = &mut sc.attn_ctx[ti * qd + h * hd..ti * qd + (h + 1) * hd];
            for (o, &s) in sc.attn_scores.iter().enumerate() {
                let j = j0 + o;
                let v_tok = if j >= pos0 {
                    &sc.v[(j - pos0) * kvd..(j - pos0 + 1) * kvd]
                } else {
                    kv_cache.get_token(j).1
                };
                axpy_f32_slices(out, s, &v_tok[kh * hd..(kh + 1) * hd]);
            }
        }
    }

    for ti in 0..t {
        kv_cache.append_token(
            pos0 + ti,
            &sc.k[ti * kvd..(ti + 1) * kvd],
            &sc.v[ti * kvd..(ti + 1) * kvd],
        );
    }

    for i in 0..t * qd {
        sc.attn_ctx[i] *= sigmoid(sc.g[i]);
    }
    model.linear_into(&names.o, &sc.attn_ctx[..t * qd], t, &mut sc.ffn_out[..t * d])
}

#[allow(clippy::too_many_arguments)]
fn kda_cached_into(
    model: &AcedModel,
    names: &KdaNames,
    t: usize,
    dt: &[f32],
    a_log: &[f32],
    conv_w: Option<&[f32]>,
    state: &mut [f32],
    conv_state: Option<&mut [f32]>,
    sc: &mut CpuScratch,
) -> Result<()> {
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let x = &sc.xn[..t * d];
    let hd = cfg.kda_head_dim;
    let nh = cfg.kda_heads;
    let qd = cfg.kda_dim;

    if sc.q.len() < t * qd {
        sc.q.resize(t * qd, 0.0);
        sc.k.resize(t * qd, 0.0);
        sc.v.resize(t * qd, 0.0);
        sc.g.resize(t * qd, 0.0);
        sc.attn_ctx.resize(t * qd, 0.0);
    }
    if sc.beta.len() < t * nh {
        sc.beta.resize(t * nh, 0.0);
    }
    if sc.ffn_out.len() < t * d {
        sc.ffn_out.resize(t * d, 0.0);
    }

    model.linear_into(&names.q, x, t, &mut sc.q[..t * qd])?;
    model.linear_into(&names.k, x, t, &mut sc.k[..t * qd])?;
    model.linear_into(&names.v, x, t, &mut sc.v[..t * qd])?;
    model.linear_into(&names.g, x, t, &mut sc.g[..t * qd])?;
    model.linear_into(&names.beta, x, t, &mut sc.beta[..t * nh])?;

    if let (Some(cw), Some(cs)) = (conv_w, conv_state) {
        apply_kda_conv4_silu(&mut sc.q[..t * qd], &mut sc.k[..t * qd], &mut sc.v[..t * qd], cw, cs, t, qd);
    }

    for ti in 0..t {
        for h in 0..nh {
            l2_normalize_slice(&mut sc.q[ti * qd + h * hd..ti * qd + (h + 1) * hd]);
            l2_normalize_slice(&mut sc.k[ti * qd + h * hd..ti * qd + (h + 1) * hd]);
        }
    }

    let kda_scale = if cfg.is_v2 { (hd as f32).sqrt().recip() } else { 1.0 };
    sc.attn_ctx[..t * qd].fill(0.0);

    #[derive(Clone, Copy)]
    struct SyncMutF32(*mut f32);
    unsafe impl Send for SyncMutF32 {}
    unsafe impl Sync for SyncMutF32 {}

    if t > 1 && nh >= 4 {
        use rayon::prelude::*;
        let ctx_ptr = SyncMutF32(sc.attn_ctx.as_mut_ptr());
        let q_sl = &sc.q[..t * qd];
        let k_sl = &sc.k[..t * qd];
        let v_sl = &sc.v[..t * qd];
        let g_sl = &sc.g[..t * qd];
        let beta_sl = &sc.beta[..t * nh];
        let decay_max = cfg.kda_decay_max;
        let is_v2 = cfg.is_v2;
        state
            .par_chunks_mut(hd * hd)
            .enumerate()
            .for_each(|(h, s)| {
                let ctx_p = ctx_ptr;
                let base = h * hd;
                let mut decay = vec![0.0f32; hd];
                let mut kv_mem = vec![0.0f32; hd];
                let mut delta = vec![0.0f32; hd];
                for ti in 0..t {
                    for e in 0..hd {
                        let idx = ti * qd + base + e;
                        let gate = -softplus(g_sl[idx] + dt[base + e])
                            * (a_log[base + e].clamp(-10.0, 4.0)).exp();
                        let gate = gate.clamp(-15.0, decay_max);
                        decay[e] = if is_v2 {
                            gate.exp()
                        } else {
                            gate.clamp(-10.0, 0.0).exp()
                        };
                    }
                    let beta = sigmoid(beta_sl[ti * nh + h]);
                    for a in 0..hd {
                        let dcy = decay[a];
                        let row = &mut s[a * hd..(a + 1) * hd];
                        for x in row.iter_mut() {
                            *x *= dcy;
                        }
                    }
                    kv_mem.fill(0.0);
                    for a in 0..hd {
                        axpy_f32_slices(&mut kv_mem, k_sl[ti * qd + base + a], &s[a * hd..(a + 1) * hd]);
                    }
                    for b in 0..hd {
                        delta[b] = (v_sl[ti * qd + base + b] - kv_mem[b]) * beta;
                    }
                    for a in 0..hd {
                        axpy_f32_slices(&mut s[a * hd..(a + 1) * hd], k_sl[ti * qd + base + a], &delta);
                    }
                    let out_h = unsafe { std::slice::from_raw_parts_mut(ctx_p.0.add(ti * qd + base), hd) };
                    for a in 0..hd {
                        axpy_f32_slices(out_h, q_sl[ti * qd + base + a] * kda_scale, &s[a * hd..(a + 1) * hd]);
                    }
                }
            });
    } else {
        for ti in 0..t {
            for h in 0..nh {
                let base = h * hd;
                for e in 0..hd {
                    let idx = ti * qd + base + e;
                    let gate = -softplus(sc.g[idx] + dt[base + e])
                        * (a_log[base + e].clamp(-10.0, 4.0)).exp();
                    let gate = gate.clamp(-15.0, cfg.kda_decay_max);
                    sc.kda_decay[e] = if cfg.is_v2 {
                        gate.exp()
                    } else {
                        gate.clamp(-10.0, 0.0).exp()
                    };
                }
                let beta = sigmoid(sc.beta[ti * nh + h]);
                let s = &mut state[h * hd * hd..(h + 1) * hd * hd];
                for a in 0..hd {
                    let dcy = sc.kda_decay[a];
                    let row = &mut s[a * hd..(a + 1) * hd];
                    for x in row.iter_mut() {
                        *x *= dcy;
                    }
                }
                sc.kda_kv_mem.fill(0.0);
                for a in 0..hd {
                    axpy_f32_slices(&mut sc.kda_kv_mem, sc.k[ti * qd + base + a], &s[a * hd..(a + 1) * hd]);
                }
                for b in 0..hd {
                    sc.kda_delta[b] = (sc.v[ti * qd + base + b] - sc.kda_kv_mem[b]) * beta;
                }
                for a in 0..hd {
                    axpy_f32_slices(&mut s[a * hd..(a + 1) * hd], sc.k[ti * qd + base + a], &sc.kda_delta);
                }
                let out_h = &mut sc.attn_ctx[ti * qd + base..ti * qd + base + hd];
                for a in 0..hd {
                    axpy_f32_slices(out_h, sc.q[ti * qd + base + a] * kda_scale, &s[a * hd..(a + 1) * hd]);
                }
            }
        }
    }

    if let Some(og_name) = &names.out_gate {
        if cfg.use_kda_out_gate && model.has_tensor(og_name) {
            if sc.out_gate.len() < t * qd {
                sc.out_gate.resize(t * qd, 0.0);
            }
            model.linear_into(og_name, &sc.xn[..t * d], t, &mut sc.out_gate[..t * qd])?;
            for i in 0..t * qd {
                sc.attn_ctx[i] *= sigmoid(sc.out_gate[i]);
            }
        }
    }

    model.linear_into(&names.o, &sc.attn_ctx[..t * qd], t, &mut sc.ffn_out[..t * d])
}

#[allow(clippy::too_many_arguments)]
fn cross_attn_cached_into(
    model: &AcedModel,
    names: &CrossNames,
    pos0: usize,
    t: usize,
    qw: &[f32],
    kw: Option<&[f32]>,
    null_sink: Option<&[f32]>,
    k_cache: &GlobalKvCache,
    v_cache: &GlobalKvCache,
    rot_q_heads: usize,
    rot_kv_heads: usize,
    causal_le: bool,
    cos_q: &[f32],
    sin_q: &[f32],
    sc: &mut CpuScratch,
) -> Result<()> {
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let x = &sc.xn[..t * d];
    let hd = cfg.head_dim;
    let nh = cfg.n_heads;
    let qd = nh * hd;
    let nkv = k_cache.kv_dim / hd;
    let rep = nh / nkv;

    if sc.q.len() < t * qd {
        sc.q.resize(t * qd, 0.0);
        sc.g.resize(t * qd, 0.0);
        sc.attn_ctx.resize(t * qd, 0.0);
    }
    if sc.ffn_out.len() < t * d {
        sc.ffn_out.resize(t * d, 0.0);
    }

    model.linear_into(&names.q, x, t, &mut sc.q[..t * qd])?;
    model.linear_into(&names.g, x, t, &mut sc.g[..t * qd])?;
    for ti in 0..t {
        for h in 0..nh {
            let base = ti * qd + h * hd;
            rmsnorm_slice(&mut sc.q[base..base + hd], qw, cfg.rms_eps);
        }
    }
    if rot_q_heads > 0 {
        apply_rope_partial(&mut sc.q[..t * qd], t, nh, rot_q_heads, hd, cos_q, sin_q);
    }

    let base_scale = (hd as f32).sqrt().recip();
    let half = hd / 2;
    let (cos_all, sin_all) = if cfg.is_v2 && rot_kv_heads > 0 {
        rope_range(0, pos0 + t, hd, cfg.rope_theta)
    } else {
        (Vec::new(), Vec::new())
    };

    sc.attn_ctx[..t * qd].fill(0.0);
    let j_max_all = (pos0 + t).max(1);

    #[derive(Clone, Copy)]
    struct SyncMutF32Ptr(*mut f32);
    unsafe impl Send for SyncMutF32Ptr {}
    unsafe impl Sync for SyncMutF32Ptr {}

    if nh * t >= 8 && j_max_all >= 32 {
        use rayon::prelude::*;
        let kv_total = nkv * j_max_all;
        if sc.cross_k_tmp.len() < kv_total * hd {
            sc.cross_k_tmp.resize(kv_total * hd, 0.0);
            sc.cross_v_tmp.resize(kv_total * hd, 0.0);
        }
        let k_ptr = SyncMutF32Ptr(sc.cross_k_tmp.as_mut_ptr());
        let v_ptr = SyncMutF32Ptr(sc.cross_v_tmp.as_mut_ptr());
        (0..kv_total).into_par_iter().try_for_each(|idx| -> Result<()> {
            let kp = k_ptr;
            let vp = v_ptr;
            let kh = idx / j_max_all;
            let j = idx % j_max_all;
            let k_dst = unsafe { std::slice::from_raw_parts_mut(kp.0.add(idx * hd), hd) };
            k_cache.dequant_head_into(j, kh, hd, k_dst)?;
            if let Some(kn_w) = kw {
                rmsnorm_slice(k_dst, kn_w, cfg.rms_eps);
            }
            if cfg.is_v2 && kh < rot_kv_heads {
                let cs = &cos_all[j * half..(j + 1) * half];
                let sn = &sin_all[j * half..(j + 1) * half];
                for e in 0..half {
                    let x1 = k_dst[e];
                    let x2 = k_dst[half + e];
                    k_dst[e] = x1 * cs[e] - x2 * sn[e];
                    k_dst[half + e] = x1 * sn[e] + x2 * cs[e];
                }
            }
            let v_dst = unsafe { std::slice::from_raw_parts_mut(vp.0.add(idx * hd), hd) };
            v_cache.dequant_head_into(j, kh, hd, v_dst)?;
            Ok(())
        })?;
        let k_pre = &sc.cross_k_tmp[..kv_total * hd];
        let v_pre = &sc.cross_v_tmp[..kv_total * hd];
        let q_sl = &sc.q[..t * qd];
        let ctx_ptr = SyncMutF32Ptr(sc.attn_ctx.as_mut_ptr());
        (0..(nh * t)).into_par_iter().for_each(|pair_idx| {
            let ctx_p = ctx_ptr;
            let h = pair_idx / t;
            let ti = pair_idx % t;
            let kh = h / rep;
            let abs_i = pos0 + ti;
            let j_end = if causal_le || cfg.use_causal_le_cross {
                abs_i + 1
            } else if abs_i == 0 {
                1
            } else {
                abs_i
            };
            let scale = if cfg.use_log_n && j_end > cfg.train_seq_len {
                base_scale * ((j_end as f32).ln() / (cfg.train_seq_len as f32).ln()).max(1.0)
            } else {
                base_scale
            };
            let qi = &q_sl[ti * qd + h * hd..ti * qd + (h + 1) * hd];
            let k_kh = &k_pre[kh * j_max_all * hd..];
            let v_kh = &v_pre[kh * j_max_all * hd..];
            let mut scores = vec![0.0f32; j_end];
            for j in 0..j_end {
                scores[j] = dot_f32_slices(qi, &k_kh[j * hd..(j + 1) * hd]) * scale;
            }
            let lse = softmax_in_place_lse(&mut scores);
            let out = unsafe { std::slice::from_raw_parts_mut(ctx_p.0.add(ti * qd + h * hd), hd) };
            for (o, &s) in scores.iter().enumerate() {
                axpy_f32_slices(out, s, &v_kh[o * hd..(o + 1) * hd]);
            }
            if let Some(ns) = null_sink {
                let sink_scale = sigmoid(lse - ns[h]);
                for v in out.iter_mut() {
                    *v *= sink_scale;
                }
            }
        });
    } else {
        if sc.cross_k_tmp.len() < j_max_all * hd {
            sc.cross_k_tmp.resize(j_max_all * hd, 0.0);
            sc.cross_v_tmp.resize(j_max_all * hd, 0.0);
        }
        for kh in 0..nkv {
            let is_rot_kv = cfg.is_v2 && kh < rot_kv_heads;
            for j in 0..j_max_all {
                let k_dst = &mut sc.cross_k_tmp[j * hd..(j + 1) * hd];
                k_cache.dequant_head_into(j, kh, hd, k_dst)?;
                if let Some(kn_w) = kw {
                    rmsnorm_slice(k_dst, kn_w, cfg.rms_eps);
                }
                if is_rot_kv {
                    let cs = &cos_all[j * half..(j + 1) * half];
                    let sn = &sin_all[j * half..(j + 1) * half];
                    for e in 0..half {
                        let x1 = k_dst[e];
                        let x2 = k_dst[half + e];
                        k_dst[e] = x1 * cs[e] - x2 * sn[e];
                        k_dst[half + e] = x1 * sn[e] + x2 * cs[e];
                    }
                }
                let v_dst = &mut sc.cross_v_tmp[j * hd..(j + 1) * hd];
                v_cache.dequant_head_into(j, kh, hd, v_dst)?;
            }
            let k_pre = &sc.cross_k_tmp[..j_max_all * hd];
            let v_pre = &sc.cross_v_tmp[..j_max_all * hd];
            for hr in 0..rep {
                let h = kh * rep + hr;
                for ti in 0..t {
                    let abs_i = pos0 + ti;
                    let j_end = if causal_le || cfg.use_causal_le_cross {
                        abs_i + 1
                    } else if abs_i == 0 {
                        1
                    } else {
                        abs_i
                    };
                    let scale = if cfg.use_log_n && j_end > cfg.train_seq_len {
                        base_scale * ((j_end as f32).ln() / (cfg.train_seq_len as f32).ln()).max(1.0)
                    } else {
                        base_scale
                    };
                    sc.attn_scores.clear();
                    let qi = &sc.q[ti * qd + h * hd..ti * qd + (h + 1) * hd];
                    for j in 0..j_end {
                        sc.attn_scores.push(dot_f32_slices(qi, &k_pre[j * hd..(j + 1) * hd]) * scale);
                    }
                    let lse = softmax_in_place_lse(&mut sc.attn_scores);
                    let out = &mut sc.attn_ctx[ti * qd + h * hd..ti * qd + (h + 1) * hd];
                    for (o, &s) in sc.attn_scores.iter().enumerate() {
                        axpy_f32_slices(out, s, &v_pre[o * hd..(o + 1) * hd]);
                    }
                    if let Some(ns) = null_sink {
                        let sink_scale = sigmoid(lse - ns[h]);
                        for v in out.iter_mut() {
                            *v *= sink_scale;
                        }
                    }
                }
            }
        }
    }

    for i in 0..t * qd {
        sc.attn_ctx[i] *= sigmoid(sc.g[i]);
    }
    model.linear_into(&names.o, &sc.attn_ctx[..t * qd], t, &mut sc.ffn_out[..t * d])
}

fn moe_cached_into(
    model: &AcedModel,
    prefix: &str,
    t: usize,
    bias: &[f32],
    has_shared_gate: bool,
    sc: &mut CpuScratch,
) -> Result<()> {
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let e_count = cfg.n_experts;
    let f = cfg.exp_ffn;

    if sc.router.len() < t * e_count {
        sc.router.resize(t * e_count, 0.0);
    }
    if sc.shexp_gate.len() < t {
        sc.shexp_gate.resize(t, 0.0);
    }
    if sc.ffn_gu.len() < 2 * f {
        sc.ffn_gu.resize(2 * f, 0.0);
    }
    if sc.ffn_act.len() < f {
        sc.ffn_act.resize(f, 0.0);
    }

    model.linear_into(&format!("{prefix}.ffn_gate_inp.weight"), &sc.xn[..t * d], t, &mut sc.router[..t * e_count])?;
    swiglu_into(
        model,
        &format!("{prefix}.ffn_gate_up_shexp.weight"),
        &format!("{prefix}.ffn_down_shexp.weight"),
        t,
        cfg.shared_ffn,
        sc,
    )?;

    if has_shared_gate {
        let sgn = if model.has_tensor(&format!("{prefix}.ffn_gate_shexp.weight")) {
            format!("{prefix}.ffn_gate_shexp.weight")
        } else {
            format!("{prefix}.ffn_gate_inp_shexp.weight")
        };
        model.linear_into(&sgn, &sc.xn[..t * d], t, &mut sc.shexp_gate[..t])?;
        for ti in 0..t {
            let sg = sigmoid(sc.shexp_gate[ti]);
            for i in 0..d {
                sc.ffn_out[ti * d + i] *= sg;
            }
        }
    }

    let gu_name = format!("{prefix}.ffn_gate_up_exps.weight");
    let down_name = format!("{prefix}.ffn_down_exps.weight");
    if t == 1 {
        for e in 0..e_count {
            sc.moe_biased[e] = (sigmoid(sc.router[e]) + bias[e], e);
        }
        sc.moe_biased.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let sum: f32 = sc.moe_biased[..cfg.top_k]
            .iter()
            .map(|&(_, e)| sigmoid(sc.router[e]))
            .sum();
        let denom = sum.max(1e-6);

        for k_i in 0..cfg.top_k {
            let e = sc.moe_biased[k_i].1;
            let w = sigmoid(sc.router[e]) / denom;
            model.linear_rows_into(&gu_name, e * 2 * f, 2 * f, &sc.xn[..d], 1, d, &mut sc.ffn_gu[..2 * f])?;
            for i in 0..f {
                sc.ffn_act[i] = silu(sc.ffn_gu[i]) * sc.ffn_gu[f + i];
            }
            model.linear_rows_into(&down_name, e * d, d, &sc.ffn_act[..f], 1, f, &mut sc.moe_ye[..d])?;
            axpy_f32_slices(&mut sc.ffn_out[..d], w, &sc.moe_ye[..d]);
        }
    } else {
        if sc.moe_buckets.len() < e_count {
            sc.moe_buckets.resize_with(e_count, Vec::new);
        }
        for b in &mut sc.moe_buckets[..e_count] {
            b.clear();
        }
        let mut max_k = 0usize;
        for ti in 0..t {
            for e in 0..e_count {
                sc.moe_biased[e] = (sigmoid(sc.router[ti * e_count + e]) + bias[e], e);
            }
            sc.moe_biased.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let sum: f32 = sc.moe_biased[..cfg.top_k]
                .iter()
                .map(|&(_, e)| sigmoid(sc.router[ti * e_count + e]))
                .sum();
            let denom = sum.max(1e-6);
            for k_i in 0..cfg.top_k {
                let e = sc.moe_biased[k_i].1;
                let w = sigmoid(sc.router[ti * e_count + e]) / denom;
                sc.moe_buckets[e].push((ti, w));
                max_k = max_k.max(sc.moe_buckets[e].len());
            }
        }
        if sc.moe_x_batch.len() < max_k * d {
            sc.moe_x_batch.resize(max_k * d, 0.0);
            sc.moe_out_batch.resize(max_k * d, 0.0);
        }
        if sc.ffn_gu.len() < max_k * 2 * f {
            sc.ffn_gu.resize(max_k * 2 * f, 0.0);
            sc.ffn_act.resize(max_k * f, 0.0);
        }
        for e in 0..e_count {
            let k = sc.moe_buckets[e].len();
            if k == 0 {
                continue;
            }
            for (bi, &(ti, _)) in sc.moe_buckets[e].iter().enumerate() {
                sc.moe_x_batch[bi * d..(bi + 1) * d].copy_from_slice(&sc.xn[ti * d..(ti + 1) * d]);
            }
            model.linear_rows_into(&gu_name, e * 2 * f, 2 * f, &sc.moe_x_batch[..k * d], k, d, &mut sc.ffn_gu[..k * 2 * f])?;
            for bi in 0..k {
                let row = &sc.ffn_gu[bi * 2 * f..(bi + 1) * 2 * f];
                let act = &mut sc.ffn_act[bi * f..(bi + 1) * f];
                for i in 0..f {
                    act[i] = silu(row[i]) * row[f + i];
                }
            }
            model.linear_rows_into(&down_name, e * d, d, &sc.ffn_act[..k * f], k, f, &mut sc.moe_out_batch[..k * d])?;
            for (bi, &(ti, w)) in sc.moe_buckets[e].iter().enumerate() {
                axpy_f32_slices(&mut sc.ffn_out[ti * d..(ti + 1) * d], w, &sc.moe_out_batch[bi * d..(bi + 1) * d]);
            }
        }
    }
    Ok(())
}

fn rope_range(pos0: usize, t: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; t * half];
    let mut sin = vec![0.0f32; t * half];
    for ti in 0..t {
        let p = pos0 + ti;
        for i in 0..half {
            let inv = 1.0 / theta.powf(i as f32 / half as f32);
            let ang = p as f32 * inv;
            cos[ti * half + i] = ang.cos();
            sin[ti * half + i] = ang.sin();
        }
    }
    (cos, sin)
}

struct AttnNames {
    q: String,
    k: String,
    v: String,
    o: String,
    g: String,
    q_norm: String,
    k_norm: String,
}

struct KdaNames {
    q: String,
    k: String,
    v: String,
    g: String,
    o: String,
    beta: String,
    a_log: String,
    dt_bias: String,
    qkv_conv: Option<String>,
    out_gate: Option<String>,
}

struct CrossNames {
    q: String,
    g: String,
    o: String,
    q_norm: String,
    k_norm: Option<String>,
    null_sink: Option<String>,
}

fn split_half(x: &[f32], t: usize, dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut a = vec![0.0f32; t * dim];
    let mut b = vec![0.0f32; t * dim];
    split_half_into(x, t, dim, &mut a, &mut b)?;
    Ok((a, b))
}

fn split_half_into(x: &[f32], t: usize, dim: usize, a: &mut [f32], b: &mut [f32]) -> Result<()> {
    if x.len() != t * dim * 2 {
        bail!("expected {} values, got {}", t * dim * 2, x.len());
    }
    for ti in 0..t {
        let row = &x[ti * dim * 2..(ti + 1) * dim * 2];
        a[ti * dim..(ti + 1) * dim].copy_from_slice(&row[..dim]);
        b[ti * dim..(ti + 1) * dim].copy_from_slice(&row[dim..]);
    }
    Ok(())
}

fn add_in_place(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

fn rmsnorm_slice(x: &mut [f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let n = x.len() as f32;
    let ms = dot_f32_slices(x, x) / n;
    let scale = 1.0 / (ms + eps).sqrt();
    for (v, wi) in x.iter_mut().zip(w) {
        *v = *v * scale * *wi;
    }
}

fn l2_normalize_slice(x: &mut [f32]) {
    let norm = dot_f32_slices(x, x).sqrt().max(1e-12);
    let inv = 1.0 / norm;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn apply_kda_conv4_silu(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    conv_w: &[f32],
    conv_state: &mut [f32],
    t: usize,
    qd: usize,
) {
    let total_c = 3 * qd;
    debug_assert_eq!(conv_w.len(), total_c * 4);
    debug_assert_eq!(conv_state.len(), total_c * 3);
    for ti in 0..t {
        for part in 0..3 {
            let slice = match part {
                0 => &mut q[ti * qd..(ti + 1) * qd],
                1 => &mut k[ti * qd..(ti + 1) * qd],
                _ => &mut v[ti * qd..(ti + 1) * qd],
            };
            let c_off = part * qd;
            for i in 0..qd {
                let c = c_off + i;
                let w = &conv_w[c * 4..(c + 1) * 4];
                let st = &mut conv_state[c * 3..(c + 1) * 3];
                let cur = slice[i];
                let acc = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + cur * w[3];
                st[0] = st[1];
                st[1] = st[2];
                st[2] = cur;
                slice[i] = silu(acc);
            }
        }
    }
}

fn softmax_in_place(x: &mut [f32]) {
    let _ = softmax_in_place_lse(x);
}

fn softmax_in_place_lse(x: &mut [f32]) -> f32 {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let lse = max + sum.max(1e-30).ln();
    let inv = 1.0 / sum.max(1e-30);
    for v in x.iter_mut() {
        *v *= inv;
    }
    lse
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn rope_cache(t: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; t * half];
    let mut sin = vec![0.0f32; t * half];
    for p in 0..t {
        for i in 0..half {
            let inv = 1.0 / theta.powf(i as f32 / half as f32);
            let ang = p as f32 * inv;
            cos[p * half + i] = ang.cos();
            sin[p * half + i] = ang.sin();
        }
    }
    (cos, sin)
}

/// Rotary layout used by poc_v3: halves `[0..D/2]` and `[D/2..D]` are rotated.
fn apply_rope(x: &mut [f32], t: usize, heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    apply_rope_partial(x, t, heads, heads, head_dim, cos, sin);
}

fn apply_rope_partial(
    x: &mut [f32],
    t: usize,
    total_heads: usize,
    rot_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    let r_heads = rot_heads.min(total_heads);
    for p in 0..t {
        for h in 0..r_heads {
            let base = p * total_heads * head_dim + h * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                let c = cos[p * half + i];
                let s = sin[p * half + i];
                x[base + i] = x1 * c - x2 * s;
                x[base + half + i] = x1 * s + x2 * c;
            }
        }
    }
}

/// Per-32-group symmetric fake quantization used by the KV STE during training.
fn fake_quant_sym(x: &mut [f32], qmax: f32) {
    const GROUP: usize = 32;
    if x.len() % GROUP != 0 {
        return;
    }
    for chunk in x.chunks_mut(GROUP) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let scale = amax / qmax;
        for v in chunk.iter_mut() {
            *v = (*v / scale).round().clamp(-qmax, qmax) * scale;
        }
    }
}

pub fn inspect(path: &Path, print_tensors: bool) -> Result<()> {
    let model = AcedModel::open(path)?;
    let cfg = &model.cfg;
    println!("{} ({})", cfg.name, path.display());
    println!(
        "  vocab={} d_model={} heads={}/{} head_dim={} ctx={} rope_theta={:.3e}",
        cfg.vocab_size, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
        cfg.context_length, cfg.rope_theta
    );
    let kda = (0..cfg.enc_layers).filter(|&i| cfg.enc_is_kda(i)).count();
    let swa = (0..cfg.enc_layers)
        .filter(|&i| !cfg.enc_is_kda(i) && cfg.enc_swa(i).is_some())
        .count();
    println!(
        "  encoder: {} layers (kda={}, swa={}, nope={}), kv_low from L{} d={}, kv_high d={}",
        cfg.enc_layers,
        kda,
        swa,
        cfg.enc_layers - kda - swa,
        cfg.kv_low_layer,
        cfg.kv_low_dim,
        cfg.kv_high_dim
    );
    let cross_high = (0..cfg.dec_layers)
        .filter(|&i| cfg.dec_is_cross(i) && cfg.dec_uses_high(i))
        .count();
    let cross = (0..cfg.dec_layers).filter(|&i| cfg.dec_is_cross(i)).count();
    println!(
        "  decoder: {} layers (self={}, cross_low={}, cross_high={})",
        cfg.dec_layers,
        cfg.dec_layers - cross,
        cross - cross_high,
        cross_high
    );
    println!(
        "  moe: {} experts top-{}, ffn={} + shared {}; kv_ste={}",
        cfg.n_experts, cfg.top_k, cfg.exp_ffn, cfg.shared_ffn, cfg.use_kv_ste
    );
    let bytes = model.total_weight_bytes();
    let params: u64 = model.file.tensors.iter().map(|t| t.n_elements).sum();
    println!(
        "  tensors={} params={:.1}M weights={:.2} GB",
        model.file.tensors.len(),
        params as f64 / 1e6,
        bytes as f64 / 1e9
    );
    if print_tensors {
        for ti in &model.file.tensors {
            println!(
                "  {:<40} dims={:?} type={} bytes={}",
                ti.name,
                &ti.dims[..ti.n_dims as usize],
                ti.ty,
                ti.n_bytes
            );
        }
    }
    Ok(())
}

pub fn forward_cli(path: &Path, tokens: &[usize], dump: Option<&Path>, top: usize) -> Result<()> {
    let model = AcedModel::open(path)?;
    let started = std::time::Instant::now();
    let logits = model.forward(tokens)?;
    let elapsed = started.elapsed();
    let vocab = model.cfg.vocab_size;
    let t = tokens.len();
    println!(
        "forward {} tokens in {:.2}s ({:.1} tok/s)",
        t,
        elapsed.as_secs_f64(),
        t as f64 / elapsed.as_secs_f64().max(1e-9)
    );

    let last = &logits[(t - 1) * vocab..t * vocab];
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| last[b].partial_cmp(&last[a]).unwrap_or(std::cmp::Ordering::Equal));
    print!("top-{top}:");
    for &id in order.iter().take(top) {
        print!(" {id}:{:.4}", last[id]);
    }
    println!();

    if let Some(path) = dump {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, &bytes)
            .with_context(|| format!("write logits to {}", path.display()))?;
        println!("dumped [{} x {}] f32 logits to {}", t, vocab, path.display());
    }
    Ok(())
}

pub fn parity_cli(path: &Path, tokens: &[usize]) -> Result<()> {
    let started = std::time::Instant::now();
    let max_diff = verify_session_parity(path, tokens)?;
    println!(
        "aced parity OK: tokens={:?} max_abs_diff={:.6e} ({:.2}s)",
        tokens,
        max_diff,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

pub(crate) struct SimpleJsonTokenizer {
    id_to_piece: Vec<String>,
    byte_map: HashMap<char, u8>,
}

impl SimpleJsonTokenizer {
    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read tokenizer {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let vocab_obj = val["model"]["vocab"]
            .as_object()
            .ok_or_else(|| anyhow!("missing model.vocab in tokenizer JSON"))?;
        let mut max_id = vocab_obj.values().filter_map(|v| v.as_u64()).max().unwrap_or(0) as usize;
        if let Some(added) = val["added_tokens"].as_array() {
            for item in added {
                if let Some(id) = item["id"].as_u64() {
                    max_id = max_id.max(id as usize);
                }
            }
        }
        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (k, v) in vocab_obj {
            if let Some(id) = v.as_u64() {
                id_to_piece[id as usize] = k.clone();
            }
        }
        if let Some(added) = val["added_tokens"].as_array() {
            for item in added {
                if let (Some(id), Some(content)) = (item["id"].as_u64(), item["content"].as_str()) {
                    id_to_piece[id as usize] = content.to_string();
                }
            }
        }
        // GPT-2 / HF ByteLevel byte-to-unicode inverse map
        let mut byte_map = HashMap::new();
        let mut bs: Vec<u8> = Vec::new();
        bs.extend(b'!'..=b'~');
        bs.extend(0xA1u8..=0xACu8);
        bs.extend(0xAEu8..=0xFFu8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            if let Some(ch) = char::from_u32(c) {
                byte_map.insert(ch, b);
            }
        }
        Ok(Self { id_to_piece, byte_map })
    }

    pub(crate) fn decode_token(&self, id: usize) -> String {
        let Some(piece) = self.id_to_piece.get(id) else {
            return String::new();
        };
        let mut bytes = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.byte_map.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

pub fn gen_cli(
    path: &Path,
    tokens: &[usize],
    max_new: usize,
    temp: f32,
    top_k: usize,
    tokenizer_path: Option<&Path>,
) -> Result<()> {
    if tokens.is_empty() {
        bail!("--tokens must not be empty");
    }
    let tok = tokenizer_path.map(SimpleJsonTokenizer::from_file).transpose()?;
    let model = AcedModel::open(path)?;
    let mut sess = AcedSession::new(model)?;

    let t0 = std::time::Instant::now();
    let mut logits = sess.prefill(tokens)?;
    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut out_ids = Vec::with_capacity(max_new);
    let dec_t0 = std::time::Instant::now();
    for _ in 0..max_new {
        let next = sample_top_k(&logits, temp, top_k, &mut rng);
        out_ids.push(next);
        if next == 0 {
            break;
        }
        logits = sess.step(next)?;
    }
    let dec_s = dec_t0.elapsed().as_secs_f64().max(1e-9);
    println!(
        "aced prefill {} tok in {:.1}ms ({:.2} tok/s), decode {} tok in {:.2}s ({:.2} tok/s)",
        tokens.len(),
        pf_ms,
        tokens.len() as f64 / (pf_ms / 1000.0).max(1e-9),
        out_ids.len(),
        dec_s,
        out_ids.len() as f64 / dec_s
    );
    println!("generated_ids: {:?}", out_ids);
    if let Some(tok) = tok {
        let text: String = out_ids.iter().map(|&id| tok.decode_token(id)).collect();
        println!("generated_text: {text:?}");
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{Seek, Write};

    pub(crate) fn write_synthetic_aced_v2_gguf(path: &Path) -> Result<()> {
        let vocab = 64usize;
        let d = 128usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 32usize;
        let kda_h = 2usize;
        let kda_hd = 64usize;
        let kda_d = kda_h * kda_hd;
        let enc_layers = 4usize;
        let enc_ffn = 256usize;
        let dec_layers = 4usize;
        let dec_swa = [2u32];
        let n_exp = 4usize;
        let top_k = 2usize;
        let exp_ffn = 64usize;
        let shared_ffn = 64usize;
        let kv_gdim = 64usize;
        let kv_nope = 1usize;
        let swa = 4usize;

        let mut meta: Vec<(&str, u32, Vec<u8>)> = Vec::new();
        let push_str = |m: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: &str| {
            let mut b = (v.len() as u64).to_le_bytes().to_vec();
            b.extend_from_slice(v.as_bytes());
            m.push((k, 8, b));
        };
        let push_u32 = |m: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: u32| {
            m.push((k, 4, v.to_le_bytes().to_vec()));
        };
        let push_f32 = |m: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: f32| {
            m.push((k, 6, v.to_le_bytes().to_vec()));
        };
        let push_bool = |m: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: bool| {
            m.push((k, 7, vec![u8::from(v)]));
        };
        let push_u32_arr = |m: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, vals: &[u32]| {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes()); // elem type U32
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            m.push((k, 9, b));
        };

        push_str(&mut meta, "general.architecture", "aced");
        push_str(&mut meta, "general.name", "v2_tiny_test");
        push_u32(&mut meta, "aced.version", 2);
        push_u32(&mut meta, "aced.vocab_size", vocab as u32);
        push_u32(&mut meta, "aced.embedding_length", d as u32);
        push_u32(&mut meta, "aced.attention.head_count", nh as u32);
        push_u32(&mut meta, "aced.attention.head_count_kv", nkv as u32);
        push_u32(&mut meta, "aced.attention.key_length", hd as u32);
        push_u32(&mut meta, "aced.kda.head_count", kda_h as u32);
        push_u32(&mut meta, "aced.kda.head_length", kda_hd as u32);
        push_u32(&mut meta, "aced.encoder.block_count", enc_layers as u32);
        push_u32(&mut meta, "aced.encoder.feed_forward_length", enc_ffn as u32);
        push_u32(&mut meta, "aced.encoder.kda_period", 4);
        push_u32(&mut meta, "aced.decoder.block_count", dec_layers as u32);
        push_u32_arr(&mut meta, "aced.decoder.swa_layers", &dec_swa);
        push_u32(&mut meta, "aced.expert_count", n_exp as u32);
        push_u32(&mut meta, "aced.expert_used_count", top_k as u32);
        push_u32(&mut meta, "aced.expert_feed_forward_length", exp_ffn as u32);
        push_u32(&mut meta, "aced.expert_shared_feed_forward_length", shared_ffn as u32);
        push_u32(&mut meta, "aced.global_kv.dim", kv_gdim as u32);
        push_u32(&mut meta, "aced.global_kv.nope_head_count", kv_nope as u32);
        push_u32(&mut meta, "aced.attention.sliding_window", swa as u32);
        push_u32(&mut meta, "aced.context_length", 128);
        push_u32(&mut meta, "aced.train_seq_len", 8);
        push_f32(&mut meta, "aced.rope.freq_base", 10_000_000.0);
        push_f32(&mut meta, "aced.attention.layer_norm_rms_epsilon", 1e-6);
        push_f32(&mut meta, "aced.kda_decay_max", -1e-6);
        push_bool(&mut meta, "aced.use_kda", true);
        push_bool(&mut meta, "aced.use_kda_conv4", true);
        push_bool(&mut meta, "aced.use_kda_out_gate", true);
        push_bool(&mut meta, "aced.use_residual_bridge", true);
        push_bool(&mut meta, "aced.use_causal_le_cross", true);
        push_bool(&mut meta, "aced.use_cross_k_norm", true);
        push_bool(&mut meta, "aced.use_null_sink", true);
        push_bool(&mut meta, "aced.use_log_n", true);

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        };

        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut make_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            (0..rows * cols).map(|_| next_f32(scale)).collect()
        };
        let add_mat = |t: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: String, rows: usize, cols: usize, data: Vec<f32>| {
            t.push((name, vec![cols as u64, rows as u64], data));
        };
        let add_vec = |t: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: String, len: usize, val: f32| {
            t.push((name, vec![len as u64], vec![val; len]));
        };

        let d_emb = make_mat(vocab, d, 0.2);
        add_mat(&mut tensors, "token_embd.weight".into(), vocab, d, d_emb);
        let d_out = make_mat(vocab, d, 0.08);
        add_mat(&mut tensors, "output.weight".into(), vocab, d, d_out);
        add_vec(&mut tensors, "enc_norm.weight".into(), d, 1.0);
        add_vec(&mut tensors, "dec_norm.weight".into(), d, 1.0);
        let d_kvg = make_mat(2 * kv_gdim, d, 0.08);
        add_mat(&mut tensors, "kv_global_proj.weight".into(), 2 * kv_gdim, d, d_kvg);
        let d_br = make_mat(d, d, 0.08);
        add_mat(&mut tensors, "bridge_proj.weight".into(), d, d, d_br);
        add_vec(&mut tensors, "emb_norm.weight".into(), d, 1.0);
        add_vec(&mut tensors, "bridge_emb_alpha".into(), 1, 0.5);

        for i in 0..enc_layers {
            let p = format!("enc.{i}");
            add_vec(&mut tensors, format!("{p}.attn_norm.weight"), d, 1.0);
            add_vec(&mut tensors, format!("{p}.ffn_norm.weight"), d, 1.0);
            let m0 = make_mat(2 * enc_ffn, d, 0.06);
            add_mat(&mut tensors, format!("{p}.ffn_gate_up.weight"), 2 * enc_ffn, d, m0);
            let m1 = make_mat(d, enc_ffn, 0.06);
            add_mat(&mut tensors, format!("{p}.ffn_down.weight"), d, enc_ffn, m1);
            if i < enc_layers - 1 && (i % 4) != 3 {
                for proj in ["q", "k", "v", "g", "o"] {
                    let mk = make_mat(kda_d, d, 0.08);
                    add_mat(&mut tensors, format!("{p}.kda_{proj}.weight"), kda_d, d, mk);
                }
                let mb = make_mat(kda_h, d, 0.08);
                add_mat(&mut tensors, format!("{p}.kda_beta.weight"), kda_h, d, mb);
                add_vec(&mut tensors, format!("{p}.kda_a_log"), kda_d, -1.0);
                add_vec(&mut tensors, format!("{p}.kda_dt_bias"), kda_d, 0.1);
                let mc = make_mat(3 * kda_d, 4, 0.15);
                add_mat(&mut tensors, format!("{p}.kda_qkv_conv.weight"), 3 * kda_d, 4, mc);
                let mog = make_mat(kda_d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.kda_out_gate.weight"), kda_d, d, mog);
            } else {
                let mq = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_q.weight"), d, d, mq);
                let mk = make_mat(nkv * hd, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_k.weight"), nkv * hd, d, mk);
                let mv = make_mat(nkv * hd, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_v.weight"), nkv * hd, d, mv);
                let mg = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_g.weight"), d, d, mg);
                let mo = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_o.weight"), d, d, mo);
                add_vec(&mut tensors, format!("{p}.attn_q_norm.weight"), hd, 1.0);
                add_vec(&mut tensors, format!("{p}.attn_k_norm.weight"), hd, 1.0);
            }
        }

        for i in 0..dec_layers {
            let p = format!("dec.{i}");
            add_vec(&mut tensors, format!("{p}.attn_norm.weight"), d, 1.0);
            add_vec(&mut tensors, format!("{p}.ffn_norm.weight"), d, 1.0);
            let mr = make_mat(n_exp, d, 0.08);
            add_mat(&mut tensors, format!("{p}.ffn_gate_inp.weight"), n_exp, d, mr);
            let msgu = make_mat(2 * shared_ffn, d, 0.06);
            add_mat(&mut tensors, format!("{p}.ffn_gate_up_shexp.weight"), 2 * shared_ffn, d, msgu);
            let msdn = make_mat(d, shared_ffn, 0.06);
            add_mat(&mut tensors, format!("{p}.ffn_down_shexp.weight"), d, shared_ffn, msdn);
            let msg = make_mat(1, d, 0.08);
            add_mat(&mut tensors, format!("{p}.ffn_gate_shexp.weight"), 1, d, msg);
            let gu_exps = make_mat(n_exp * 2 * exp_ffn, d, 0.05);
            tensors.push((format!("{p}.ffn_gate_up_exps.weight"), vec![d as u64, (2 * exp_ffn) as u64, n_exp as u64], gu_exps));
            let dn_exps = make_mat(n_exp * d, exp_ffn, 0.05);
            tensors.push((format!("{p}.ffn_down_exps.weight"), vec![exp_ffn as u64, d as u64, n_exp as u64], dn_exps));
            add_vec(&mut tensors, format!("{p}.ffn_exp_bias"), n_exp, 0.0);

            if i == 2 {
                let mq = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_q.weight"), d, d, mq);
                let mk = make_mat(nkv * hd, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_k.weight"), nkv * hd, d, mk);
                let mv = make_mat(nkv * hd, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_v.weight"), nkv * hd, d, mv);
                let mg = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_g.weight"), d, d, mg);
                let mo = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.attn_o.weight"), d, d, mo);
                add_vec(&mut tensors, format!("{p}.attn_q_norm.weight"), hd, 1.0);
                add_vec(&mut tensors, format!("{p}.attn_k_norm.weight"), hd, 1.0);
            } else {
                let mq = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.cross_q.weight"), d, d, mq);
                let mg = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.cross_g.weight"), d, d, mg);
                let mo = make_mat(d, d, 0.08);
                add_mat(&mut tensors, format!("{p}.cross_o.weight"), d, d, mo);
                add_vec(&mut tensors, format!("{p}.cross_q_norm.weight"), hd, 1.0);
                add_vec(&mut tensors, format!("{p}.cross_k_norm.weight"), hd, 1.0);
                add_vec(&mut tensors, format!("{p}.cross_null_sink"), nh, -0.5);
            }
        }

        let align = |n: usize| (n + 31) & !31;
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut cur = 0usize;
        for (_, _, data) in &tensors {
            offsets.push(cur as u64);
            cur = align(cur + data.len() * 4);
        }

        let mut f = std::fs::File::create(path)?;
        f.write_all(b"GGUF")?;
        f.write_all(&3u32.to_le_bytes())?;
        f.write_all(&(tensors.len() as u64).to_le_bytes())?;
        f.write_all(&(meta.len() as u64).to_le_bytes())?;
        for (k, ty, val) in &meta {
            f.write_all(&(k.len() as u64).to_le_bytes())?;
            f.write_all(k.as_bytes())?;
            f.write_all(&ty.to_le_bytes())?;
            f.write_all(val)?;
        }
        for ((name, dims, _), off) in tensors.iter().zip(offsets.iter()) {
            f.write_all(&(name.len() as u64).to_le_bytes())?;
            f.write_all(name.as_bytes())?;
            f.write_all(&(dims.len() as u32).to_le_bytes())?;
            for &dim in dims {
                f.write_all(&dim.to_le_bytes())?;
            }
            f.write_all(&0u32.to_le_bytes())?; // F32
            f.write_all(&off.to_le_bytes())?;
        }
        let pos = f.stream_position()? as usize;
        let pad0 = align(pos) - pos;
        f.write_all(&vec![0u8; pad0])?;
        let data_start = f.stream_position()? as usize;
        for ((_, _, data), &off) in tensors.iter().zip(offsets.iter()) {
            let cur_pos = f.stream_position()? as usize;
            let want_pos = data_start + off as usize;
            if cur_pos < want_pos {
                f.write_all(&vec![0u8; want_pos - cur_pos])?;
            }
            f.write_all(bytemuck::cast_slice(data))?;
        }
        let end_pos = f.stream_position()? as usize;
        let pad_end = align(end_pos) - end_pos;
        if pad_end > 0 {
            f.write_all(&vec![0u8; pad_end])?;
        }
        Ok(())
    }

    #[test]
    fn aced_v2_cpu_oracle_vs_session_and_suffix_prefill() {
        let dir = std::env::temp_dir().join("flashmoe_aced_v2_test.gguf");
        write_synthetic_aced_v2_gguf(&dir).unwrap();

        let tokens = vec![1usize, 5, 12, 7, 3, 19, 42, 8, 2, 11]; // 10 tokens (> 2 * swa_window=4, > train_seq_len=8)
        let m1 = AcedModel::open(&dir).unwrap();
        let o1 = m1.forward(&tokens[..1]).unwrap();
        let mut s1 = AcedSession::new_with_kv_quant(m1, KvCacheQuant::F32).unwrap();
        let l1 = s1.forward_batch(&tokens[..1]).unwrap();
        let mut d1 = 0.0f32;
        for (&a, &b) in o1.iter().zip(l1.iter()) { d1 = d1.max((a - b).abs()); }
        eprintln!("1-token oracle vs session diff = {d1:.6e}");
        let diff = verify_session_parity(&dir, &tokens).unwrap();
        assert!(diff < 1e-4, "ACED v2 CPU oracle vs session diff too high: {diff}");

        // Test Suffix-Only Prefill (prefill 9 tokens, then step token 10) vs oracle last token
        let oracle = AcedModel::open(&dir).unwrap();
        let oracle_logits = oracle.forward(&tokens).unwrap();
        let vocab = oracle.cfg.vocab_size;
        let oracle_last = &oracle_logits[(tokens.len() - 1) * vocab..];

        let mut sess_f32 = AcedSession::new_with_kv_quant(oracle, KvCacheQuant::F32).unwrap();
        let _ = sess_f32.prefill(&tokens[..tokens.len() - 1]).unwrap();
        let step_last = sess_f32.step(*tokens.last().unwrap()).unwrap();
        let mut suf_diff = 0.0f32;
        for (&a, &b) in oracle_last.iter().zip(step_last.iter()) {
            suf_diff = suf_diff.max((a - b).abs());
        }
        assert!(suf_diff < 1e-4, "Suffix-only prefill + step diff too high: {suf_diff}");

        // Test Q8_0 and Q4_0 Global KV cache quantization
        for q in [KvCacheQuant::Q8_0, KvCacheQuant::Q4_0] {
            let m = AcedModel::open(&dir).unwrap();
            let mut s = AcedSession::new_with_kv_quant(m, q).unwrap();
            let l = s.prefill(&tokens).unwrap();
            assert_eq!(l.len(), vocab);
            assert!(l.iter().all(|v| v.is_finite()));
        }

        let _ = std::fs::remove_file(&dir);
    }
}
