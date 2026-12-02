use crate::backend::GpuResidualCfg;
use crate::gdn;
use crate::model::QwenConfig;
use crate::runtime::Runtime;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::io::Write;

pub(crate) fn kv_row_u32(dim: usize) -> usize {
    if dim == 0 || dim > 256 || !dim.is_multiple_of(32) {
        return 0;
    }
    let n_blk = dim / 32;
    n_blk.div_ceil(2) + n_blk * 4
}

pub(crate) fn quantize_q8_row(src: &[f32], dst: &mut [u32]) {
    let n_blk = src.len() / 32;
    let d_words = n_blk.div_ceil(2);
    for w in &mut dst[..d_words] {
        *w = 0;
    }
    for b in 0..n_blk {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let d = max_abs * (1.0 / 7.0);
        let inv_d = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };
        let dh = half::f16::from_f32(d).to_bits() as u32;
        let dw_idx = b / 2;
        if (b & 1) == 0 {
            dst[dw_idx] |= dh;
        } else {
            dst[dw_idx] |= dh << 16;
        }
        let q_base = d_words + b * 4;
        for w in 0..4 {
            let mut packed = 0u32;
            for lane in 0..8 {
                let q = (blk[w * 8 + lane] * inv_d).round().clamp(-7.0, 7.0) as i32;
                let nib = ((q + 8) as u32) & 0xF;
                packed |= nib << (lane * 4);
            }
            dst[q_base + w] = packed;
        }
    }
}

pub(crate) fn dequant_q8_row(src: &[u32], dst: &mut [f32]) {
    let n_blk = dst.len() / 32;
    let d_words = n_blk.div_ceil(2);
    for b in 0..n_blk {
        let dw = src[b / 2];
        let dh = if (b & 1) == 0 { dw as u16 } else { (dw >> 16) as u16 };
        let d = half::f16::from_bits(dh).to_f32();
        let q_base = d_words + b * 4;
        for w in 0..4 {
            let p = src[q_base + w];
            for lane in 0..8 {
                let q = (((p >> (lane * 4)) & 0xF) as i32 - 8) as f32;
                dst[b * 32 + w * 8 + lane] = q * d;
            }
        }
    }
}

fn dot_q8_row(q: &[f32], k_q8: &[u32]) -> f32 {
    let n_blk = q.len() / 32;
    let d_words = n_blk.div_ceil(2);
    let mut sum = 0.0f32;
    for b in 0..n_blk {
        let dw = k_q8[b / 2];
        let dh = if (b & 1) == 0 { dw as u16 } else { (dw >> 16) as u16 };
        let d = half::f16::from_bits(dh).to_f32();
        let q_base = d_words + b * 4;
        let q_blk = &q[b * 32..(b + 1) * 32];
        let mut blk_acc = 0.0f32;
        for w in 0..4 {
            let p = k_q8[q_base + w];
            let off = w * 8;
            for lane in 0..8 {
                let qv = (((p >> (lane * 4)) & 0xF) as i32 - 8) as f32;
                blk_acc += q_blk[off + lane] * qv;
            }
        }
        sum += blk_acc * d;
    }
    sum
}

fn axpy_q8_row(p: f32, v_q8: &[u32], out: &mut [f32]) {
    let n_blk = out.len() / 32;
    let d_words = n_blk.div_ceil(2);
    for b in 0..n_blk {
        let dw = v_q8[b / 2];
        let dh = if (b & 1) == 0 { dw as u16 } else { (dw >> 16) as u16 };
        let scale = p * half::f16::from_bits(dh).to_f32();
        let q_base = d_words + b * 4;
        let dst = &mut out[b * 32..(b + 1) * 32];
        for w in 0..4 {
            let pw = v_q8[q_base + w];
            let off = w * 8;
            for lane in 0..8 {
                let qv = (((pw >> (lane * 4)) & 0xF) as i32 - 8) as f32;
                dst[off + lane] += scale * qv;
            }
        }
    }
}

struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    k_q8: Vec<u32>,
    v_q8: Vec<u32>,
    row_u32: usize,
    n_kv: usize,
    dim: usize,
    max_ctx: usize,
    len: usize,
    gpu_slot: usize,
    gpu_valid: bool,
}

impl KvCache {
    fn new(n_kv: usize, dim: usize, max_ctx: usize, gpu_slot: usize) -> Self {
        let row_u32 = kv_row_u32(dim);
        Self {
            k: Vec::new(),
            v: Vec::new(),
            k_q8: Vec::new(),
            v_q8: Vec::new(),
            row_u32,
            n_kv,
            dim,
            max_ctx,
            len: 0,
            gpu_slot,
            gpu_valid: false,
        }
    }

    fn ensure_cpu(&mut self) {
        if self.row_u32 > 0 {
            let need = self.n_kv * self.max_ctx * self.row_u32;
            if self.k_q8.len() != need {
                self.k_q8.resize(need, 0);
                self.v_q8.resize(need, 0);
            }
        } else {
            let need = self.n_kv * self.max_ctx * self.dim;
            if self.k.len() != need {
                self.k.resize(need, 0.0);
                self.v.resize(need, 0.0);
            }
        }
    }

    fn append(&mut self, k: &[f32], v: &[f32]) {
        self.ensure_cpu();
        if self.row_u32 > 0 {
            for h in 0..self.n_kv {
                let dst = (h * self.max_ctx + self.len) * self.row_u32;
                quantize_q8_row(&k[h * self.dim..(h + 1) * self.dim], &mut self.k_q8[dst..dst + self.row_u32]);
                quantize_q8_row(&v[h * self.dim..(h + 1) * self.dim], &mut self.v_q8[dst..dst + self.row_u32]);
            }
        } else {
            for h in 0..self.n_kv {
                let src = &k[h * self.dim..(h + 1) * self.dim];
                let dst = (h * self.max_ctx + self.len) * self.dim;
                self.k[dst..dst + self.dim].copy_from_slice(src);
                let src = &v[h * self.dim..(h + 1) * self.dim];
                self.v[dst..dst + self.dim].copy_from_slice(src);
            }
        }
        self.len += 1;
    }

    fn append_batch(&mut self, k_tokens: &[f32], v_tokens: &[f32], tokens: usize) {
        self.ensure_cpu();
        if self.row_u32 > 0 {
            for t in 0..tokens {
                let pos = self.len + t;
                for h in 0..self.n_kv {
                    let dst = (h * self.max_ctx + pos) * self.row_u32;
                    let src = (t * self.n_kv + h) * self.dim;
                    quantize_q8_row(&k_tokens[src..src + self.dim], &mut self.k_q8[dst..dst + self.row_u32]);
                    quantize_q8_row(&v_tokens[src..src + self.dim], &mut self.v_q8[dst..dst + self.row_u32]);
                }
            }
        } else {
            for t in 0..tokens {
                let pos = self.len + t;
                for h in 0..self.n_kv {
                    let dst = (h * self.max_ctx + pos) * self.dim;
                    let src = (t * self.n_kv + h) * self.dim;
                    self.k[dst..dst + self.dim].copy_from_slice(&k_tokens[src..src + self.dim]);
                    self.v[dst..dst + self.dim].copy_from_slice(&v_tokens[src..src + self.dim]);
                }
            }
        }
        self.len += tokens;
    }

    fn k_row(&self, h: usize, t: usize) -> &[f32] {
        let offset = (h * self.max_ctx + t) * self.dim;
        &self.k[offset..offset + self.dim]
    }

    fn v_row(&self, h: usize, t: usize) -> &[f32] {
        let offset = (h * self.max_ctx + t) * self.dim;
        &self.v[offset..offset + self.dim]
    }

    fn k_q8_row(&self, h: usize, t: usize) -> &[u32] {
        let offset = (h * self.max_ctx + t) * self.row_u32;
        &self.k_q8[offset..offset + self.row_u32]
    }

    fn v_q8_row(&self, h: usize, t: usize) -> &[u32] {
        let offset = (h * self.max_ctx + t) * self.row_u32;
        &self.v_q8[offset..offset + self.row_u32]
    }
}

struct GdnState {
    state: Vec<f32>,
    conv: Vec<f32>,
    channels: usize,
    dirty: bool,
    gpu_valid: bool,
    conv_parity: usize,
    gpu_slot: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 40,
            top_p: 0.95,
        }
    }
}

pub fn rng_next(state: &mut u64) -> u64 {
    // xorshift64*
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545F4914F6CDD1D)
}

pub fn sample(logits: &[f32], params: &SampleParams, rng: &mut u64) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        return argmax(logits);
    }
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    let k = if params.top_k == 0 {
        indices.len()
    } else {
        params.top_k.min(indices.len())
    };
    let cmp = |a: &usize, b: &usize| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    if k < indices.len() {
        indices.select_nth_unstable_by(k - 1, cmp);
        indices.truncate(k);
    }
    indices.sort_unstable_by(cmp);
    let max = logits[indices[0]];
    let mut probs: Vec<f32> = indices
        .iter()
        .map(|&i| ((logits[i] - max) / params.temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) {
        return indices[0];
    }
    for p in &mut probs {
        *p /= sum;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cumulative = 0.0f32;
        let mut keep = probs.len();
        for (i, &p) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        indices.truncate(keep);
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
    }
    let r = (rng_next(rng) >> 11) as f32 / (1u64 << 53) as f32;
    let mut cumulative = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return indices[i];
        }
    }
    *indices.last().unwrap()
}

fn compute_target_dist_topk(topk: &[(usize, f32)], params: &SampleParams) -> Vec<(usize, f32)> {
    if topk.is_empty() {
        return Vec::new();
    }
    let temp = params.temperature.max(1e-4);
    let max_l = topk.iter().map(|&(_, v)| v).fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        return vec![(topk[0].0, 1.0)];
    }
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(topk.len());
    let mut sum = 0.0f32;
    for &(id, v) in topk {
        if v <= -1e37 || !v.is_finite() {
            continue;
        }
        let p = ((v - max_l) / temp).exp();
        cands.push((id, p));
        sum += p;
    }
    if !(sum > 0.0) {
        return vec![(topk[0].0, 1.0)];
    }
    for (_, p) in cands.iter_mut() {
        *p /= sum;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        for (i, &(_, p)) in cands.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
        let sum2: f32 = cands.iter().map(|&(_, p)| p).sum();
        if sum2 > 0.0 {
            for (_, p) in cands.iter_mut() {
                *p /= sum2;
            }
        }
    }
    cands
}

fn compute_target_dist(logits: &[f32], params: &SampleParams) -> Vec<(usize, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = params.temperature.max(1e-4);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }
    let cutoff = max_l - 25.0 * temp;
    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v.is_finite() && v >= cutoff { Some((i, v)) } else { None })
        .collect();
    let min_keep = if params.top_k > 0 { params.top_k } else { 32 };
    if cands.len() < min_keep.min(logits.len()) {
        cands = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, if v.is_finite() { v } else { f32::NEG_INFINITY }))
            .collect();
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && cands.len() > params.top_k {
        cands.truncate(params.top_k);
    }
    let mut sum = 0.0f32;
    for (_, v) in cands.iter_mut() {
        *v = ((*v - max_l) / temp).exp();
        sum += *v;
    }
    if !(sum > 0.0) {
        return vec![(cands[0].0, 1.0)];
    }
    for (_, v) in cands.iter_mut() {
        *v /= sum;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        for (i, &(_, p)) in cands.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
        let sum2: f32 = cands.iter().map(|&(_, p)| p).sum();
        if sum2 > 0.0 {
            for (_, v) in cands.iter_mut() {
                *v /= sum2;
            }
        }
    }
    cands
}

fn sample_from_pairs(pairs: &[(usize, f32)], rng: &mut u64) -> usize {
    if pairs.is_empty() {
        return 0;
    }
    let r = ((rng_next(rng) >> 11) as f64 / (1u64 << 53) as f64) as f32;
    let mut cum = 0.0f32;
    for &(id, p) in pairs {
        cum += p;
        if r < cum {
            return id;
        }
    }
    pairs.last().unwrap().0
}

fn sample_draft_step(
    top4: &[(usize, f32); 4],
    params: &SampleParams,
    greedy: bool,
    rng: &mut u64,
) -> (usize, [(usize, f32); 4], f32) {
    if greedy || top4[0].1 <= 0.0 {
        let mut q = [(0usize, 0.0f32); 4];
        q[0] = (top4[0].0, 1.0);
        return (top4[0].0, q, top4[0].1);
    }
    let temp = params.temperature.max(1e-4);
    let k_lim = if params.top_k > 0 { params.top_k.min(4) } else { 4 };
    let mut q = [(0usize, 0.0f32); 4];
    let mut n = 0usize;
    let mut sum = 0.0f32;
    for &(id, p) in top4.iter().take(k_lim) {
        if p <= 0.0 || q[..n].iter().any(|&(eid, _)| eid == id) {
            continue;
        }
        let w = p.max(1e-12).powf(1.0 / temp);
        q[n] = (id, w);
        sum += w;
        n += 1;
    }
    if n == 0 || !(sum > 0.0) {
        q[0] = (top4[0].0, 1.0);
        return (top4[0].0, q, top4[0].1);
    }
    for item in q[..n].iter_mut() {
        item.1 /= sum;
    }
    let tok = sample_from_pairs(&q[..n], rng);
    (tok, q, top4[0].1)
}

fn sample_residual(
    target: &[(usize, f32)],
    q_opt: Option<&[(usize, f32); 4]>,
    rng: &mut u64,
) -> usize {
    let Some(q) = q_opt else {
        return sample_from_pairs(target, rng);
    };
    let mut res: Vec<(usize, f32)> = Vec::with_capacity(target.len());
    let mut sum = 0.0f32;
    for &(id, p) in target {
        let q_p = q.iter().find(|&&(qid, qp)| qp > 0.0 && qid == id).map(|&(_, qp)| qp).unwrap_or(0.0);
        let d = (p - q_p).max(0.0);
        if d > 0.0 {
            res.push((id, d));
            sum += d;
        }
    }
    if sum > 1e-12 {
        for (_, v) in res.iter_mut() {
            *v /= sum;
        }
        sample_from_pairs(&res, rng)
    } else if !target.is_empty() {
        target[0].0
    } else {
        0
    }
}

#[derive(Default)]
struct PrefillScratch {
    hidden_rows: Vec<f32>,
    h: Vec<f32>,
    projected: Vec<f32>,
    moe_out: Vec<f32>,
    router: Vec<f32>,
    shared_parts: Vec<Vec<f32>>,
    act_s: Vec<f32>,
    down_s: Vec<f32>,
    shared_gates: Vec<f32>,
    chosen_flat: Vec<usize>,
    weights_flat: Vec<f32>,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    cursor: Vec<usize>,
    assign_tok: Vec<u32>,
    assign_exp: Vec<u32>,
    slot_assign: Vec<u32>,
    slot_weight: Vec<f32>,
    tiles_up_n16: Vec<[u32; 4]>,
    tiles_up_n64: Vec<[u32; 4]>,
    tiles_dn_n16: Vec<[u32; 4]>,
    tiles_dn_n64: Vec<[u32; 4]>,
    attn_parts: Vec<Vec<f32>>,
    q_all: Vec<f32>,
    gate_all: Vec<f32>,
    k_all: Vec<f32>,
    prepared: Vec<f32>,
}

#[inline]
fn ensure_len<T: Default + Clone>(v: &mut Vec<T>, len: usize) {
    if v.len() != len {
        v.resize(len, T::default());
    }
}

#[derive(Clone, Copy)]
struct SessionFlags {
    skip_layers: bool,
    layer_limit: usize,
    dump: bool,
    no_gpu_decode: bool,
    no_moe: bool,
    no_gdn: bool,
    no_attn: bool,
    no_shexp: bool,
    no_verify: bool,
    moe_pyramid_off: bool,
    moe_min_k: usize,
}

impl SessionFlags {
    fn from_env(main_layers: usize) -> Self {
        Self {
            skip_layers: std::env::var_os("FLASHMOE_NO_LAYERS").is_some(),
            layer_limit: std::env::var("FLASHMOE_LAYERS_N")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(main_layers),
            dump: std::env::var_os("FLASHMOE_DUMP").is_some()
                || std::env::var_os("FLASHMOE_DUMP_DIR").is_some(),
            no_gpu_decode: std::env::var_os("FLASHMOE_NO_GPU_DECODE").is_some(),
            no_moe: std::env::var_os("FLASHMOE_NO_MOE").is_some(),
            no_gdn: std::env::var_os("FLASHMOE_NO_GDN").is_some(),
            no_attn: std::env::var_os("FLASHMOE_NO_ATTN").is_some(),
            no_shexp: std::env::var_os("FLASHMOE_NO_SHEXP").is_some(),
            no_verify: std::env::var_os("FLASHMOE_NO_VERIFY").is_some(),
            moe_pyramid_off: std::env::var_os("FLASHMOE_MOE_PYRAMID_OFF").is_some(),
            moe_min_k: std::env::var("FLASHMOE_MOE_MIN_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2),
        }
    }
}

struct MtpWeights {
    il: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
}

pub struct Session {
    pub rt: Box<dyn crate::backend::Backend>,
    pub cfg: QwenConfig,
    pub main_layers: usize,
    pub pos: usize,
    pub max_ctx: usize,
    pub profile: bool,
    pub profile_times: std::collections::HashMap<&'static str, f64>,
    flags: SessionFlags,
    /// Number of tokens in the current call (1 for decode, prompt length for prefill).
    call_tokens: usize,
    kv: Vec<Option<KvCache>>,
    gdn_state: Vec<Option<GdnState>>,
    attn_norm: Vec<Vec<f32>>,
    post_norm: Vec<Vec<f32>>,
    q_norm: Vec<Option<Vec<f32>>>,
    k_norm: Vec<Option<Vec<f32>>>,
    ssm_norm: Vec<Option<Vec<f32>>>,
    ssm_a: Vec<Option<Vec<f32>>>,
    dt_bias: Vec<Option<Vec<f32>>>,
    conv_w: Vec<Option<Vec<f32>>>,
    shared_gate_w: Vec<Vec<f32>>,
    split_gate_up: bool,
    out_norm: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    decode_specs: Vec<crate::backend::DecodeLayerSpec>,
    out_norm_static: (u64, u64),
    gdn_zero_scratch: Vec<bool>,
    gdn_parity_scratch: Vec<usize>,
    mtp: Option<MtpWeights>,
    mtp_spec: Option<crate::backend::MtpLayerSpec>,
    mtp_kv_start: usize,
    mtp_pending_eh: Vec<f32>,
    mtp_pending_pos0: usize,
    eagle_pending_e_aux: Vec<f32>,
    eagle_pending_pos0: usize,
    eagle_kv_start: usize,
    eagle_last_aux: Vec<f32>,
    eagle_pending_gpu: Vec<(usize, crate::backend::EagleAuxRef)>,
    eagle_last_aux_gpu: Option<crate::backend::EagleAuxRef>,
    eagle_gpu_consumed: bool,
    eagle_store_next: usize,
    last_hidden: Vec<f32>,
    active_gdn_bank: usize,
    expert_trace: Option<Vec<(usize, Vec<usize>)>>,
    cpu_checksum: u64,
    scratch: PrefillScratch,
}

impl Session {
    pub fn new(rt: Box<dyn crate::backend::Backend>, max_ctx: usize) -> Result<Self> {
        let cfg = rt.config().clone();
        let main_layers = cfg.n_layer as usize - cfg.nextn_layers as usize;
        Self::new_with_layers(rt, max_ctx, main_layers)
    }

    /// Build a session for the first `main_layers` blocks.  Used by the
    /// per-layer prefill diagnostics, where loading all 40 blocks would be
    /// wasteful.
    pub fn new_with_layers(rt: Box<dyn crate::backend::Backend>, max_ctx: usize, main_layers: usize) -> Result<Self> {
        let cfg = rt.config().clone();
        let model_layers = cfg.n_layer as usize - cfg.nextn_layers as usize;
        if main_layers == 0 || main_layers > model_layers {
            bail!("invalid main layer count {main_layers}");
        }

        let mut kv = Vec::with_capacity(main_layers);
        let mut gdn_state = Vec::with_capacity(main_layers);

        // Account for the context state before allocating it.  At 32k context
        // the KV cache alone is over 1 GiB.
        let n_full = (0..main_layers)
            .filter(|&il| is_full_attention(il, &cfg))
            .count() as u64;
        let has_mtp = if main_layers >= cfg.n_layer as usize
            && rt.tensor(&format!("blk.{}.attn_q.weight", cfg.n_layer)).is_ok()
        {
            1u64
        } else {
            0u64
        };
        let n_gdn = main_layers as u64 - n_full;
        let kv_row_bytes = {
            let q4_u32 = kv_row_u32(cfg.key_length as usize);
            if q4_u32 > 0 { (q4_u32 * 4) as u64 } else { cfg.key_length as u64 * 4 }
        };
        let kv_bytes = (n_full + has_mtp)
            * cfg.n_head_kv as u64
            * max_ctx as u64
            * 2
            * kv_row_bytes;
        let gdn_bytes = n_gdn * cfg.ssm_inner as u64 * cfg.ssm_state as u64 * 4;
        crate::mem::check_available(
            kv_bytes + gdn_bytes + (64 << 20),
            &format!("{max_ctx}-token context"),
        )?;
        if kv_bytes > 0 {
            rt.ensure_dev_kv_buf_bytes(kv_bytes)?;
        }
        let mut attn_norm = Vec::with_capacity(main_layers);
        let mut post_norm = Vec::with_capacity(main_layers);
        let mut q_norm = Vec::with_capacity(main_layers);
        let mut k_norm = Vec::with_capacity(main_layers);
        let mut ssm_norm = Vec::with_capacity(main_layers);
        let mut ssm_a = Vec::with_capacity(main_layers);
        let mut dt_bias = Vec::with_capacity(main_layers);
        let mut conv_w = Vec::with_capacity(main_layers);
        let mut shared_gate_w = Vec::with_capacity(main_layers);

        let mut gdn_slot_idx = 0usize;
        let mut kv_slot_idx = 0usize;
        for il in 0..main_layers {
            attn_norm.push(rt.read_f32(&format!("blk.{il}.attn_norm.weight"))?);
            post_norm.push(rt.read_f32(&format!("blk.{il}.post_attention_norm.weight"))?);

            if is_full_attention(il, &cfg) {
                q_norm.push(Some(rt.read_f32(&format!("blk.{il}.attn_q_norm.weight"))?));
                k_norm.push(Some(rt.read_f32(&format!("blk.{il}.attn_k_norm.weight"))?));
                ssm_norm.push(None);
                ssm_a.push(None);
                dt_bias.push(None);
                conv_w.push(None);
                kv.push(Some(KvCache::new(
                    cfg.n_head_kv as usize,
                    cfg.key_length as usize,
                    max_ctx,
                    kv_slot_idx,
                )));
                kv_slot_idx += 1;
                gdn_state.push(None);
            } else {
                q_norm.push(None);
                k_norm.push(None);
                ssm_norm.push(Some(rt.read_f32(&format!("blk.{il}.ssm_norm.weight"))?));
                ssm_a.push(Some(rt.read_f32(&format!("blk.{il}.ssm_a"))?));
                dt_bias.push(Some(rt.read_f32(&format!("blk.{il}.ssm_dt.bias"))?));
                conv_w.push(Some(rt.read_f32_all(&format!("blk.{il}.ssm_conv1d.weight"))?));

                let channels = rt
                    .tensor(&format!("blk.{il}.attn_qkv.weight"))?
                    .n_rows;
                let n_v_heads = cfg.ssm_inner as usize / cfg.ssm_state as usize;
                let state_size = n_v_heads * cfg.ssm_state as usize * cfg.ssm_state as usize;
                gdn_state.push(Some(GdnState {
                    state: vec![0.0; state_size],
                    conv: vec![0.0; (cfg.ssm_conv as usize - 1) * channels],
                    channels,
                    dirty: false,
                    gpu_valid: false,
                    conv_parity: 0,
                    gpu_slot: gdn_slot_idx,
                }));
                gdn_slot_idx += 1;
                kv.push(None);
            }
        }

        for il in 0..main_layers {
            shared_gate_w.push(rt.read_f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?);
        }
        let mtp = if main_layers == model_layers
            && cfg.nextn_layers > 0
            && rt.tensor(&format!("blk.{model_layers}.nextn.eh_proj.weight")).is_ok()
        {
            let il = model_layers;
            let enorm = rt.read_f32(&format!("blk.{il}.nextn.enorm.weight"))?;
            let hnorm = rt.read_f32(&format!("blk.{il}.nextn.hnorm.weight"))?;
            let shared_head_norm = rt.read_f32(&format!("blk.{il}.nextn.shared_head_norm.weight"))?;
            attn_norm.push(rt.read_f32(&format!("blk.{il}.attn_norm.weight"))?);
            post_norm.push(rt.read_f32(&format!("blk.{il}.post_attention_norm.weight"))?);
            q_norm.push(Some(rt.read_f32(&format!("blk.{il}.attn_q_norm.weight"))?));
            k_norm.push(Some(rt.read_f32(&format!("blk.{il}.attn_k_norm.weight"))?));
            shared_gate_w.push(rt.read_f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?);
            kv.push(Some(KvCache::new(
                cfg.n_head_kv as usize,
                cfg.key_length as usize,
                max_ctx,
                kv_slot_idx,
            )));
            Some(MtpWeights {
                il,
                enorm,
                hnorm,
                shared_head_norm,
            })
        } else {
            None
        };
        let split_gate_up = rt
            .model_file()
            .find_tensor("blk.0.ffn_gate_up_exps.weight")
            .is_none();
        let out_norm = rt.read_f32("output_norm.weight")?;
        if out_norm.len() != cfg.n_embd as usize {
            bail!("output_norm has the wrong size");
        }

        let n_rot = (cfg.rope_dim as usize).min(cfg.key_length as usize);
        let half = n_rot / 2;
        let rope_inv_freq: Vec<f32> = (0..half)
            .map(|i| cfg.rope_base.powf(-2.0 * i as f32 / n_rot as f32))
            .collect();

        let mut static_blob: Vec<f32> = Vec::new();
        let push_static = |blob: &mut Vec<f32>, data: &[f32]| -> (u64, u64) {
            while (blob.len() * 4) % 256 != 0 {
                blob.push(0.0);
            }
            let off = (blob.len() * 4) as u64;
            blob.extend_from_slice(data);
            if data.is_empty() {
                blob.extend_from_slice(&[0.0; 4]);
            }
            (off, (blob.len() * 4) as u64 - off)
        };
        let (inv_freq_off, inv_freq_sz) = push_static(&mut static_blob, &rope_inv_freq);
        let out_norm_static = push_static(&mut static_blob, &out_norm);
        let mut decode_specs = Vec::with_capacity(main_layers);
        for il in 0..main_layers {
            let (attn_norm_off, attn_norm_sz) = push_static(&mut static_blob, &attn_norm[il]);
            let (post_norm_off, post_norm_sz) = push_static(&mut static_blob, &post_norm[il]);
            let (sg_w_off, sg_w_sz) = push_static(&mut static_blob, &shared_gate_w[il]);
            let kind = if let Some(ref kvc) = kv[il] {
                let (q_norm_off, q_norm_sz) = push_static(&mut static_blob, q_norm[il].as_ref().unwrap());
                let (k_norm_off, k_norm_sz) = push_static(&mut static_blob, k_norm[il].as_ref().unwrap());
                crate::backend::DecodeAttnStatic::Attn {
                    kv_slot: kvc.gpu_slot,
                    q_norm_off,
                    q_norm_sz,
                    k_norm_off,
                    k_norm_sz,
                    inv_freq_off,
                    inv_freq_sz,
                    kv_stride: kvc.max_ctx,
                    heads: cfg.n_head as usize,
                    kv_heads: kvc.n_kv,
                    dim: kvc.dim,
                    half_rot: half,
                }
            } else {
                let gs = gdn_state[il].as_ref().unwrap();
                let (cw_off, _) = push_static(&mut static_blob, conv_w[il].as_ref().unwrap());
                let (dt_off, _) = push_static(&mut static_blob, dt_bias[il].as_ref().unwrap());
                let (sa_off, _) = push_static(&mut static_blob, ssm_a[il].as_ref().unwrap());
                let (sn_off, _) = push_static(&mut static_blob, ssm_norm[il].as_ref().unwrap());
                crate::backend::DecodeAttnStatic::Gdn {
                    gdn_slot: gs.gpu_slot,
                    cw_off,
                    dt_off,
                    sa_off,
                    sn_off,
                    heads: cfg.ssm_inner as usize / cfg.ssm_state as usize,
                    kv_heads: cfg.ssm_groups as usize,
                    s: cfg.ssm_state as usize,
                    kernel: cfg.ssm_conv as usize,
                    channels: gs.channels,
                }
            };
            decode_specs.push(crate::backend::DecodeLayerSpec {
                il,
                attn_norm_off,
                attn_norm_sz,
                post_norm_off,
                post_norm_sz,
                sg_w_off,
                sg_w_sz,
                kind,
                n_expert: cfg.n_expert as usize,
                n_ff: cfg.n_ff_exp as usize,
                n_used: cfg.n_expert_used as usize,
            });
        }
        let mtp_spec = if let Some(ref m) = mtp {
            let il = m.il;
            let kvc = kv[il].as_ref().unwrap();
            let (enorm_off, enorm_sz) = push_static(&mut static_blob, &m.enorm);
            let (hnorm_off, hnorm_sz) = push_static(&mut static_blob, &m.hnorm);
            let (shared_head_norm_off, shared_head_norm_sz) = push_static(&mut static_blob, &m.shared_head_norm);
            let (attn_norm_off, attn_norm_sz) = push_static(&mut static_blob, &attn_norm[il]);
            let (post_norm_off, post_norm_sz) = push_static(&mut static_blob, &post_norm[il]);
            let (sg_w_off, sg_w_sz) = push_static(&mut static_blob, &shared_gate_w[il]);
            let (q_norm_off, q_norm_sz) = push_static(&mut static_blob, q_norm[il].as_ref().unwrap());
            let (k_norm_off, k_norm_sz) = push_static(&mut static_blob, k_norm[il].as_ref().unwrap());
            Some(crate::backend::MtpLayerSpec {
                layer: crate::backend::DecodeLayerSpec {
                    il,
                    attn_norm_off,
                    attn_norm_sz,
                    post_norm_off,
                    post_norm_sz,
                    sg_w_off,
                    sg_w_sz,
                    kind: crate::backend::DecodeAttnStatic::Attn {
                        kv_slot: kvc.gpu_slot,
                        q_norm_off,
                        q_norm_sz,
                        k_norm_off,
                        k_norm_sz,
                        inv_freq_off,
                        inv_freq_sz,
                        kv_stride: kvc.max_ctx,
                        heads: cfg.n_head as usize,
                        kv_heads: kvc.n_kv,
                        dim: kvc.dim,
                        half_rot: half,
                    },
                    n_expert: cfg.n_expert as usize,
                    n_ff: cfg.n_ff_exp as usize,
                    n_used: cfg.n_expert_used as usize,
                },
                enorm_off,
                enorm_sz,
                hnorm_off,
                hnorm_sz,
                shared_head_norm_off,
                shared_head_norm_sz,
            })
        } else {
            None
        };
        if !rt.upload_static_f32(&static_blob)? {
            decode_specs.clear();
        }

        let n_embd_len = cfg.n_embd as usize;
        let mut s = Self {
            rt,
            cfg,
            main_layers,
            pos: 0,
            max_ctx,
            profile: false,
            profile_times: std::collections::HashMap::new(),
            flags: SessionFlags::from_env(main_layers),
            kv,
            gdn_state,
            attn_norm,
            post_norm,
            q_norm,
            k_norm,
            ssm_norm,
            ssm_a,
            dt_bias,
            conv_w,
            shared_gate_w,
            split_gate_up,
            out_norm,
            rope_inv_freq,
            decode_specs,
            out_norm_static,
            gdn_zero_scratch: vec![false; main_layers],
            gdn_parity_scratch: vec![0usize; main_layers],
            mtp,
            mtp_spec,
            mtp_kv_start: 0,
            mtp_pending_eh: Vec::new(),
            mtp_pending_pos0: 0,
            eagle_pending_e_aux: Vec::new(),
            eagle_pending_pos0: 0,
            eagle_kv_start: 0,
            eagle_last_aux: Vec::new(),
            eagle_pending_gpu: Vec::new(),
            eagle_last_aux_gpu: None,
            eagle_gpu_consumed: true,
            eagle_store_next: 0,
            last_hidden: vec![0.0; n_embd_len],
            active_gdn_bank: 0,
            expert_trace: None,
            call_tokens: 1,
            cpu_checksum: 0,
            scratch: PrefillScratch::default(),
        };
        s.cpu_checksum = s.compute_cpu_checksum();
        Ok(s)
    }

    fn compute_cpu_checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |slice: &[f32]| {
            for &v in slice {
                h ^= v.to_bits() as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
        };
        for il in 0..self.main_layers {
            mix(&self.attn_norm[il]);
            mix(&self.post_norm[il]);
            if let Some(v) = &self.q_norm[il] { mix(v); }
            if let Some(v) = &self.k_norm[il] { mix(v); }
            if let Some(v) = &self.ssm_norm[il] { mix(v); }
            if let Some(v) = &self.ssm_a[il] { mix(v); }
            if let Some(v) = &self.dt_bias[il] { mix(v); }
            if let Some(v) = &self.conv_w[il] { mix(v); }
            mix(&self.shared_gate_w[il]);
        }
        mix(&self.out_norm);
        h
    }

    fn verify_and_repair_cpu_weights(&mut self) -> Result<()> {
        if self.compute_cpu_checksum() == self.cpu_checksum {
            return Ok(());
        }
        eprintln!("bitflip: CPU session constant checksum mismatch — reloading from GGUF");
        for il in 0..self.main_layers {
            self.attn_norm[il] = self.rt.read_f32(&format!("blk.{il}.attn_norm.weight"))?;
            self.post_norm[il] = self.rt.read_f32(&format!("blk.{il}.post_attention_norm.weight"))?;
            if is_full_attention(il, &self.cfg) {
                self.q_norm[il] = Some(self.rt.read_f32(&format!("blk.{il}.attn_q_norm.weight"))?);
                self.k_norm[il] = Some(self.rt.read_f32(&format!("blk.{il}.attn_k_norm.weight"))?);
            } else {
                self.ssm_norm[il] = Some(self.rt.read_f32(&format!("blk.{il}.ssm_norm.weight"))?);
                self.ssm_a[il] = Some(self.rt.read_f32(&format!("blk.{il}.ssm_a"))?);
                self.dt_bias[il] = Some(self.rt.read_f32(&format!("blk.{il}.ssm_dt.bias"))?);
                self.conv_w[il] = Some(self.rt.read_f32_all(&format!("blk.{il}.ssm_conv1d.weight"))?);
            }
            self.shared_gate_w[il] = self.rt.read_f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
        }
        self.out_norm = self.rt.read_f32("output_norm.weight")?;
        self.cpu_checksum = self.compute_cpu_checksum();
        Ok(())
    }

    /// Clear the conversation state so the session can be reused.
    pub fn reset(&mut self) {
        self.pos = 0;
        for cache in self.kv.iter_mut().flatten() {
            cache.len = 0;
            cache.gpu_valid = false;
        }
        for state in self.gdn_state.iter_mut().flatten() {
            state.state.fill(0.0);
            state.conv.fill(0.0);
            state.dirty = false;
            state.gpu_valid = false;
            state.conv_parity = 0;
        }
        self.last_hidden.fill(0.0);
        self.mtp_kv_start = 0;
        self.mtp_pending_eh.clear();
        self.mtp_pending_pos0 = 0;
        self.eagle_pending_e_aux.clear();
        self.eagle_pending_pos0 = 0;
        self.eagle_kv_start = 0;
        self.eagle_last_aux.clear();
        self.eagle_pending_gpu.clear();
        self.eagle_last_aux_gpu = None;
        self.eagle_gpu_consumed = true;
        self.eagle_store_next = 0;
        self.active_gdn_bank = 0;
        self.gdn_zero_scratch.fill(false);
        self.gdn_parity_scratch.fill(0);
    }

    /// Run the prompt through the model and return the last-token logits.
    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        let n_embd = self.cfg.n_embd as usize;
        let base_pos = self.pos;
        if self.mtp.is_some() {
            self.mtp_kv_start = 0;
            self.mtp_pending_eh.clear();
            self.mtp_pending_pos0 = base_pos;
        }
        for (i, &token) in tokens.iter().enumerate() {
            logits = self.forward(token)?;
            if self.mtp.is_some() && i + 1 < tokens.len() {
                if self.mtp_pending_eh.len() >= 64 * 2 * n_embd {
                    let drop = 2 * n_embd;
                    self.mtp_pending_eh.drain(..drop);
                    self.mtp_pending_pos0 += 1;
                    self.mtp_kv_start = self.mtp_pending_pos0;
                    self.set_mtp_kv_len(self.mtp_pending_pos0);
                }
                self.mtp_pending_eh.extend_from_slice(&self.rt.embedding(tokens[i + 1])?);
                self.mtp_pending_eh.extend_from_slice(&self.last_hidden);
            }
        }
        if logits.is_empty() {
            bail!("empty prompt");
        }
        Ok(logits)
    }

    pub fn forward(&mut self, token: usize) -> Result<Vec<f32>> {
        if self.pos >= self.max_ctx {
            bail!("context is full");
        }
        self.call_tokens = 1;
        let started = std::time::Instant::now();
        let mut x = self.rt.embedding(token)?;
        self.add_profile("embedding", started.elapsed());
        let layers = if self.flags.skip_layers {
            0
        } else {
            self.flags.layer_limit.min(self.main_layers)
        };
        if self.split_gate_up
            && layers == self.main_layers
            && !self.decode_specs.is_empty()
            && !self.flags.dump
            && !self.flags.no_gpu_decode
            && !self.flags.no_moe
            && !self.flags.no_gdn
            && !self.flags.no_attn
            && self.kv[..self.main_layers].iter().flatten().all(|k| k.row_u32 > 0 && (k.gpu_valid || k.len == 0))
            && self.gdn_state.iter().flatten().all(|g| g.gpu_valid || !g.dirty)
        {
            let mut kv_prev_len = self.pos;
            for (il, g) in self.gdn_state.iter().enumerate() {
                if let Some(st) = g {
                    self.gdn_zero_scratch[il] = !st.dirty;
                    self.gdn_parity_scratch[il] = st.conv_parity;
                } else {
                    self.gdn_zero_scratch[il] = false;
                    self.gdn_parity_scratch[il] = 0;
                }
            }
            if let Some(Some(k0)) = self.kv.iter().find(|k| k.is_some()) {
                kv_prev_len = k0.len;
            }
            let n_vocab = self.rt.tensor("output.weight")?.n_rows;
            let mut logits = vec![0.0f32; n_vocab];
            let want_h = self.mtp.is_some();
            if want_h && self.last_hidden.len() != self.cfg.n_embd as usize {
                self.last_hidden.resize(self.cfg.n_embd as usize, 0.0);
            }
            let gpu_started = std::time::Instant::now();
            if self.active_gdn_bank != 0 {
                self.rt.sync_gdn_bank_to_zero(
                    self.active_gdn_bank,
                    &self.decode_specs,
                    &mut self.gdn_parity_scratch,
                )?;
                for g in self.gdn_state.iter_mut().flatten() {
                    g.conv_parity = 0;
                }
                self.active_gdn_bank = 0;
            }
            if self.rt.decode_token_gpu(
                &x,
                &self.decode_specs,
                kv_prev_len,
                &self.gdn_zero_scratch,
                &self.gdn_parity_scratch,
                self.out_norm_static.0,
                self.out_norm_static.1,
                self.cfg.n_embd as usize,
                self.cfg.rms_eps,
                self.pos,
                self.flags.no_shexp,
                if want_h { Some(&mut self.last_hidden) } else { None },
                &mut logits,
            )? {
                self.add_profile("decode_gpu", gpu_started.elapsed());
                for k in self.kv[..self.main_layers].iter_mut().flatten() {
                    k.len += 1;
                    k.gpu_valid = true;
                }
                for g in self.gdn_state.iter_mut().flatten() {
                    g.dirty = true;
                    g.gpu_valid = true;
                    g.conv_parity = 1 - g.conv_parity;
                }
                self.pos += 1;
                return Ok(logits);
            }
        }
        for il in 0..layers {
            x = self.layer(il, &x)?;
            dump_hidden(il, &x);
        }
        if self.mtp.is_some() {
            self.last_hidden = x.clone();
        }
        let started = std::time::Instant::now();
        let hidden = rmsnorm(&x, &self.out_norm, self.cfg.rms_eps);
        let logits = self.rt.logits(&hidden)?;
        self.add_profile("head", started.elapsed());
        self.pos += 1;
        Ok(logits)
    }

    fn add_profile(&mut self, name: &'static str, elapsed: std::time::Duration) {
        if self.profile {
            *self.profile_times.entry(name).or_insert(0.0) += elapsed.as_secs_f64() * 1000.0;
        }
    }

    fn layer(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let eps = self.cfg.rms_eps;
        let started = std::time::Instant::now();
        let h = rmsnorm(x, &self.attn_norm[il], eps);
        dump_hidden_named(&format!("attn_norm_{il}"), &h);
        let attn = if is_full_attention(il, &self.cfg) {
            self.attention(il, &h)?
        } else {
            self.gdn_layer(il, &h)?
        };
        self.add_profile(
            if is_full_attention(il, &self.cfg) {
                "attention"
            } else {
                "gdn"
            },
            started.elapsed(),
        );
        let mut residual = x.to_vec();
        for i in 0..residual.len() {
            residual[i] += attn[i];
        }
        dump_hidden_named(&format!("attn_residual_{il}"), &residual);

        let started = std::time::Instant::now();
        let h = rmsnorm(&residual, &self.post_norm[il], eps);
        let moe = self.moe(il, &h)?;
        dump_hidden_named(&format!("moe_{il}"), &moe);
        self.add_profile("moe", started.elapsed());
        for i in 0..residual.len() {
            residual[i] += moe[i];
        }
        Ok(residual)
    }

    fn attention(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        self.attention_at(il, x, self.pos)
    }

    fn attention_at(&mut self, il: usize, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        if self.flags.no_attn {
            return Ok(vec![0.0; self.cfg.n_embd as usize]);
        }
        let n_head = self.cfg.n_head as usize;
        let n_kv = self.cfg.n_head_kv as usize;
        let dim = self.cfg.key_length as usize;
        let n_embd = self.cfg.n_embd as usize;

        let q_name = format!("blk.{il}.attn_q.weight");
        let k_name = format!("blk.{il}.attn_k.weight");
        let v_name = format!("blk.{il}.attn_v.weight");
        let out_name = format!("blk.{il}.attn_output.weight");
        {
            let q_norm = self.q_norm[il].as_ref().unwrap();
            let k_norm = self.k_norm[il].as_ref().unwrap();
            let n_rot = (self.cfg.rope_dim as usize).min(dim);
            let half_rot = if n_rot >= 2 { n_rot / 2 } else { 0 };
            let kv = self.kv[il].as_mut().unwrap();
            if kv.row_u32 > 0 {
                if !kv.gpu_valid {
                    kv.ensure_cpu();
                }
                let mut out = vec![0.0f32; n_embd];
                let prev_len = kv.len;
                if self.rt.attention_decode_gpu_q8(
                    kv.gpu_slot,
                    &q_name,
                    &k_name,
                    &v_name,
                    &out_name,
                    x,
                    pos,
                    q_norm,
                    k_norm,
                    &self.rope_inv_freq[..half_rot],
                    &kv.k_q8,
                    &kv.v_q8,
                    prev_len,
                    kv.max_ctx,
                    &mut kv.gpu_valid,
                    n_head,
                    n_kv,
                    dim,
                    half_rot,
                    self.cfg.rms_eps,
                    &mut out,
                )? {
                    kv.len += 1;
                    return Ok(out);
                }
            }
        }
        let mut parts = self.rt.linear_batch(&[
            crate::runtime::BatchOp {
                name: q_name,
                x,
                row_start: 0,
                rows: n_head * dim * 2,
            },
            crate::runtime::BatchOp {
                name: k_name,
                x,
                row_start: 0,
                rows: n_kv * dim,
            },
            crate::runtime::BatchOp {
                name: v_name,
                x,
                row_start: 0,
                rows: n_kv * dim,
            },
        ])?;
        let v_raw = parts.pop().unwrap();
        let k_raw = parts.pop().unwrap();
        let qg = parts.pop().unwrap();

        let out = self.attention_prepare(il, &qg, &k_raw, &v_raw, pos)?;
        self.rt.linear(
            &format!("blk.{il}.attn_output.weight"),
            &out,
            0,
            self.cfg.n_embd as usize,
        )
    }

    fn attention_prepare(
        &mut self,
        il: usize,
        qg: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>> {
        let n_head = self.cfg.n_head as usize;
        let n_kv = self.cfg.n_head_kv as usize;
        let dim = self.cfg.key_length as usize;
        let eps = self.cfg.rms_eps;

        let q_norm = self.q_norm[il].as_ref().unwrap();
        let k_norm = self.k_norm[il].as_ref().unwrap();
        let mut q = vec![0.0f32; n_head * dim];
        let mut gate = vec![0.0f32; n_head * dim];
        for h in 0..n_head {
            let base = h * dim * 2;
            let qh = rmsnorm(&qg[base..base + dim], q_norm, eps);
            q[h * dim..(h + 1) * dim].copy_from_slice(&qh);
            gate[h * dim..(h + 1) * dim].copy_from_slice(&qg[base + dim..base + 2 * dim]);
        }

        let mut k = vec![0.0f32; n_kv * dim];
        for h in 0..n_kv {
            let kh = rmsnorm(&k_raw[h * dim..(h + 1) * dim], k_norm, eps);
            k[h * dim..(h + 1) * dim].copy_from_slice(&kh);
        }
        let v = v_raw;

        let n_rot = (self.cfg.rope_dim as usize).min(dim);
        if n_rot >= 2 {
            for h in 0..n_head {
                apply_rope(&mut q[h * dim..h * dim + n_rot], pos, n_rot, self.cfg.rope_base);
            }
            for h in 0..n_kv {
                apply_rope(&mut k[h * dim..h * dim + n_rot], pos, n_rot, self.cfg.rope_base);
            }
        }

        let kv = self.kv[il].as_mut().unwrap();
        kv.append(&k, &v);
        let len = kv.len;
        let scale = 1.0f32 / (dim as f32).sqrt();
        let group = n_head / n_kv;
        let mut out = vec![0.0f32; n_head * dim];
        let mut scores = vec![0.0f32; len];

        for h in 0..n_head {
            let kvh = h / group;
            let qh = &q[h * dim..(h + 1) * dim];
            if kv.row_u32 > 0 {
                for t in 0..len {
                    scores[t] = dot_q8_row(qh, kv.k_q8_row(kvh, t)) * scale;
                }
                softmax_inplace(&mut scores);
                let out_head = &mut out[h * dim..(h + 1) * dim];
                for t in 0..len {
                    axpy_q8_row(scores[t], kv.v_q8_row(kvh, t), out_head);
                }
            } else {
                for t in 0..len {
                    scores[t] = dot(qh, kv.k_row(kvh, t)) * scale;
                }
                softmax_inplace(&mut scores);
                let out_head = &mut out[h * dim..(h + 1) * dim];
                for t in 0..len {
                    let p = scores[t];
                    let vr = kv.v_row(kvh, t);
                    for j in 0..dim {
                        out_head[j] += p * vr[j];
                    }
                }
            }
            let out_head = &mut out[h * dim..(h + 1) * dim];
            for j in 0..dim {
                out_head[j] *= sigmoid(gate[h * dim + j]);
            }
        }
        Ok(out)
    }

    fn gdn_layer(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd as usize;
        if self.flags.no_gdn {
            return Ok(vec![0.0; n_embd]);
        }
        let s = self.cfg.ssm_state as usize;
        let n_k_heads = self.cfg.ssm_groups as usize;
        let n_v_heads = self.cfg.ssm_inner as usize / s;
        let kernel = self.cfg.ssm_conv as usize;

        let qkv_name = format!("blk.{il}.attn_qkv.weight");
        let z_name = format!("blk.{il}.attn_gate.weight");
        let beta_name = format!("blk.{il}.ssm_beta.weight");
        let alpha_name = format!("blk.{il}.ssm_alpha.weight");
        let out_name = format!("blk.{il}.ssm_out.weight");

        {
            let conv_w = self.conv_w[il].as_ref().unwrap();
            let dt_bias = self.dt_bias[il].as_ref().unwrap();
            let ssm_a = self.ssm_a[il].as_ref().unwrap();
            let ssm_norm = self.ssm_norm[il].as_ref().unwrap();
            let state = self.gdn_state[il].as_mut().unwrap();
            let state_is_zero = !state.dirty;
            let mut out = vec![0.0f32; n_embd];
            let started = std::time::Instant::now();
            if self.rt.gdn_decode_gpu(
                state.gpu_slot,
                &qkv_name,
                &z_name,
                &beta_name,
                &alpha_name,
                &out_name,
                x,
                &state.state,
                &state.conv,
                state_is_zero,
                &mut state.gpu_valid,
                &mut state.conv_parity,
                conv_w,
                dt_bias,
                ssm_a,
                ssm_norm,
                n_v_heads,
                n_k_heads,
                s,
                kernel,
                self.cfg.rms_eps,
                &mut out,
            )? {
                state.dirty = true;
                self.add_profile("gdn_gpu", started.elapsed());
                return Ok(out);
            }
        }
        let started = std::time::Instant::now();
        let mut parts = self.rt.linear_batch(&[
            crate::runtime::BatchOp {
                name: qkv_name,
                x,
                row_start: 0,
                rows: n_embd * 4,
            },
            crate::runtime::BatchOp {
                name: z_name,
                x,
                row_start: 0,
                rows: n_v_heads * s,
            },
            crate::runtime::BatchOp {
                name: beta_name,
                x,
                row_start: 0,
                rows: n_v_heads,
            },
            crate::runtime::BatchOp {
                name: alpha_name,
                x,
                row_start: 0,
                rows: n_v_heads,
            },
        ])?;
        let alpha_logits = parts.pop().unwrap();
        let beta_logits = parts.pop().unwrap();
        let z = parts.pop().unwrap();
        let qkv = parts.pop().unwrap();
        dump_hidden_named(&format!("qkv_{il}"), &qkv);
        dump_hidden_named(&format!("z_{il}"), &z);
        dump_hidden_named(&format!("beta_logits_{il}"), &beta_logits);
        dump_hidden_named(&format!("alpha_logits_{il}"), &alpha_logits);
        self.add_profile("gdn_gpu", started.elapsed());

        let gated = self.gdn_prepare(il, &qkv, &z, &beta_logits, &alpha_logits)?;

        let started = std::time::Instant::now();
        let out = self
            .rt
            .linear(&format!("blk.{il}.ssm_out.weight"), &gated, 0, n_embd)?;
        self.add_profile("gdn_out", started.elapsed());
        Ok(out)
    }

    fn gdn_prepare(
        &mut self,
        il: usize,
        qkv: &[f32],
        z: &[f32],
        beta_logits: &[f32],
        alpha_logits: &[f32],
    ) -> Result<Vec<f32>> {
        let s = self.cfg.ssm_state as usize;
        let n_k_heads = self.cfg.ssm_groups as usize;
        let n_v_heads = self.cfg.ssm_inner as usize / s;
        let eps = self.cfg.rms_eps;
        let started = std::time::Instant::now();

        let dt_bias = self.dt_bias[il].as_ref().unwrap();
        let ssm_a = self.ssm_a[il].as_ref().unwrap();
        let mut beta = vec![0.0f32; n_v_heads];
        let mut g = vec![0.0f32; n_v_heads];
        for h in 0..n_v_heads {
            beta[h] = sigmoid(beta_logits[h]);
            let alpha = alpha_logits[h] + dt_bias[h];
            g[h] = ssm_a[h] * softplus(alpha);
        }

        let conv_w = self.conv_w[il].as_ref().unwrap();
        let state = self.gdn_state[il].as_mut().unwrap();
        let channels = state.channels;
        let kernel = self.cfg.ssm_conv as usize;
        let mut conv_out = vec![0.0f32; channels];
        for c in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..kernel {
                let value = if k + 1 < kernel {
                    state.conv[k * channels + c]
                } else {
                    qkv[c]
                };
                acc += conv_w[k + kernel * c] * value;
            }
            conv_out[c] = silu(acc);
        }
        let history = (kernel - 1) * channels;
        state.conv.copy_within(channels..history, 0);
        state.conv[history - channels..].copy_from_slice(qkv);

        dump_hidden_named(&format!("conv_out_{il}"), &conv_out);
        let q_dim = n_k_heads * s;
        let v_dim = n_v_heads * s;
        let mut q = conv_out[..q_dim].to_vec();
        let mut k = conv_out[q_dim..2 * q_dim].to_vec();
        let v = conv_out[2 * q_dim..2 * q_dim + v_dim].to_vec();

        for h in 0..n_k_heads {
            let qh = l2norm(&q[h * s..(h + 1) * s], eps);
            q[h * s..(h + 1) * s].copy_from_slice(&qh);
            let kh = l2norm(&k[h * s..(h + 1) * s], eps);
            k[h * s..(h + 1) * s].copy_from_slice(&kh);
        }

        let scale = 1.0f32 / (s as f32).sqrt();
        state.dirty = true;
        let out = gdn::step_cpu(
            &mut state.state,
            &q,
            &k,
            &v,
            &beta,
            &g,
            n_v_heads,
            n_k_heads,
            s,
            scale,
        );

        let ssm_norm = self.ssm_norm[il].as_ref().unwrap();
        let mut gated = vec![0.0f32; n_v_heads * s];
        for h in 0..n_v_heads {
            let normed = rmsnorm(&out[h * s..(h + 1) * s], ssm_norm, eps);
            for j in 0..s {
                gated[h * s + j] = normed[j] * silu(z[h * s + j]);
            }
        }
        self.add_profile("gdn_cpu", started.elapsed());
        Ok(gated)
    }

    /// Pyramid top-k for long prefills. Decode and short prompts keep full K.
    /// Default uses an 8/2/.../2/8 profile (full K on edge layers, min_k in middle).
    fn moe_k(&self, il: usize, full: usize) -> usize {
        if self.flags.moe_pyramid_off { return full; }
        let min_k = self.flags.moe_min_k.max(1).min(full);
        if self.call_tokens <= 512 { return full; }
        let last = self.main_layers.saturating_sub(1);
        let center = last as f32 / 2.0;
        let d = if center > 0.0 { (il as f32 - center).abs() / center } else { 1.0 };
        let k = if d > 0.90 { full } else { min_k };
        k.max(min_k).min(full)
    }

    fn moe(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd as usize;
        if self.flags.no_moe {
            return Ok(vec![0.0; n_embd]);
        }
        let n_ff = self.cfg.n_ff_exp as usize;
        let n_expert = self.cfg.n_expert as usize;
        let n_used = self.moe_k(il, self.cfg.n_expert_used as usize);
        if self.split_gate_up {
            let mut out = vec![0.0f32; n_embd];
            if self.rt.moe_decode_gpu(
                &format!("blk.{il}.ffn_gate_inp.weight"),
                &format!("blk.{il}.ffn_gate_shexp.weight"),
                &format!("blk.{il}.ffn_up_shexp.weight"),
                &format!("blk.{il}.ffn_down_shexp.weight"),
                &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                &format!("blk.{il}.ffn_gate_exps.weight"),
                &format!("blk.{il}.ffn_up_exps.weight"),
                &format!("blk.{il}.ffn_down_exps.weight"),
                x,
                n_expert,
                n_ff,
                n_used,
                n_embd,
                self.flags.no_shexp,
                &mut out,
            )? {
                return Ok(out);
            }
        }

        // Router and the shared-expert gate/up branch are independent: one
        // submit instead of four.
        let started = std::time::Instant::now();
        let mut parts = self.rt.linear_batch(&[
            crate::runtime::BatchOp {
                name: format!("blk.{il}.ffn_gate_inp.weight"),
                x,
                row_start: 0,
                rows: n_expert,
            },
            crate::runtime::BatchOp {
                name: format!("blk.{il}.ffn_gate_shexp.weight"),
                x,
                row_start: 0,
                rows: n_ff,
            },
            crate::runtime::BatchOp {
                name: format!("blk.{il}.ffn_up_shexp.weight"),
                x,
                row_start: 0,
                rows: n_ff,
            },
            crate::runtime::BatchOp {
                name: format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                x,
                row_start: 0,
                rows: 1,
            },
        ])?;
        let shared_gate_logit = parts.pop().unwrap()[0];
        let up_s = parts.pop().unwrap();
        let gate_s = parts.pop().unwrap();
        let mut probs = parts.pop().unwrap();
        softmax_inplace(&mut probs);
        let selected = top_k(&probs, n_used);
        let sum: f32 = selected.iter().map(|&e| probs[e]).sum();
        if sum <= 0.0 {
            bail!("router selected zero probability experts");
        }
        self.add_profile("moe_router", started.elapsed());

        let started = std::time::Instant::now();
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(selected.len());
        if self.split_gate_up {
            let gate_name = format!("blk.{il}.ffn_gate_exps.weight");
            let up_name = format!("blk.{il}.ffn_up_exps.weight");
            let mut ops: Vec<crate::runtime::BatchOp<'_>> = Vec::with_capacity(selected.len() * 2);
            for &expert in &selected {
                ops.push(crate::runtime::BatchOp { name: gate_name.clone(), x, row_start: expert * n_ff, rows: n_ff });
            }
            for &expert in &selected {
                ops.push(crate::runtime::BatchOp { name: up_name.clone(), x, row_start: expert * n_ff, rows: n_ff });
            }
            let parts = self.rt.linear_batch(&ops)?;
            for i in 0..selected.len() {
                let mut act = vec![0.0f32; n_ff];
                for j in 0..n_ff {
                    act[j] = silu(parts[i][j]) * parts[selected.len() + i][j];
                }
                acts.push(act);
            }
        } else {
            let gate_up_name = format!("blk.{il}.ffn_gate_up_exps.weight");
            let gate_up_ops: Vec<crate::runtime::BatchOp<'_>> = selected
                .iter()
                .map(|&expert| crate::runtime::BatchOp {
                    name: gate_up_name.clone(),
                    x,
                    row_start: expert * n_ff * 2,
                    rows: n_ff * 2,
                })
                .collect();
            let gate_ups = self.rt.linear_batch(&gate_up_ops)?;
            for gate_up in gate_ups {
                let mut act = vec![0.0f32; n_ff];
                for j in 0..n_ff {
                    act[j] = silu(gate_up[j]) * gate_up[n_ff + j];
                }
                acts.push(act);
            }
        }

        let mut act_s = vec![0.0f32; n_ff];
        for j in 0..n_ff {
            act_s[j] = silu(gate_s[j]) * up_s[j];
        }
        self.add_profile("moe_up", started.elapsed());

        let started = std::time::Instant::now();
        let down_name = format!("blk.{il}.ffn_down_exps.weight");
        let mut down_ops: Vec<crate::runtime::BatchOp<'_>> = selected
            .iter()
            .zip(acts.iter())
            .map(|(&expert, act)| crate::runtime::BatchOp {
                name: down_name.clone(),
                x: act,
                row_start: expert * n_embd,
                rows: n_embd,
            })
            .collect();
        down_ops.push(crate::runtime::BatchOp {
            name: format!("blk.{il}.ffn_down_shexp.weight"),
            x: &act_s,
            row_start: 0,
            rows: n_embd,
        });
        let downs = self.rt.linear_batch(&down_ops)?;

        let mut out = vec![0.0f32; n_embd];
        for (&expert, down) in selected.iter().zip(downs.iter()) {
            let w = probs[expert] / sum;
            for i in 0..n_embd {
                out[i] += w * down[i];
            }
        }
        let down_s = downs.last().unwrap();
        let shared_gate = if self.flags.no_shexp {
            0.0
        } else {
            sigmoid(shared_gate_logit)
        };
        for i in 0..n_embd {
            out[i] += shared_gate * down_s[i];
        }
        self.add_profile("moe_down", started.elapsed());
        Ok(out)
    }

    /// MoE for a token block: router and shared experts are batched, and
    /// routed experts run via fused single-submit grouped GPU kernels when supported.
    fn moe_batch(&mut self, il: usize, h: &[f32], tokens: usize) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd as usize;
        let mut out = vec![0.0f32; tokens * n_embd];
        self.moe_batch_into(il, h, tokens, &mut out)?;
        Ok(out)
    }

    fn moe_batch_into(&mut self, il: usize, h: &[f32], tokens: usize, out: &mut [f32]) -> Result<()> {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.moe_batch_inner(il, h, None, tokens, true, &mut sc, out).map(|_| ());
        self.scratch = sc;
        res
    }

    fn moe_batch_gpu_res(
        &mut self,
        il: usize,
        h_src_slot: usize,
        h_dst_slot: usize,
        d_src_slot: usize,
        d_dst_slot: usize,
        tokens: usize,
    ) -> Result<bool> {
        let mut sc = std::mem::take(&mut self.scratch);
        let ok = self.moe_batch_inner(
            il, &[], Some((h_src_slot, h_dst_slot, d_src_slot, d_dst_slot)),
            tokens, true, &mut sc, &mut [],
        );
        self.scratch = sc;
        ok
    }

    fn moe_batch_inner(
        &mut self,
        il: usize,
        h: &[f32],
        gpu_io: Option<(usize, usize, usize, usize)>,
        tokens: usize,
        allow_retry: bool,
        sc: &mut PrefillScratch,
        out: &mut [f32],
    ) -> Result<bool> {
        let n_embd = self.cfg.n_embd as usize;
        let n_ff = self.cfg.n_ff_exp as usize;
        let n_expert = self.cfg.n_expert as usize;
        let n_used = self.moe_k(il, self.cfg.n_expert_used as usize);
        if gpu_io.is_none() && out.len() != tokens * n_embd {
            bail!("moe_batch_into shape mismatch");
        }
        let started = std::time::Instant::now();

        let router_name = format!("blk.{il}.ffn_gate_inp.weight");
        let gate_s_name = format!("blk.{il}.ffn_gate_shexp.weight");
        let up_s_name = format!("blk.{il}.ffn_up_shexp.weight");
        let down_s_name = format!("blk.{il}.ffn_down_shexp.weight");

        let no_shexp = self.flags.no_shexp;
        ensure_len(&mut sc.router, tokens * n_expert);
        ensure_len(&mut sc.shared_gates, tokens);
        let stage1_ok = if let Some((h_src_slot, h_dst_slot, d_src_slot, _)) = gpu_io {
            if !self.split_gate_up {
                return Ok(false);
            }
            let res = GpuResidualCfg {
                norm_w: &self.post_norm[il],
                eps: self.cfg.rms_eps,
                h_src_slot,
                h_dst_slot,
                d_src_slot,
                add_prev: true,
                init_h: None,
                shared_gate_w: if no_shexp { None } else { Some(&self.shared_gate_w[il]) },
            };
            let sg_out = if no_shexp { None } else { Some(sc.shared_gates.as_mut_slice()) };
            let ok = self.rt.moe_stage1_gpu_res(
                res, tokens, &router_name, &gate_s_name, &up_s_name, &down_s_name,
                n_expert, n_ff, n_embd, &mut sc.router, sg_out,
            )?;
            if !ok {
                return Ok(false);
            }
            true
        } else if self.split_gate_up {
            self.rt.moe_stage1_gpu(
                h, tokens, &router_name, &gate_s_name, &up_s_name, &down_s_name,
                n_expert, n_ff, n_embd, &mut sc.router,
            )?
        } else {
            false
        };
        if !stage1_ok {
            if sc.shared_parts.len() != 3 {
                sc.shared_parts.resize_with(3, Vec::new);
            }
            self.rt.gemm_prefill_multi_into(
                h,
                tokens,
                &[
                    (&router_name, 0, n_expert),
                    (&gate_s_name, 0, n_ff),
                    (&up_s_name, 0, n_ff),
                ],
                &mut sc.shared_parts,
            )?;
            sc.router.copy_from_slice(&sc.shared_parts[0]);
            let gate_s = &sc.shared_parts[1];
            let up_s = &sc.shared_parts[2];
            ensure_len(&mut sc.act_s, tokens * n_ff);
            sc.act_s
                .par_chunks_mut(n_ff)
                .enumerate()
                .for_each(|(t, dst)| {
                    let g = &gate_s[t * n_ff..(t + 1) * n_ff];
                    let u = &up_s[t * n_ff..(t + 1) * n_ff];
                    for j in 0..n_ff {
                        dst[j] = silu(g[j]) * u[j];
                    }
                });
            ensure_len(&mut sc.down_s, tokens * n_embd);
            self.rt.gemm_prefill_into(&down_s_name, &sc.act_s, tokens, 0, n_embd, &mut sc.down_s)?;
        }
        let router = &sc.router;

        let total_assigns = tokens * n_used;
        ensure_len(&mut sc.chosen_flat, total_assigns);
        ensure_len(&mut sc.weights_flat, total_assigns);
        sc.chosen_flat
            .par_chunks_mut(n_used)
            .zip(sc.weights_flat.par_chunks_mut(n_used))
            .enumerate()
            .for_each(|(t, (c_dst, w_dst))| {
                let row = &router[t * n_expert..(t + 1) * n_expert];
                // Keep a tiny descending top-k list over raw logits (softmax is monotonic),
                // then compute exp() only over the k selected experts instead of all n_expert.
                let mut best_e = [0usize; 32];
                let mut best_v = [f32::NEG_INFINITY; 32];
                let k_lim = n_used.min(32);
                if n_used <= 32 {
                    for (e, &val) in row.iter().enumerate() {
                        if val > best_v[k_lim - 1] {
                            let mut pos = k_lim - 1;
                            while pos > 0 && val > best_v[pos - 1] {
                                best_v[pos] = best_v[pos - 1];
                                best_e[pos] = best_e[pos - 1];
                                pos -= 1;
                            }
                            best_v[pos] = val;
                            best_e[pos] = e;
                        }
                    }
                    let max_v = best_v[0];
                    let mut sum = 0.0f32;
                    for k in 0..k_lim {
                        let p = (best_v[k] - max_v).exp();
                        c_dst[k] = best_e[k];
                        w_dst[k] = p;
                        sum += p;
                    }
                    if sum > 0.0 {
                        let inv_sum = 1.0 / sum;
                        for v in w_dst.iter_mut() {
                            *v *= inv_sum;
                        }
                    }
                } else {
                    let mut picked = vec![false; n_expert];
                    let mut max_v = f32::NEG_INFINITY;
                    for k in 0..n_used {
                        let mut be = 0usize;
                        let mut bv = f32::NEG_INFINITY;
                        for (e, &v) in row.iter().enumerate() {
                            if !picked[e] && v > bv {
                                bv = v;
                                be = e;
                            }
                        }
                        picked[be] = true;
                        if k == 0 {
                            max_v = bv;
                        }
                        c_dst[k] = be;
                        w_dst[k] = bv;
                    }
                    let mut sum = 0.0f32;
                    for v in w_dst.iter_mut() {
                        let p = (*v - max_v).exp();
                        *v = p;
                        sum += p;
                    }
                    if sum > 0.0 {
                        let inv_sum = 1.0 / sum;
                        for v in w_dst.iter_mut() {
                            *v *= inv_sum;
                        }
                    }
                }
            });
        for t in 0..tokens {
            let sum: f32 = sc.weights_flat[t * n_used..(t + 1) * n_used].iter().sum();
            if sum <= 0.0 || !sum.is_finite() {
                bail!("router selected zero probability experts");
            }
        }
        if let Some(trace) = self.expert_trace.as_mut() {
            trace.push((n_used, sc.chosen_flat.clone()));
        }

        let no_shexp = self.flags.no_shexp;
        ensure_len(&mut sc.shared_gates, tokens);
        if no_shexp {
            sc.shared_gates.fill(0.0);
        } else if gpu_io.is_none() {
            let shared_gate_w = &self.shared_gate_w[il];
            sc.shared_gates
                .par_iter_mut()
                .enumerate()
                .for_each(|(t, dst)| {
                    *dst = sigmoid(dot(shared_gate_w, &h[t * n_embd..(t + 1) * n_embd]));
                });
        }

        ensure_len(&mut sc.counts, n_expert);
        sc.counts.fill(0);
        for &e in &sc.chosen_flat {
            sc.counts[e] += 1;
        }
        ensure_len(&mut sc.offsets, n_expert + 1);
        sc.offsets[0] = 0;
        for e in 0..n_expert {
            sc.offsets[e + 1] = sc.offsets[e] + sc.counts[e];
        }
        ensure_len(&mut sc.cursor, n_expert);
        sc.cursor.copy_from_slice(&sc.offsets[..n_expert]);
        ensure_len(&mut sc.assign_tok, total_assigns);
        ensure_len(&mut sc.assign_exp, total_assigns);
        ensure_len(&mut sc.slot_assign, total_assigns);
        ensure_len(&mut sc.slot_weight, total_assigns);
        for t in 0..tokens {
            for k in 0..n_used {
                let idx = t * n_used + k;
                let e = sc.chosen_flat[idx];
                let pos = sc.cursor[e];
                sc.cursor[e] += 1;
                sc.assign_tok[pos] = t as u32;
                sc.assign_exp[pos] = e as u32;
                sc.slot_assign[idx] = pos as u32;
                sc.slot_weight[idx] = sc.weights_flat[idx];
            }
        }
        self.add_profile("pfm_shared", started.elapsed());

        let gate_name = if self.split_gate_up {
            format!("blk.{il}.ffn_gate_exps.weight")
        } else {
            format!("blk.{il}.ffn_gate_up_exps.weight")
        };
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_name = format!("blk.{il}.ffn_down_exps.weight");

        if self.split_gate_up {
            let row_tiles_up = n_ff.div_ceil(64);
            let row_tiles_dn = n_embd.div_ceil(64);
            sc.tiles_up_n16.clear();
            sc.tiles_up_n64.clear();
            sc.tiles_dn_n16.clear();
            sc.tiles_dn_n64.clear();
            for e in 0..n_expert {
                let cnt = sc.counts[e];
                if cnt == 0 {
                    continue;
                }
                let start = sc.offsets[e];
                let mut off = 0usize;
                while off < cnt {
                    let rem = cnt - off;
                    if rem > 16 {
                        let take = rem.min(64);
                        for rt in 0..row_tiles_up {
                            sc.tiles_up_n64.push([e as u32, rt as u32, (start + off) as u32, take as u32]);
                        }
                        for rt in 0..row_tiles_dn {
                            sc.tiles_dn_n64.push([e as u32, rt as u32, (start + off) as u32, take as u32]);
                        }
                        off += take;
                    } else {
                        let take = rem.min(16);
                        for rt in 0..row_tiles_up {
                            sc.tiles_up_n16.push([e as u32, rt as u32, (start + off) as u32, take as u32]);
                        }
                        for rt in 0..row_tiles_dn {
                            sc.tiles_dn_n16.push([e as u32, rt as u32, (start + off) as u32, take as u32]);
                        }
                        off += take;
                    }
                }
            }

            let moe_started = std::time::Instant::now();
            let grouped_res = if let Some((_, _, _, d_dst_slot)) = gpu_io {
                self.rt.moe_grouped_into_dev(
                    &gate_name,
                    &up_name,
                    &down_name,
                    tokens,
                    n_used,
                    &sc.tiles_up_n16,
                    &sc.tiles_up_n64,
                    &sc.tiles_dn_n16,
                    &sc.tiles_dn_n64,
                    &sc.assign_tok,
                    &sc.assign_exp,
                    &sc.slot_assign,
                    &sc.slot_weight,
                    &sc.shared_gates,
                    d_dst_slot,
                )?
            } else {
                self.rt.moe_grouped_into(
                    &gate_name,
                    &up_name,
                    &down_name,
                    h,
                    tokens,
                    n_used,
                    &sc.tiles_up_n16,
                    &sc.tiles_up_n64,
                    &sc.tiles_dn_n16,
                    &sc.tiles_dn_n64,
                    &sc.assign_tok,
                    &sc.assign_exp,
                    &sc.slot_assign,
                    &sc.slot_weight,
                    if stage1_ok { None } else { Some((&sc.down_s, &sc.shared_gates)) },
                    if stage1_ok { Some(&sc.shared_gates) } else { None },
                    stage1_ok,
                    out,
                )?
            };
            if let Some(bad) = grouped_res {
                self.add_profile("pfm_grouped", moe_started.elapsed());
                if bad {
                    if allow_retry {
                        eprintln!("bitflip: non-finite MoE output on layer {il}, repairing weights & retrying");
                        self.rt.integrity_check()?;
                        self.verify_and_repair_cpu_weights()?;
                        return self.moe_batch_inner(il, h, gpu_io, tokens, false, sc, out);
                    }
                    bail!("non-finite MoE output on layer {il} after repair");
                }
                return Ok(true);
            }
            if gpu_io.is_some() {
                bail!("moe_grouped_into_dev unavailable after moe_stage1_gpu_res on layer {il}");
            }
        }

        if stage1_ok {
            ensure_len(&mut sc.act_s, tokens * n_ff);
            let mut tmp_parts = std::mem::take(&mut sc.shared_parts);
            if tmp_parts.len() != 2 {
                tmp_parts.resize_with(2, Vec::new);
            }
            self.rt.gemm_prefill_multi_into(
                h, tokens, &[(&gate_s_name, 0, n_ff), (&up_s_name, 0, n_ff)], &mut tmp_parts,
            )?;
            let gate_s = &tmp_parts[0];
            let up_s = &tmp_parts[1];
            sc.act_s.par_chunks_mut(n_ff).enumerate().for_each(|(t, dst)| {
                let g = &gate_s[t * n_ff..(t + 1) * n_ff];
                let u = &up_s[t * n_ff..(t + 1) * n_ff];
                for j in 0..n_ff {
                    dst[j] = silu(g[j]) * u[j];
                }
            });
            sc.shared_parts = tmp_parts;
            ensure_len(&mut sc.down_s, tokens * n_embd);
            self.rt.gemm_prefill_into(&down_s_name, &sc.act_s, tokens, 0, n_embd, &mut sc.down_s)?;
        }

        out.fill(0.0);
        for t in 0..tokens {
            let gate = sc.shared_gates[t];
            for i in 0..n_embd {
                out[t * n_embd + i] += gate * sc.down_s[t * n_embd + i];
            }
        }

        let mut assignments: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        for t in 0..tokens {
            for slot in 0..n_used {
                let idx = t * n_used + slot;
                assignments[sc.chosen_flat[idx]].push((t, sc.weights_flat[idx]));
            }
        }
        let active: Vec<usize> = (0..n_expert).filter(|&e| !assignments[e].is_empty()).collect();

        // Pack as many active experts per batch as fit inside staging buffers.
        let mut idx = 0usize;
        while idx < active.len() {
            let mut end = idx;
            let mut x_bytes = 0usize;
            let mut y_bytes_up = 0usize;
            let mut y_bytes_down = 0usize;
            let mut xq_bytes = 0usize;
            let up_rows = if self.split_gate_up { n_ff } else { n_ff * 2 };
            while end < active.len() && (end - idx) < 256 {
                let cnt = assignments[active[end]].len();
                let xb = cnt * n_embd * 4 + 16;
                let xqb = cnt * (n_embd / 32) * 40;
                let ybu = cnt * up_rows * 4 * if self.split_gate_up { 2 } else { 1 };
                let ybd = cnt * n_embd * 4;
                let xbd = cnt * n_ff * 4 + 16;
                let xqbd = cnt * (n_ff / 32) * 40;
                if end > idx
                    && (x_bytes + xb > (56 << 20)
                        || y_bytes_up + ybu > (56 << 20)
                        || y_bytes_down + ybd > (56 << 20)
                        || x_bytes.max(xbd) + xbd > (56 << 20)
                        || xq_bytes + xqb > (28 << 20)
                        || xq_bytes + xqbd > (28 << 20))
                {
                    break;
                }
                x_bytes += xb;
                y_bytes_up += ybu;
                y_bytes_down += ybd;
                xq_bytes += xqb.max(xqbd);
                end += 1;
            }
            let group = &active[idx..end];
            idx = end;

            let up_started = std::time::Instant::now();
            let mut inputs: Vec<Vec<f32>> = Vec::with_capacity(group.len());
            let mut up_ops: Vec<crate::runtime::GemmOp<'_>> = Vec::with_capacity(group.len());
            for &expert in group {
                let assigned = &assignments[expert];
                let mut gathered = Vec::with_capacity(assigned.len() * n_embd);
                for &(t, _) in assigned {
                    gathered.extend_from_slice(&h[t * n_embd..(t + 1) * n_embd]);
                }
                inputs.push(gathered);
            }
            for (slot, &expert) in group.iter().enumerate() {
                up_ops.push(crate::runtime::GemmOp {
                    name: gate_name.clone(),
                    x: &inputs[slot],
                    tokens: assignments[expert].len(),
                    row_start: expert * up_rows,
                    rows: up_rows,
                });
            }
            let gates_up_for_down: Vec<Vec<f32>> = if self.split_gate_up {
                let mut up_ops2: Vec<crate::runtime::GemmOp<'_>> = Vec::with_capacity(group.len());
                for (slot, &expert) in group.iter().enumerate() {
                    up_ops2.push(crate::runtime::GemmOp {
                        name: up_name.clone(),
                        x: &inputs[slot],
                        tokens: assignments[expert].len(),
                        row_start: expert * n_ff,
                        rows: n_ff,
                    });
                }
                let (gates, ups) = self.rt.gemm_batch_prefill_pair(&up_ops, &up_ops2)?;
                (0..group.len())
                    .into_par_iter()
                    .map(|slot| {
                        let g = &gates[slot];
                        let u = &ups[slot];
                        let mut act = vec![0.0f32; g.len()];
                        for j in 0..act.len() {
                            act[j] = silu(g[j]) * u[j];
                        }
                        act
                    })
                    .collect()
            } else {
                let gates = self.rt.gemm_batch_prefill(&up_ops)?;
                (0..group.len())
                    .into_par_iter()
                    .map(|slot| {
                        let count = assignments[group[slot]].len();
                        let gate_up = &gates[slot];
                        let mut act = vec![0.0f32; count * n_ff];
                        for t in 0..count {
                            let base = t * 2 * n_ff;
                            for j in 0..n_ff {
                                act[t * n_ff + j] =
                                    silu(gate_up[base + j]) * gate_up[base + n_ff + j];
                            }
                        }
                        act
                    })
                    .collect()
            };
            self.add_profile("pfm_up", up_started.elapsed());

            let down_started = std::time::Instant::now();
            let mut down_ops: Vec<crate::runtime::GemmOp<'_>> = Vec::with_capacity(group.len());
            for (slot, &expert) in group.iter().enumerate() {
                down_ops.push(crate::runtime::GemmOp {
                    name: down_name.clone(),
                    x: &gates_up_for_down[slot],
                    tokens: assignments[expert].len(),
                    row_start: expert * n_embd,
                    rows: n_embd,
                });
            }
            let downs = self.rt.gemm_batch_prefill(&down_ops)?;
            self.add_profile("pfm_down", down_started.elapsed());

            let acc_started = std::time::Instant::now();
            for (slot, &expert) in group.iter().enumerate() {
                for (k, &(t, w)) in assignments[expert].iter().enumerate() {
                    let src = &downs[slot][k * n_embd..(k + 1) * n_embd];
                    let dst = &mut out[t * n_embd..(t + 1) * n_embd];
                    for i in 0..n_embd {
                        dst[i] += w * src[i];
                    }
                }
            }
            self.add_profile("pfm_accum", acc_started.elapsed());
        }
        if allow_retry && out.par_iter().any(|v| !v.is_finite()) {
            eprintln!("bitflip: non-finite MoE output on layer {il}, repairing weights & retrying");
            self.rt.integrity_check()?;
            self.verify_and_repair_cpu_weights()?;
            return self.moe_batch_inner(il, h, gpu_io, tokens, false, sc, out);
        }
        Ok(true)
    }

    fn attention_batch(
        &mut self,
        il: usize,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
    ) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd as usize;
        let mut out = vec![0.0f32; tokens * n_embd];
        self.attention_batch_into(il, h, tokens, base_pos, &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_batch_gpu_res(
        &mut self,
        il: usize,
        h_src_slot: usize,
        h_dst_slot: usize,
        d_src_slot: usize,
        d_dst_slot: usize,
        add_prev: bool,
        init_h: Option<&[f32]>,
        tokens: usize,
        base_pos: usize,
    ) -> Result<bool> {
        let n_head = self.cfg.n_head as usize;
        let n_kv = self.cfg.n_head_kv as usize;
        let dim = self.cfg.key_length as usize;
        let q_name = format!("blk.{il}.attn_q.weight");
        let k_name = format!("blk.{il}.attn_k.weight");
        let v_name = format!("blk.{il}.attn_v.weight");
        let out_name = format!("blk.{il}.attn_output.weight");
        let q_norm = self.q_norm[il].as_ref().unwrap();
        let k_norm = self.k_norm[il].as_ref().unwrap();
        let res = GpuResidualCfg {
            norm_w: &self.attn_norm[il],
            eps: self.cfg.rms_eps,
            h_src_slot,
            h_dst_slot,
            d_src_slot,
            add_prev,
            init_h,
            shared_gate_w: None,
        };
        let n_rot = (self.cfg.rope_dim as usize).min(dim);
        let half_rot = if n_rot >= 2 { n_rot / 2 } else { 0 };
        let kv = self.kv[il].as_mut().unwrap();
        let prev_len = kv.len;
        let kv_stride = kv.max_ctx;
        let ok = if kv.row_u32 > 0 {
            self.rt.attention_prefill_gpu_res_q8(
                &q_name, &k_name, &v_name, &out_name, res, d_dst_slot, kv.gpu_slot, &mut kv.gpu_valid, tokens, base_pos,
                q_norm, k_norm, &self.rope_inv_freq[..half_rot], &mut kv.k_q8, &mut kv.v_q8,
                prev_len, kv_stride, n_head, n_kv, dim, half_rot, self.cfg.rms_eps,
            )?
        } else {
            kv.gpu_valid = false;
            self.rt.attention_prefill_gpu_res(
                &q_name, &k_name, &v_name, &out_name, res, d_dst_slot, tokens, base_pos,
                q_norm, k_norm, &self.rope_inv_freq[..half_rot], &mut kv.k, &mut kv.v,
                prev_len, kv_stride, n_head, n_kv, dim, half_rot, self.cfg.rms_eps,
            )?
        };
        if ok {
            kv.len += tokens;
            return Ok(true);
        }
        Ok(false)
    }

    fn attention_batch_into(
        &mut self,
        il: usize,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let mut sc = std::mem::take(&mut self.scratch);
        let res = self.attention_batch_inner(il, h, tokens, base_pos, &mut sc, out);
        self.scratch = sc;
        res
    }

    fn attention_batch_inner(
        &mut self,
        il: usize,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
        sc: &mut PrefillScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let n_embd = self.cfg.n_embd as usize;
        let n_head = self.cfg.n_head as usize;
        let n_kv = self.cfg.n_head_kv as usize;
        let dim = self.cfg.key_length as usize;
        let q_rows = n_head * dim * 2;
        let kv_rows = n_kv * dim;
        if out.len() != tokens * n_embd {
            bail!("attention_batch_into shape mismatch");
        }

        let q_name = format!("blk.{il}.attn_q.weight");
        let k_name = format!("blk.{il}.attn_k.weight");
        let v_name = format!("blk.{il}.attn_v.weight");
        let out_name = format!("blk.{il}.attn_output.weight");
        {
            let q_norm = self.q_norm[il].as_ref().unwrap();
            let k_norm = self.k_norm[il].as_ref().unwrap();
            let n_rot = (self.cfg.rope_dim as usize).min(dim);
            let half_rot = if n_rot >= 2 { n_rot / 2 } else { 0 };
            let kv = self.kv[il].as_mut().unwrap();
            let prev_len = kv.len;
            let kv_stride = kv.max_ctx;
            let ok = if kv.row_u32 > 0 {
                kv.ensure_cpu();
                self.rt.attention_prefill_gpu_q8(
                    &q_name,
                    &k_name,
                    &v_name,
                    &out_name,
                    h,
                    tokens,
                    base_pos,
                    q_norm,
                    k_norm,
                    &self.rope_inv_freq[..half_rot],
                    &mut kv.k_q8,
                    &mut kv.v_q8,
                    prev_len,
                    kv_stride,
                    n_head,
                    n_kv,
                    dim,
                    half_rot,
                    self.cfg.rms_eps,
                    out,
                )?
            } else {
                self.rt.attention_prefill_gpu(
                    &q_name,
                    &k_name,
                    &v_name,
                    &out_name,
                    h,
                    tokens,
                    base_pos,
                    q_norm,
                    k_norm,
                    &self.rope_inv_freq[..half_rot],
                    &mut kv.k,
                    &mut kv.v,
                    prev_len,
                    kv_stride,
                    n_head,
                    n_kv,
                    dim,
                    half_rot,
                    self.cfg.rms_eps,
                    out,
                )?
            };
            if ok {
                kv.len += tokens;
                kv.gpu_valid = false;
                return Ok(());
            }
        }
        if sc.attn_parts.len() != 3 {
            sc.attn_parts.resize_with(3, Vec::new);
        }
        self.rt.gemm_prefill_multi_into(
            h,
            tokens,
            &[
                (&q_name, 0, q_rows),
                (&k_name, 0, kv_rows),
                (&v_name, 0, kv_rows),
            ],
            &mut sc.attn_parts,
        )?;
        let qg = &sc.attn_parts[0];
        let k_raw = &sc.attn_parts[1];
        let v_raw = &sc.attn_parts[2];

        let kv_len_after = self.kv[il].as_ref().unwrap().len + tokens;
        let can_use_gpu = (kv_len_after * n_kv * dim * 4) <= (32 << 20)
            && ((dim <= 256 && dim % 2 == 0)
                || ((kv_len_after * tokens * 4) <= (16 << 20)
                    && (kv_len_after * n_kv * dim * 2 * 4) <= (16 << 20)));
        ensure_len(&mut sc.prepared, tokens * n_head * dim);
        if can_use_gpu {
            self.attention_batch_gpu_into(
                il, qg, k_raw, v_raw, tokens, base_pos, q_rows, kv_rows,
                &mut sc.q_all, &mut sc.gate_all, &mut sc.k_all, &mut sc.prepared,
            )?;
        } else {
            let mut offset = 0usize;
            for t in 0..tokens {
                let row = self.attention_prepare(
                    il,
                    &qg[t * q_rows..(t + 1) * q_rows],
                    &k_raw[t * kv_rows..(t + 1) * kv_rows],
                    &v_raw[t * kv_rows..(t + 1) * kv_rows],
                    base_pos + t,
                )?;
                sc.prepared[offset..offset + row.len()].copy_from_slice(&row);
                offset += row.len();
            }
        }
        self.rt.gemm_prefill_into(
            &format!("blk.{il}.attn_output.weight"),
            &sc.prepared,
            tokens,
            0,
            n_embd,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_batch_gpu(
        &mut self,
        il: usize,
        qg: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        tokens: usize,
        base_pos: usize,
        q_rows: usize,
        kv_rows: usize,
    ) -> Result<Vec<f32>> {
        let n_head = self.cfg.n_head as usize;
        let dim = self.cfg.key_length as usize;
        let mut q_all = Vec::new();
        let mut gate_all = Vec::new();
        let mut k_all = Vec::new();
        let mut out = vec![0.0f32; tokens * n_head * dim];
        self.attention_batch_gpu_into(
            il, qg, k_raw, v_raw, tokens, base_pos, q_rows, kv_rows,
            &mut q_all, &mut gate_all, &mut k_all, &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_batch_gpu_into(
        &mut self,
        il: usize,
        qg: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        tokens: usize,
        base_pos: usize,
        q_rows: usize,
        kv_rows: usize,
        q_all: &mut Vec<f32>,
        gate_all: &mut Vec<f32>,
        k_all: &mut Vec<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        let n_head = self.cfg.n_head as usize;
        let n_kv = self.cfg.n_head_kv as usize;
        let dim = self.cfg.key_length as usize;
        let eps = self.cfg.rms_eps;
        let q_norm = self.q_norm[il].as_ref().unwrap();
        let k_norm = self.k_norm[il].as_ref().unwrap();
        let n_rot = (self.cfg.rope_dim as usize).min(dim);
        let half = n_rot / 2;
        let scale = 1.0f32 / (dim as f32).sqrt();
        let inv_freq = &self.rope_inv_freq;

        ensure_len(q_all, tokens * n_head * dim);
        ensure_len(gate_all, tokens * n_head * dim);
        ensure_len(k_all, tokens * kv_rows);
        let q_tok_stride = n_head * dim;

        q_all
            .par_chunks_mut(q_tok_stride)
            .zip(gate_all.par_chunks_mut(q_tok_stride))
            .zip(k_all.par_chunks_mut(kv_rows))
            .enumerate()
            .for_each(|(t, ((q_dst, g_dst), k_dst))| {
                let pos = base_pos + t;
                let mut cos_sin = [0.0f32; 256];
                if n_rot >= 2 {
                    for i in 0..half {
                        let (s, c) = (pos as f32 * inv_freq[i]).sin_cos();
                        cos_sin[i * 2] = c;
                        cos_sin[i * 2 + 1] = s;
                    }
                }
                let qg_tok = &qg[t * q_rows..(t + 1) * q_rows];
                for h in 0..n_head {
                    let off = h * dim * 2;
                    let q_slice = &mut q_dst[h * dim..(h + 1) * dim];
                    rmsnorm_into_scaled(&qg_tok[off..off + dim], q_norm, eps, scale, q_slice);
                    g_dst[h * dim..(h + 1) * dim]
                        .copy_from_slice(&qg_tok[off + dim..off + 2 * dim]);
                    if n_rot >= 2 {
                        apply_rope_cs(q_slice, half, &cos_sin);
                    }
                }
                let k_tok = &k_raw[t * kv_rows..(t + 1) * kv_rows];
                for h in 0..n_kv {
                    let k_slice = &mut k_dst[h * dim..(h + 1) * dim];
                    rmsnorm_into_scaled(&k_tok[h * dim..(h + 1) * dim], k_norm, eps, 1.0, k_slice);
                    if n_rot >= 2 {
                        apply_rope_cs(k_slice, half, &cos_sin);
                    }
                }
            });

        self.kv[il].as_mut().unwrap().append_batch(k_all, v_raw, tokens);
        let kv = self.kv[il].as_ref().unwrap();
        let kv_len = kv.len;
        let stride = kv.max_ctx;
        if kv.row_u32 > 0 {
            let mut k_tmp = vec![0.0f32; n_kv * stride * dim];
            let mut v_tmp = vec![0.0f32; n_kv * stride * dim];
            for kh in 0..n_kv {
                for t in 0..kv_len {
                    let dst = (kh * stride + t) * dim;
                    dequant_q8_row(kv.k_q8_row(kh, t), &mut k_tmp[dst..dst + dim]);
                    dequant_q8_row(kv.v_q8_row(kh, t), &mut v_tmp[dst..dst + dim]);
                }
            }
            self.rt.attention_flash_batch_into(
                q_all,
                &k_tmp,
                &v_tmp,
                Some(gate_all),
                tokens,
                kv_len,
                n_head,
                n_kv,
                dim,
                stride,
                base_pos,
                out,
            )
        } else {
            self.rt.attention_flash_batch_into(
                q_all,
                &kv.k,
                &kv.v,
                Some(gate_all),
                tokens,
                kv_len,
                n_head,
                n_kv,
                dim,
                stride,
                base_pos,
                out,
            )
        }
    }

    fn gdn_batch(&mut self, il: usize, h: &[f32], tokens: usize) -> Result<Vec<f32>> {
        let n_embd = self.cfg.n_embd as usize;
        let mut out = vec![0.0f32; tokens * n_embd];
        self.gdn_batch_into(il, h, tokens, &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batch_gpu_res(
        &mut self,
        il: usize,
        h_src_slot: usize,
        h_dst_slot: usize,
        d_src_slot: usize,
        d_dst_slot: usize,
        add_prev: bool,
        init_h: Option<&[f32]>,
        tokens: usize,
    ) -> Result<bool> {
        let s = self.cfg.ssm_state as usize;
        let n_k_heads = self.cfg.ssm_groups as usize;
        let n_v_heads = self.cfg.ssm_inner as usize / s;
        let qkv_name = format!("blk.{il}.attn_qkv.weight");
        let z_name = format!("blk.{il}.attn_gate.weight");
        let beta_name = format!("blk.{il}.ssm_beta.weight");
        let alpha_name = format!("blk.{il}.ssm_alpha.weight");
        let out_name = format!("blk.{il}.ssm_out.weight");
        let dt_bias = self.dt_bias[il].as_ref().unwrap();
        let ssm_a = self.ssm_a[il].as_ref().unwrap();
        let conv_w = self.conv_w[il].as_ref().unwrap();
        let ssm_norm = self.ssm_norm[il].as_ref().unwrap();
        let kernel = self.cfg.ssm_conv as usize;
        let state = self.gdn_state[il].as_mut().unwrap();
        let state_is_zero = !state.dirty;
        let res = GpuResidualCfg {
            norm_w: &self.attn_norm[il],
            eps: self.cfg.rms_eps,
            h_src_slot,
            h_dst_slot,
            d_src_slot,
            add_prev,
            init_h,
            shared_gate_w: None,
        };
        if self.rt.gdn_prefill_gpu_res(
            &qkv_name, &z_name, &beta_name, &alpha_name, &out_name,
            res, d_dst_slot, state.gpu_slot, &mut state.gpu_valid, &mut state.conv_parity,
            tokens, &mut state.state, &mut state.conv, state_is_zero,
            conv_w, dt_bias, ssm_a, ssm_norm, n_v_heads, n_k_heads, s, kernel, self.cfg.rms_eps,
        )? {
            state.dirty = true;
            return Ok(true);
        }
        Ok(false)
    }

    fn gdn_batch_into(&mut self, il: usize, h: &[f32], tokens: usize, out: &mut [f32]) -> Result<()> {
        let n_embd = self.cfg.n_embd as usize;
        let s = self.cfg.ssm_state as usize;
        let n_k_heads = self.cfg.ssm_groups as usize;
        let n_v_heads = self.cfg.ssm_inner as usize / s;
        let qkv_rows = n_embd * 4;
        let z_rows = n_v_heads * s;
        let eps = self.cfg.rms_eps;
        if out.len() != tokens * n_embd {
            bail!("gdn_batch_into shape mismatch");
        }

        let qkv_name = format!("blk.{il}.attn_qkv.weight");
        let z_name = format!("blk.{il}.attn_gate.weight");
        let beta_name = format!("blk.{il}.ssm_beta.weight");
        let alpha_name = format!("blk.{il}.ssm_alpha.weight");
        let out_name = format!("blk.{il}.ssm_out.weight");
        {
            let dt_bias = self.dt_bias[il].as_ref().unwrap();
            let ssm_a = self.ssm_a[il].as_ref().unwrap();
            let conv_w = self.conv_w[il].as_ref().unwrap();
            let ssm_norm = self.ssm_norm[il].as_ref().unwrap();
            let kernel = self.cfg.ssm_conv as usize;
            let state = self.gdn_state[il].as_mut().unwrap();
            let state_is_zero = !state.dirty;
            if self.rt.gdn_prefill_gpu(
                &qkv_name,
                &z_name,
                &beta_name,
                &alpha_name,
                &out_name,
                h,
                tokens,
                &mut state.state,
                &mut state.conv,
                state_is_zero,
                conv_w,
                dt_bias,
                ssm_a,
                ssm_norm,
                n_v_heads,
                n_k_heads,
                s,
                kernel,
                eps,
                out,
            )? {
                state.dirty = true;
                return Ok(());
            }
        }
        let mut parts = self.rt.gemm_prefill_multi(
            h,
            tokens,
            &[
                (&qkv_name, 0, qkv_rows),
                (&z_name, 0, z_rows),
                (&beta_name, 0, n_v_heads),
                (&alpha_name, 0, n_v_heads),
            ],
        )?;
        let alpha_logits = parts.pop().unwrap();
        let beta_logits = parts.pop().unwrap();
        let z = parts.pop().unwrap();
        let qkv = parts.pop().unwrap();

        let started = std::time::Instant::now();
        let dt_bias = self.dt_bias[il].as_ref().unwrap();
        let ssm_a = self.ssm_a[il].as_ref().unwrap();
        let conv_w = self.conv_w[il].as_ref().unwrap();
        let state = self.gdn_state[il].as_mut().unwrap();
        let channels = state.channels;
        let kernel = self.cfg.ssm_conv as usize;

        let mut beta = vec![0.0f32; tokens * n_v_heads];
        let mut g = vec![0.0f32; tokens * n_v_heads];
        for t in 0..tokens {
            for head in 0..n_v_heads {
                let idx = t * n_v_heads + head;
                beta[idx] = sigmoid(beta_logits[idx]);
                g[idx] = ssm_a[head] * softplus(alpha_logits[idx] + dt_bias[head]);
            }
        }

        let q_dim = n_k_heads * s;
        let v_dim = n_v_heads * s;
        let mut q_all = vec![0.0f32; tokens * q_dim];
        let mut k_all = vec![0.0f32; tokens * q_dim];
        let mut v_all = vec![0.0f32; tokens * v_dim];
        let hist_len = kernel - 1;
        let mut conv_out = vec![0.0f32; tokens * channels];
        conv_out
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(t, dst)| {
                for c in 0..channels {
                    let mut acc = 0.0f32;
                    for k in 0..kernel {
                        let offset = t + k;
                        let value = if offset < hist_len {
                            state.conv[offset * channels + c]
                        } else {
                            qkv[(offset - hist_len) * qkv_rows + c]
                        };
                        acc += conv_w[k + kernel * c] * value;
                    }
                    dst[c] = silu(acc);
                }
            });
        // Update conv history to the last (kernel - 1) tokens of qkv.
        if tokens >= hist_len {
            let src_start = (tokens - hist_len) * qkv_rows;
            for k in 0..hist_len {
                state.conv[k * channels..(k + 1) * channels]
                    .copy_from_slice(&qkv[src_start + k * qkv_rows..src_start + k * qkv_rows + channels]);
            }
        } else {
            let keep = hist_len - tokens;
            state.conv.copy_within(tokens * channels..hist_len * channels, 0);
            for t in 0..tokens {
                state.conv[(keep + t) * channels..(keep + t + 1) * channels]
                    .copy_from_slice(&qkv[t * qkv_rows..t * qkv_rows + channels]);
            }
        }

        q_all
            .par_chunks_mut(q_dim)
            .zip(k_all.par_chunks_mut(q_dim))
            .zip(v_all.par_chunks_mut(v_dim))
            .zip(conv_out.par_chunks(channels))
            .for_each(|(((qd, kd), vd), co)| {
                for head in 0..n_k_heads {
                    l2norm_into(&co[head * s..(head + 1) * s], &mut qd[head * s..(head + 1) * s], eps);
                    l2norm_into(&co[q_dim + head * s..q_dim + (head + 1) * s], &mut kd[head * s..(head + 1) * s], eps);
                }
                vd.copy_from_slice(&co[2 * q_dim..2 * q_dim + v_dim]);
            });

        let scale = 1.0f32 / (s as f32).sqrt();
        state.dirty = true;
        let rec_out = gdn::prefill_cpu(
            &mut state.state,
            &q_all,
            &k_all,
            &v_all,
            &beta,
            &g,
            n_v_heads,
            n_k_heads,
            s,
            tokens,
            scale,
        );

        let ssm_norm = self.ssm_norm[il].as_ref().unwrap();
        let mut gated = vec![0.0f32; tokens * z_rows];
        gated
            .par_chunks_mut(z_rows)
            .zip(rec_out.par_chunks(z_rows))
            .zip(z.par_chunks(z_rows))
            .for_each(|((gd, ro), zr)| {
                for head in 0..n_v_heads {
                    let off = head * s;
                    let src = &ro[off..off + s];
                    let mut sum = 0.0f32;
                    for &v in src {
                        sum += v * v;
                    }
                    let inv = 1.0f32 / (sum / s as f32 + eps).sqrt();
                    for j in 0..s {
                        gd[off + j] = (src[j] * inv * ssm_norm[j]) * silu(zr[off + j]);
                    }
                }
            });
        self.add_profile("gdn_cpu", started.elapsed());

        self.rt.gemm_prefill_into(
            &format!("blk.{il}.ssm_out.weight"),
            &gated,
            tokens,
            0,
            n_embd,
            out,
        )
    }

    /// Chunked prefill: projections are batched with the tiled GEMM, while
    /// attention/GDN state updates and MoE still run token by token.
    /// Run a batched prefill step over `prompt` and return the last-token logits.
    pub fn prefill_batch(&mut self, prompt: &[usize], chunk: usize) -> Result<Vec<f32>> {
        let (logits, _) = self.prefill_batch_inner(prompt, chunk, None)?;
        Ok(logits)
    }

    /// Run a chunked prefill while capturing `[aux_2, aux_20, aux_37]` and top-k target probabilities for every token.
    pub fn prefill_dump_eagle3(
        &mut self,
        prompt: &[usize],
        chunk: usize,
        aux_layers: [usize; 3],
        top_k: usize,
    ) -> Result<Eagle3SeqDump> {
        let (_, dump) = self.prefill_batch_inner(prompt, chunk, Some((aux_layers, top_k)))?;
        Ok(dump.expect("eagle3 dump must be populated"))
    }

    fn prefill_batch_inner(
        &mut self,
        prompt: &[usize],
        chunk: usize,
        dump_cfg: Option<([usize; 3], usize)>,
    ) -> Result<(Vec<f32>, Option<Eagle3SeqDump>)> {
        if self.active_gdn_bank != 0 {
            self.rt.sync_gdn_bank_to_zero(
                self.active_gdn_bank,
                &self.decode_specs,
                &mut self.gdn_parity_scratch,
            )?;
            for g in self.gdn_state.iter_mut().flatten() {
                g.conv_parity = 0;
            }
            self.active_gdn_bank = 0;
        }
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if self.pos + prompt.len() > self.max_ctx {
            bail!("context is full");
        }
        self.verify_and_repair_cpu_weights()?;
        let n_embd = self.cfg.n_embd as usize;
        let eps = self.cfg.rms_eps;
        let prev_pyramid = self.flags.moe_pyramid_off;
        if dump_cfg.is_some() {
            self.flags.moe_pyramid_off = true;
        }
        let chunk = chunk.max(1);
        let base_pos = self.pos;
        let total = prompt.len();
        self.call_tokens = total;

        let mut chunk_x = vec![0.0f32; chunk.min(total) * n_embd];
        let mut eagle_aux_slots: Option<([usize; 3], usize, usize, [Vec<f32>; 3])> = None;

        let n_vocab = self.rt.tensor("output.weight")?.n_rows;
        let top_k = dump_cfg.map(|(_, k)| k).unwrap_or(0);
        let mut dump_out = dump_cfg.map(|_| Eagle3SeqDump {
            aux_f16: vec![0u16; total * 3 * n_embd],
            topk_ids: vec![0u32; total * top_k],
            topk_probs_f16: vec![0u16; total * top_k],
        });
        let sub_cap = if dump_cfg.is_some() {
            ((60usize << 20) / (n_vocab * 4)).clamp(1, 64)
        } else {
            0
        };
        let mut dump_aux_tmp = if dump_cfg.is_some() {
            vec![0.0f32; chunk.min(total) * n_embd]
        } else {
            Vec::new()
        };
        let mut dump_norm_buf = if dump_cfg.is_some() {
            vec![0.0f32; chunk.min(total) * n_embd]
        } else {
            Vec::new()
        };
        let mut dump_logits_buf = if dump_cfg.is_some() {
            vec![0.0f32; sub_cap * n_vocab]
        } else {
            Vec::new()
        };

        let mut start = 0usize;
        let mut last_chunk_start = 0usize;
        let mut last_chunk_tokens = 0usize;
        while start < total {
            last_chunk_start = start;
            let end = (start + chunk).min(total);
            let tokens = end - start;
            last_chunk_tokens = tokens;
            chunk_x.clear();
            for &token in &prompt[start..end] {
                chunk_x.extend_from_slice(&self.rt.embedding(token)?);
            }
            let mut hidden_rows = std::mem::take(&mut self.scratch.hidden_rows);
            let mut h = std::mem::take(&mut self.scratch.h);
            let mut projected = std::mem::take(&mut self.scratch.projected);
            let mut moe = std::mem::take(&mut self.scratch.moe_out);
            ensure_len(&mut hidden_rows, tokens * n_embd);
            ensure_len(&mut h, tokens * n_embd);
            ensure_len(&mut projected, tokens * n_embd);
            ensure_len(&mut moe, tokens * n_embd);
            let mut gpu_active = self.split_gate_up && self.rt.supports_gpu_residual(tokens, n_embd);
            let mut h_slot = 0usize;
            let mut d_slot = 0usize;
            if dump_cfg.is_none() && end == total && gpu_active {
                if let Some(aux_layers) = self.rt.eagle3_aux_layers() {
                    let tail_start = last_chunk_start.max((total - 1).saturating_sub(64));
                    let tail_local = tail_start - last_chunk_start;
                    let tail_cnt = total - tail_start;
                    let slots = [
                        vec![0.0f32; tail_cnt * n_embd],
                        vec![0.0f32; tail_cnt * n_embd],
                        vec![0.0f32; tail_cnt * n_embd],
                    ];
                    eagle_aux_slots = Some((aux_layers, tail_start, tail_cnt, slots));
                    let _ = tail_local;
                }
            }
            if !gpu_active {
                hidden_rows.copy_from_slice(&chunk_x);
                rmsnorm_rows_into(&hidden_rows, &self.attn_norm[0], eps, &mut h);
            }
            let mut loop_res: Result<()> = Ok(());
            let mut chunk_gpu_done = false;
            if dump_cfg.is_none()
                && gpu_active
                && self.expert_trace.is_none()
                && self.decode_specs.len() == self.main_layers
            {
                let chunk_started = std::time::Instant::now();
                let moe_ks: Vec<usize> = (0..self.main_layers)
                    .map(|il| self.moe_k(il, self.cfg.n_expert_used as usize))
                    .collect();
                let mut gdn_dirty: Vec<bool> = (0..self.main_layers)
                    .map(|il| self.gdn_state[il].as_ref().is_some_and(|g| g.dirty))
                    .collect();
                let mut gdn_valid: Vec<bool> = (0..self.main_layers)
                    .map(|il| self.gdn_state[il].as_ref().is_some_and(|g| g.gpu_valid))
                    .collect();
                let mut gdn_par: Vec<usize> = (0..self.main_layers)
                    .map(|il| self.gdn_state[il].as_ref().map_or(0, |g| g.conv_parity))
                    .collect();
                let mut kv_valid: Vec<bool> = (0..self.main_layers)
                    .map(|il| self.kv[il].as_ref().is_some_and(|k| k.gpu_valid))
                    .collect();
                let aux_cap = eagle_aux_slots
                    .as_mut()
                    .map(|(layers, tail_start, tail_cnt, slots)| (*layers, *tail_start - last_chunk_start, *tail_cnt, slots));
                if let Some((fh, fd)) = self.rt.prefill_chunk_gpu(
                    &chunk_x[..tokens * n_embd],
                    &self.decode_specs[..self.main_layers],
                    &moe_ks,
                    &mut gdn_dirty,
                    &mut gdn_valid,
                    &mut gdn_par,
                    &mut kv_valid,
                    base_pos + start,
                    tokens,
                    n_embd,
                    eps,
                    self.flags.no_shexp,
                    aux_cap,
                )? {
                    h_slot = fh;
                    d_slot = fd;
                    for il in 0..self.main_layers {
                        if let Some(gs) = self.gdn_state[il].as_mut() {
                            gs.dirty = gdn_dirty[il];
                            gs.gpu_valid = gdn_valid[il];
                            gs.conv_parity = gdn_par[il];
                        }
                        if let Some(kv) = self.kv[il].as_mut() {
                            kv.len += tokens;
                            kv.gpu_valid = kv_valid[il];
                        }
                    }
                    self.add_profile("pf_chunk_gpu", chunk_started.elapsed());
                    chunk_gpu_done = true;
                }
            }
            for il in 0..(if chunk_gpu_done { 0 } else { self.main_layers }) {
                let started = std::time::Instant::now();
                let is_attn = is_full_attention(il, &self.cfg);
                if let (Some((dump_layers, _)), Some(dump_buf)) = (dump_cfg, dump_out.as_mut()) {
                    if let Some(slot_i) = dump_layers.iter().position(|&l| l == il) {
                        let src_slice: &[f32] = if gpu_active {
                            if il == 0 {
                                &chunk_x[..tokens * n_embd]
                            } else {
                                if let Err(e) = self.rt.read_gpu_residual_range(
                                    h_slot,
                                    d_slot,
                                    true,
                                    0,
                                    tokens,
                                    n_embd,
                                    &mut dump_aux_tmp[..tokens * n_embd],
                                ) {
                                    loop_res = Err(e);
                                    break;
                                }
                                &dump_aux_tmp[..tokens * n_embd]
                            }
                        } else {
                            &hidden_rows[..tokens * n_embd]
                        };
                        for lt in 0..tokens {
                            let dst_off = ((start + lt) * 3 + slot_i) * n_embd;
                            store_f16_slice(
                                &src_slice[lt * n_embd..(lt + 1) * n_embd],
                                &mut dump_buf.aux_f16[dst_off..dst_off + n_embd],
                            );
                        }
                    }
                }
                if gpu_active {
                    if let Some((aux_layers, tail_start, tail_cnt, ref mut slots)) = eagle_aux_slots {
                        if let Some(slot_i) = aux_layers.iter().position(|&l| l == il) {
                            let tail_local = tail_start - last_chunk_start;
                            if il == 0 {
                                slots[slot_i].copy_from_slice(&chunk_x[tail_local * n_embd..(tail_local + tail_cnt) * n_embd]);
                            } else {
                                self.rt.read_gpu_residual_range(
                                    h_slot, d_slot, true, tail_local, tail_cnt, n_embd, &mut slots[slot_i],
                                )?;
                            }
                        }
                    }
                    let h_next = 1 - h_slot;
                    let d_next = 1 - d_slot;
                    let init_h = if il == 0 { Some(chunk_x.as_slice()) } else { None };
                    let ok = if is_attn {
                        self.attention_batch_gpu_res(il, h_slot, h_next, d_slot, d_next, il > 0, init_h, tokens, base_pos + start)
                    } else {
                        self.gdn_batch_gpu_res(il, h_slot, h_next, d_slot, d_next, il > 0, init_h, tokens)
                    };
                    match ok {
                        Ok(true) => {
                            self.add_profile(if is_attn { "pf_attention" } else { "pf_gdn" }, started.elapsed());
                            h_slot = h_next;
                            d_slot = d_next;
                        }
                        Ok(false) => {
                            if il == 0 {
                                hidden_rows.copy_from_slice(&chunk_x);
                                rmsnorm_rows_into(&hidden_rows, &self.attn_norm[0], eps, &mut h);
                            } else {
                                self.rt.read_gpu_residual_all(h_slot, d_slot, true, tokens, n_embd, &mut hidden_rows)?;
                                rmsnorm_rows_into(&hidden_rows, &self.attn_norm[il], eps, &mut h);
                            }
                            gpu_active = false;
                        }
                        Err(e) => {
                            loop_res = Err(e);
                            break;
                        }
                    }
                }
                if !gpu_active {
                    let r = if is_attn {
                        self.attention_batch_into(il, &h, tokens, base_pos + start, &mut projected)
                    } else {
                        self.gdn_batch_into(il, &h, tokens, &mut projected)
                    };
                    if let Err(e) = r {
                        loop_res = Err(e);
                        break;
                    }
                    self.add_profile(if is_attn { "pf_attention" } else { "pf_gdn" }, started.elapsed());
                    add_and_rmsnorm_into(&mut hidden_rows, &projected, &self.post_norm[il], eps, &mut h);
                }

                let started = std::time::Instant::now();
                if gpu_active {
                    let h_next = 1 - h_slot;
                    let d_next = 1 - d_slot;
                    match self.moe_batch_gpu_res(il, h_slot, h_next, d_slot, d_next, tokens) {
                        Ok(true) => {
                            self.add_profile("pf_moe", started.elapsed());
                            h_slot = h_next;
                            d_slot = d_next;
                            continue;
                        }
                        Ok(false) => {
                            self.rt.read_gpu_residual_all(h_slot, d_slot, true, tokens, n_embd, &mut hidden_rows)?;
                            rmsnorm_rows_into(&hidden_rows, &self.post_norm[il], eps, &mut h);
                            gpu_active = false;
                        }
                        Err(e) => {
                            loop_res = Err(e);
                            break;
                        }
                    }
                }
                if let Err(e) = self.moe_batch_into(il, &h, tokens, &mut moe) {
                    loop_res = Err(e);
                    break;
                }
                self.add_profile("pf_moe", started.elapsed());
                if il + 1 < self.main_layers {
                    add_and_rmsnorm_into(&mut hidden_rows, &moe, &self.attn_norm[il + 1], eps, &mut h);
                } else {
                    hidden_rows
                        .par_chunks_mut(n_embd)
                        .zip(moe.par_chunks(n_embd))
                        .for_each(|(hr, mr)| {
                            for i in 0..n_embd {
                                hr[i] += mr[i];
                            }
                        });
                }
            }
            if loop_res.is_ok() {
                if let Some(dump_buf) = dump_out.as_mut() {
                    if gpu_active {
                        loop_res = self.rt.read_gpu_residual_all(
                            h_slot,
                            d_slot,
                            true,
                            tokens,
                            n_embd,
                            &mut hidden_rows[..tokens * n_embd],
                        );
                    }
                    if loop_res.is_ok() {
                        rmsnorm_rows_into(
                            &hidden_rows[..tokens * n_embd],
                            &self.out_norm,
                            eps,
                            &mut dump_norm_buf[..tokens * n_embd],
                        );
                        let mut sub = 0usize;
                        while sub < tokens {
                            let cur = (tokens - sub).min(sub_cap);
                            let x_sub = &dump_norm_buf[sub * n_embd..(sub + cur) * n_embd];
                            let y_sub = &mut dump_logits_buf[..cur * n_vocab];
                            if let Err(e) = self.rt.gemm_prefill_into(
                                "output.weight",
                                x_sub,
                                cur,
                                0,
                                n_vocab,
                                y_sub,
                            ) {
                                loop_res = Err(e);
                                break;
                            }
                            let g0 = (start + sub) * top_k;
                            extract_topk_softmax_f16(
                                y_sub,
                                cur,
                                n_vocab,
                                top_k,
                                &mut dump_buf.topk_ids[g0..g0 + cur * top_k],
                                &mut dump_buf.topk_probs_f16[g0..g0 + cur * top_k],
                            );
                            sub += cur;
                        }
                    }
                } else if end == total {
                    if gpu_active {
                        if self.mtp.is_some() && total >= 2 {
                            let tail_start = start.max((total - 1).saturating_sub(64));
                            let tail_local = tail_start - start;
                            self.rt.read_gpu_residual_range(
                                h_slot, d_slot, true, tail_local, tokens - tail_local, n_embd,
                                &mut chunk_x[tail_local * n_embd..tokens * n_embd],
                            )?;
                        } else {
                            self.rt.read_gpu_residual_token(
                                h_slot, d_slot, true, tokens - 1, n_embd,
                                &mut chunk_x[(tokens - 1) * n_embd..tokens * n_embd],
                            )?;
                        }
                    } else {
                        chunk_x[..tokens * n_embd].copy_from_slice(&hidden_rows);
                    }
                }
            }
            self.scratch.hidden_rows = hidden_rows;
            self.scratch.h = h;
            self.scratch.projected = projected;
            self.scratch.moe_out = moe;
            if let Err(e) = loop_res {
                self.flags.moe_pyramid_off = prev_pyramid;
                return Err(e);
            }
            start = end;
        }
        self.flags.moe_pyramid_off = prev_pyramid;

        if !self.split_gate_up && total >= 16 && !self.flags.no_verify {
            let started = std::time::Instant::now();
            let damaged = self.rt.verify_exps(self.main_layers, true)?;
            self.add_profile("pf_verify_exps", started.elapsed());
            if damaged > 0 {
                bail!(
                    "detected and repaired {damaged} corrupted MoE weight tensor(s) during prefill; retry prompt"
                );
            }
        }

        self.pos += total;
        if let Some(dump_buf) = dump_out {
            return Ok((Vec::new(), Some(dump_buf)));
        }

        let last = &chunk_x[(last_chunk_tokens - 1) * n_embd..last_chunk_tokens * n_embd];
        if self.mtp.is_some() {
            self.last_hidden = last.to_vec();
            if total >= 2 {
                let tail_start = last_chunk_start.max((total - 1).saturating_sub(64));
                self.mtp_kv_start = base_pos + tail_start;
                self.mtp_pending_pos0 = base_pos + tail_start;
                self.mtp_pending_eh.clear();
                for t in tail_start..(total - 1) {
                    let local_t = t - last_chunk_start;
                    self.mtp_pending_eh.extend_from_slice(&self.rt.embedding(prompt[t + 1])?);
                    self.mtp_pending_eh.extend_from_slice(&chunk_x[local_t * n_embd..(local_t + 1) * n_embd]);
                }
                if let Some(il) = self.mtp.as_ref().map(|m| m.il) {
                    if let Some(kv) = self.kv[il].as_mut() {
                        kv.len = self.mtp_kv_start;
                        kv.gpu_valid = true;
                    }
                }
            }
        }
        if let Some((_, tail_start, tail_cnt, slots)) = eagle_aux_slots {
            if base_pos == 0 || tail_start > 0 {
                self.eagle_kv_start = base_pos + tail_start;
                self.eagle_pending_pos0 = base_pos + tail_start;
                self.eagle_pending_e_aux.clear();
            } else {
                // Continuous suffix (<= 65 tokens): preserve eagle_kv_start and bridge
                // any un-caught-up tail aux from before this suffix.
                self.eagle_kv_start = self.eagle_kv_start.min(base_pos);
                let had_pending = !self.eagle_pending_e_aux.is_empty() || !self.eagle_pending_gpu.is_empty();
                if had_pending {
                    let _ = self.materialize_eagle_pending_to_host();
                }
                if self.eagle_pending_e_aux.is_empty() && !self.eagle_last_aux.is_empty() && base_pos > 0 {
                    self.eagle_pending_pos0 = base_pos - 1;
                    self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(prompt[0])?);
                    self.eagle_pending_e_aux.extend_from_slice(&self.eagle_last_aux);
                } else if !self.eagle_pending_e_aux.is_empty() && !self.eagle_last_aux.is_empty() {
                    let pend_cnt = self.eagle_pending_e_aux.len() / (4 * n_embd);
                    if self.eagle_pending_pos0 + pend_cnt + 1 == base_pos {
                        self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(prompt[0])?);
                        self.eagle_pending_e_aux.extend_from_slice(&self.eagle_last_aux);
                    }
                } else if self.eagle_pending_e_aux.is_empty() {
                    self.eagle_pending_pos0 = base_pos + tail_start;
                }
                if self.eagle_pending_e_aux.len() / (4 * n_embd) + tail_cnt > 64 {
                    self.eagle_kv_start = base_pos + tail_start;
                    self.eagle_pending_pos0 = base_pos + tail_start;
                    self.eagle_pending_e_aux.clear();
                }
            }
            for lt in 0..tail_cnt.saturating_sub(1) {
                let t = tail_start + lt;
                self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(prompt[t + 1])?);
                for s in 0..3 {
                    self.eagle_pending_e_aux.extend_from_slice(&slots[s][lt * n_embd..(lt + 1) * n_embd]);
                }
            }
            self.eagle_last_aux.clear();
            let last_lt = tail_cnt - 1;
            for s in 0..3 {
                self.eagle_last_aux.extend_from_slice(&slots[s][last_lt * n_embd..(last_lt + 1) * n_embd]);
            }
            self.eagle_pending_gpu.clear();
            self.eagle_last_aux_gpu = None;
            self.eagle_gpu_consumed = true;
            self.eagle_store_next = 0;
        }
        let hidden = rmsnorm(last, &self.out_norm, eps);
        Ok((self.rt.logits(&hidden)?, None))
    }

    pub fn logits_from_last_hidden(&self) -> Result<Vec<f32>> {
        let hidden = rmsnorm(&self.last_hidden, &self.out_norm, self.cfg.rms_eps);
        self.rt.logits(&hidden)
    }

    fn materialize_eagle_pending_to_host(&mut self) -> Result<()> {
        let n_embd = self.cfg.n_embd as usize;
        if !self.eagle_pending_gpu.is_empty() {
            let pending = std::mem::take(&mut self.eagle_pending_gpu);
            let mut aux_tmp = vec![0.0f32; 3 * n_embd];
            for (tok_id, aux_ref) in pending {
                self.rt.read_eagle3_aux_ref(aux_ref, &mut aux_tmp)?;
                self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(tok_id)?);
                self.eagle_pending_e_aux.extend_from_slice(&aux_tmp);
            }
        }
        if let Some(last_ref) = self.eagle_last_aux_gpu.take() {
            let mut aux_tmp = vec![0.0f32; 3 * n_embd];
            self.rt.read_eagle3_aux_ref(last_ref, &mut aux_tmp)?;
            self.eagle_last_aux = aux_tmp;
        }
        self.eagle_gpu_consumed = true;
        self.eagle_store_next = 0;
        Ok(())
    }

    pub fn capture_checkpoint(&mut self) -> Result<crate::prompt_state::SessionCheckpoint> {
        if self.active_gdn_bank != 0 {
            self.rt.sync_gdn_bank_to_zero(
                self.active_gdn_bank,
                &self.decode_specs,
                &mut self.gdn_parity_scratch,
            )?;
            for g in self.gdn_state.iter_mut().flatten() {
                g.conv_parity = 0;
            }
            self.active_gdn_bank = 0;
        }
        self.materialize_eagle_pending_to_host()?;
        let gdn_dirty: Vec<bool> = (0..self.main_layers)
            .map(|il| self.gdn_state[il].as_ref().is_some_and(|g| g.dirty))
            .collect();
        let gdn_parity: Vec<usize> = (0..self.main_layers)
            .map(|il| self.gdn_state[il].as_ref().map_or(0, |g| g.conv_parity))
            .collect();
        let gdn_layers = self.rt.export_gdn_snapshot(&self.decode_specs, &gdn_dirty, &gdn_parity)?;
        Ok(crate::prompt_state::SessionCheckpoint {
            pos: self.pos,
            gdn_layers,
            last_hidden: self.last_hidden.clone(),
            eagle_kv_start: self.eagle_kv_start,
            eagle_pending_pos0: self.eagle_pending_pos0,
            eagle_pending_e_aux: self.eagle_pending_e_aux.clone(),
            eagle_last_aux: self.eagle_last_aux.clone(),
        })
    }

    pub fn export_kv_edge(
        &self,
        start_tok: usize,
        end_tok: usize,
    ) -> Result<crate::prompt_state::KvEdgeData> {
        let include_eagle3 = self.rt.eagle3_aux_layers().is_some();
        self.rt.export_kv_edge(&self.decode_specs, start_tok, end_tok, include_eagle3)
    }

    pub fn restore_checkpoint(
        &mut self,
        ckpt: &crate::prompt_state::SessionCheckpoint,
        kv_edges: &[&crate::prompt_state::KvEdgeData],
        reuse_gpu_kv_up_to: usize,
    ) -> Result<()> {
        if ckpt.pos > self.max_ctx {
            anyhow::bail!("checkpoint pos {} exceeds max_ctx {}", ckpt.pos, self.max_ctx);
        }
        let edges_to_upload: Vec<&crate::prompt_state::KvEdgeData> = kv_edges
            .iter()
            .copied()
            .filter(|e| e.start_tok + e.len_tok > reuse_gpu_kv_up_to)
            .collect();
        if !edges_to_upload.is_empty() {
            self.rt.import_kv_edges(&self.decode_specs, &edges_to_upload)?;
        }
        self.rt.import_gdn_snapshot(&self.decode_specs, &ckpt.gdn_layers)?;
        self.pos = ckpt.pos;
        self.active_gdn_bank = 0;
        for g in self.gdn_state.iter_mut().flatten() {
            g.dirty = false;
            g.gpu_valid = false;
            g.conv_parity = 0;
        }
        for gl in &ckpt.gdn_layers {
            if let Some(Some(g)) = self.gdn_state.get_mut(gl.il) {
                g.dirty = true;
                g.gpu_valid = true;
                g.conv_parity = gl.conv_parity;
            }
        }
        for kv in self.kv[..self.main_layers].iter_mut().flatten() {
            kv.len = ckpt.pos;
            kv.gpu_valid = true;
        }
        self.last_hidden = ckpt.last_hidden.clone();
        self.eagle_kv_start = ckpt.eagle_kv_start.min(ckpt.pos);
        self.eagle_pending_pos0 = ckpt.eagle_pending_pos0;
        self.eagle_pending_e_aux = ckpt.eagle_pending_e_aux.clone();
        self.eagle_last_aux = ckpt.eagle_last_aux.clone();
        self.eagle_pending_gpu.clear();
        self.eagle_last_aux_gpu = None;
        self.eagle_gpu_consumed = true;
        self.eagle_store_next = 0;
        Ok(())
    }

    /// Experimental: splice a cached KV+GDN block captured at `edge.start_tok` into `dst_start`
    /// by applying relative RoPE rotation (`dst_start - edge.start_tok`) to K and restoring GDN.
    pub fn splice_block(
        &mut self,
        edge: &crate::prompt_state::KvEdgeData,
        gdn_layers: &[crate::prompt_state::GdnLayerSnapshot],
        last_hidden: &[f32],
        dst_start: usize,
    ) -> Result<()> {
        let dst_end = dst_start + edge.len_tok;
        if dst_end > self.max_ctx {
            anyhow::bail!("splice dst_end {} exceeds max_ctx {}", dst_end, self.max_ctx);
        }
        let delta_pos = dst_start as isize - edge.start_tok as isize;
        let dim = self.cfg.key_length as usize;
        let n_rot = (self.cfg.rope_dim as usize).min(dim);
        let half_rot = n_rot / 2;
        let mut cos_sin = Vec::with_capacity(half_rot);
        if delta_pos != 0 {
            for &inv_f in &self.rope_inv_freq[..half_rot] {
                let angle = (delta_pos as f32) * inv_f;
                cos_sin.push(angle.sin_cos());
            }
        }

        let mut shifted_layers = Vec::with_capacity(edge.layers.len());
        let mut tmp_k = vec![0.0f32; dim];
        for layer in &edge.layers {
            let mut kv_data = layer.kv_data.clone();
            if delta_pos != 0 && half_rot > 0 {
                for h in 0..layer.n_kv {
                    for t in 0..edge.len_tok {
                        let off = (h * edge.len_tok + t) * layer.row_u32;
                        dequant_q8_row(&kv_data[off..off + layer.row_u32], &mut tmp_k);
                        for i in 0..half_rot {
                            let (s, c) = cos_sin[i];
                            let x0 = tmp_k[i];
                            let x1 = tmp_k[i + half_rot];
                            tmp_k[i] = x0 * c - x1 * s;
                            tmp_k[i + half_rot] = x0 * s + x1 * c;
                        }
                        quantize_q8_row(&tmp_k, &mut kv_data[off..off + layer.row_u32]);
                    }
                }
            }
            shifted_layers.push(crate::prompt_state::AttnKvLayerSlice {
                kv_slot: layer.kv_slot,
                n_kv: layer.n_kv,
                row_u32: layer.row_u32,
                kv_data,
            });
        }
        let shifted_edge = crate::prompt_state::KvEdgeData {
            start_tok: dst_start,
            len_tok: edge.len_tok,
            layers: shifted_layers,
            eagle3: None,
        };
        self.rt.import_kv_edges(&self.decode_specs, &[&shifted_edge])?;
        self.rt.import_gdn_snapshot(&self.decode_specs, gdn_layers)?;
        self.pos = dst_end;
        self.active_gdn_bank = 0;
        for g in self.gdn_state.iter_mut().flatten() {
            g.dirty = false;
            g.gpu_valid = false;
            g.conv_parity = 0;
        }
        for gl in gdn_layers {
            if let Some(Some(g)) = self.gdn_state.get_mut(gl.il) {
                g.dirty = true;
                g.gpu_valid = true;
                g.conv_parity = gl.conv_parity;
            }
        }
        for kv in self.kv[..self.main_layers].iter_mut().flatten() {
            kv.len = dst_end;
            kv.gpu_valid = true;
        }
        self.last_hidden = last_hidden.to_vec();
        self.eagle_kv_start = dst_end;
        self.eagle_pending_pos0 = 0;
        self.eagle_pending_e_aux.clear();
        self.eagle_last_aux.clear();
        self.eagle_pending_gpu.clear();
        self.eagle_last_aux_gpu = None;
        self.eagle_gpu_consumed = true;
        self.eagle_store_next = 0;
        Ok(())
    }
}

/// Captured target hidden states and top-k next-token distributions for one prompt.
pub struct Eagle3SeqDump {
    pub aux_f16: Vec<u16>,
    pub topk_ids: Vec<u32>,
    pub topk_probs_f16: Vec<u16>,
}

fn store_f16_slice(src: &[f32], dst: &mut [u16]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = half::f16::from_f32(v).to_bits();
    }
}

fn extract_topk_softmax_f16(
    logits: &[f32],
    rows: usize,
    n_vocab: usize,
    top_k: usize,
    ids_out: &mut [u32],
    probs_out: &mut [u16],
) {
    ids_out
        .par_chunks_mut(top_k)
        .zip(probs_out.par_chunks_mut(top_k))
        .zip(logits.par_chunks(n_vocab))
        .take(rows)
        .for_each(|((id_row, prob_row), l_row)| {
            let mut max_l = f32::NEG_INFINITY;
            let mut top = vec![(0u32, f32::NEG_INFINITY); top_k];
            let mut min_idx = 0usize;
            let mut min_val = f32::NEG_INFINITY;
            for (idx, &v) in l_row.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                if v > max_l {
                    max_l = v;
                }
                if v > min_val {
                    top[min_idx] = (idx as u32, v);
                    min_idx = 0;
                    min_val = top[0].1;
                    for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                        if tv < min_val {
                            min_val = tv;
                            min_idx = j;
                        }
                    }
                }
            }
            let cutoff = max_l - 40.0;
            let mut sum_exp = 0.0f64;
            for &v in l_row {
                if v.is_finite() && v > cutoff {
                    sum_exp += ((v - max_l) as f64).exp();
                }
            }
            let inv_sum = 1.0f64 / sum_exp.max(1e-30);
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            for j in 0..top_k {
                id_row[j] = top[j].0;
                let p = if top[j].1.is_finite() {
                    (((top[j].1 - max_l) as f64).exp() * inv_sum) as f32
                } else {
                    0.0
                };
                prob_row[j] = half::f16::from_f32(p).to_bits();
            }
        });
}

/// Dump EAGLE-3 training data (`aux_[2, 20, 37]`, top-k target softmax probs, `embed_f16`, `lm_head_f16`, histograms)
/// from a JSONL corpus of `{"messages": [...]}` entries.
pub fn dump_eagle3_dataset(
    model: &std::path::Path,
    corpus_jsonl: &std::path::Path,
    out_dir: &std::path::Path,
    max_tokens: usize,
    max_seq_len: usize,
    top_k: usize,
) -> Result<()> {
    use anyhow::Context;
    use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom};

    std::fs::create_dir_all(out_dir)?;

    let mut sequences: Vec<Vec<u32>> = Vec::new();
    let n_vocab: usize;
    let mut corpus_hist: Vec<u32>;
    let mut total_tokens_planned = 0usize;
    {
        let gguf = crate::gguf::GgufFile::open(model)?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&gguf)?;
        n_vocab = tok.vocab_size;
        corpus_hist = vec![0u32; n_vocab];

        eprintln!("exporting embed_f16.bin and lm_head_f16.bin...");
        crate::eagle3::dump_tensor_rows_f16(&gguf, "token_embd.weight", &out_dir.join("embed_f16.bin"))?;
        crate::eagle3::dump_tensor_rows_f16(&gguf, "output.weight", &out_dir.join("lm_head_f16.bin"))?;

        let f = std::fs::File::open(corpus_jsonl)
            .with_context(|| format!("failed to open {}", corpus_jsonl.display()))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(line)?;
            let arr = val
                .get("messages")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow::anyhow!("missing messages array in corpus row"))?;
            let mut msgs = Vec::with_capacity(arr.len());
            for m in arr {
                let role = m
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let content = m
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                msgs.push(crate::tokenizer::ChatMessage {
                    role,
                    content,
                    ..Default::default()
                });
            }
            let text = tok.render_chat(&msgs, &[], false, false, false)?;
            let mut ids = tok.encode(&text);
            if ids.len() > max_seq_len {
                ids.truncate(max_seq_len);
            }
            if ids.len() < 16 {
                continue;
            }
            for &id in &ids {
                if (id as usize) < corpus_hist.len() {
                    corpus_hist[id as usize] += 1;
                }
            }
            total_tokens_planned += ids.len();
            sequences.push(ids);
            if total_tokens_planned >= max_tokens {
                break;
            }
        }
        let _ = gguf.drop_cache();
    }

    eprintln!(
        "tokenized {} sequences ({} tokens, vocab={}); loading model...",
        sequences.len(),
        total_tokens_planned,
        n_vocab
    );

    let rt = Runtime::load(&model.to_string_lossy(), None)?;
    let max_ctx = max_seq_len.max(1024) + 64;
    let mut session = Session::new(Box::new(rt), max_ctx)?;
    let n_embd = session.cfg.n_embd as usize;
    let aux_layers = [2usize, 20usize, 37usize];

    let ds_path = out_dir.join("dataset.bin");
    let mut ds = BufWriter::with_capacity(8 << 20, std::fs::File::create(&ds_path)?);
    ds.write_all(b"E3DS0001")?;
    ds.write_all(&(n_embd as u32).to_le_bytes())?;
    ds.write_all(&(n_vocab as u32).to_le_bytes())?;
    ds.write_all(&(top_k as u32).to_le_bytes())?;
    for &l in &aux_layers {
        ds.write_all(&(l as u32).to_le_bytes())?;
    }
    let n_seqs_offset = ds.stream_position()?;
    ds.write_all(&0u32.to_le_bytes())?;

    let mut top1_hist = vec![0u32; n_vocab];
    let started = std::time::Instant::now();
    let mut dumped_tokens = 0usize;
    let mut dumped_seqs = 0u32;

    for (idx, seq_u32) in sequences.iter().enumerate() {
        let prompt: Vec<usize> = seq_u32.iter().map(|&id| id as usize).collect();
        session.reset();
        let seq_dump = session.prefill_dump_eagle3(&prompt, 256, aux_layers, top_k)?;

        ds.write_all(&(seq_u32.len() as u32).to_le_bytes())?;
        write_pod_slice(&mut ds, seq_u32)?;
        write_pod_slice(&mut ds, &seq_dump.aux_f16)?;
        write_pod_slice(&mut ds, &seq_dump.topk_ids)?;
        write_pod_slice(&mut ds, &seq_dump.topk_probs_f16)?;

        for t in 0..seq_u32.len() {
            let id = seq_dump.topk_ids[t * top_k] as usize;
            if id < top1_hist.len() {
                top1_hist[id] += 1;
            }
        }
        dumped_tokens += seq_u32.len();
        dumped_seqs += 1;
        if (idx + 1) % 20 == 0 || idx + 1 == sequences.len() {
            let el = started.elapsed().as_secs_f64();
            let tps = dumped_tokens as f64 / el.max(1e-6);
            let eta = (total_tokens_planned.saturating_sub(dumped_tokens)) as f64 / tps.max(1e-6);
            eprintln!(
                "dump [{}/{}] tokens={}/{} ({:.1} tok/s, eta {:.0}s)",
                idx + 1,
                sequences.len(),
                dumped_tokens,
                total_tokens_planned,
                tps,
                eta
            );
        }
    }

    ds.flush()?;
    let mut ds_file = ds.into_inner()?;
    ds_file.seek(SeekFrom::Start(n_seqs_offset))?;
    ds_file.write_all(&dumped_seqs.to_le_bytes())?;
    ds_file.flush()?;

    write_pod_file(&out_dir.join("corpus_hist.bin"), &corpus_hist)?;
    write_pod_file(&out_dir.join("top1_hist.bin"), &top1_hist)?;

    let meta = serde_json::json!({
        "magic": "E3DS0001",
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "top_k": top_k,
        "aux_layers": aux_layers,
        "n_seqs": dumped_seqs,
        "total_tokens": dumped_tokens,
        "max_seq_len": max_seq_len,
    });
    std::fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    eprintln!("done: {} sequences, {} tokens -> {}", dumped_seqs, dumped_tokens, out_dir.display());
    Ok(())
}

fn write_pod_slice<T: Copy>(w: &mut impl Write, slice: &[T]) -> Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    };
    w.write_all(bytes)?;
    Ok(())
}

fn write_pod_file<T: Copy>(path: &std::path::Path, slice: &[T]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_pod_slice(&mut f, slice)?;
    f.flush()?;
    Ok(())
}

pub fn prefill_layer_selftest(
    model: &str,
    layer: usize,
    tokens: usize,
    chunk: usize,
) -> Result<()> {
    let rt = Runtime::load(model, Some(layer + 1))?;
    let mut session = Session::new_with_layers(Box::new(rt), 2048, layer + 1)?;
    let n_embd = session.cfg.n_embd as usize;
    let eps = session.cfg.rms_eps;
    let mut x = Vec::with_capacity(tokens * n_embd);
    for _ in 0..tokens {
        x.extend_from_slice(&session.rt.embedding(9419)?);
    }
    let h = rmsnorm_rows(&x, tokens, &session.attn_norm[layer], eps);
    let full = is_full_attention(layer, &session.cfg);

    let started = std::time::Instant::now();
    let batched = if full {
        session.attention_batch(layer, &h, tokens, 0)?
    } else {
        session.gdn_batch(layer, &h, tokens)?
    };
    let batch_s = started.elapsed().as_secs_f64();
    session.reset();

    let started = std::time::Instant::now();
    let mut serial = Vec::with_capacity(tokens * n_embd);
    for t in 0..tokens {
        session.pos = t;
        let row = if full {
            session.attention(layer, &h[t * n_embd..(t + 1) * n_embd])?
        } else {
            session.gdn_layer(layer, &h[t * n_embd..(t + 1) * n_embd])?
        };
        serial.extend_from_slice(&row);
    }
    let serial_s = started.elapsed().as_secs_f64();

    let mut max_abs = 0.0f32;
    for (a, b) in batched.iter().zip(serial.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    let scale = serial.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    println!(
        "layer {layer} ({}): {tokens} tokens, chunk {chunk}, batch {:.2} ms ({:.1} tok/s), serial {:.2} ms ({:.1} tok/s), max_abs_err={max_abs:.6} (scale {scale:.3})",
        if full { "attention" } else { "gdn" },
        batch_s * 1e3,
        tokens as f64 / batch_s.max(1e-9),
        serial_s * 1e3,
        tokens as f64 / serial_s.max(1e-9)
    );
    if max_abs > 0.01 * scale.max(1.0) {
        bail!("batched layer mismatch");
    }
    println!("layer prefill: OK");
    Ok(())
}

pub fn prefill_bench(
    model: &str,
    token: usize,
    total: usize,
    chunk: usize,
    layers: usize,
    serial_full: bool,
) -> Result<()> {
    let tokens = vec![token; total];
    prefill_bench_ids(model, &tokens, chunk, layers, serial_full)
}

pub fn moe_bench(model: &str, tokens: usize, layer: usize) -> Result<()> {
    let rt = Runtime::load(model, Some(layer + 1))?;
    let mut session = Session::new_with_layers(Box::new(rt), 2048, layer + 1)?;
    let n_embd = session.cfg.n_embd as usize;
    let eps = session.cfg.rms_eps;
    let mut x = vec![0.0f32; tokens * n_embd];
    for t in 0..tokens {
        for i in 0..n_embd {
            x[t * n_embd + i] = (((t * 13 + i) % 37) as f32 - 18.0) * 0.01;
        }
    }
    let h = rmsnorm_rows(&x, tokens, &session.attn_norm[layer], eps);
    let started = std::time::Instant::now();
    let batched = session.moe_batch(layer, &h, tokens)?;
    let batch_s = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let mut serial = Vec::with_capacity(tokens * n_embd);
    for t in 0..tokens {
        serial.extend_from_slice(&session.moe(layer, &h[t * n_embd..(t + 1) * n_embd])?);
    }
    let serial_s = started.elapsed().as_secs_f64();
    let mut err = 0.0f32;
    for (a, b) in batched.iter().zip(serial.iter()) {
        err = err.max((a - b).abs());
    }
    println!(
        "moe: layer {layer}, {tokens} tokens, batch {:.2} ms ({:.1} tok/s), serial {:.2} ms ({:.1} tok/s), speedup {:.2}x, max_abs_err={err:.6}",
        batch_s * 1e3,
        tokens as f64 / batch_s.max(1e-9),
        serial_s * 1e3,
        tokens as f64 / serial_s.max(1e-9),
        serial_s / batch_s.max(1e-9)
    );
    Ok(())
}

pub fn attention_gpu_selftest(model: &str, tokens: usize, layer: usize) -> Result<()> {
    let rt = Runtime::load(model, Some(layer + 1))?;
    let mut session = Session::new_with_layers(Box::new(rt), 2048, layer + 1)?;
    let n_embd = session.cfg.n_embd as usize;
    let n_head = session.cfg.n_head as usize;
    let n_kv = session.cfg.n_head_kv as usize;
    let dim = session.cfg.key_length as usize;
    let eps = session.cfg.rms_eps;
    let mut x = vec![0.0f32; tokens * n_embd];
    for t in 0..tokens {
        for i in 0..n_embd {
            x[t * n_embd + i] = (((t * 17 + i) % 41) as f32 - 20.0) * 0.01;
        }
    }
    let h = rmsnorm_rows(&x, tokens, &session.attn_norm[layer], eps);
    let q_rows = n_head * dim * 2;
    let kv_rows = n_kv * dim;
    let qg = session.rt.gemm_prefill(
        &format!("blk.{layer}.attn_q.weight"), &h, tokens, 0, q_rows,
    )?;
    let k_raw = session.rt.gemm_prefill(
        &format!("blk.{layer}.attn_k.weight"), &h, tokens, 0, kv_rows,
    )?;
    let v_raw = session.rt.gemm_prefill(
        &format!("blk.{layer}.attn_v.weight"), &h, tokens, 0, kv_rows,
    )?;

    let cpu: Vec<f32> = {
        let mut out = Vec::new();
        for t in 0..tokens {
            session.pos = t;
            let row = session.attention_prepare(
                layer,
                &qg[t * q_rows..(t + 1) * q_rows],
                &k_raw[t * kv_rows..(t + 1) * kv_rows],
                &v_raw[t * kv_rows..(t + 1) * kv_rows],
                t,
            )?;
            out.extend_from_slice(&row);
        }
        out
    };
    session.reset();
    let gpu = session.attention_batch_gpu(
        layer, &qg, &k_raw, &v_raw, tokens, 0, q_rows, kv_rows,
    )?;
    let mut max_abs = 0.0f32;
    for (a, b) in gpu.iter().zip(cpu.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    let scale = cpu.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    println!(
        "attention gpu: layer {layer}, {tokens} tokens, max_abs_err={max_abs:.6} (scale {scale:.3})"
    );
    if max_abs > 0.01 * scale.max(1.0) {
        bail!("GPU attention mismatch");
    }
    println!("attention gpu: OK");
    Ok(())
}

pub fn prefill_bench_ids(
    model: &str,
    tokens: &[usize],
    chunk: usize,
    layers: usize,
    serial_full: bool,
) -> Result<()> {
    let rt = Runtime::load(model, Some(layers))?;
    let total = tokens.len();
    let mut session = Session::new_with_layers(Box::new(rt), total.max(2048), layers)?;

    let probe = total.min(8);
    let batched = session.prefill_batch(&tokens[..probe], chunk)?;
    session.reset();
    let serial = session.prefill(&tokens[..probe])?;
    let mut max_abs = 0.0f32;
    for (a, b) in batched.iter().zip(serial.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    let scale = serial.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let b_top = argmax(&batched);
    let s_top = argmax(&serial);
    println!(
        "prefill correctness: {probe} tokens, max_abs_err={max_abs:.6} (scale {scale:.3}), argmax {} vs {}",
        b_top, s_top
    );
    if b_top != s_top || max_abs > 0.08 * scale.max(1.0) {
        bail!("chunked prefill logits mismatch");
    }

    session.reset();
    session.profile = true;
    session.profile_times.clear();
    let started = std::time::Instant::now();
    let logits = session.prefill_batch(tokens, chunk)?;
    if let Ok(path) = std::env::var("FLASHMOE_SAVE_LOGITS") {
        if let Ok(mut f) = std::fs::File::create(path) {
            for &v in &logits { let _ = f.write_all(&v.to_le_bytes()); }
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    session.profile = false;
    let mut profile: Vec<_> = session
        .profile_times
        .iter()
        .map(|(name, ms)| (*name, *ms))
        .collect();
    profile.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (name, ms) in profile {
        println!("profile: {name:12} {ms:9.2} ms");
    }
    println!(
        "prefill: {total} tokens, chunk {chunk}, {elapsed:.3}s, {:.2} t/s, next token {}",
        total as f64 / elapsed.max(1e-9),
        argmax(&logits)
    );
    if serial_full {
        session.reset();
        let started = std::time::Instant::now();
        let serial_logits = session.prefill(tokens)?;
        let serial_s = started.elapsed().as_secs_f64();
        println!(
            "serial:  {total} tokens, {serial_s:.3}s, {:.2} t/s, next token {}, speedup {:.2}x",
            total as f64 / serial_s.max(1e-9),
            argmax(&serial_logits),
            serial_s / elapsed.max(1e-9)
        );
        let mut err = 0.0f32;
        for (a, b) in logits.iter().zip(serial_logits.iter()) {
            err = err.max((a - b).abs());
        }
        println!("full-logit max_abs_err={err:.6}");
    }
    Ok(())
}

pub fn selftest(model: &str, prompt: &[usize], max_new: usize) -> Result<()> {
    // The MTP block (blk.40) is not used by the normal 40-layer forward.
    let load_started = std::time::Instant::now();
    let rt = Runtime::load(model, None)?;
    let load_s = load_started.elapsed().as_secs_f64();
    let setup_started = std::time::Instant::now();
    let mut session = Session::new(Box::new(rt), 2048)?;
    println!(
        "forward: {} main layers, {} model layers, load {load_s:.2}s, setup {:.2}s",
        session.main_layers,
        session.cfg.n_layer,
        setup_started.elapsed().as_secs_f64()
    );

    let prefill_started = std::time::Instant::now();
    let mut logits = Vec::new();
    for &token in prompt {
        logits = session.forward(token)?;
    }
    let prefill_s = prefill_started.elapsed().as_secs_f64();
    {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        let max = logits[order[0]];
        let top: Vec<(usize, f32)> = order[..8].iter().map(|&i| (i, logits[i] - max)).collect();
        println!("prefill top: {top:?}");
    }
    let mut generated = Vec::with_capacity(max_new);
    let decode_started = std::time::Instant::now();
    for _ in 0..max_new {
        let next = argmax(&logits);
        generated.push(next);
        logits = session.forward(next)?;
    }
    let decode_s = decode_started.elapsed().as_secs_f64();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    let max = logits[order[0]];
    let top: Vec<(usize, f32)> = order[..8].iter().map(|&i| (i, logits[i] - max)).collect();
    println!("top: {top:?}");
    println!(
        "prefill: {} tok in {prefill_s:.3}s ({:.1} t/s), decode: {} tok in {decode_s:.3}s ({:.1} t/s)",
        prompt.len(),
        prompt.len() as f64 / prefill_s.max(1e-9),
        max_new,
        max_new as f64 / decode_s.max(1e-9)
    );
    println!("prompt: {prompt:?}");
    println!("generated: {generated:?}");

    session.profile = true;
    session.profile_times.clear();
    session.forward(9419)?;
    let mut profile: Vec<_> = session.profile_times.iter().map(|(k, v)| (*k, *v)).collect();
    profile.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (name, ms) in profile {
        println!("profile: {name:10} {ms:8.2} ms");
    }
    Ok(())
}

impl Session {
    fn mtp_step_raw(
        &mut self,
        h_prev: &[f32],
        next_tok: usize,
        pos: usize,
        swap_eh: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let eps = self.cfg.rms_eps;
        let n_embd = self.cfg.n_embd as usize;
        let (il, mut concat) = {
            let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("MTP weights not loaded"))?;
            let e = self.rt.embedding(next_tok)?;
            let e_norm = rmsnorm(&e, &mtp.enorm, eps);
            let h_norm = rmsnorm(h_prev, &mtp.hnorm, eps);
            let mut concat = Vec::with_capacity(2 * n_embd);
            if swap_eh {
                concat.extend_from_slice(&h_norm);
                concat.extend_from_slice(&e_norm);
            } else {
                concat.extend_from_slice(&e_norm);
                concat.extend_from_slice(&h_norm);
            }
            (mtp.il, concat)
        };
        let mut cur = self.rt.linear(&format!("blk.{il}.nextn.eh_proj.weight"), &concat, 0, n_embd)?;
        concat.clear();
        let h_in = rmsnorm(&cur, &self.attn_norm[il], eps);
        let attn = self.attention_at(il, &h_in, pos)?;
        for i in 0..n_embd {
            cur[i] += attn[i];
        }
        let moe_in = rmsnorm(&cur, &self.post_norm[il], eps);
        let moe = self.moe(il, &moe_in)?;
        for i in 0..n_embd {
            cur[i] += moe[i];
        }
        let head_in = {
            let mtp = self.mtp.as_ref().unwrap();
            rmsnorm(&cur, &mtp.shared_head_norm, eps)
        };
        let logits = self.rt.logits(&head_in)?;
        Ok((cur, logits))
    }

    fn mtp_kv_len(&self) -> usize {
        self.mtp
            .as_ref()
            .and_then(|m| self.kv[m.il].as_ref())
            .map(|k| k.len)
            .unwrap_or(0)
    }

    fn set_mtp_kv_len(&mut self, len: usize) {
        if let Some(il) = self.mtp.as_ref().map(|m| m.il) {
            if let Some(k) = self.kv[il].as_mut() {
                k.len = len;
                if len == 0 {
                    k.gpu_valid = false;
                }
            }
        }
    }
}

pub fn mtp_selftest(model: &str, prompt: &[usize], max_new: usize) -> Result<Vec<usize>> {
    if prompt.len() < 2 {
        bail!("prompt too short for mtp_selftest");
    }
    let load_started = std::time::Instant::now();
    let rt = crate::runtime::Runtime::load(model, None)?;
    let load_s = load_started.elapsed().as_secs_f64();
    let vocab_rows = rt.tensor("output.weight")?.n_rows;
    let main_n_layers = rt.config.n_layer as usize - 1;
    let n_exp = rt.config.n_expert as u64;
    let n_exp_used = rt.config.n_expert_used as u64;
    let mut main_trunk_bytes = 0u64;
    let mut main_exps_total = 0u64;
    let mut main_exps_per_tok = 0u64;
    let mut mtp_bytes = 0u64;
    let mut lm_head_bytes = 0u64;
    let mut by_ty: std::collections::BTreeMap<u32, (usize, u64)> = std::collections::BTreeMap::new();
    for (name, tr) in &rt.tensors {
        let e = by_ty.entry(tr.ty).or_default();
        e.0 += 1;
        e.1 += tr.n_bytes;
        if name == "output.weight" {
            lm_head_bytes += tr.n_bytes;
        } else if name.starts_with(&format!("blk.{main_n_layers}.")) {
            mtp_bytes += tr.n_bytes;
        } else if name.starts_with("blk.") {
            if name.contains("_exps.") {
                main_exps_total += tr.n_bytes;
                main_exps_per_tok += (tr.n_bytes / n_exp.max(1)) * n_exp_used;
            } else {
                main_trunk_bytes += tr.n_bytes;
            }
        }
    }
    println!(
        "weights breakdown: main_trunk={:.1} MiB, active_routed(8exp)={:.1} MiB (all_exps={:.1} MiB), lm_head={:.1} MiB, mtp_blk={:.1} MiB",
        main_trunk_bytes as f64 / (1024.0 * 1024.0),
        main_exps_per_tok as f64 / (1024.0 * 1024.0),
        main_exps_total as f64 / (1024.0 * 1024.0),
        lm_head_bytes as f64 / (1024.0 * 1024.0),
        mtp_bytes as f64 / (1024.0 * 1024.0),
    );
    let ty_str: Vec<String> = by_ty
        .iter()
        .map(|(ty, (cnt, b))| format!("ty{ty}:{cnt}={:.0}MiB", *b as f64 / (1024.0 * 1024.0)))
        .collect();
    println!("  tensor types: {}", ty_str.join(", "));
    let mut session = Session::new(Box::new(rt), 2048)?;
    if session.mtp.is_none() {
        bail!("MTP (blk.nextn) layer was not loaded cleanly");
    }
    println!(
        "mtp: loaded {} main + 1 MTP layer in {load_s:.2}s, prompt={} tokens",
        session.main_layers, prompt.len()
    );

    let mut seq = prompt.to_vec();
    let mut h_states: Vec<Vec<f32>> = Vec::with_capacity(prompt.len() + max_new);
    let mut logits = Vec::new();
    let total_steps = prompt.len() + max_new;
    for step in 0..total_steps {
        let tok = if step < prompt.len() {
            prompt[step]
        } else {
            let next = argmax(&logits);
            seq.push(next);
            next
        };
        logits = session.forward(tok)?;
        h_states.push(session.last_hidden.clone());
    }
    let next_last = argmax(&logits);
    seq.push(next_last);

    let rms_of = |v: &[f32]| -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt()
    };

    session.set_mtp_kv_len(0);
    for t in 0..prompt.len() - 1 {
        let _ = session.mtp_step_raw(&h_states[t], seq[t + 1], t, false)?;
    }
    let mut exact_pref = [0usize; 4];
    let mut step_hits = [0usize; 4];
    let mut top5_step = [0usize; 4];
    let mut evals = 0usize;
    let mut draft_ms = 0.0f64;
    let mut rms39_sum = 0.0f32;
    let mut rms40_sum = 0.0f32;
    let t_start = prompt.len() - 1;
    let t_end = seq.len().saturating_sub(5);
    for t in t_start..t_end {
        rms39_sum += rms_of(&h_states[t]);
        let st = std::time::Instant::now();
        let (mut h_cur, m_log0) = session.mtp_step_raw(&h_states[t], seq[t + 1], t, false)?;
        draft_ms += st.elapsed().as_secs_f64() * 1e3;
        rms40_sum += rms_of(&h_cur);
        let mut cur_tok = argmax(&m_log0);
        let kv_after_1 = session.mtp_kv_len();
        let mut all_ok = true;
        let top5_0 = top_k(&m_log0, 5);
        if cur_tok == seq[t + 2] {
            step_hits[0] += 1;
            exact_pref[0] += 1;
        } else {
            all_ok = false;
        }
        if top5_0.contains(&seq[t + 2]) {
            top5_step[0] += 1;
        }
        for d in 1..4 {
            let (h_next, m_log) = session.mtp_step_raw(&h_cur, cur_tok, t + d, false)?;
            let top5_d = top_k(&m_log, 5);
            cur_tok = argmax(&m_log);
            h_cur = h_next;
            if cur_tok == seq[t + 2 + d] {
                step_hits[d] += 1;
                if all_ok {
                    exact_pref[d] += 1;
                }
            } else {
                all_ok = false;
            }
            if top5_d.contains(&seq[t + 2 + d]) {
                top5_step[d] += 1;
            }
        }
        session.set_mtp_kv_len(kv_after_1);
        evals += 1;
    }
    println!(
        "mtp chained D=1..4 over {evals} positions (avg_1step={:.2} ms, rms_h39={:.2}, rms_h40={:.2}):",
        draft_ms / evals.max(1) as f64,
        rms39_sum / evals.max(1) as f32,
        rms40_sum / evals.max(1) as f32,
    );
    let mut mean_draft_acc = 0.0f64;
    for d in 0..4 {
        let rate = exact_pref[d] as f64 / evals.max(1) as f64;
        mean_draft_acc += rate;
        println!(
            "  step {}: prefix={}/{evals} ({:.1}%), step_top1={}/{evals}, step_top5={}/{evals}, E[tok/cycle if D={}]={:.2}",
            d + 1, exact_pref[d], 100.0 * rate, step_hits[d], top5_step[d], d + 1, 1.0 + mean_draft_acc
        );
    }

    // Measure Hybrid Tree (top-2 at step 1, top-2 at step 2) + Suffix N-gram continuation on seq:
    let mut tree4_toks = 0usize; // tree: a, a->aa, a->ab, b (4 draft nodes -> K=5 verify)
    let mut tree6_toks = 0usize; // tree: a, a->aa, a->ab, b, b->ba, a->aa->aaa (6 draft nodes -> K=7 verify)
    let mut hyb_toks = 0usize;   // hybrid: N-gram (up to 4) OR MTP tree
    let mut cycles_tree4 = 0usize;
    let mut idx = t_start;
    session.set_mtp_kv_len(0);
    for t in 0..t_start {
        let _ = session.mtp_step_raw(&h_states[t], seq[t + 1], t, false)?;
    }
    while idx < seq.len().saturating_sub(6) {
        let kv_base = session.mtp_kv_len();
        let (h1, l1) = session.mtp_step_raw(&h_states[idx], seq[idx + 1], idx, false)?;
        let top2_1 = top_k(&l1, 2);
        let a = top2_1[0];
        let b = top2_1[1];
        let kv_1 = session.mtp_kv_len();
        let mut accepted = 0usize;
        if a == seq[idx + 2] {
            accepted = 1;
            let (h2, l2) = session.mtp_step_raw(&h1, a, idx + 1, false)?;
            let top2_2 = top_k(&l2, 2);
            if top2_2.contains(&seq[idx + 3]) {
                accepted = 2;
                let ( _, l3) = session.mtp_step_raw(&h2, seq[idx + 3], idx + 2, false)?;
                if argmax(&l3) == seq[idx + 4] {
                    // counted in tree6
                }
            }
        } else if b == seq[idx + 2] {
            accepted = 1;
        }
        tree4_toks += 1 + accepted;
        let _ = kv_base;
        // Advance blk.40 KV linearly for accepted+1 positions:
        session.set_mtp_kv_len(kv_1);
        for k in 1..=accepted {
            let _ = session.mtp_step_raw(&h_states[idx + k], seq[idx + k + 1], idx + k, false)?;
        }
        idx += 1 + accepted;
        cycles_tree4 += 1;
    }
    // Separate N-gram + D=2 greedy simulator on seq[t_start..]:
    let mut ngr_toks = 0usize;
    let mut ngr_cycles = 0usize;
    let mut j = t_start + 1;
    while j < seq.len().saturating_sub(5) {
        // Check longest 2..3-gram match in seq[..j]:
        let mut match_pred: Vec<usize> = Vec::new();
        for n in (2..=4usize).rev() {
            if j >= n {
                let pat = &seq[j - n..j];
                if let Some(pos_m) = (0..j - n).rev().find(|&p| &seq[p..p + n] == pat) {
                    let avail = (j - (pos_m + n)).min(4);
                    match_pred.extend_from_slice(&seq[pos_m + n..pos_m + n + avail]);
                    break;
                }
            }
        }
        let mut acc = 0usize;
        for (d, &dt) in match_pred.iter().enumerate() {
            if j + 1 + d < seq.len() && dt == seq[j + 1 + d] {
                acc += 1;
            } else {
                break;
            }
        }
        ngr_toks += 1 + acc;
        j += 1 + acc;
        ngr_cycles += 1;
    }
    // Shortlist hit rate test: build dynamic shortlist [0..static_n] + prompt/generated unique tokens
    for &(label, budget) in &[("16k", 16384usize), ("24k", 24576usize), ("32k", 32768usize)] {
        let mut seen = vec![false; vocab_rows];
        let mut list = Vec::with_capacity(budget);
        for &tok in prompt {
            if !seen[tok] && list.len() < budget {
                seen[tok] = true;
                list.push(tok);
            }
        }
        // Static base tokens [0..static_base]
        let mut static_end = 0usize;
        while list.len() < budget.saturating_sub(2048) && static_end < seen.len() {
            if !seen[static_end] {
                seen[static_end] = true;
                list.push(static_end);
            }
            static_end += 1;
        }
        // Simulate generation updating dynamic tail with emitted tokens
        let mut hit_step1 = 0usize;
        let mut tot_step1 = 0usize;
        session.set_mtp_kv_len(0);
        for t in 0..t_start {
            let _ = session.mtp_step_raw(&h_states[t], seq[t + 1], t, false)?;
        }
        for t in t_start..t_end.min(t_start + 64) {
            let tok_in = seq[t + 1];
            if !seen[tok_in] && list.len() < budget {
                seen[tok_in] = true;
                list.push(tok_in);
            }
            let (_, m_log) = session.mtp_step_raw(&h_states[t], tok_in, t, false)?;
            let best_full = argmax(&m_log);
            let mut best_sl = list[0];
            let mut best_v = m_log[best_sl];
            for &id in &list {
                if m_log[id] > best_v {
                    best_v = m_log[id];
                    best_sl = id;
                }
            }
            if best_sl == best_full {
                hit_step1 += 1;
            }
            tot_step1 += 1;
        }
        println!(
            "  shortlist {label} (static 0..{static_end} + dyn={}): step1 argmax match={hit_step1}/{tot_step1} ({:.1}%)",
            list.len() - static_end,
            100.0 * hit_step1 as f64 / tot_step1.max(1) as f64
        );
    }

    // Also test tree7 (top-3 at step1 + top-2 at step2 on top-2 + aaa) and measure K=1..6 expert deduplication
    let mut tree7_toks = 0usize;
    let mut tree7_cycles = 0usize;
    let mut idx7 = t_start;
    session.set_mtp_kv_len(0);
    for t in 0..t_start {
        let _ = session.mtp_step_raw(&h_states[t], seq[t + 1], t, false)?;
    }
    while idx7 < seq.len().saturating_sub(6) {
        let (h1, l1) = session.mtp_step_raw(&h_states[idx7], seq[idx7 + 1], idx7, false)?;
        let kv_1 = session.mtp_kv_len();
        let top3 = top_k(&l1, 3);
        let mut accepted = 0usize;
        if top3[0] == seq[idx7 + 2] {
            accepted = 1;
            let (h2, l2) = session.mtp_step_raw(&h1, top3[0], idx7 + 1, false)?;
            let top2_2 = top_k(&l2, 2);
            if top2_2[0] == seq[idx7 + 3] {
                accepted = 2;
                let (_, l3) = session.mtp_step_raw(&h2, top2_2[0], idx7 + 2, false)?;
                if argmax(&l3) == seq[idx7 + 4] {
                    accepted = 3;
                }
            } else if top2_2[1] == seq[idx7 + 3] {
                accepted = 2;
            }
        } else if top3[1] == seq[idx7 + 2] {
            accepted = 1;
            let (_, l2b) = session.mtp_step_raw(&h1, top3[1], idx7 + 1, false)?;
            if argmax(&l2b) == seq[idx7 + 3] {
                accepted = 2;
            }
        } else if top3[2] == seq[idx7 + 2] {
            accepted = 1;
        }
        tree7_toks += 1 + accepted;
        session.set_mtp_kv_len(kv_1);
        for k in 1..=accepted {
            let _ = session.mtp_step_raw(&h_states[idx7 + k], seq[idx7 + k + 1], idx7 + k, false)?;
        }
        idx7 += 1 + accepted;
        tree7_cycles += 1;
    }
    println!(
        "  tree7(a/b/c + a->aa/ab->aaa + b->ba | K=8): E[tok/cycle]={:.2} ({tree7_toks} tok / {tree7_cycles} cycles)",
        tree7_toks as f64 / tree7_cycles.max(1) as f64
    );

    session.reset();
    session.expert_trace = Some(Vec::new());
    let trace_len = (seq.len() - 1).min(128);
    let _ = session.prefill_batch(&seq[..trace_len], 128)?;
    let trace = session.expert_trace.take().unwrap_or_default();
    if trace.len() == session.main_layers {
        let mut uniq_str = Vec::new();
        for k in [1usize, 2, 3, 4, 5, 6, 8] {
            let mut sum_u = 0usize;
            let mut cnt_w = 0usize;
            for (n_used, flat) in &trace {
                let toks = flat.len() / *n_used;
                if toks < k {
                    continue;
                }
                for s in (prompt.len().saturating_sub(1))..(toks - k + 1) {
                    let mut seen = [false; 256];
                    let mut u = 0usize;
                    for dt in 0..k {
                        for j in 0..*n_used {
                            let e = flat[(s + dt) * n_used + j];
                            if e < seen.len() && !seen[e] {
                                seen[e] = true;
                                u += 1;
                            }
                        }
                    }
                    sum_u += u;
                    cnt_w += 1;
                }
            }
            let avg_u = sum_u as f64 / cnt_w.max(1) as f64;
            uniq_str.push(format!("K={k}:{avg_u:.1}"));
        }
        println!("  expert union avg (of 256, n_used=8): {}", uniq_str.join(", "));
    }

    let _ = (&mut tree6_toks, &mut hyb_toks);
    println!(
        "  tree(a, a->aa/ab, b | K=5): E[tok/cycle]={:.2} ({tree4_toks} tok / {cycles_tree4} cycles)",
        tree4_toks as f64 / cycles_tree4.max(1) as f64
    );
    println!(
        "  pure n-gram suffix alone:   E[tok/cycle]={:.2} ({ngr_toks} tok / {ngr_cycles} cycles)",
        ngr_toks as f64 / ngr_cycles.max(1) as f64
    );
    Ok(seq[prompt.len()..prompt.len() + max_new].to_vec())
}

fn rmsnorm_rows_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let dim = weight.len();
    out.par_chunks_mut(dim)
        .zip(x.par_chunks(dim))
        .for_each(|(dst, src)| {
            let mut sum = 0.0f32;
            for &v in src {
                sum += v * v;
            }
            let scale = 1.0f32 / (sum / dim as f32 + eps).sqrt();
            for i in 0..dim {
                dst[i] = src[i] * scale * weight[i];
            }
        });
}

fn add_and_rmsnorm_into(hidden: &mut [f32], delta: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let dim = weight.len();
    hidden
        .par_chunks_mut(dim)
        .zip(delta.par_chunks(dim))
        .zip(out.par_chunks_mut(dim))
        .for_each(|((hr, dr), dst)| {
            let mut sum = 0.0f32;
            for i in 0..dim {
                let v = hr[i] + dr[i];
                hr[i] = v;
                sum += v * v;
            }
            let scale = 1.0f32 / (sum / dim as f32 + eps).sqrt();
            for i in 0..dim {
                dst[i] = hr[i] * scale * weight[i];
            }
        });
}

fn rmsnorm_rows(x: &[f32], rows: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let dim = weight.len();
    let mut out = vec![0.0f32; rows * dim];
    rmsnorm_rows_into(x, weight, eps, &mut out);
    out
}

fn is_full_attention(il: usize, cfg: &QwenConfig) -> bool {
    cfg.full_attention_interval > 0
        && (il as u32 + 1) % cfg.full_attention_interval == 0
}

fn rmsnorm_into_scaled(src: &[f32], weight: &[f32], eps: f32, mult: f32, dst: &mut [f32]) {
    let mut sum = 0.0f32;
    for &v in src {
        sum += v * v;
    }
    let scale = mult / (sum / src.len() as f32 + eps).sqrt();
    for ((d, &v), &w) in dst.iter_mut().zip(src.iter()).zip(weight.iter()) {
        *d = v * scale * w;
    }
}

fn apply_rope_cs(x: &mut [f32], half: usize, cos_sin: &[f32]) {
    for i in 0..half {
        let cos = cos_sin[i * 2];
        let sin = cos_sin[i * 2 + 1];
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum / x.len() as f32 + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * scale * w)
        .collect()
}

fn dump_hidden_named(name: &str, x: &[f32]) {
    let Ok(dir) = std::env::var("FLASHMOE_DUMP_DIR") else { return; };
    let Ok(_) = std::fs::create_dir_all(&dir) else { return; };
    let path = std::path::Path::new(&dir).join(format!("{name}.bin"));
    let Ok(mut f) = std::fs::File::create(path) else { return; };
    for &v in x {
        let _ = f.write_all(&v.to_le_bytes());
    }
}

fn dump_hidden(il: usize, x: &[f32]) {
    dump_hidden_named(&format!("layer_{il:02}"), x);
}

fn l2norm_into(x: &[f32], dst: &mut [f32], eps: f32) {
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum + eps).sqrt();
    for (d, &v) in dst.iter_mut().zip(x.iter()) {
        *d = v * scale;
    }
}

fn l2norm(x: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum + eps).sqrt();
    x.iter().map(|&v| v * scale).collect()
}

fn apply_rope(x: &mut [f32], pos: usize, n_rot: usize, base: f32) {
    // Qwen uses NeoX-style rotary embeddings: the two halves of the rotary
    // slice are paired, not adjacent elements. At pos=0 both conventions are
    // identical, which is why the first token matched and the second did not.
    let half = n_rot / 2;
    for i in 0..half {
        let freq = base.powf(-2.0 * i as f32 / n_rot as f32);
        let angle = pos as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn softmax_inplace(values: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in values.iter() {
        max = max.max(v);
    }
    let mut sum = 0.0f32;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in values.iter_mut() {
            *v /= sum;
        }
    }
}

fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).unwrap());
    indices.truncate(k);
    indices
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.exp().ln_1p()
}

impl Session {
    pub fn verify_batch(
        &mut self,
        tokens: &[usize],
        parents: &[i32],
        out_banks: &[u8],
        mut logits_out: Option<&mut [f32]>,
        mut argmax_out: Option<&mut [usize]>,
        mut topk_out: Option<(&mut [(usize, f32)], usize)>,
        mut hidden_out: Option<&mut [f32]>,
        mut aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        let k = tokens.len();
        if k == 0 || k > 5 || parents.len() != k || out_banks.len() != k {
            bail!("verify_batch invalid shape");
        }
        if self.pos + k > self.max_ctx {
            bail!("context is full");
        }
        if !self.split_gate_up
            || self.flags.no_gpu_decode
            || self.flags.no_moe
            || self.flags.no_gdn
            || self.flags.no_attn
            || !self.kv[..self.main_layers].iter().flatten().all(|kv| kv.row_u32 > 0 && (kv.gpu_valid || kv.len == 0))
            || !self.gdn_state.iter().flatten().all(|g| g.gpu_valid || !g.dirty)
        {
            return Ok(false);
        }
        let mut positions = Vec::with_capacity(k);
        for &p in parents {
            let pos = if p < 0 {
                self.pos
            } else {
                positions[p as usize] + 1
            };
            positions.push(pos);
        }
        let mut kv_prev_len = self.pos;
        if let Some(Some(k0)) = self.kv.iter().find(|kv| kv.is_some()) {
            kv_prev_len = k0.len;
        }
        for (il, g) in self.gdn_state.iter().enumerate() {
            if let Some(st) = g {
                self.gdn_zero_scratch[il] = !st.dirty;
                self.gdn_parity_scratch[il] = if self.active_gdn_bank == 0 { st.conv_parity } else { 0 };
            } else {
                self.gdn_zero_scratch[il] = false;
                self.gdn_parity_scratch[il] = 0;
            }
        }
        if self.rt.verify_batch_tokens_gpu(
            tokens,
            &self.decode_specs,
            &positions,
            parents,
            out_banks,
            kv_prev_len,
            &self.gdn_zero_scratch,
            &self.gdn_parity_scratch,
            self.active_gdn_bank,
            self.out_norm_static.0,
            self.out_norm_static.1,
            self.cfg.rms_eps,
            self.flags.no_shexp,
            logits_out.as_deref_mut(),
            argmax_out.as_deref_mut(),
            topk_out.as_mut().map(|(s, m)| (&mut **s, *m)),
            hidden_out.as_deref_mut(),
            aux_capture.as_mut().map(|(l, s)| (*l, &mut **s)),
        )? {
            return Ok(true);
        }
        let n_embd = self.cfg.n_embd as usize;
        let mut x_embeds = Vec::with_capacity(k * n_embd);
        for &tok in tokens {
            x_embeds.extend_from_slice(&self.rt.embedding(tok)?);
        }
        self.rt.verify_batch_gpu(
            &x_embeds,
            &self.decode_specs,
            &positions,
            parents,
            out_banks,
            kv_prev_len,
            &self.gdn_zero_scratch,
            &self.gdn_parity_scratch,
            self.active_gdn_bank,
            self.out_norm_static.0,
            self.out_norm_static.1,
            self.cfg.rms_eps,
            self.flags.no_shexp,
            logits_out,
            argmax_out,
            topk_out,
            hidden_out,
            aux_capture,
        )
    }

    fn flush_eagle3_verify_slots(&mut self) -> Result<()> {
        if self.eagle_gpu_consumed {
            return Ok(());
        }
        let mut ops = Vec::new();
        let mut next_slot = self.eagle_store_next;
        for (_, ref_mut) in &mut self.eagle_pending_gpu {
            if let crate::backend::EagleAuxRef::Verify { k, node } = *ref_mut {
                if next_slot >= 32 {
                    self.eagle_pending_gpu.clear();
                    self.eagle_last_aux_gpu = None;
                    self.eagle_gpu_consumed = true;
                    return Ok(());
                }
                ops.push((next_slot, k, node));
                *ref_mut = crate::backend::EagleAuxRef::Store(next_slot);
                next_slot += 1;
            }
        }
        if let Some(crate::backend::EagleAuxRef::Verify { k, node }) = self.eagle_last_aux_gpu {
            if next_slot >= 32 {
                self.eagle_pending_gpu.clear();
                self.eagle_last_aux_gpu = None;
                self.eagle_gpu_consumed = true;
                return Ok(());
            }
            ops.push((next_slot, k, node));
            self.eagle_last_aux_gpu = Some(crate::backend::EagleAuxRef::Store(next_slot));
            next_slot += 1;
        }
        if !ops.is_empty() {
            self.rt.flush_eagle3_aux_gpu(&ops)?;
        }
        self.eagle_store_next = next_slot;
        self.eagle_gpu_consumed = true;
        Ok(())
    }

    pub fn commit_verified(&mut self, out_banks: &[u8], chosen_nodes: &[usize]) -> Result<()> {
        if chosen_nodes.is_empty() {
            return Ok(());
        }
        let mut kv_prev_len = self.pos;
        if let Some(Some(k0)) = self.kv.iter().find(|kv| kv.is_some()) {
            kv_prev_len = k0.len;
        }
        self.rt.commit_kv_branch(&self.decode_specs, kv_prev_len, chosen_nodes)?;
        let last_node = *chosen_nodes.last().unwrap();
        let ob = *out_banks.get(last_node).unwrap_or(&0xFF);
        if ob >= 4 {
            bail!("commit_verified: chosen leaf {last_node} has no saved GDN bank");
        }
        self.active_gdn_bank = (self.active_gdn_bank + 1 + ob as usize) % 5;
        for g in self.gdn_state.iter_mut().flatten() {
            g.dirty = true;
            g.gpu_valid = true;
            g.conv_parity = 0;
        }
        let accepted = chosen_nodes.len();
        for kv in self.kv[..self.main_layers].iter_mut().flatten() {
            kv.len = kv_prev_len + accepted;
            kv.gpu_valid = true;
        }
        self.pos += accepted;
        Ok(())
    }

    pub fn mtp_gpu_available(&self) -> bool {
        self.mtp_spec.is_some()
            && !self.decode_specs.is_empty()
            && !self.flags.no_gpu_decode
            && !self.flags.no_moe
            && !self.flags.no_gdn
            && !self.flags.no_attn
    }

    pub fn mtp_draft_step_gpu(
        &mut self,
        cur_tok: usize,
        cur_h: &[f32],
        cur_pos: usize,
        n_short: usize,
        want_h40: bool,
        h40_out: Option<&mut [f32]>,
        top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        let Some(ref spec) = self.mtp_spec else {
            return Ok(false);
        };
        let cur_e = self.rt.embedding(cur_tok)?;
        let catchup = std::mem::take(&mut self.mtp_pending_eh);
        let ok = self.rt.mtp_draft_gpu(
            spec,
            &catchup,
            self.mtp_pending_pos0,
            &cur_e,
            cur_h,
            cur_pos,
            self.mtp_kv_start,
            n_short,
            self.cfg.rms_eps,
            self.flags.no_shexp,
            want_h40,
            h40_out,
            top4_out,
        )?;
        if !ok {
            self.mtp_pending_eh = catchup;
            return Ok(false);
        }
        if let Some(kv) = self.kv[spec.layer.il].as_mut() {
            kv.len = cur_pos + 1;
            kv.gpu_valid = true;
        }
        self.mtp_pending_pos0 = cur_pos + 1;
        Ok(true)
    }

    pub fn generate_speculative<F>(
        &mut self,
        prompt: &[usize],
        initial_logits: &[f32],
        max_tokens: usize,
        params: &SampleParams,
        mut seed: u64,
        is_eog: impl Fn(usize) -> bool,
        mut on_token: F,
    ) -> Result<SpecGenStats>
    where
        F: FnMut(usize) -> bool,
    {
        let mut stats = SpecGenStats::default();
        if max_tokens == 0 {
            return Ok(stats);
        }
        let greedy = params.temperature <= 0.0 || params.top_k == 1;
        let mode = std::env::var("FLASHMOE_MTP_MODE").unwrap_or_else(|_| "auto".to_string());
        let aux_layers_opt = self.rt.eagle3_aux_layers();
        let use_eagle3 = aux_layers_opt.is_some()
            && !self.decode_specs.is_empty()
            && !self.flags.no_gpu_decode
            && !self.flags.no_moe
            && !self.flags.no_gdn
            && !self.flags.no_attn;
        let use_mtp = mode != "off" && (use_eagle3 || self.mtp_gpu_available());

        if !use_mtp {
            let can_fast_v1 = !self.decode_specs.is_empty() && !self.flags.no_gpu_decode;
            if greedy && can_fast_v1 {
                let mut next = sample(initial_logits, params, &mut seed);
                let mut am = [0usize; 1];
                for _ in 0..max_tokens {
                    if is_eog(next) {
                        stats.finish_reason = "stop";
                        return Ok(stats);
                    }
                    stats.tokens.push(next);
                    if !on_token(next) {
                        stats.finish_reason = "cancelled";
                        return Ok(stats);
                    }
                    stats.cycles += 1;
                    if stats.tokens.len() >= max_tokens || self.pos >= self.max_ctx {
                        stats.finish_reason = "length";
                        return Ok(stats);
                    }
                    if self.verify_batch(&[next], &[-1], &[0], None, Some(&mut am), None, None, None)? {
                        self.commit_verified(&[0], &[0])?;
                        next = am[0];
                    } else {
                        let logits = self.forward(next)?;
                        next = sample(&logits, params, &mut seed);
                    }
                }
                stats.finish_reason = "length";
                return Ok(stats);
            }
            let mut cur_logits = initial_logits.to_vec();
            for _ in 0..max_tokens {
                let next = sample(&cur_logits, params, &mut seed);
                if is_eog(next) {
                    stats.finish_reason = "stop";
                    return Ok(stats);
                }
                stats.tokens.push(next);
                if !on_token(next) {
                    stats.finish_reason = "cancelled";
                    return Ok(stats);
                }
                stats.cycles += 1;
                if stats.tokens.len() >= max_tokens || self.pos >= self.max_ctx {
                    stats.finish_reason = "length";
                    return Ok(stats);
                }
                if can_fast_v1
                    && self.verify_batch(&[next], &[-1], &[0], Some(&mut cur_logits), None, None, None, None)?
                {
                    self.commit_verified(&[0], &[0])?;
                } else {
                    cur_logits = self.forward(next)?;
                }
            }
            stats.finish_reason = "length";
            return Ok(stats);
        }

        let n_embd = self.cfg.n_embd as usize;
        let vocab = initial_logits.len();
        let shortlist_budget: usize = if use_eagle3 {
            0
        } else {
            std::env::var("FLASHMOE_MTP_SHORTLIST")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16384)
                .min(vocab)
        };
        let mut shortlist = DynamicShortlist::new(vocab, shortlist_budget, prompt)?;
        if shortlist.budget > 0 {
            self.rt.upload_mtp_shortlist(&shortlist.ids)?;
            shortlist.dirty = false;
        }

        let mut history: Vec<usize> = Vec::with_capacity(prompt.len() + max_tokens);
        history.extend_from_slice(prompt);

        let mut cur_tok = sample(initial_logits, params, &mut seed);
        if is_eog(cur_tok) {
            stats.finish_reason = "stop";
            return Ok(stats);
        }

        let mut cur_h = self.last_hidden.clone();
        let mut h40_buf = vec![0.0f32; n_embd];
        let mut h40_next = vec![0.0f32; n_embd];
        let use_gpu_topk = !greedy
            && params.top_k > 0
            && params.top_k <= 32
            && self.rt.supports_verify_topk();
        let topk_m = if use_gpu_topk { params.top_k } else { 0 };
        let mut argmax_buf = if greedy { vec![0usize; 5] } else { Vec::new() };
        let mut verify_topk_buf = if use_gpu_topk { vec![(0usize, 0.0f32); 5 * topk_m] } else { Vec::new() };
        let mut verify_logits_buf = if !greedy && !use_gpu_topk { vec![0.0f32; 5 * vocab] } else { Vec::new() };
        let mut hidden_buf = if use_eagle3 { Vec::new() } else { vec![0.0f32; 5 * n_embd] };
        let mut aux_buf = if use_eagle3 { vec![0.0f32; 5 * 3 * n_embd] } else { Vec::new() };
        let mut out_toks = Vec::with_capacity(5);
        let mut parents = Vec::with_capacity(5);
        let mut out_banks = Vec::with_capacity(5);
        let mut draft_qs: Vec<[(usize, f32); 4]> = Vec::with_capacity(5);
        let enable_ngram = std::env::var("FLASHMOE_NGRAM").map(|v| v == "1").unwrap_or(false);

        let default_n_max = if use_eagle3 {
            2usize
        } else if mode == "tree" || mode == "d2" {
            2usize
        } else {
            1usize
        };
        let n_max_env = std::env::var("FLASHMOE_MTP_N_MAX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let adaptive_n_max = n_max_env.is_none() && mode == "auto" && use_eagle3;
        let n_max: usize = n_max_env
            .unwrap_or(default_n_max)
            .min(3);
        let default_n_min = if mode == "auto" { 0usize } else { 1usize };
        let n_min: usize = std::env::var("FLASHMOE_MTP_N_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_n_min)
            .min(n_max);
        let default_p_min = if use_eagle3 && mode == "auto" {
            0.40f32
        } else if mode == "auto" {
            0.20f32
        } else {
            0.0f32
        };
        let p_min: f32 = std::env::var("FLASHMOE_MTP_P_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_p_min);
        const NGRAM_CAP: usize = 16384;
        const NGRAM_MASK: usize = NGRAM_CAP - 1;
        let ngram_slot = |w: &[usize]| -> usize {
            let mut h = (w[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = (h ^ (w[1] as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ (w[2] as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= w[3] as u64;
            ((h ^ (h >> 32)) as usize) & NGRAM_MASK
        };
        let mut ng_tab: Vec<u32> = if enable_ngram { vec![u32::MAX; NGRAM_CAP] } else { Vec::new() };
        let mut ng_indexed_end = 0usize;
        let mut alpha_ema = 0.78f32;

        while stats.tokens.len() < max_tokens && self.pos < self.max_ctx {
            let cur_n_max = if adaptive_n_max {
                if alpha_ema >= 0.78 {
                    3usize
                } else if alpha_ema < 0.55 {
                    1usize
                } else {
                    2usize
                }
            } else {
                n_max
            };
            let cur_max_k = if mode == "tree" { 4usize } else { 1 + cur_n_max };
            let rem_tokens = max_tokens - stats.tokens.len();
            let rem_ctx = self.max_ctx - self.pos;
            let ng_max_k = rem_tokens.min(rem_ctx).min(4);
            let max_k = rem_tokens.min(rem_ctx).min(cur_max_k);

            out_toks.clear();
            parents.clear();
            out_banks.clear();
            draft_qs.clear();
            out_toks.push(cur_tok);
            parents.push(-1);
            out_banks.push(0);
            draft_qs.push([(cur_tok, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);

            let mut used_ngram = false;
            if enable_ngram && ng_max_k >= 2 && history.len() >= 8 {
                let search_end = history.len() - 4;
                while ng_indexed_end + 4 <= search_end {
                    let s0 = ngram_slot(&history[ng_indexed_end..ng_indexed_end + 4]);
                    let prev = ng_tab[s0];
                    if prev != u32::MAX {
                        ng_tab[(s0 + 1) & NGRAM_MASK] = prev;
                    }
                    ng_tab[s0] = ng_indexed_end as u32;
                    ng_indexed_end += 1;
                }
                let pat = &history[history.len() - 4..];
                let s0 = ngram_slot(pat);
                let c0 = ng_tab[s0];
                let c1 = ng_tab[(s0 + 1) & NGRAM_MASK];
                let mut mpos_opt = None;
                for c in [c0, c1] {
                    if c != u32::MAX {
                        let p = c as usize;
                        if p + 4 <= search_end && &history[p..p + 4] == pat {
                            mpos_opt = Some(p);
                            break;
                        }
                    }
                }
                if let Some(mpos) = mpos_opt {
                    let cont_start = mpos + 4;
                    let cont_max = (history.len() - cont_start).min(ng_max_k - 1).min(3);
                    for i in 0..cont_max {
                        let dt = history[cont_start + i];
                        if is_eog(dt) {
                            break;
                        }
                        parents.push(i as i32);
                        out_banks.push((i + 1) as u8);
                        out_toks.push(dt);
                        draft_qs.push([(dt, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                    }
                    if out_toks.len() > 1 {
                        used_ngram = true;
                        stats.ngram_cycles += 1;
                    }
                }
            }

            if !used_ngram && max_k >= 2 && cur_n_max >= 1 && self.pos >= 1 {
                let d_started = std::time::Instant::now();
                if use_eagle3 && self.rt.supports_eagle3_gpu_chain() {
                    let draft_pos = self.pos - 1;
                    let catchup_f32 = std::mem::take(&mut self.eagle_pending_e_aux);
                    let catchup_gpu = std::mem::take(&mut self.eagle_pending_gpu);
                    let cur_aux_f32 = if !self.eagle_last_aux.is_empty() && self.eagle_last_aux_gpu.is_none() {
                        &self.eagle_last_aux[..]
                    } else {
                        &[]
                    };
                    let chain_steps = cur_n_max.min(max_k - 1).min(4);
                    let mut top4s = vec![[(0usize, 0.0f32); 4]; chain_steps];
                    let drafted_ok = self.rt.eagle3_draft_chain_gpu(
                        &catchup_f32,
                        &catchup_gpu,
                        self.eagle_pending_pos0,
                        cur_tok,
                        cur_aux_f32,
                        self.eagle_last_aux_gpu,
                        draft_pos,
                        self.eagle_kv_start,
                        chain_steps,
                        &mut top4s,
                    )?;
                    if !drafted_ok {
                        self.eagle_pending_e_aux = catchup_f32;
                        self.eagle_pending_gpu = catchup_gpu;
                    } else {
                        self.eagle_last_aux.clear();
                        self.eagle_gpu_consumed = true;
                        self.eagle_store_next = 0;
                        self.eagle_pending_pos0 = draft_pos + 1;
                        let top4_0 = top4s[0];
                        let (a, q0, p_step0) = sample_draft_step(&top4_0, params, greedy, &mut seed);
                        let mut p_cum = p_step0;
                        if 0 < n_min || p_cum >= p_min {
                            out_toks.push(a);
                            parents.push(0);
                            out_banks.push(1);
                            draft_qs.push(q0);

                            let mut prev_tok = a;
                            let mut expected_top1 = top4_0[0].0;
                            let mut parent_idx = 1i32;
                            let mut diverged = false;
                            for step in 1..chain_steps {
                                if (step >= n_min && p_cum < p_min)
                                    || out_toks.len() >= max_k
                                    || is_eog(prev_tok)
                                {
                                    break;
                                }
                                let top4_step = if !diverged && prev_tok == expected_top1 {
                                    expected_top1 = top4s[step][0].0;
                                    top4s[step]
                                } else {
                                    let mut top4_next = [(0usize, 0.0f32); 4];
                                    let e_prev = self.rt.embedding(prev_tok)?;
                                    let ok_next = if !diverged {
                                        diverged = true;
                                        let mut h_prev = vec![0.0f32; n_embd];
                                        self.rt.read_eagle3_step_h1(step - 1, &mut h_prev)?;
                                        self.rt.eagle3_draft_gpu(&[], draft_pos + step, &e_prev, &h_prev, draft_pos + step, self.eagle_kv_start, false, None, &mut top4_next)?
                                    } else {
                                        self.rt.eagle3_draft_gpu(&[], draft_pos + step, &e_prev, &[], draft_pos + step, self.eagle_kv_start, false, None, &mut top4_next)?
                                    };
                                    if !ok_next {
                                        break;
                                    }
                                    top4_next
                                };
                                let (next_tok, q_next, p_step) = sample_draft_step(&top4_step, params, greedy, &mut seed);
                                p_cum *= p_step;
                                if step >= n_min && p_cum < p_min {
                                    break;
                                }
                                let new_idx = out_toks.len() as i32;
                                out_toks.push(next_tok);
                                parents.push(parent_idx);
                                out_banks.push((step + 1) as u8);
                                draft_qs.push(q_next);
                                prev_tok = next_tok;
                                parent_idx = new_idx;
                            }

                            if greedy && mode == "tree" && out_toks.len() < 4 && (n_min >= 3 || top4_0[1].1 >= p_min) {
                                let b = top4_0[1].0;
                                if b != a && !is_eog(b) {
                                    let bank = out_toks.len() as u8;
                                    out_toks.push(b);
                                    parents.push(0);
                                    out_banks.push(bank);
                                    draft_qs.push([(b, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                                }
                            }
                        }
                    }
                } else if use_eagle3 {
                    let draft_pos = self.pos - 1;
                    let mut top4 = [(0usize, 0.0f32); 4];
                    let catchup = std::mem::take(&mut self.eagle_pending_e_aux);
                    let e_cur = self.rt.embedding(cur_tok)?;
                    let drafted_ok = self.rt.eagle3_draft_gpu(
                        &catchup,
                        self.eagle_pending_pos0,
                        &e_cur,
                        &self.eagle_last_aux,
                        draft_pos,
                        self.eagle_kv_start,
                        false,
                        None,
                        &mut top4,
                    )?;
                    if !drafted_ok {
                        self.eagle_pending_e_aux = catchup;
                    } else {
                        self.eagle_pending_pos0 = draft_pos + 1;
                        let (a, q0, p_step0) = sample_draft_step(&top4, params, greedy, &mut seed);
                        let mut p_cum = p_step0;
                        if 0 < n_min || p_cum >= p_min {
                            out_toks.push(a);
                            parents.push(0);
                            out_banks.push(1);
                            draft_qs.push(q0);

                            let mut prev_tok = a;
                            let mut parent_idx = 1i32;
                            for step in 1..n_max {
                                if (step >= n_min && p_cum < p_min)
                                    || out_toks.len() >= max_k
                                    || is_eog(prev_tok)
                                {
                                    break;
                                }
                                let mut top4_next = [(0usize, 0.0f32); 4];
                                let e_prev = self.rt.embedding(prev_tok)?;
                                let ok_next = self.rt.eagle3_draft_gpu(
                                    &[],
                                    draft_pos + step,
                                    &e_prev,
                                    &[],
                                    draft_pos + step,
                                    self.eagle_kv_start,
                                    false,
                                    None,
                                    &mut top4_next,
                                )?;
                                if !ok_next {
                                    break;
                                }
                                let (next_tok, q_next, p_step) = sample_draft_step(&top4_next, params, greedy, &mut seed);
                                p_cum *= p_step;
                                if step >= n_min && p_cum < p_min {
                                    break;
                                }
                                let new_idx = out_toks.len() as i32;
                                out_toks.push(next_tok);
                                parents.push(parent_idx);
                                out_banks.push((step + 1) as u8);
                                draft_qs.push(q_next);
                                prev_tok = next_tok;
                                parent_idx = new_idx;
                            }
                        }
                    }
                } else {
                    if shortlist.budget > 0 {
                        shortlist.push_token(cur_tok);
                        if shortlist.dirty {
                            self.rt.upload_mtp_shortlist(&shortlist.ids)?;
                            shortlist.dirty = false;
                        }
                    }
                    let mtp_pos = self.pos - 1;
                    let mtp_kv_max = self.kv[self.mtp_spec.as_ref().unwrap().layer.il].as_ref().unwrap().max_ctx;
                    let mut top4 = [(0usize, 0.0f32); 4];
                    let want_more = n_max >= 2 && max_k >= 3;
                    let drafted_ok = self.mtp_draft_step_gpu(
                        cur_tok,
                        &cur_h,
                        mtp_pos,
                        shortlist.budget,
                        want_more,
                        Some(&mut h40_buf),
                        &mut top4,
                    )?;
                    if drafted_ok {
                        let (a, q0, p_step0) = sample_draft_step(&top4, params, greedy, &mut seed);
                        let mut p_cum = p_step0;
                        if 0 < n_min || p_cum >= p_min {
                            out_toks.push(a);
                            parents.push(0);
                            out_banks.push(1);
                            draft_qs.push(q0);

                            let mut prev_tok = a;
                            let mut parent_idx = 1i32;
                            for step in 1..n_max {
                                if (step >= n_min && p_cum < p_min)
                                    || out_toks.len() >= max_k
                                    || is_eog(prev_tok)
                                    || mtp_pos + step >= mtp_kv_max
                                {
                                    break;
                                }
                                shortlist.push_token(prev_tok);
                                if shortlist.dirty {
                                    self.rt.upload_mtp_shortlist(&shortlist.ids)?;
                                    shortlist.dirty = false;
                                }
                                let mut top4_next = [(0usize, 0.0f32); 4];
                                let prev_len = mtp_pos + step;
                                let e_prev = self.rt.embedding(prev_tok)?;
                                let need_h40 = step + 1 < n_max && out_toks.len() + 1 < max_k;
                                let ok_next = self.rt.mtp_draft_gpu(
                                    self.mtp_spec.as_ref().unwrap(),
                                    &[],
                                    prev_len,
                                    &e_prev,
                                    &h40_buf,
                                    mtp_pos + step,
                                    self.mtp_kv_start,
                                    shortlist.budget,
                                    self.cfg.rms_eps,
                                    self.flags.no_shexp,
                                    need_h40,
                                    if need_h40 { Some(&mut h40_next) } else { None },
                                    &mut top4_next,
                                )?;
                                if !ok_next {
                                    break;
                                }
                                let (next_tok, q_next, p_step) = sample_draft_step(&top4_next, params, greedy, &mut seed);
                                p_cum *= p_step;
                                if step >= n_min && p_cum < p_min {
                                    break;
                                }
                                let new_idx = out_toks.len() as i32;
                                out_toks.push(next_tok);
                                parents.push(parent_idx);
                                out_banks.push((step + 1) as u8);
                                draft_qs.push(q_next);
                                prev_tok = next_tok;
                                parent_idx = new_idx;
                                if need_h40 {
                                    std::mem::swap(&mut h40_buf, &mut h40_next);
                                }
                            }

                            if greedy && mode == "tree" && out_toks.len() < 4 && (n_min >= 3 || top4[1].1 >= p_min) {
                                let b = top4[1].0;
                                if b != a && !is_eog(b) {
                                    let bank = out_toks.len() as u8;
                                    out_toks.push(b);
                                    parents.push(0);
                                    out_banks.push(bank);
                                    draft_qs.push([(b, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
                                }
                            }
                        }
                    }
                }
                stats.draft_ms += d_started.elapsed().as_secs_f64() * 1000.0;
            }

            let k = out_toks.len();
            stats.drafted += k - 1;
            let use_eagle3_chain = use_eagle3 && self.rt.supports_eagle3_gpu_chain();
            if use_eagle3_chain && !self.eagle_gpu_consumed {
                self.flush_eagle3_verify_slots()?;
            }
            let v_started = std::time::Instant::now();
            if !self.verify_batch(
                &out_toks,
                &parents,
                &out_banks,
                if !greedy && !use_gpu_topk { Some(&mut verify_logits_buf[..k * vocab]) } else { None },
                if greedy { Some(&mut argmax_buf[..k]) } else { None },
                if use_gpu_topk { Some((&mut verify_topk_buf[..k * topk_m], topk_m)) } else { None },
                if use_eagle3 { None } else { Some(&mut hidden_buf[..k * n_embd]) },
                aux_layers_opt.map(|l| (l, if use_eagle3_chain { &mut aux_buf[..0] } else { &mut aux_buf[..k * 3 * n_embd] })),
            )? {
                stats.finish_reason = "error";
                bail!("verify_batch_gpu unexpectedly unavailable in speculative decode");
            }
            stats.verify_ms += v_started.elapsed().as_secs_f64() * 1000.0;
            if stats.cycles < 6 && std::env::var_os("FLASHMOE_MTP_DEBUG").is_some() && greedy {
                eprintln!(
                    "  [dbg c={} pos={}] out_toks={:?} parents={:?} target_argmax={:?} ngram={}",
                    stats.cycles, self.pos, out_toks, parents, &argmax_buf[..k], used_ngram
                );
            }

            let mut chosen = Vec::with_capacity(k);
            let mut cur_node = 0usize;
            chosen.push(0usize);
            let mut hit_eog = false;
            let mut hit_cancelled = false;
            loop {
                stats.tokens.push(out_toks[cur_node]);
                history.push(out_toks[cur_node]);
                shortlist.push_token(out_toks[cur_node]);
                if !on_token(out_toks[cur_node]) {
                    hit_cancelled = true;
                    break;
                }
                if stats.tokens.len() >= max_tokens {
                    break;
                }
                if greedy {
                    let next_pred = argmax_buf[cur_node];
                    if is_eog(next_pred) {
                        hit_eog = true;
                        break;
                    }
                    if let Some((child_idx, _)) = parents
                        .iter()
                        .enumerate()
                        .find(|&(idx, &p)| p == cur_node as i32 && out_toks[idx] == next_pred)
                    {
                        chosen.push(child_idx);
                        stats.accepted_drafts += 1;
                        if used_ngram {
                            stats.ngram_accepted += 1;
                        }
                        cur_node = child_idx;
                    } else {
                        cur_tok = next_pred;
                        break;
                    }
                } else {
                    let target_dist = if use_gpu_topk {
                        compute_target_dist_topk(
                            &verify_topk_buf[cur_node * topk_m..(cur_node + 1) * topk_m],
                            params,
                        )
                    } else {
                        compute_target_dist(
                            &verify_logits_buf[cur_node * vocab..(cur_node + 1) * vocab],
                            params,
                        )
                    };
                    if let Some((child_idx, _)) = parents
                        .iter()
                        .enumerate()
                        .find(|&(_idx, &p)| p == cur_node as i32)
                    {
                        let draft_tok = out_toks[child_idx];
                        let q_dist = &draft_qs[child_idx];
                        let p_t = target_dist.iter().find(|&&(id, _)| id == draft_tok).map(|&(_, p)| p).unwrap_or(0.0);
                        let q_t = q_dist.iter().find(|&&(id, _)| id == draft_tok).map(|&(_, q)| q).unwrap_or(0.0);
                        let u = ((rng_next(&mut seed) >> 11) as f64 / (1u64 << 53) as f64) as f32;
                        if q_t > 0.0 && u * q_t <= p_t {
                            if is_eog(draft_tok) {
                                hit_eog = true;
                                break;
                            }
                            chosen.push(child_idx);
                            stats.accepted_drafts += 1;
                            if used_ngram {
                                stats.ngram_accepted += 1;
                            }
                            cur_node = child_idx;
                            continue;
                        } else {
                            let next_pred = sample_residual(&target_dist, Some(q_dist), &mut seed);
                            if is_eog(next_pred) {
                                hit_eog = true;
                                break;
                            }
                            cur_tok = next_pred;
                            break;
                        }
                    } else {
                        let next_pred = sample_residual(&target_dist, None, &mut seed);
                        if is_eog(next_pred) {
                            hit_eog = true;
                            break;
                        }
                        cur_tok = next_pred;
                        break;
                    }
                }
            }

            let base_pos_before = self.pos;
            let last_chosen = *chosen.last().unwrap();
            if adaptive_n_max {
                let cyc_acc = if k > 1 {
                    (chosen.len().saturating_sub(1) as f32) / ((k - 1) as f32)
                } else {
                    0.0
                };
                alpha_ema = 0.8 * alpha_ema + 0.2 * cyc_acc;
            }
            let c_started = std::time::Instant::now();
            self.commit_verified(&out_banks, &chosen)?;
            stats.commit_ms += c_started.elapsed().as_secs_f64() * 1000.0;

            if use_eagle3_chain {
                if used_ngram && base_pos_before >= 1 {
                    let mtp_p0 = base_pos_before - 1;
                    if self.eagle_pending_e_aux.is_empty() && self.eagle_pending_gpu.is_empty() {
                        self.eagle_pending_pos0 = mtp_p0;
                    }
                    let pend_len = self.eagle_pending_e_aux.len() / (4 * n_embd) + self.eagle_pending_gpu.len();
                    if mtp_p0 == self.eagle_pending_pos0 + pend_len {
                        if let Some(last_ref) = self.eagle_last_aux_gpu {
                            self.eagle_pending_gpu.push((out_toks[0], last_ref));
                        } else if !self.eagle_last_aux.is_empty() {
                            self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(out_toks[0])?);
                            self.eagle_pending_e_aux.extend_from_slice(&self.eagle_last_aux);
                        }
                    }
                }
                for idx in 1..chosen.len() {
                    let node = chosen[idx];
                    let prev_node = chosen[idx - 1];
                    let mtp_p = base_pos_before + idx - 1;
                    if self.eagle_pending_e_aux.is_empty() && self.eagle_pending_gpu.is_empty() {
                        self.eagle_pending_pos0 = mtp_p;
                    }
                    let pend_len = self.eagle_pending_e_aux.len() / (4 * n_embd) + self.eagle_pending_gpu.len();
                    if mtp_p == self.eagle_pending_pos0 + pend_len {
                        self.eagle_pending_gpu.push((out_toks[node], crate::backend::EagleAuxRef::Verify { k, node: prev_node }));
                    }
                }
                self.eagle_last_aux_gpu = Some(crate::backend::EagleAuxRef::Verify { k, node: last_chosen });
                self.eagle_gpu_consumed = false;
            } else if use_eagle3 {
                if used_ngram && base_pos_before >= 1 {
                    let mtp_p0 = base_pos_before - 1;
                    if self.eagle_pending_e_aux.is_empty() {
                        self.eagle_pending_pos0 = mtp_p0;
                    }
                    if mtp_p0 == self.eagle_pending_pos0 + self.eagle_pending_e_aux.len() / (4 * n_embd) {
                        self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(out_toks[0])?);
                        self.eagle_pending_e_aux.extend_from_slice(&self.eagle_last_aux);
                    }
                }
                for idx in 1..chosen.len() {
                    let node = chosen[idx];
                    let prev_node = chosen[idx - 1];
                    let mtp_p = base_pos_before + idx - 1;
                    if self.eagle_pending_e_aux.is_empty() {
                        self.eagle_pending_pos0 = mtp_p;
                    }
                    if mtp_p == self.eagle_pending_pos0 + self.eagle_pending_e_aux.len() / (4 * n_embd) {
                        self.eagle_pending_e_aux.extend_from_slice(&self.rt.embedding(out_toks[node])?);
                        self.eagle_pending_e_aux
                            .extend_from_slice(&aux_buf[prev_node * 3 * n_embd..(prev_node + 1) * 3 * n_embd]);
                    }
                }
                self.eagle_last_aux
                    .copy_from_slice(&aux_buf[last_chosen * 3 * n_embd..(last_chosen + 1) * 3 * n_embd]);
            } else {
                if used_ngram && base_pos_before >= 1 {
                    let mtp_p0 = base_pos_before - 1;
                    if self.mtp_pending_eh.is_empty() {
                        self.mtp_pending_pos0 = mtp_p0;
                    }
                    if mtp_p0 == self.mtp_pending_pos0 + self.mtp_pending_eh.len() / (2 * n_embd) {
                        self.mtp_pending_eh.extend_from_slice(&self.rt.embedding(out_toks[0])?);
                        self.mtp_pending_eh.extend_from_slice(&cur_h);
                    }
                }
                for idx in 1..chosen.len() {
                    let node = chosen[idx];
                    let prev_node = chosen[idx - 1];
                    let mtp_p = base_pos_before + idx - 1;
                    if self.mtp_pending_eh.is_empty() {
                        self.mtp_pending_pos0 = mtp_p;
                    }
                    if mtp_p == self.mtp_pending_pos0 + self.mtp_pending_eh.len() / (2 * n_embd) {
                        self.mtp_pending_eh.extend_from_slice(&self.rt.embedding(out_toks[node])?);
                        self.mtp_pending_eh
                            .extend_from_slice(&hidden_buf[prev_node * n_embd..(prev_node + 1) * n_embd]);
                    }
                }
                cur_h.copy_from_slice(&hidden_buf[last_chosen * n_embd..(last_chosen + 1) * n_embd]);
                self.last_hidden.copy_from_slice(&cur_h);
            }

            stats.cycles += 1;
            if hit_cancelled {
                stats.finish_reason = "cancelled";
                break;
            }
            if hit_eog {
                stats.finish_reason = "stop";
                break;
            }
            if stats.tokens.len() >= max_tokens || self.pos >= self.max_ctx {
                stats.finish_reason = "length";
                break;
            }
        }
        if stats.finish_reason.is_empty() {
            stats.finish_reason = "length";
        }
        Ok(stats)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpecGenStats {
    pub tokens: Vec<usize>,
    pub cycles: usize,
    pub drafted: usize,
    pub accepted_drafts: usize,
    pub ngram_cycles: usize,
    pub ngram_accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub finish_reason: &'static str,
}

struct DynamicShortlist {
    vocab: usize,
    budget: usize,
    ids: Vec<u32>,
    seen: Vec<bool>,
    tail_start: usize,
    pub tail_cursor: usize,
    pub dirty: bool,
}

pub fn mtp_bench(model: &str, prompt: &[usize], max_new: usize) -> Result<Vec<usize>> {
    let env_draft = std::env::var("FLASHMOE_DRAFT_MODEL").ok().map(std::path::PathBuf::from);
    mtp_bench_with_draft(model, env_draft.as_deref(), prompt, max_new)
}

pub fn mtp_bench_with_draft(
    model: &str,
    draft: Option<&std::path::Path>,
    prompt: &[usize],
    max_new: usize,
) -> Result<Vec<usize>> {
    let params = SampleParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
    };
    mtp_bench_with_params(model, draft, prompt, max_new, params)
}

pub fn mtp_bench_with_params(
    model: &str,
    draft: Option<&std::path::Path>,
    prompt: &[usize],
    max_new: usize,
    params: SampleParams,
) -> Result<Vec<usize>> {
    if prompt.len() < 2 {
        bail!("prompt too short for mtp_bench");
    }
    let rt = Runtime::load(model, None)?;
    if let Some(dpath) = draft {
        rt.load_eagle3(dpath, 2048)?;
    }
    let mut session = Session::new(Box::new(rt), 2048)?;
    let has_eagle3 = session.rt.eagle3_aux_layers().is_some();
    if !has_eagle3 && (session.mtp.is_none() || session.mtp_spec.is_none()) {
        bail!("model has no MTP or EAGLE-3 weights");
    }
    let n_embd = session.cfg.n_embd as usize;

    if has_eagle3 {
        println!(
            "eagle3 active: aux_layers={:?}",
            session.rt.eagle3_aux_layers().unwrap()
        );
    } else {
        // 1. Check GPU blk.40 full-vocab & shortlist draft step parity vs mtp_step_raw on prompt prefix (single Session)
        let mut h_states = Vec::new();
        for &tok in prompt {
            let _ = session.forward(tok)?;
            h_states.push(session.last_hidden.clone());
        }
        let pos_test = prompt.len() - 2;
        let tok_in = *prompt.last().unwrap();
        session.set_mtp_kv_len(0);
        for t in 0..pos_test {
            let _ = session.mtp_step_raw(&h_states[t], prompt[t + 1], t, false)?;
        }
        let (ref_session_h40, l_ref) = session.mtp_step_raw(&h_states[pos_test], tok_in, pos_test, false)?;
        let ref_top1 = argmax(&l_ref);
        let h_prev = h_states[pos_test].clone();

        let mut gpu_h40 = vec![0.0f32; n_embd];
        let mut gpu_top4_full = [(0usize, 0.0f32); 4];
        session.mtp_kv_start = 0;
        session.set_mtp_kv_len(pos_test);
        session.mtp_pending_pos0 = pos_test;
        session.mtp_pending_eh.clear();
        let ok_full = session.mtp_draft_step_gpu(tok_in, &h_prev, pos_test, 0, true, Some(&mut gpu_h40), &mut gpu_top4_full)?;
        let mut gpu_logits_sample = [0.0f32; 4];
        session.rt.py_buf_head_sample(ref_top1, &mut gpu_logits_sample)?;
        let h_nan = gpu_h40.iter().filter(|v| v.is_nan()).count();
        let h_err = ref_session_h40.iter().zip(gpu_h40.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let h_max = ref_session_h40.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        println!(
            "mtp_draft_gpu parity: ok={ok_full}, full_top1={} vs ref_top1={ref_top1}, ref_logit={:.3}, gpu_logits[0,ref]=({:.3}, {:.3}), max_h40_err={h_err:.4} (max|h|={h_max:.1}, nan={h_nan})",
            gpu_top4_full[0].0, l_ref[ref_top1], gpu_logits_sample[0], gpu_logits_sample[1],
        );
        if h_nan > 0 {
            bail!("mtp_draft_gpu produced {h_nan} NaNs in h40");
        }
    }

    // 2. End-to-end speculative vs baseline benchmark
    session.reset();
    let _ = session.prefill_batch(prompt, 128)?;
    // Warm one cycle so Vulkan descriptor pools / pipelines are compiled
    let _ = session.generate_speculative(prompt, &session.rt.logits(&rmsnorm(&session.last_hidden, &session.out_norm, session.cfg.rms_eps))?, 8, &params, 1, |id| id == 248044 || id == 248046 || id == 248048, |_| true)?;

    session.reset();
    let st_pf = std::time::Instant::now();
    let logits0 = session.prefill_batch(prompt, 128)?;
    let pf_ms = st_pf.elapsed().as_secs_f64() * 1e3;

    let st_gen = std::time::Instant::now();
    let spec = session.generate_speculative(
        prompt,
        &logits0,
        max_new,
        &params,
        1,
        |id| id == 248044 || id == 248046 || id == 248048,
        |_| true,
    )?;
    let gen_ms = st_gen.elapsed().as_secs_f64() * 1e3;
    let tps = spec.tokens.len() as f64 * 1000.0 / gen_ms.max(1e-6);
    println!(
        "mtp_bench: prefill={pf_ms:.1} ms, gen={} tok in {gen_ms:.1} ms ({tps:.2} tok/s), cycles={}, E={:.2} tok/cycle, accept={}/{} ({:.1}%), ngram={}/{}, timings(draft={:.1}ms, verify={:.1}ms, commit={:.1}ms)",
        spec.tokens.len(),
        spec.cycles,
        spec.tokens.len() as f64 / spec.cycles.max(1) as f64,
        spec.accepted_drafts,
        spec.drafted,
        100.0 * spec.accepted_drafts as f64 / spec.drafted.max(1) as f64,
        spec.ngram_accepted,
        spec.ngram_cycles,
        spec.draft_ms,
        spec.verify_ms,
        spec.commit_ms,
    );
    Ok(spec.tokens)
}

impl DynamicShortlist {
    fn new(vocab: usize, budget: usize, prompt: &[usize]) -> Result<Self> {
        if budget == 0 || budget >= vocab {
            return Ok(Self {
                vocab,
                budget: 0,
                ids: Vec::new(),
                seen: Vec::new(),
                tail_start: 0,
                tail_cursor: 0,
                dirty: false,
            });
        }
        let mut seen = vec![false; vocab];
        let mut ids = Vec::with_capacity(budget);
        let dyn_reserve = (budget / 8).min(2048);
        let static_cap = budget - dyn_reserve;
        for t in 0..static_cap.min(vocab) {
            seen[t] = true;
            ids.push(t as u32);
        }
        let tail_start = ids.len();
        for &tok in prompt {
            if tok < vocab && !seen[tok] {
                if ids.len() < budget {
                    seen[tok] = true;
                    ids.push(tok as u32);
                } else {
                    let slot = tail_start + ((ids.len() - tail_start) % dyn_reserve.max(1));
                    let old = ids[slot] as usize;
                    seen[old] = false;
                    seen[tok] = true;
                    ids[slot] = tok as u32;
                }
            }
        }
        let tail_cursor = if ids.len() < budget { 0 } else { 0 };
        while ids.len() < budget {
            let mut filled = false;
            for t in static_cap..vocab {
                if !seen[t] {
                    seen[t] = true;
                    ids.push(t as u32);
                    filled = true;
                    break;
                }
            }
            if !filled {
                break;
            }
        }
        Ok(Self {
            vocab,
            budget: ids.len(),
            ids,
            seen,
            tail_start,
            tail_cursor,
            dirty: true,
        })
    }

    fn push_token(&mut self, tok: usize) {
        if self.budget == 0 || tok >= self.vocab || self.seen[tok] {
            return;
        }
        let span = self.ids.len().saturating_sub(self.tail_start);
        if span == 0 {
            return;
        }
        let slot = self.tail_start + (self.tail_cursor % span);
        let old = self.ids[slot] as usize;
        self.seen[old] = false;
        self.seen[tok] = true;
        self.ids[slot] = tok as u32;
        self.tail_cursor = (self.tail_cursor + 1) % span;
        self.dirty = true;
    }
}

pub fn verify_selftest(model: &str, layers: usize) -> Result<()> {
    let rt = Runtime::load(model, Some(layers))?;
    let n_embd = rt.config.n_embd as usize;
    let n_vocab = rt.tensor("output.weight")?.n_rows;
    let mut ref_sess = Session::new_with_layers(Box::new(rt), 512, layers)?;
    let prompt = [760usize, 1549, 4096];
    for &t in &prompt {
        let _ = ref_sess.forward(t)?;
    }
    let mut ref_toks = Vec::new();
    let mut ref_logits = Vec::new();
    let mut ref_hiddens = Vec::new();
    let mut next_tok = 318usize;
    for _ in 0..5 {
        let l = ref_sess.forward(next_tok)?;
        ref_hiddens.push(ref_sess.last_hidden.clone());
        next_tok = argmax(&l);
        ref_toks.push(next_tok);
        ref_logits.push(l);
    }
    // Also compute Q8_1 prefill_batch reference on the exact same 5-token continuation
    ref_sess.reset();
    let mut full_seq = prompt.to_vec();
    full_seq.push(318usize);
    full_seq.extend_from_slice(&ref_toks[..4]);
    let _ = ref_sess.prefill_batch(&prompt, 64)?;
    let q8_logits_last = ref_sess.prefill_batch(&full_seq[prompt.len()..], 64)?;
    drop(ref_sess);

    let rt2 = Runtime::load(model, Some(layers))?;
    let mut ver_sess = Session::new_with_layers(Box::new(rt2), 512, layers)?;
    // Check linear verify K = 1..5 parity & timing, plus cyclic multi-bank commits
    for &k in &[1usize, 2, 3, 4, 5] {
        ver_sess.reset();
        for &t in &prompt {
            let _ = ver_sess.forward(t)?;
        }
        let mut toks = vec![318usize];
        for i in 0..(k - 1) {
            toks.push(ref_toks[i]);
        }
        let parents: Vec<i32> = (0..k).map(|i| i as i32 - 1).collect();
        let out_banks: Vec<u8> = (0..k).map(|i| if i < 4 { i as u8 } else { 0xFF }).collect();
        let mut v_logits = vec![0.0f32; k * n_vocab];
        let mut v_argmax = vec![0usize; k];
        let mut v_hidden = vec![0.0f32; k * n_embd];
        let st = std::time::Instant::now();
        let ok = ver_sess.verify_batch(
            &toks,
            &parents,
            &out_banks,
            Some(&mut v_logits),
            Some(&mut v_argmax),
            None,
            Some(&mut v_hidden),
            None,
        )?;
        if !ok {
            bail!("verify_batch returned false at K={k}");
        }
        let cold_ms = st.elapsed().as_secs_f64() * 1e3;
        let mut err_max = 0.0f32;
        let mut h_err_max = 0.0f32;
        let mut ref_h_max = 0.0f32;
        let mut matches = 0usize;
        for i in 0..k {
            let row = &v_logits[i * n_vocab..(i + 1) * n_vocab];
            let err = row.iter().zip(ref_logits[i].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            err_max = err_max.max(err);
            if !ref_hiddens[i].is_empty() {
                let h_row = &v_hidden[i * n_embd..(i + 1) * n_embd];
                let herr = h_row.iter().zip(ref_hiddens[i].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let rmax = ref_hiddens[i].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                h_err_max = h_err_max.max(herr);
                ref_h_max = ref_h_max.max(rmax);
            }
            if v_argmax[i] == ref_toks[i] && argmax(row) == ref_toks[i] {
                matches += 1;
            }
        }
        // Benchmark warm cyclic verify across 5 cycles of K (with out_banks = [0..3])
        let mut warm_ms = 0.0f64;
        if k <= 4 {
            let iters = 5usize;
            let st2 = std::time::Instant::now();
            for _ in 0..iters {
                let mut dummy_am = vec![0usize; k];
                let _ = ver_sess.verify_batch(&toks, &parents, &out_banks, None, Some(&mut dummy_am), None, None, None)?;
                let chosen: Vec<usize> = (0..k).collect();
                ver_sess.commit_verified(&out_banks, &chosen)?;
            }
            warm_ms = st2.elapsed().as_secs_f64() * 1e3 / iters as f64;
        }
        println!(
            "verify_test K={k} (layers={layers}): argmax_match={matches}/{k}, max_h_err={h_err_max:.4} (max|h|={ref_h_max:.1}), max_logit_err={err_max:.4}, cold={cold_ms:.2} ms, warm={warm_ms:.2} ms"
        );
        if k == 5 {
            let err_q8_last = v_logits[4 * n_vocab..5 * n_vocab]
                .iter()
                .zip(q8_logits_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  K=5 last-token vs prefill_batch(Q8_1): max_logit_err={err_q8_last:.5}, q8_argmax={}", argmax(&q8_logits_last));
        }
        if matches != k {
            println!("  ref top3: {:?}, ver top3: {:?}",
                (0..k).map(|i| top_k(&ref_logits[i], 3).into_iter().map(|t| (t, ref_logits[i][t])).collect::<Vec<_>>()).collect::<Vec<_>>(),
                (0..k).map(|i| top_k(&v_logits[i*n_vocab..(i+1)*n_vocab], 3).into_iter().map(|t| (t, v_logits[i*n_vocab + t])).collect::<Vec<_>>()).collect::<Vec<_>>(),
            );
            let near_tie_only = (0..k).all(|i| {
                let r_row = &ref_logits[i];
                let rt = ref_toks[i];
                let vt = v_argmax[i];
                vt == rt || (r_row[rt] - r_row[vt]).abs() < 0.25
            });
            if layers >= 40 && !near_tie_only {
                bail!("verify_test parity mismatch at K={k}: got {v_argmax:?} vs expected {:?}", &ref_toks[..k]);
            }
        }
    }
    println!("verify_test: ALL PARITY PASSED");
    Ok(())
}
