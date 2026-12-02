//! Dedicated model thread.
//!
//! Vulkan objects are created and used on this thread only.  Requests arrive
//! over a channel and tokens stream back through a Tokio channel, so the
//! Axum handlers never touch Vulkan state directly.

use anyhow::{Context, Result};
use flashmoe_core::aced::{sample_top_k, AcedModel, AcedSession};
use flashmoe_core::aced_gpu::AcedGpuSession;
use flashmoe_core::forward::{SampleParams, Session};
use flashmoe_core::runtime::Runtime;
use flashmoe_core::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::prompt_cache::{
    PromptCache, DEFAULT_DISK_BUDGET_BYTES, DEFAULT_RAM_BUDGET_BYTES,
};

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: Vec<u32>,
    pub checkpoint_hints: Vec<usize>,
    pub max_tokens: usize,
    pub params: SampleParams,
    pub seed: u64,
    pub events: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    Token {
        id: u32,
        text: String,
    },
    Done(GenStats),
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: String,
}

impl GenStats {
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.completion_tokens as f64 * 1000.0 / self.decode_ms
        } else {
            0.0
        }
    }

    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            self.prompt_tokens as f64 * 1000.0 / self.prefill_ms
        } else {
            0.0
        }
    }
}

enum Command {
    Generate(GenerateRequest),
    Shutdown,
}

pub struct EngineHandle {
    pub model_id: String,
    pub path: PathBuf,
    pub is_aced: bool,
    tx: Sender<Command>,
    join: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone)]
pub struct EngineClient {
    pub model_id: String,
    pub is_aced: bool,
    tx: Sender<Command>,
    cancel: Arc<AtomicBool>,
}

impl EngineClient {
    pub fn generate(&self, request: GenerateRequest) -> Result<()> {
        self.tx
            .send(Command::Generate(request))
            .map_err(|_| anyhow::anyhow!("engine thread is gone"))
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl EngineHandle {
    /// Start a model thread and wait until the weights are resident.
    pub fn spawn(
        model_id: String,
        path: PathBuf,
        ctx: usize,
        tokenizer: Arc<Tokenizer>,
    ) -> Result<Self> {
        let is_aced = flashmoe_core::gguf::GgufFile::open(&path)
            .ok()
            .and_then(|f| f.get_str("general.architecture").map(|s| s.eq_ignore_ascii_case("aced")))
            .unwrap_or(false);
        let (tx, rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let thread_cancel = cancel.clone();
        let thread_path = path.clone();
        let join = std::thread::Builder::new()
            .name("flashmoe-engine".into())
            .stack_size(8 << 20)
            .spawn(move || {
                if is_aced {
                    run_aced_engine(
                        thread_path,
                        ctx,
                        tokenizer,
                        rx,
                        thread_cancel,
                        ready_tx,
                    );
                } else {
                    run_engine(
                        thread_path,
                        ctx,
                        tokenizer,
                        rx,
                        thread_cancel,
                        ready_tx,
                    );
                }
            })
            .context("spawn engine thread")?;

        match ready_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(Ok(())) => Ok(Self {
                model_id,
                path,
                is_aced,
                tx,
                join: Some(join),
                cancel,
            }),
            Ok(Err(error)) => {
                let _ = join.join();
                Err(anyhow::anyhow!("{error}"))
            }
            Err(_) => {
                cancel.store(true, Ordering::Relaxed);
                let _ = tx.send(Command::Shutdown);
                Err(anyhow::anyhow!("engine load timed out"))
            }
        }
    }

    pub fn client(&self) -> EngineClient {
        EngineClient {
            model_id: self.model_id.clone(),
            is_aced: self.is_aced,
            tx: self.tx.clone(),
            cancel: self.cancel.clone(),
        }
    }

    pub fn shutdown(mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _ = self.tx.send(Command::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _ = self.tx.send(Command::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

enum AcedBackend {
    Gpu(AcedGpuSession),
    Cpu(AcedSession),
}

impl AcedBackend {
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::Gpu(s) => s.reset(),
            Self::Cpu(s) => {
                s.reset();
                Ok(())
            }
        }
    }

    fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        match self {
            Self::Gpu(s) => s.prefill(tokens),
            Self::Cpu(s) => s.prefill(tokens),
        }
    }

    fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        match self {
            Self::Gpu(s) => s.step(token),
            Self::Cpu(s) => s.step(token),
        }
    }
}

fn run_aced_engine(
    path: PathBuf,
    ctx: usize,
    tokenizer: Arc<Tokenizer>,
    rx: Receiver<Command>,
    cancel: Arc<AtomicBool>,
    ready: Sender<std::result::Result<(), String>>,
) {
    let model = match AcedModel::open(&path) {
        Ok(m) => m,
        Err(error) => {
            let _ = ready.send(Err(format!("{error:#}")));
            return;
        }
    };
    let mut backend = match AcedGpuSession::new_with_max_ctx(model, ctx) {
        Ok(gpu) => {
            tracing::info!("loaded ACED model on Vulkan GPU (ctx={ctx})");
            AcedBackend::Gpu(gpu)
        }
        Err(gpu_err) => {
            tracing::warn!("ACED Vulkan GPU unavailable ({gpu_err:#}), falling back to CPU");
            let cpu_model = match AcedModel::open(&path) {
                Ok(m) => m,
                Err(error) => {
                    let _ = ready.send(Err(format!("{error:#}")));
                    return;
                }
            };
            let sess = match AcedSession::new(cpu_model) {
                Ok(s) => s,
                Err(error) => {
                    let _ = ready.send(Err(format!("{error:#}")));
                    return;
                }
            };
            AcedBackend::Cpu(sess)
        }
    };

    let eos_id = tokenizer.eos.unwrap_or(0) as usize;
    let im_end_ids = tokenizer.encode("<|im_end|>");
    let im_end_id = if im_end_ids.len() == 1 { Some(im_end_ids[0] as usize) } else { None };
    let _ = ready.send(Ok(()));

    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Generate(req) => {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(err) = backend.reset() {
                    let _ = req.events.send(EngineEvent::Error(format!("aced reset: {err:#}")));
                    continue;
                }
                let max_prompt = ctx.saturating_sub(1).max(1);
                let prompt_slice = if req.prompt.len() > max_prompt {
                    &req.prompt[req.prompt.len() - max_prompt..]
                } else {
                    &req.prompt[..]
                };
                let prompt_usize: Vec<usize> = prompt_slice.iter().map(|&id| id as usize).collect();
                let mut stats = GenStats {
                    prompt_tokens: prompt_usize.len(),
                    ..Default::default()
                };
                let pf_t0 = Instant::now();
                let mut logits = match backend.prefill(&prompt_usize) {
                    Ok(l) => l,
                    Err(err) => {
                        let _ = req.events.send(EngineEvent::Error(format!("aced prefill: {err:#}")));
                        continue;
                    }
                };
                stats.prefill_ms = pf_t0.elapsed().as_secs_f64() * 1000.0;

                let mut rng = req.seed.max(1);
                let mut out_ids: Vec<u32> = Vec::with_capacity(req.max_tokens);
                let mut emitted_bytes = 0usize;
                let dec_t0 = Instant::now();
                let mut finish_reason = "length".to_string();

                for step_idx in 0..req.max_tokens {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = "cancelled".to_string();
                        break;
                    }
                    // Apply mild repetition penalty over last 64 generated tokens
                    let win_start = out_ids.len().saturating_sub(64);
                    for &prev_id in &out_ids[win_start..] {
                        let idx = prev_id as usize;
                        if idx < logits.len() {
                            if logits[idx] > 0.0 {
                                logits[idx] /= 1.12;
                            } else {
                                logits[idx] *= 1.12;
                            }
                        }
                    }
                    let next = sample_top_k(&logits, req.params.temperature, req.params.top_k, &mut rng);
                    if next == eos_id || im_end_id == Some(next) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    let next_u32 = next as u32;
                    out_ids.push(next_u32);
                    stats.completion_tokens += 1;

                    let decoded = tokenizer.decode_skip(&out_ids, false);
                    if decoded.len() > emitted_bytes && decoded.is_char_boundary(emitted_bytes) {
                        let piece = decoded[emitted_bytes..].to_string();
                        emitted_bytes = decoded.len();
                        let _ = req.events.send(EngineEvent::Token { id: next_u32, text: piece });
                    }

                    if step_idx + 1 < req.max_tokens {
                        match backend.step(next) {
                            Ok(l) => logits = l,
                            Err(err) => {
                                let _ = req.events.send(EngineEvent::Error(format!("aced step: {err:#}")));
                                finish_reason = "error".to_string();
                                break;
                            }
                        }
                    }
                }
                stats.decode_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
                stats.finish_reason = finish_reason;
                let _ = req.events.send(EngineEvent::Done(stats));
            }
        }
    }
}

fn run_engine(
    path: PathBuf,
    ctx: usize,
    tokenizer: Arc<Tokenizer>,
    rx: Receiver<Command>,
    cancel: Arc<AtomicBool>,
    ready: Sender<std::result::Result<(), String>>,
) {
    let eagle3_path = std::env::var("FLASHMOE_DRAFT_MODEL")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            path.parent().and_then(|p| {
                [
                    "DSpine/Qwen3.5-35B-A3B-Eagle3-64k-25m-q4_0.gguf",
                    "DSpine/Qwen3.5-35B-A3B-Eagle3-64k-q4_0.gguf",
                    "DSpine/Qwen3.5-35B-A3B-Eagle3.gguf",
                ]
                .into_iter()
                .map(|rel| p.join(rel))
                .find(|cand| cand.is_file())
            })
        });
    let max_load_layers = if eagle3_path.is_some() {
        flashmoe_core::gguf::GgufFile::open(&path)
            .ok()
            .and_then(|f| flashmoe_core::model::QwenConfig::parse(&f).ok())
            .filter(|c| c.nextn_layers > 0 && c.n_layer > c.nextn_layers)
            .map(|c| (c.n_layer - c.nextn_layers) as usize)
    } else {
        None
    };
    let runtime = match Runtime::load(&path.to_string_lossy(), max_load_layers) {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(format!("{error:#}")));
            return;
        }
    };
    let model_file_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let eagle_tag = eagle3_path
        .as_ref()
        .map(|p| {
            let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            format!("{}:{len}", p.display())
        })
        .unwrap_or_else(|| "none".to_string());
    let model_key = format!("{}:{model_file_len}:{ctx}:{eagle_tag}", path.display());

    if let Some(dpath) = eagle3_path {
        if runtime.config.n_embd == 2048 && runtime.config.n_layer >= 40 {
            let draft_ctx = std::env::var("FLASHMOE_EAGLE3_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(ctx)
                .min(ctx);
            if let Err(err) = runtime.load_eagle3(&dpath, draft_ctx) {
                tracing::warn!("failed to load EAGLE-3 drafter {}: {err:#}", dpath.display());
            }
        }
    }
    let mut session = match Session::new(Box::new(runtime), ctx) {
        Ok(session) => session,
        Err(error) => {
            let _ = ready.send(Err(format!("{error:#}")));
            return;
        }
    };
    if let Err(error) = session.rt.integrity_check() {
        let _ = ready.send(Err(format!("weight integrity check: {error:#}")));
        return;
    }

    let ram_budget = std::env::var("FLASHMOE_CACHE_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_RAM_BUDGET_BYTES);
    let disk_budget = std::env::var("FLASHMOE_CACHE_DISK_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|gb| gb.saturating_mul(1024 * 1024 * 1024))
        .unwrap_or(DEFAULT_DISK_BUDGET_BYTES);
    let cache_dir = std::env::var("FLASHMOE_CACHE_DIR").ok().map(PathBuf::from);
    let mut prompt_cache = match PromptCache::open(&model_key, cache_dir, ram_budget, disk_budget) {
        Ok(c) => Some(c),
        Err(err) => {
            tracing::warn!("prompt cache disabled: {err:#}");
            None
        }
    };

    let _ = ready.send(Ok(()));

    let mut live = LiveState::default();
    while let Ok(command) = rx.recv() {
        match command {
            Command::Shutdown => break,
            Command::Generate(request) => {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(error) = generate(
                    &mut session,
                    &tokenizer,
                    request,
                    &cancel,
                    &mut live,
                    prompt_cache.as_mut(),
                ) {
                    tracing::warn!("generation failed: {error:#}");
                }
            }
        }
    }
    if let Some(cache) = prompt_cache.as_mut() {
        save_live_tail(&mut session, &mut live, cache, 64);
    }
}

#[derive(Default)]
struct LiveState {
    tokens: Vec<u32>,
    last_ckpt_len: usize,
}

fn save_live_tail(
    session: &mut Session,
    live: &mut LiveState,
    cache: &mut PromptCache,
    min_delta: usize,
) {
    if live.tokens.is_empty() || session.pos != live.tokens.len() {
        return;
    }
    let parent_len = cache
        .find_parent_len_for_insert(&live.tokens)
        .min(live.last_ckpt_len);
    if live.tokens.len() < parent_len + min_delta {
        return;
    }
    let kv_edge = if live.tokens.len() > parent_len {
        match session.export_kv_edge(parent_len, live.tokens.len()) {
            Ok(edge) => Some(edge),
            Err(err) => {
                tracing::debug!("skip cache kv export [{parent_len}..{}]: {err:#}", live.tokens.len());
                return;
            }
        }
    } else {
        None
    };
    match session.capture_checkpoint() {
        Ok(ckpt) => {
            cache.insert_checkpoint(&live.tokens, kv_edge, Some(ckpt));
            live.last_ckpt_len = live.tokens.len();
        }
        Err(err) => {
            tracing::debug!("skip cache checkpoint capture at {}: {err:#}", live.tokens.len());
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn build_save_points(
    prefix_len: usize,
    prompt_len: usize,
    hints: &[usize],
    lcp_hint: usize,
) -> Vec<usize> {
    let mut pts = Vec::new();
    for &h in hints {
        if h > prefix_len && h <= prompt_len {
            pts.push(h);
        }
    }
    if lcp_hint > prefix_len && lcp_hint < prompt_len {
        pts.push(lcp_hint);
    }
    let mut p = ((prefix_len / 4096) + 1) * 4096;
    while p < prompt_len {
        pts.push(p);
        p += 4096;
    }
    pts.sort_unstable();
    pts.dedup();
    if pts.last().copied() != Some(prompt_len) {
        pts.push(prompt_len);
    }
    pts
}

fn generate(
    session: &mut Session,
    tokenizer: &Tokenizer,
    request: GenerateRequest,
    cancel: &AtomicBool,
    live: &mut LiveState,
    mut prompt_cache: Option<&mut PromptCache>,
) -> Result<()> {
    let events = request.events;
    let fail = |error: String| {
        let _ = events.send(EngineEvent::Error(error));
    };

    if request.prompt.is_empty() {
        fail("empty prompt".into());
        return Ok(());
    }
    let prompt_u32 = request.prompt;
    let prompt_usize: Vec<usize> = prompt_u32.iter().map(|&token| token as usize).collect();
    if prompt_u32.len() + 1 > session.max_ctx {
        fail(format!(
            "prompt is {} tokens, context is {}",
            prompt_u32.len(),
            session.max_ctx
        ));
        return Ok(());
    }
    let max_tokens = request.max_tokens.min(session.max_ctx - prompt_u32.len());
    let prefill_started = Instant::now();

    let live_lcp = if session.pos == live.tokens.len() && !live.tokens.is_empty() {
        common_prefix_len(&live.tokens, &prompt_u32)
    } else {
        0
    };
    let fast_in_place =
        live_lcp == live.tokens.len() && live_lcp > 0 && prompt_u32.len() >= live_lcp;

    let mut lcp_hint = 0usize;
    let mut last_ckpt_len = live.last_ckpt_len;
    let prefix_len = if fast_in_place {
        live_lcp
    } else if let Some(cache) = prompt_cache.as_deref_mut() {
        save_live_tail(session, live, cache, 64);
        let lk = cache.lookup(&prompt_u32);
        lcp_hint = lk.lcp_len;
        if lk.checkpoint_len > 0 {
            let reuse_gpu_kv = live_lcp.min(lk.checkpoint_len);
            match cache.load_restorable(&lk, reuse_gpu_kv) {
                Ok((ckpt, edges)) => {
                    let edge_refs: Vec<&flashmoe_core::prompt_state::KvEdgeData> =
                        edges.iter().map(|e| e.as_ref()).collect();
                    if let Err(err) = session.restore_checkpoint(&ckpt, &edge_refs, reuse_gpu_kv) {
                        tracing::warn!("prompt cache restore failed: {err:#}");
                        session.reset();
                        live.tokens.clear();
                        live.last_ckpt_len = 0;
                        last_ckpt_len = 0;
                        0
                    } else {
                        last_ckpt_len = lk.checkpoint_len;
                        tracing::debug!(
                            "prompt cache hit: restored {} toks (reused {} gpu kv toks, lcp={})",
                            lk.checkpoint_len,
                            reuse_gpu_kv,
                            lk.lcp_len
                        );
                        lk.checkpoint_len
                    }
                }
                Err(err) => {
                    tracing::warn!("prompt cache load failed: {err:#}");
                    session.reset();
                    live.tokens.clear();
                    live.last_ckpt_len = 0;
                    last_ckpt_len = 0;
                    0
                }
            }
        } else {
            session.reset();
            live.tokens.clear();
            live.last_ckpt_len = 0;
            last_ckpt_len = 0;
            0
        }
    } else {
        session.reset();
        live.tokens.clear();
        live.last_ckpt_len = 0;
        last_ckpt_len = 0;
        0
    };

    let splice_enabled = std::env::var("FLASHMOE_CACHE_SPLICE").ok().as_deref() == Some("1");
    let mut prompt_tail_len = prompt_u32.len().saturating_sub(prefix_len);
    let mut logits = Vec::new();
    if prefix_len == prompt_u32.len() {
        match session.logits_from_last_hidden() {
            Ok(l) => logits = l,
            Err(error) => {
                session.reset();
                live.tokens.clear();
                live.last_ckpt_len = 0;
                fail(format!("{error:#}"));
                return Ok(());
            }
        }
    } else {
        let mut cur = prefix_len;
        if splice_enabled && prompt_u32.len().saturating_sub(cur) >= 512 {
            if let Some(cache) = prompt_cache.as_deref_mut() {
                if let Some((rel_off, blk)) = cache.find_splice_match(&prompt_u32[cur..], 512) {
                    if rel_off > 0 {
                        let pre = &prompt_usize[cur..cur + rel_off];
                        let pre_res = if pre.len() >= 16 || session.rt.eagle3_aux_layers().is_some() {
                            session.prefill_batch(pre, pre.len().min(1024))
                        } else {
                            session.prefill(pre)
                        };
                        if let Err(error) = pre_res {
                            session.reset();
                            live.tokens.clear();
                            live.last_ckpt_len = 0;
                            fail(format!("{error:#}"));
                            return Ok(());
                        }
                        cur += rel_off;
                    }
                    if let Err(error) = session.splice_block(
                        &blk.edge,
                        &blk.ckpt.gdn_layers,
                        &blk.ckpt.last_hidden,
                        cur,
                    ) {
                        tracing::warn!("splice_block failed at {cur}: {error:#}");
                    } else {
                        cur += blk.tokens.len();
                        prompt_tail_len = prompt_tail_len.saturating_sub(blk.tokens.len());
                        tracing::info!(
                            "FLASHMOE_CACHE_SPLICE: spliced {} tokens at pos {}",
                            blk.tokens.len(),
                            cur - blk.tokens.len()
                        );
                    }
                }
            }
        }

        if cur == prompt_u32.len() {
            match session.logits_from_last_hidden() {
                Ok(l) => logits = l,
                Err(error) => {
                    session.reset();
                    live.tokens.clear();
                    live.last_ckpt_len = 0;
                    fail(format!("{error:#}"));
                    return Ok(());
                }
            }
        } else {
            let save_points = build_save_points(
                cur,
                prompt_u32.len(),
                &request.checkpoint_hints,
                lcp_hint,
            );
            for (seg_idx, &seg_end) in save_points.iter().enumerate() {
                if seg_end <= cur {
                    continue;
                }
                let seg = &prompt_usize[cur..seg_end];
                let seg_res = if seg.len() >= 16 || session.rt.eagle3_aux_layers().is_some() {
                    session.prefill_batch(seg, seg.len().min(1024))
                } else {
                    session.prefill(seg)
                };
                match seg_res {
                    Ok(l) => {
                        if seg_idx + 1 == save_points.len() {
                            logits = l;
                        }
                    }
                    Err(error) => {
                        session.reset();
                        live.tokens.clear();
                        live.last_ckpt_len = 0;
                        fail(format!("{error:#}"));
                        return Ok(());
                    }
                }
                cur = seg_end;

                if let Some(cache) = prompt_cache.as_deref_mut() {
                    let is_hint = request.checkpoint_hints.contains(&seg_end) || seg_end == lcp_hint;
                    let min_step = if is_hint { 1 } else { 64 };
                    let parent_len = cache
                        .find_parent_len_for_insert(&prompt_u32[..seg_end])
                        .min(last_ckpt_len);
                    if seg_end >= parent_len + min_step {
                        if let (Ok(edge), Ok(ckpt)) = (
                            session.export_kv_edge(parent_len, seg_end),
                            session.capture_checkpoint(),
                        ) {
                            let edge_arc = std::sync::Arc::new(edge);
                            let ckpt_arc = std::sync::Arc::new(ckpt);
                            if splice_enabled && seg_end - parent_len >= 512 {
                                cache.insert_splice_block(
                                    prompt_u32[parent_len..seg_end].to_vec(),
                                    edge_arc.clone(),
                                    ckpt_arc.clone(),
                                );
                            }
                            cache.insert_checkpoint(
                                &prompt_u32[..seg_end],
                                Some((*edge_arc).clone()),
                                Some((*ckpt_arc).clone()),
                            );
                            last_ckpt_len = seg_end;
                        }
                    }
                }
            }
        }
    }

    live.tokens = prompt_u32.clone();
    live.last_ckpt_len = last_ckpt_len;
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
    let prompt_tokens = prompt_tail_len;

    let mut stats = GenStats {
        prompt_tokens,
        prefill_ms,
        finish_reason: "length".into(),
        ..Default::default()
    };
    let rng = request.seed.max(1);
    let mut pending: Vec<u8> = Vec::new();
    let decode_started = Instant::now();

    let spec_res = session.generate_speculative(
        &prompt_usize,
        &logits,
        max_tokens,
        &request.params,
        rng,
        |id| tokenizer.is_eog(id as u32),
        |next_id| {
            if cancel.load(Ordering::Relaxed) || events.is_closed() {
                return false;
            }
            let next = next_id as u32;
            if let Some(piece) = tokenizer.token_piece(next) {
                pending.extend_from_slice(&piece);
                if let Ok(text) = std::str::from_utf8(&pending) {
                    if !text.is_empty() {
                        let _ = events.send(EngineEvent::Token {
                            id: next,
                            text: text.to_owned(),
                        });
                    }
                    pending.clear();
                } else if let Err(error) = std::str::from_utf8(&pending) {
                    let valid = error.valid_up_to();
                    if valid > 0 {
                        let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
                        let _ = events.send(EngineEvent::Token { id: next, text });
                        pending.drain(..valid);
                    }
                }
            }
            stats.completion_tokens += 1;
            true
        },
    );
    match spec_res {
        Ok(spec) => {
            live.tokens.extend(spec.tokens.iter().map(|&t| t as u32));
            stats.finish_reason = spec.finish_reason.into();
        }
        Err(error) => {
            session.reset();
            live.tokens.clear();
            live.last_ckpt_len = 0;
            fail(format!("{error:#}"));
            return Ok(());
        }
    }

    if !pending.is_empty() {
        let text = String::from_utf8_lossy(&pending).into_owned();
        let _ = events.send(EngineEvent::Token { id: 0, text });
    }
    stats.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    let _ = events.send(EngineEvent::Done(stats));
    Ok(())
}

pub fn model_context_length(path: &Path, fallback: usize) -> usize {
    let Ok(file) = flashmoe_core::gguf::GgufFile::open(path) else {
        return fallback;
    };
    let Ok(config) = flashmoe_core::model::QwenConfig::parse(&file) else {
        return fallback;
    };
    (config.n_ctx_train as usize).min(fallback).max(512)
}
