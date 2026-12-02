use crate::backend::GpuResidualCfg;

const GPU_RES_SLOT_BYTES: u64 = 16 << 20;
use crate::gemv::{dequant_row, dispatch_type};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::QwenConfig;
use crate::vk::{Buffer, BufferSlice, Context, Pipeline};
use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::cell::OnceCell;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
macro_rules! shader_pipeline {
    ($ctx:expr, $file:expr, $n:expr, $push:expr) => {{
        let code = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/shaders/",
            $file
        ))))?;
        Pipeline::new($ctx, &code, $n, $push)
    }};
}

macro_rules! shader_pipeline_w32 {
    ($ctx:expr, $file:expr, $n:expr, $push:expr) => {{
        let code = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/shaders/",
            $file
        ))))?;
        Pipeline::new_with_subgroup_size($ctx, &code, $n, $push, Some(32))
    }};
}


enum KvCacheSlice<'a> {
    F32(&'a mut [f32], &'a mut [f32]),
    Q8(&'a mut [u32], &'a mut [u32]),
}

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub name: String,
    pub ty: u32,
    pub n_in: usize,
    pub n_rows: usize,
    pub row_bytes: usize,
    pub buffer_index: usize,
    pub n_bytes: u64,
    pub checksum_xor: u32,
    pub checksum_sum: u32,
    pub freivalds_offset: Option<u64>,
    pub freivalds_norm: f32,
}

pub struct BatchOp<'a> {
    pub name: String,
    pub x: &'a [f32],
    pub row_start: usize,
    pub rows: usize,
}

pub struct GemmOp<'a> {
    pub name: String,
    pub x: &'a [f32],
    pub tokens: usize,
    pub row_start: usize,
    pub rows: usize,
}

#[derive(Clone, Copy)]
pub struct RuntimeFlags {
    pub timing: bool,
    pub no_verify: bool,
    pub f16_iq4xs: bool,
    pub gemm_4x4: bool,
    pub mmq_conv: bool,
    pub use_128: bool,
    pub no_n128: bool,
    pub no_dot4: bool,
    pub dot4_no_down: bool,
    pub no_gpu_residual: bool,
    pub no_gpu_decode: bool,
    pub no_gpu_gdn: bool,
    pub no_gpu_attn: bool,
    pub no_gpu_moe: bool,
    pub no_grouped_moe: bool,
    pub no_moe_stage1: bool,
}

impl RuntimeFlags {
    fn from_env() -> Self {
        Self {
            timing: std::env::var_os("FLASHMOE_TIMING").is_some(),
            no_verify: std::env::var("FLASHMOE_NO_VERIFY").map(|v| v != "0").unwrap_or(false),
            f16_iq4xs: std::env::var_os("FLASHMOE_F16").is_some(),
            gemm_4x4: std::env::var_os("FLASHMOE_GEMM_4X4").is_some(),
            mmq_conv: std::env::var_os("FLASHMOE_MMQ_CONV").is_some(),
            use_128: std::env::var_os("FLASHMOE_128").is_some(),
            no_n128: std::env::var_os("FLASHMOE_NO_N128").is_some(),
            no_dot4: std::env::var_os("FLASHMOE_NO_DOT4").is_some(),
            dot4_no_down: std::env::var_os("FLASHMOE_DOT4_NO_DOWN").is_some(),
            no_gpu_residual: std::env::var_os("FLASHMOE_NO_GPU_RESIDUAL").is_some(),
            no_gpu_decode: std::env::var_os("FLASHMOE_NO_GPU_DECODE").is_some(),
            no_gpu_gdn: std::env::var_os("FLASHMOE_NO_GPU_GDN").is_some(),
            no_gpu_attn: std::env::var_os("FLASHMOE_NO_GPU_ATTN").is_some(),
            no_gpu_moe: std::env::var_os("FLASHMOE_NO_GPU_MOE").is_some(),
            no_grouped_moe: std::env::var_os("FLASHMOE_NO_GROUPED_MOE").is_some(),
            no_moe_stage1: std::env::var_os("FLASHMOE_NO_MOE_STAGE1").is_some(),
        }
    }
}


impl RuntimeFlags {
    pub(crate) fn allow_dot4(&self) -> bool {
        !self.no_dot4 && !self.mmq_conv && !self.gemm_4x4
    }

    pub(crate) fn allow_dot4_tensor(&self, ty: u32, name: &str) -> bool {
        (!self.no_dot4 || ty == 12)
            && !self.mmq_conv
            && !self.gemm_4x4
            && !(self.dot4_no_down && name.contains("down") && ty != 12)
    }
}

/// Resident quantized weights in regular Vulkan buffers.
pub struct Runtime {
    pub file: GgufFile,
    pub config: QwenConfig,
    pub flags: RuntimeFlags,
    pub tensors: HashMap<String, TensorRef>,
    pub pipelines: HashMap<u32, Pipeline>,
    pub x_buf: Buffer,
    pub y_buf: Buffer,
    pub px_buf: Buffer,
    pub py_buf: Buffer,
    pub dev_y_buf: Buffer,
    pub dev_hidden_buf: Buffer,
    pub dev_delta_buf: Buffer,
    pub mmq_buf: Buffer,
    pub gemm_iq4xs: OnceCell<Pipeline>,
    pub gemm_iq4xs_8x8: OnceCell<Pipeline>,
    pub iq4xs_to_mmq: OnceCell<Pipeline>,
    pub gemm_mmq: OnceCell<Pipeline>,
    pub quantize_x_q8_1: OnceCell<Pipeline>,
    pub gemm_iq4xs_dot4: OnceCell<Pipeline>,
    pub gemm_q3k_dot4: OnceCell<Pipeline>,
    pub gemm_q4k_dot4: OnceCell<Pipeline>,
    pub gemm_q5k_dot4: OnceCell<Pipeline>,
    pub gemm_q6k_dot4: OnceCell<Pipeline>,
    pub gemm_q8_0_dot4: OnceCell<Pipeline>,
    pub gemm_q4_0_dot4: OnceCell<Pipeline>,
    pub gemm_iq4xs_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q3k_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q4k_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q5k_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q6k_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q8_0_dot4_n16: OnceCell<Pipeline>,
    pub gemm_q8_0_dot4_n128: OnceCell<Pipeline>,
    pub gemm_q3k_dot4_n128: OnceCell<Pipeline>,
    pub gemm_q4k_dot4_n128: OnceCell<Pipeline>,
    pub gemm_q5k_dot4_n128: OnceCell<Pipeline>,
    pub gemm_q6k_dot4_n128: OnceCell<Pipeline>,
    pub gemm_iq4xs_dot4_n128: OnceCell<Pipeline>,
    pub gemm_iq4xs_dot4_128x64: OnceCell<Pipeline>,
    pub gemm_iq4xs_f16: OnceCell<Pipeline>,
    pub xq_buf: Buffer,
    pub gemm_iq4xs_n32: OnceCell<Pipeline>,
    pub gemm_q4_0: OnceCell<Pipeline>,
    pub gemm_q8_0: OnceCell<Pipeline>,
    pub gemm_q3k: OnceCell<Pipeline>,
    pub gemm_q5k: OnceCell<Pipeline>,
    pub gemm_q6k: OnceCell<Pipeline>,
    pub integrity_pipeline: OnceCell<Pipeline>,
    pub partial_buf: Buffer,
    pub verify_gemm_pipeline: OnceCell<Pipeline>,
    pub verify_gemm_q8_pipeline: OnceCell<Pipeline>,
    pub verify_gemm_multi_pipeline: OnceCell<Pipeline>,
    pub verify_gemm_multi_q8_pipeline: OnceCell<Pipeline>,
    pub verify_moe_pipeline: OnceCell<Pipeline>,
    pub freivalds_buf: Buffer,
    pub verify_out_buf: Buffer,
    pub flash_attn_pipeline: OnceCell<Pipeline>,
    pub flash_attn_f16_pipeline: OnceCell<Pipeline>,
    pub flash_attn_q8_pipeline: OnceCell<Pipeline>,
    pub attn_prep_pipeline: OnceCell<Pipeline>,
    pub attn_prep_q8_pipeline: OnceCell<Pipeline>,
    pub attn_decode_q8_pipeline: OnceCell<Pipeline>,
    pub dev_kv_buf: OnceCell<Buffer>,
    pub moe_gu_n4: HashMap<u32, Pipeline>,
    pub moe_gu_n8: HashMap<u32, Pipeline>,
    pub moe_gu_n16: HashMap<u32, Pipeline>,
    pub moe_gu_n32: HashMap<u32, Pipeline>,
    pub moe_gu_n64: HashMap<u32, Pipeline>,
    pub moe_dn_n4: HashMap<u32, Pipeline>,
    pub moe_dn_n8: HashMap<u32, Pipeline>,
    pub moe_dn_n16: HashMap<u32, Pipeline>,
    pub moe_dn_n32: HashMap<u32, Pipeline>,
    pub moe_dn_n64: HashMap<u32, Pipeline>,
    pub moe_dec_gu: HashMap<u32, Pipeline>,
    pub moe_dec_dn: HashMap<u32, Pipeline>,
    pub gemv_k_q8: HashMap<u32, Pipeline>,
    pub gemv_k_q8_k1: HashMap<u32, Pipeline>,
    pub gemv_k_q8_k2: HashMap<u32, Pipeline>,
    pub gemv_k_q8_k3: HashMap<u32, Pipeline>,
    pub gemv_k_q8_k4: HashMap<u32, Pipeline>,
    pub gemv_k_f32: OnceCell<Pipeline>,
    pub gemv_k_f32_q8: Vec<Pipeline>,
    pub embed_dequant: HashMap<u32, Pipeline>,
    pub moe_v_gu: HashMap<u32, Pipeline>,
    pub moe_v_gu_k1: HashMap<u32, Pipeline>,
    pub moe_v_gu_k2: HashMap<u32, Pipeline>,
    pub moe_v_gu_km: [HashMap<u32, Pipeline>; 4],
    pub moe_v_dn: HashMap<u32, Pipeline>,
    pub moe_v_dn_k1: HashMap<u32, Pipeline>,
    pub moe_v_dn_k2: HashMap<u32, Pipeline>,
    pub moe_v_dn_km: [HashMap<u32, Pipeline>; 4],
    pub gdn_verify_step: OnceCell<Pipeline>,
    pub attn_prep_k_q8: OnceCell<Pipeline>,
    pub attn_verify_q8: OnceCell<Pipeline>,
    pub attn_verify_q8_split: OnceCell<Pipeline>,
    pub attn_verify_q8_reduce: OnceCell<Pipeline>,
    pub eagle_prep_k: OnceCell<Pipeline>,
    pub eagle_verify: OnceCell<Pipeline>,
    pub eagle_verify_reduce: OnceCell<Pipeline>,
    pub attn_split_buf: Buffer,
    pub eagle3: OnceCell<eagle3_gpu::Eagle3Gpu>,
    pub moe_verify_route: OnceCell<Pipeline>,
    pub moe_prefill_route: OnceCell<Pipeline>,
    pub moe_verify_reduce: OnceCell<Pipeline>,
    pub argmax_k: OnceCell<Pipeline>,
    pub topk_verify: OnceCell<Pipeline>,
    pub mtp_prep: OnceCell<Pipeline>,
    pub shortlist_gemv: HashMap<u32, Pipeline>,
    pub shortlist_topk: OnceCell<Pipeline>,
    pub shortlist_topk_p1: OnceCell<Pipeline>,
    pub shortlist_topk_p2: OnceCell<Pipeline>,
    pub moe_decode_topk: OnceCell<Pipeline>,
    pub moe_scatter_add: OnceCell<Pipeline>,
    pub gdn_conv_silu: OnceCell<Pipeline>,
    pub gdn_chunk_wy: OnceCell<Pipeline>,
    pub gdn_chunk_scan: OnceCell<Pipeline>,
    pub gdn_gate_norm: OnceCell<Pipeline>,
    pub gdn_decode_step: OnceCell<Pipeline>,
    pub dev_gdn_state_buf: OnceCell<Buffer>,
    pub rmsnorm_res_f32: OnceCell<Pipeline>,
    pub dev_static_buf: OnceCell<Buffer>,
    pub attn_q_buf: Buffer,
    pub attn_k_buf: Buffer,
    pub attn_v_buf: Buffer,
    pub attn_g_buf: Buffer,
    pub attn_o_buf: Buffer,
    pub gemm_f32: OnceCell<Pipeline>,
    pub gemm_f32_q8x: OnceCell<Pipeline>,
    pub silu_mul_q8_1: OnceCell<Pipeline>,
    pub add_rmsnorm_q8_1: OnceCell<Pipeline>,
    pub softmax: OnceCell<Pipeline>,
    pub f32_w_buf: Buffer,
    pub f32_x_buf: Buffer,
    pub f32_y_buf: Buffer,
    pub sm_s_buf: Buffer,
    pub sm_p_buf: Buffer,
    pub buffers: Vec<Buffer>,
    pub total_weight_bytes: u64,
    decode_cache: std::sync::Mutex<Option<DecodeCache>>,
    verify_cache: std::sync::Mutex<Option<verify::VerifyCache>>,
    mtp_cache: std::sync::Mutex<Option<mtp::MtpGpuCache>>,
    #[allow(dead_code)]
    lock_file: std::fs::File,
    pub ctx: Context,
}

type CachedDispatch = (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet);


struct PreparedMulti<'a> {
    y_offsets: Vec<usize>,
    y_cursor: usize,
    n_in: usize,
    tokens: usize,
    needs_f32: bool,
    qset: Option<vk::DescriptorSet>,
    x_blocks: u32,
    xq_bytes: u64,
    gsets: Vec<(vk::DescriptorSet, u32, u32, usize, &'a Pipeline)>,
    v_multi: Option<(&'a Pipeline, vk::DescriptorSet, [u8; 48], Vec<&'a str>, u32)>,
}

struct PreparedAddNorm {
    set: vk::DescriptorSet,
    push: [u8; 16],
    xq_buf: vk::Buffer,
    xq_bytes: u64,
    write_f32: bool,
    h_bytes: u64,
}

mod attn;
mod backend_impl;
mod decode;
mod diag;
mod eagle3_gpu;
mod snapshot;
mod gemm;
mod gdn;
mod moe;
mod mtp;
mod prefill_chunk;
mod verify;

use decode::DecodeCache;
pub use diag::{batch_selftest, dequant_test, embed_test, gemv_k_bench, integrity_check, integrity_selftest, prefill_selftest, selftest};

impl Runtime {
    pub fn load(path: &str, max_layers: Option<usize>) -> Result<Self> {
        let lock_file = OpenOptions::new()
            .create(true)
            .write(true)
            .open("/tmp/flashmoe-model.lock")?;
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            bail!("another FlashMoE process already has a model loaded (unload it first)");
        }
        let file = GgufFile::open(path)?;
        let config = QwenConfig::parse(&file)?;
        let flags = RuntimeFlags::from_env();
        let override_file = std::env::var("FLASHMOE_OVERRIDE_FILE").ok().map(GgufFile::open).transpose()?;
        let override_patterns: Vec<String> = std::env::var("FLASHMOE_OVERRIDE_PATTERN")
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let override_invert = std::env::var_os("FLASHMOE_OVERRIDE_INVERT").is_some();
        let override_index: std::collections::HashMap<&str, &crate::gguf::TensorInfo> = match &override_file {
            Some(of) => of.tensors.iter().map(|t| (t.name.as_str(), t)).collect(),
            None => std::collections::HashMap::new(),
        };
        let use_override = |name: &str| -> bool {
            if override_file.is_none() { return false; }
            let hit = override_patterns.iter().any(|p| name.contains(p.as_str()));
            hit ^ override_invert
        };
        let max_layers = max_layers.unwrap_or(usize::MAX);
        let mut selected: Vec<&TensorInfo> = Vec::new();
        for tensor in &file.tensors {
            let include = match layer_index(&tensor.name) {
                Some(layer) => layer < max_layers,
                None => true,
            };
            if include {
                selected.push(tensor);
            }
        }
        let planned: u64 = selected.iter().map(|t| t.n_bytes).sum();
        if std::env::var_os("FLASHMOE_SKIP_MEMCHECK").is_none() {
            crate::mem::check_available(planned, &format!("model '{}'", file.path.display()))?;
        }
        eprintln!(
            "runtime: budget {}, available {}, reserve {}",
            crate::mem::format_gib(planned),
            crate::mem::format_gib(crate::mem::meminfo().available),
            crate::mem::format_gib(crate::mem::reserve_bytes())
        );
        file.evict_page_cache();

        let ctx = Context::new()?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut buffers = Vec::with_capacity(selected.len());
        let mut tensors = HashMap::with_capacity(selected.len());
        let mut pipelines: HashMap<u32, Pipeline> = HashMap::new();
        let mut total_weight_bytes = 0u64;
        let mut fast_used = 0u64;
        let device_local_bytes: u64 = (0..ctx.mem_properties.memory_heap_count as usize)
            .filter_map(|i| {
                let h = ctx.mem_properties.memory_heaps[i];
                h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL).then_some(h.size)
            })
            .max()
            .unwrap_or(15u64 << 30);
        let fast_limit = device_local_bytes.saturating_sub(1300 << 20);
        let mut max_in = 1usize;
        let mut max_rows = 1usize;
        let mut since_guard = 0u64;
        let mut freivalds_data: Vec<f32> = Vec::new();
        let mut moe_s_jobs: Vec<(String, usize, u64, u32, usize, usize, usize)> = Vec::new();
        let mut used_tys: std::collections::HashSet<u32> = [2u32, 8, 14].into_iter().collect();
        let mut moe_tys: std::collections::HashSet<u32> = std::collections::HashSet::new();

        for tensor in selected {
            let (tensor, src_file) = if use_override(&tensor.name) {
                match override_index.get(tensor.name.as_str()) {
                    Some(t) => (*t, override_file.as_ref().unwrap()),
                    None => (tensor, &file),
                }
            } else {
                (tensor, &file)
            };
            let n_in = tensor.dims[0] as usize;
            let n_rows: usize = tensor.dims[1..tensor.n_dims as usize]
                .iter()
                .product::<u64>() as usize;
            if n_in == 0 || n_rows == 0 {
                continue;
            }
            used_tys.insert(tensor.ty);
            let row_bytes = (tensor.n_bytes / n_rows as u64) as usize;
            max_in = max_in.max(n_in);
            max_rows = max_rows.max(n_rows.min(300_000));
            if !pipelines.contains_key(&tensor.ty) {
                let (_, spv, _) = dispatch_type(tensor.ty)?;
                let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
                pipelines.insert(tensor.ty, Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?);
            }
            let bytes = src_file.tensor_bytes(tensor);
            let buffer = if !tensor.name.starts_with("token_embd") && fast_used + tensor.n_bytes <= fast_limit {
                match Buffer::new(&ctx, tensor.n_bytes, usage, true) {
                    Ok(buffer) => {
                        fast_used += tensor.n_bytes;
                        buffer
                    }
                    Err(_) => Buffer::new_host_only(&ctx, tensor.n_bytes, usage, true)?,
                }
            } else {
                Buffer::new_host_only(&ctx, tensor.n_bytes, usage, true)?
            };
            buffer.write(bytes)?;
            let (checksum_xor, checksum_sum) = weight_checksum(bytes);
            let buffer_index = buffers.len();
            let (freivalds_offset, freivalds_norm) = if tensor.n_dims == 2
                && n_rows >= 32
                && !tensor.name.contains("embd")
                && tensor.name != "output.weight"
                && n_in % 32 == 0
                && matches!(tensor.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
            {
                let (s, norm) = crate::gemv::compute_freivalds_s(
                    tensor.ty,
                    bytes,
                    n_rows,
                    n_in,
                    row_bytes,
                )?;
                let off = freivalds_data.len() as u64;
                freivalds_data.extend_from_slice(&s);
                (Some(off), norm)
            } else {
                if tensor.n_dims == 3
                    && (tensor.name.ends_with(".ffn_down_exps.weight")
                        || tensor.name.ends_with(".ffn_gate_exps.weight")
                        || tensor.name.ends_with(".ffn_up_exps.weight"))
                    && n_in % 128 == 0
                    && matches!(tensor.ty, 8 | 11 | 12 | 13 | 14 | 23)
                {
                    let rows_per_exp = tensor.dims[1] as usize;
                    let n_exp = tensor.dims[2] as usize;
                    if rows_per_exp > 0 && n_exp > 0 {
                        moe_tys.insert(tensor.ty);
                        moe_s_jobs.push((
                            tensor.name.clone(),
                            buffer_index,
                            tensor.n_bytes,
                            tensor.ty,
                            rows_per_exp,
                            n_in,
                            n_exp,
                        ));
                    }
                }
                (None, 0.0)
            };
            src_file.drop_cache_range(src_file.data_offset + tensor.offset, tensor.n_bytes);
            since_guard += tensor.n_bytes;
            if since_guard >= (1u64 << 30) {
                crate::mem::below_floor(2 << 30, "model load")?;
                since_guard = 0;
            }
            buffers.push(buffer);
            total_weight_bytes += tensor.n_bytes;
            tensors.insert(
                tensor.name.clone(),
                TensorRef {
                    name: tensor.name.clone(),
                    ty: tensor.ty,
                    n_in,
                    n_rows,
                    row_bytes,
                    buffer_index,
                    n_bytes: tensor.n_bytes,
                    checksum_xor,
                    checksum_sum,
                    freivalds_offset,
                    freivalds_norm,
                },
            );
        }
        let _ = file.drop_cache();

        let full_usage = usage
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let x_buf = Buffer::new(&ctx, (max_in.max(65536) * 4) as u64, full_usage, true)?;
        let y_buf = Buffer::new_host_cached(&ctx, (max_rows.max(32768) * 4) as u64, full_usage)?;
        let px_buf = Buffer::new(&ctx, 64 << 20, full_usage, true)?;
        let py_buf = Buffer::new_host_cached(&ctx, 64 << 20, full_usage)?;
        let dev_y_buf = Buffer::new(&ctx, 64 << 20, full_usage, false)?;
        let dev_hidden_buf = Buffer::new(&ctx, GPU_RES_SLOT_BYTES * 2, full_usage, false)?;
        let dev_delta_buf = Buffer::new(&ctx, GPU_RES_SLOT_BYTES * 2, full_usage, false)?;
        let partial_buf = Buffer::new_host_cached(&ctx, 4 << 20, full_usage)?;


        let gemm_iq4xs = OnceCell::new();
        let gemm_iq4xs_8x8 = OnceCell::new();
        let iq4xs_to_mmq = OnceCell::new();
        let gemm_mmq = OnceCell::new();
        let gemm_iq4xs_dot4 = OnceCell::new();
        let gemm_iq4xs_dot4_n16 = OnceCell::new();
        let gemm_iq4xs_dot4_n128 = OnceCell::new();
        let gemm_iq4xs_dot4_128x64 = OnceCell::new();
        let gemm_iq4xs_f16 = OnceCell::new();
        let gemm_iq4xs_n32 = OnceCell::new();
        if used_tys.contains(&23) {
            gemm_iq4xs.set(shader_pipeline!(&ctx, "gemm_iq4xs.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_8x8.set(shader_pipeline!(&ctx, "gemm_iq4xs_8x8.comp.spv", 3, 12)?).ok();
            iq4xs_to_mmq.set(shader_pipeline!(&ctx, "iq4xs_to_mmq.comp.spv", 2, 8)?).ok();
            gemm_mmq.set(shader_pipeline!(&ctx, "gemm_mmq.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_dot4.set(shader_pipeline!(&ctx, "gemm_iq4xs_dot4.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_dot4_n16.set(shader_pipeline!(&ctx, "gemm_iq4xs_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_dot4_n128.set(shader_pipeline!(&ctx, "gemm_iq4xs_dot4_n128.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_dot4_128x64.set(shader_pipeline!(&ctx, "gemm_iq4xs_dot4_128x64.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_f16.set(shader_pipeline!(&ctx, "gemm_iq4xs_f16.comp.spv", 3, 12)?).ok();
            gemm_iq4xs_n32.set(shader_pipeline!(&ctx, "gemm_iq4xs_n32.comp.spv", 3, 12)?).ok();
        }
        let quantize_x_q8_1 = OnceCell::new();
        quantize_x_q8_1.set(shader_pipeline!(&ctx, "quantize_x_q8_1.comp.spv", 2, 8)?).ok();
        let gemm_q3k_dot4 = OnceCell::new();
        let gemm_q3k_dot4_n16 = OnceCell::new();
        let gemm_q3k_dot4_n128 = OnceCell::new();
        let gemm_q3k = OnceCell::new();
        if used_tys.contains(&11) {
            gemm_q3k_dot4.set(shader_pipeline!(&ctx, "gemm_q3k_dot4.comp.spv", 3, 12)?).ok();
            gemm_q3k_dot4_n16.set(shader_pipeline!(&ctx, "gemm_q3k_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_q3k_dot4_n128.set(shader_pipeline!(&ctx, "gemm_q3k_dot4_n128.comp.spv", 3, 12)?).ok();
            gemm_q3k.set(shader_pipeline!(&ctx, "gemm_q3k.comp.spv", 3, 12)?).ok();
        }
        let gemm_q4k_dot4 = OnceCell::new();
        let gemm_q4k_dot4_n16 = OnceCell::new();
        let gemm_q4k_dot4_n128 = OnceCell::new();
        if used_tys.contains(&12) {
            gemm_q4k_dot4.set(shader_pipeline!(&ctx, "gemm_q4k_dot4.comp.spv", 3, 12)?).ok();
            gemm_q4k_dot4_n16.set(shader_pipeline!(&ctx, "gemm_q4k_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_q4k_dot4_n128.set(shader_pipeline!(&ctx, "gemm_q4k_dot4_n128.comp.spv", 3, 12)?).ok();
        }
        let gemm_q5k_dot4 = OnceCell::new();
        let gemm_q5k_dot4_n16 = OnceCell::new();
        let gemm_q5k_dot4_n128 = OnceCell::new();
        let gemm_q5k = OnceCell::new();
        if used_tys.contains(&13) {
            gemm_q5k_dot4.set(shader_pipeline!(&ctx, "gemm_q5k_dot4.comp.spv", 3, 12)?).ok();
            gemm_q5k_dot4_n16.set(shader_pipeline!(&ctx, "gemm_q5k_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_q5k_dot4_n128.set(shader_pipeline!(&ctx, "gemm_q5k_dot4_n128.comp.spv", 3, 12)?).ok();
            gemm_q5k.set(shader_pipeline!(&ctx, "gemm_q5k.comp.spv", 3, 12)?).ok();
        }
        let gemm_q6k_dot4 = OnceCell::new();
        let gemm_q6k_dot4_n16 = OnceCell::new();
        let gemm_q6k_dot4_n128 = OnceCell::new();
        let gemm_q6k = OnceCell::new();
        if used_tys.contains(&14) {
            gemm_q6k_dot4.set(shader_pipeline!(&ctx, "gemm_q6k_dot4.comp.spv", 3, 12)?).ok();
            gemm_q6k_dot4_n16.set(shader_pipeline!(&ctx, "gemm_q6k_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_q6k_dot4_n128.set(shader_pipeline!(&ctx, "gemm_q6k_dot4_n128.comp.spv", 3, 12)?).ok();
            gemm_q6k.set(shader_pipeline!(&ctx, "gemm_q6k.comp.spv", 3, 12)?).ok();
        }
        let gemm_q8_0_dot4 = OnceCell::new();
        let gemm_q8_0_dot4_n16 = OnceCell::new();
        let gemm_q8_0_dot4_n128 = OnceCell::new();
        let gemm_q8_0 = OnceCell::new();
        if used_tys.contains(&8) {
            gemm_q8_0_dot4.set(shader_pipeline!(&ctx, "gemm_q8_0_dot4.comp.spv", 3, 12)?).ok();
            gemm_q8_0_dot4_n16.set(shader_pipeline!(&ctx, "gemm_q8_0_dot4_n16.comp.spv", 3, 12)?).ok();
            gemm_q8_0_dot4_n128.set(shader_pipeline!(&ctx, "gemm_q8_0_dot4_n128.comp.spv", 3, 12)?).ok();
            gemm_q8_0.set(shader_pipeline!(&ctx, "gemm_q8_0.comp.spv", 3, 12)?).ok();
        }
        let gemm_q4_0_dot4 = OnceCell::new();
        let gemm_q4_0 = OnceCell::new();
        if used_tys.contains(&2) {
            gemm_q4_0_dot4.set(shader_pipeline!(&ctx, "gemm_q4_0_dot4.comp.spv", 3, 12)?).ok();
            gemm_q4_0.set(shader_pipeline!(&ctx, "gemm_q4_0.comp.spv", 3, 12)?).ok();
        }
        let xq_buf = Buffer::new(&ctx, 32 << 20, full_usage, false)?;
        let mmq_buf = Buffer::new(&ctx, 144 << 20, full_usage, false)?;
        let integrity_pipeline = OnceCell::new();
        integrity_pipeline
            .set(shader_pipeline!(&ctx, "integrity_check.comp.spv", 2, 16)?)
            .ok();
        let verify_gemm_pipeline = OnceCell::new();
        verify_gemm_pipeline
            .set(shader_pipeline!(&ctx, "verify_gemm.comp.spv", 4, 20)?)
            .ok();
        let verify_gemm_q8_pipeline = OnceCell::new();
        verify_gemm_q8_pipeline
            .set(shader_pipeline!(&ctx, "verify_gemm_q8.comp.spv", 4, 20)?)
            .ok();
        let verify_gemm_multi_pipeline = OnceCell::new();
        verify_gemm_multi_pipeline
            .set(shader_pipeline!(&ctx, "verify_gemm_multi.comp.spv", 10, 48)?)
            .ok();
        let verify_gemm_multi_q8_pipeline = OnceCell::new();
        verify_gemm_multi_q8_pipeline
            .set(shader_pipeline!(&ctx, "verify_gemm_multi_q8.comp.spv", 10, 48)?)
            .ok();
        let verify_moe_pipeline = OnceCell::new();
        verify_moe_pipeline
            .set(shader_pipeline!(&ctx, "verify_moe_out.comp.spv", 13, 32)?)
            .ok();

        let no_verify = std::env::var("FLASHMOE_NO_VERIFY").map(|v| v != "0").unwrap_or(false);
        let mut total_freivalds_floats = if no_verify { 0 } else { freivalds_data.len() as u64 };
        if !no_verify {
            for (name, _, _, _, _, n_in, n_exp) in &moe_s_jobs {
                if let Some(tr) = tensors.get_mut(name) {
                    tr.freivalds_offset = Some(total_freivalds_floats);
                    tr.freivalds_norm = 1.0;
                    total_freivalds_floats += (*n_exp * *n_in) as u64;
                }
            }
        }
        let freivalds_bytes = (total_freivalds_floats.max(1) * 4) as u64;
        let freivalds_buf = Buffer::new(&ctx, freivalds_bytes, full_usage, true)?;
        if !no_verify && !freivalds_data.is_empty() {
            freivalds_buf.write_at(0, &freivalds_data)?;
        }
        if !no_verify && !moe_s_jobs.is_empty() {
            let mut pre_s_pipes: HashMap<u32, Pipeline> = HashMap::new();
            macro_rules! load_pre_s {
                ($ty:expr, $q:literal) => {
                    if moe_tys.contains(&$ty) {
                        pre_s_pipes.insert($ty, shader_pipeline!(&ctx, concat!("pre_s_", $q, ".spv"), 2, 16)?);
                    }
                };
            }
            load_pre_s!(8, "8");
            load_pre_s!(11, "11");
            load_pre_s!(12, "12");
            load_pre_s!(13, "13");
            load_pre_s!(14, "14");
            load_pre_s!(23, "23");

            #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct PrePush { rows: u32, cols: u32, n_expert: u32, reserved: u32 }

            for chunk_jobs in moe_s_jobs.chunks(16) {
                let mut sets = Vec::with_capacity(chunk_jobs.len());
                for (name, buf_idx, n_bytes, ty, _, n_in, n_exp) in chunk_jobs {
                    let p = pre_s_pipes.get(ty).unwrap();
                    let off = tensors.get(name).unwrap().freivalds_offset.unwrap();
                    let out_bytes = (*n_exp * *n_in * 4) as u64;
                    let set = p.prepare_ranges(&[
                        BufferSlice { buffer: buffers[*buf_idx].buffer, offset: 0, size: *n_bytes },
                        BufferSlice { buffer: freivalds_buf.buffer, offset: off * 4, size: out_bytes },
                    ]);
                    sets.push((p, set, PrePush { rows: 0, cols: *n_in as u32, n_expert: *n_exp as u32, reserved: 0 }));
                }
                for (j_idx, item) in sets.iter_mut().enumerate() {
                    item.2.rows = chunk_jobs[j_idx].4 as u32;
                }
                ctx.submit_one(|cb| {
                    unsafe {
                        for (p, set, push) in &sets {
                            ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                            p.bind_prepared(cb, *set);
                            ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(push));
                            ctx.device.cmd_dispatch(cb, push.cols / 128, push.n_expert, 1);
                        }
                        let bf = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(freivalds_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE);
                        ctx.device.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[bf], &[],
                        );
                    }
                    Ok(())
                })?;
            }
        }
        let verify_out_buf = Buffer::new_host_cached(&ctx, 1 << 20, full_usage)?;
        let attn_split_buf = Buffer::new(&ctx, 3 * 1024 * 1024, full_usage, true)?;
        let flash_attn_pipeline = OnceCell::new();
        flash_attn_pipeline
            .set(shader_pipeline_w32!(&ctx, "flash_attn_prefill.comp.spv", 6, 40)?)
            .ok();
        let flash_attn_f16_pipeline = OnceCell::new();
        flash_attn_f16_pipeline
            .set(shader_pipeline_w32!(&ctx, "flash_attn_prefill_f16.comp.spv", 6, 40)?)
            .ok();
        let flash_attn_q8_pipeline = OnceCell::new();
        flash_attn_q8_pipeline
            .set(shader_pipeline_w32!(&ctx, "flash_attn_prefill_q8.comp.spv", 6, 40)?)
            .ok();
        let attn_prep_pipeline = OnceCell::new();
        attn_prep_pipeline
            .set(shader_pipeline_w32!(&ctx, "attn_prep.comp.spv", 12, 44)?)
            .ok();
        let attn_prep_q8_pipeline = OnceCell::new();
        attn_prep_q8_pipeline
            .set(shader_pipeline_w32!(&ctx, "attn_prep_q8.comp.spv", 12, 44)?)
            .ok();
        let attn_decode_q8_pipeline = OnceCell::new();
        attn_decode_q8_pipeline
            .set(shader_pipeline_w32!(&ctx, "attn_decode_q8.comp.spv", 5, 28)?)
            .ok();
        let dev_kv_buf = OnceCell::new();
        let mut moe_gu_n4 = HashMap::new();
        let mut moe_gu_n8 = HashMap::new();
        let mut moe_gu_n16 = HashMap::new();
        let mut moe_gu_n32 = HashMap::new();
        let mut moe_gu_n64 = HashMap::new();
        let mut moe_dn_n4 = HashMap::new();
        let mut moe_dn_n8 = HashMap::new();
        let mut moe_dn_n16 = HashMap::new();
        let mut moe_dn_n32 = HashMap::new();
        let mut moe_dn_n64 = HashMap::new();
        let mut moe_dec_gu = HashMap::new();
        let mut moe_dec_dn = HashMap::new();
        let mut gemv_k_q8 = HashMap::new();
        let mut gemv_k_q8_k1 = HashMap::new();
        let mut gemv_k_q8_k2 = HashMap::new();
        let mut gemv_k_q8_k3 = HashMap::new();
        let mut gemv_k_q8_k4 = HashMap::new();
        let mut moe_v_gu = HashMap::new();
        let mut moe_v_gu_k1 = HashMap::new();
        let mut moe_v_gu_k2 = HashMap::new();
        let mut moe_v_gu_km: [HashMap<u32, Pipeline>; 4] = std::array::from_fn(|_| HashMap::new());
        let mut moe_v_dn = HashMap::new();
        let mut moe_v_dn_k1 = HashMap::new();
        let mut moe_v_dn_k2 = HashMap::new();
        let mut moe_v_dn_km: [HashMap<u32, Pipeline>; 4] = std::array::from_fn(|_| HashMap::new());
        let mut shortlist_gemv = HashMap::new();
        let mut embed_dequant = HashMap::new();
        macro_rules! load_moe_var {
            ($ty:expr, $q:literal) => {
                if moe_tys.contains(&$ty) {
                    moe_gu_n4.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_gu_", $q, "_n4.spv"), 7, 20)?);
                    moe_gu_n8.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_gu_", $q, "_n8.spv"), 7, 20)?);
                    moe_gu_n16.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_gu_", $q, "_n16.spv"), 7, 20)?);
                    moe_gu_n32.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_gu_", $q, "_n32.spv"), 7, 20)?);
                    moe_gu_n64.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_gu_", $q, "_n64.spv"), 7, 20)?);
                    moe_dn_n4.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dn_", $q, "_n4.spv"), 4, 16)?);
                    moe_dn_n8.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dn_", $q, "_n8.spv"), 4, 16)?);
                    moe_dn_n16.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dn_", $q, "_n16.spv"), 4, 16)?);
                    moe_dn_n32.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dn_", $q, "_n32.spv"), 4, 16)?);
                    moe_dn_n64.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dn_", $q, "_n64.spv"), 4, 16)?);
                    moe_dec_gu.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dec_gu_", $q, ".spv"), 5, 8)?);
                    moe_dec_dn.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_dec_dn_", $q, ".spv"), 6, 12)?);
                    moe_v_gu.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_", $q, ".spv"), 5, 16)?);
                    moe_v_gu_k1.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_k1_", $q, ".spv"), 5, 16)?);
                    moe_v_gu_k2.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_k2_", $q, ".spv"), 5, 16)?);
                    moe_v_dn.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_", $q, ".spv"), 4, 16)?);
                    moe_v_dn_k1.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_k1_", $q, ".spv"), 4, 16)?);
                    moe_v_dn_k2.insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_k2_", $q, ".spv"), 4, 16)?);
                    moe_v_gu_km[0].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_km_k2_", $q, ".spv"), 5, 16)?);
                    moe_v_gu_km[1].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_km_k3_", $q, ".spv"), 5, 16)?);
                    moe_v_gu_km[2].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_km_k4_", $q, ".spv"), 5, 16)?);
                    moe_v_gu_km[3].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_gu_km_k5_", $q, ".spv"), 5, 16)?);
                    moe_v_dn_km[0].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_km_k2_", $q, ".spv"), 4, 16)?);
                    moe_v_dn_km[1].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_km_k3_", $q, ".spv"), 4, 16)?);
                    moe_v_dn_km[2].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_km_k4_", $q, ".spv"), 4, 16)?);
                    moe_v_dn_km[3].insert($ty, shader_pipeline_w32!(&ctx, concat!("moe_v_dn_km_k5_", $q, ".spv"), 4, 16)?);
                }
                if used_tys.contains(&$ty) {
                    gemv_k_q8.insert($ty, shader_pipeline_w32!(&ctx, concat!("gemv_k_", $q, ".spv"), 3, 12)?);
                    gemv_k_q8_k1.insert($ty, shader_pipeline_w32!(&ctx, concat!("gemv_k_k1_", $q, ".spv"), 3, 12)?);
                    gemv_k_q8_k2.insert($ty, shader_pipeline_w32!(&ctx, concat!("gemv_k_k2_", $q, ".spv"), 3, 12)?);
                    gemv_k_q8_k3.insert($ty, shader_pipeline_w32!(&ctx, concat!("gemv_k_k3_", $q, ".spv"), 3, 12)?);
                    gemv_k_q8_k4.insert($ty, shader_pipeline_w32!(&ctx, concat!("gemv_k_k4_", $q, ".spv"), 3, 12)?);
                    shortlist_gemv.insert($ty, shader_pipeline_w32!(&ctx, concat!("shortlist_gemv_", $q, ".spv"), 4, 8)?);
                    embed_dequant.insert($ty, shader_pipeline_w32!(&ctx, concat!("embed_dequant_", $q, ".spv"), 4, 36)?);
                }
            };
        }
        load_moe_var!(8, "8");
        load_moe_var!(11, "11");
        load_moe_var!(12, "12");
        load_moe_var!(13, "13");
        load_moe_var!(14, "14");
        load_moe_var!(23, "23");
        embed_dequant.insert(2, shader_pipeline_w32!(&ctx, "embed_dequant_2.spv", 4, 36)?);
        gemv_k_q8.insert(2, shader_pipeline_w32!(&ctx, "gemv_k_2.spv", 3, 12)?);
        gemv_k_q8_k1.insert(2, shader_pipeline_w32!(&ctx, "gemv_k_k1_2.spv", 3, 12)?);
        gemv_k_q8_k2.insert(2, shader_pipeline_w32!(&ctx, "gemv_k_k2_2.spv", 3, 12)?);
        gemv_k_q8_k3.insert(2, shader_pipeline_w32!(&ctx, "gemv_k_k3_2.spv", 3, 12)?);
        gemv_k_q8_k4.insert(2, shader_pipeline_w32!(&ctx, "gemv_k_k4_2.spv", 3, 12)?);
        let moe_decode_topk = OnceCell::new();
        moe_decode_topk
            .set(shader_pipeline_w32!(&ctx, "moe_decode_topk.comp.spv", 7, 16)?)
            .ok();
        let moe_scatter_add = OnceCell::new();
        moe_scatter_add
            .set(shader_pipeline!(&ctx, "moe_scatter_add.comp.spv", 7, 16)?)
            .ok();
        let gdn_conv_silu = OnceCell::new();
        gdn_conv_silu
            .set(shader_pipeline_w32!(&ctx, "gdn_conv_silu.comp.spv", 4, 16)?)
            .ok();
        let gdn_chunk_wy = OnceCell::new();
        gdn_chunk_wy
            .set(shader_pipeline_w32!(&ctx, "gdn_chunk_wy.comp.spv", 11, 20)?)
            .ok();
        let gdn_chunk_scan = OnceCell::new();
        gdn_chunk_scan
            .set(shader_pipeline_w32!(&ctx, "gdn_chunk_scan.comp.spv", 8, 20)?)
            .ok();
        let gdn_gate_norm = OnceCell::new();
        gdn_gate_norm
            .set(shader_pipeline_w32!(&ctx, "gdn_gate_norm.comp.spv", 6, 16)?)
            .ok();
        let gdn_decode_step = OnceCell::new();
        gdn_decode_step
            .set(shader_pipeline_w32!(&ctx, "gdn_decode_step.comp.spv", 8, 48)?)
            .ok();
        let dev_gdn_state_buf = OnceCell::new();
        let rmsnorm_res_f32 = OnceCell::new();
        rmsnorm_res_f32
            .set(shader_pipeline!(&ctx, "rmsnorm_res_f32.comp.spv", 7, 20)?)
            .ok();
        let dev_static_buf = OnceCell::new();
        let gemm_f32 = OnceCell::new();
        gemm_f32
            .set(shader_pipeline!(&ctx, "gemm_f32.comp.spv", 3, 12)?)
            .ok();
        let gemm_f32_q8x = OnceCell::new();
        gemm_f32_q8x
            .set(shader_pipeline_w32!(&ctx, "gemm_f32_q8x.comp.spv", 3, 12)?)
            .ok();
        let gemv_k_f32 = OnceCell::new();
        gemv_k_f32
            .set(shader_pipeline_w32!(&ctx, "batch_gemv_f32.comp.spv", 3, 12)?)
            .ok();
        let gemv_k_f32_q8 = vec![
            shader_pipeline_w32!(&ctx, "gemv_k_f32_q8_k1.spv", 3, 12)?,
            shader_pipeline_w32!(&ctx, "gemv_k_f32_q8_k2.spv", 3, 12)?,
            shader_pipeline_w32!(&ctx, "gemv_k_f32_q8_k3.spv", 3, 12)?,
            shader_pipeline_w32!(&ctx, "gemv_k_f32_q8_k4.spv", 3, 12)?,
            shader_pipeline_w32!(&ctx, "gemv_k_f32_q8_k5.spv", 3, 12)?,
        ];
        let gdn_verify_step = OnceCell::new();
        gdn_verify_step
            .set(shader_pipeline_w32!(&ctx, "gdn_verify_step.comp.spv", 12, 64)?)
            .ok();
        let attn_prep_k_q8 = OnceCell::new();
        attn_prep_k_q8
            .set(shader_pipeline_w32!(&ctx, "attn_prep_k_q8.comp.spv", 10, 68)?)
            .ok();
        let attn_verify_q8 = OnceCell::new();
        attn_verify_q8
            .set(shader_pipeline_w32!(&ctx, "attn_verify_q8.comp.spv", 6, 36)?)
            .ok();
        let attn_verify_q8_split = OnceCell::new();
        attn_verify_q8_split
            .set(shader_pipeline_w32!(&ctx, "attn_verify_q8_split.comp.spv", 4, 40)?)
            .ok();
        let attn_verify_q8_reduce = OnceCell::new();
        attn_verify_q8_reduce
            .set(shader_pipeline_w32!(&ctx, "attn_verify_q8_reduce.comp.spv", 4, 20)?)
            .ok();
        let eagle_prep_k = OnceCell::new();
        eagle_prep_k
            .set(shader_pipeline_w32!(&ctx, "attn_prep_k_llama.spv", 10, 68)?)
            .ok();
        let eagle_verify = OnceCell::new();
        eagle_verify
            .set(shader_pipeline_w32!(&ctx, "attn_verify_llama.spv", 6, 36)?)
            .ok();
        let eagle_verify_reduce = OnceCell::new();
        eagle_verify_reduce
            .set(shader_pipeline_w32!(&ctx, "attn_verify_reduce_llama.spv", 4, 20)?)
            .ok();
        let moe_verify_route = OnceCell::new();
        moe_verify_route
            .set(shader_pipeline_w32!(&ctx, "moe_verify_route.comp.spv", 2, 20)?)
            .ok();
        let moe_prefill_route = OnceCell::new();
        moe_prefill_route
            .set(shader_pipeline_w32!(&ctx, "moe_prefill_route.comp.spv", 8, 64)?)
            .ok();
        let moe_verify_reduce = OnceCell::new();
        moe_verify_reduce
            .set(shader_pipeline!(&ctx, "moe_verify_reduce.comp.spv", 4, 12)?)
            .ok();
        let argmax_k = OnceCell::new();
        argmax_k
            .set(shader_pipeline_w32!(&ctx, "argmax_k.comp.spv", 2, 4)?)
            .ok();
        let topk_verify = OnceCell::new();
        topk_verify
            .set(shader_pipeline_w32!(&ctx, "topk_verify.comp.spv", 2, 8)?)
            .ok();
        let mtp_prep = OnceCell::new();
        mtp_prep
            .set(shader_pipeline_w32!(&ctx, "mtp_prep.comp.spv", 5, 8)?)
            .ok();
        let shortlist_topk = OnceCell::new();
        shortlist_topk
            .set(shader_pipeline_w32!(&ctx, "shortlist_topk.comp.spv", 3, 4)?)
            .ok();
        let shortlist_topk_p1 = OnceCell::new();
        shortlist_topk_p1
            .set(shader_pipeline_w32!(&ctx, "shortlist_topk_p1.comp.spv", 3, 4)?)
            .ok();
        let shortlist_topk_p2 = OnceCell::new();
        shortlist_topk_p2
            .set(shader_pipeline_w32!(&ctx, "shortlist_topk_p2.comp.spv", 3, 4)?)
            .ok();
        let silu_mul_q8_1 = OnceCell::new();
        silu_mul_q8_1
            .set(shader_pipeline!(&ctx, "silu_mul_q8_1.comp.spv", 4, 12)?)
            .ok();
        let add_rmsnorm_q8_1 = OnceCell::new();
        add_rmsnorm_q8_1
            .set(shader_pipeline!(&ctx, "add_rmsnorm_q8_1.comp.spv", 8, 16)?)
            .ok();
        let softmax = OnceCell::new();
        softmax
            .set(shader_pipeline!(&ctx, "softmax_causal.comp.spv", 2, 16)?)
            .ok();
        let attn_q_buf = Buffer::new(&ctx, 16 << 20, full_usage, true)?;
        let attn_k_buf = Buffer::new(&ctx, 16 << 20, full_usage, true)?;
        let attn_v_buf = Buffer::new(&ctx, 16 << 20, full_usage, true)?;
        let attn_g_buf = Buffer::new(&ctx, 16 << 20, full_usage, true)?;
        let attn_o_buf = Buffer::new_host_cached(&ctx, 16 << 20, full_usage)?;
        let f32_w_buf = Buffer::new(&ctx, 4 << 20, full_usage, true)?;
        let f32_x_buf = Buffer::new(&ctx, 16 << 20, full_usage, true)?;
        let f32_y_buf = Buffer::new_host_cached(&ctx, 16 << 20, full_usage)?;
        let sm_s_buf = Buffer::new(&ctx, 8 << 20, full_usage, true)?;
        let sm_p_buf = Buffer::new_host_cached(&ctx, 4 << 20, full_usage)?;
        Ok(Self {
            file,
            config,
            flags,
            tensors,
            pipelines,
            x_buf,
            y_buf,
            px_buf,
            py_buf,
            dev_y_buf,
            dev_hidden_buf,
            dev_delta_buf,
            gemm_iq4xs,
            gemm_iq4xs_8x8,
            iq4xs_to_mmq,
            gemm_mmq,
            quantize_x_q8_1,
            gemm_iq4xs_dot4,
            gemm_q3k_dot4,
            gemm_q4k_dot4,
            gemm_q5k_dot4,
            gemm_q6k_dot4,
            gemm_q8_0_dot4,
            gemm_q4_0_dot4,
            gemm_iq4xs_dot4_n16,
            gemm_q3k_dot4_n16,
            gemm_q4k_dot4_n16,
            gemm_q5k_dot4_n16,
            gemm_q6k_dot4_n16,
            gemm_q8_0_dot4_n16,
            gemm_q8_0_dot4_n128,
            gemm_q3k_dot4_n128,
            gemm_q4k_dot4_n128,
            gemm_q5k_dot4_n128,
            gemm_q6k_dot4_n128,
            gemm_iq4xs_dot4_n128,
            gemm_iq4xs_dot4_128x64,
            gemm_iq4xs_f16,
            xq_buf,
            mmq_buf,
            gemm_iq4xs_n32,
            gemm_q4_0,
            gemm_q8_0,
            gemm_q3k,
            gemm_q5k,
            gemm_q6k,
            integrity_pipeline,
            partial_buf,
            verify_gemm_pipeline,
            verify_gemm_q8_pipeline,
            verify_gemm_multi_pipeline,
            verify_gemm_multi_q8_pipeline,
            verify_moe_pipeline,
            freivalds_buf,
            verify_out_buf,
            flash_attn_pipeline,
            flash_attn_f16_pipeline,
            flash_attn_q8_pipeline,
            attn_prep_pipeline,
            attn_prep_q8_pipeline,
            attn_decode_q8_pipeline,
            dev_kv_buf,
            moe_gu_n4,
            moe_gu_n8,
            moe_gu_n16,
            moe_gu_n32,
            moe_gu_n64,
            moe_dn_n4,
            moe_dn_n8,
            moe_dn_n16,
            moe_dn_n32,
            moe_dn_n64,
            moe_dec_gu,
            moe_dec_dn,
            gemv_k_q8,
            gemv_k_q8_k1,
            gemv_k_q8_k2,
            gemv_k_q8_k3,
            gemv_k_q8_k4,
            gemv_k_f32,
            gemv_k_f32_q8,
            embed_dequant,
            moe_v_gu,
            moe_v_gu_k1,
            moe_v_gu_k2,
            moe_v_gu_km,
            moe_v_dn,
            moe_v_dn_k1,
            moe_v_dn_k2,
            moe_v_dn_km,
            gdn_verify_step,
            attn_prep_k_q8,
            attn_verify_q8,
            attn_verify_q8_split,
            attn_verify_q8_reduce,
            eagle_prep_k,
            eagle_verify,
            eagle_verify_reduce,
            attn_split_buf,
            eagle3: OnceCell::new(),
            moe_verify_route,
            moe_prefill_route,
            moe_verify_reduce,
            argmax_k,
            topk_verify,
            mtp_prep,
            shortlist_gemv,
            shortlist_topk,
            shortlist_topk_p1,
            shortlist_topk_p2,
            moe_decode_topk,
            moe_scatter_add,
            gdn_conv_silu,
            gdn_chunk_wy,
            gdn_chunk_scan,
            gdn_gate_norm,
            gdn_decode_step,
            dev_gdn_state_buf,
            rmsnorm_res_f32,
            dev_static_buf,
            attn_q_buf,
            attn_k_buf,
            attn_v_buf,
            attn_g_buf,
            attn_o_buf,
            gemm_f32,
            gemm_f32_q8x,
            silu_mul_q8_1,
            add_rmsnorm_q8_1,
            softmax,
            f32_w_buf,
            f32_x_buf,
            f32_y_buf,
            sm_s_buf,
            sm_p_buf,
            buffers,
            total_weight_bytes,
            decode_cache: std::sync::Mutex::new(None),
            verify_cache: std::sync::Mutex::new(None),
            mtp_cache: std::sync::Mutex::new(None),
            lock_file,
            ctx,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorRef> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor '{name}' is not resident"))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        let info = self.file.find_tensor(name).ok_or_else(|| anyhow!("missing"))?;
        let bytes = self.file.tensor_bytes(info);
        if tensor.ty == 0 {
            if bytes.len() < tensor.n_in * 4 {
                bail!("F32 tensor '{name}' is truncated");
            }
            Ok((0..tensor.n_in)
                .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect())
        } else {
            dequant_row(tensor.ty, bytes, tensor.n_in)
        }
    }

    pub fn read_f32_all(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        let info = self.file.find_tensor(name).ok_or_else(|| anyhow!("missing"))?;
        let bytes = self.file.tensor_bytes(info);
        let mut out = Vec::with_capacity(tensor.n_rows * tensor.n_in);
        for row in 0..tensor.n_rows {
            let start = row * tensor.row_bytes;
            let slice = &bytes[start..start + tensor.row_bytes];
            out.extend_from_slice(&dequant_row(tensor.ty, slice, tensor.n_in)?);
        }
        Ok(out)
    }

    pub fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let tensor = self.tensor("token_embd.weight")?;
        if token >= tensor.n_rows {
            bail!("token {token} is outside the vocabulary");
        }
        let mut bytes = vec![0u8; tensor.row_bytes];
        self.buffers[tensor.buffer_index]
            .read_at((token * tensor.row_bytes) as u64, &mut bytes)?;
        dequant_row(tensor.ty, &bytes, tensor.n_in)
    }

    pub fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let tensor = self.tensor("output.weight")?;
        self.linear("output.weight", hidden, 0, tensor.n_rows)
    }


    pub(crate) fn ensure_dev_kv_buf_bytes(&self, min_bytes: u64) -> Result<&Buffer> {
        if let Some(b) = self.dev_kv_buf.get() {
            return Ok(b);
        }
        let full_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let b = Buffer::new(&self.ctx, min_bytes.max(16 << 20), full_usage, false)?;
        let _ = self.dev_kv_buf.set(b);
        Ok(self.dev_kv_buf.get().unwrap())
    }

    fn ensure_dev_kv_buf(&self) -> Result<&Buffer> {
        self.ensure_dev_kv_buf_bytes(64 << 20)
    }

    pub(super) fn ensure_dev_gdn_buf(&self) -> Result<&Buffer> {
        if let Some(b) = self.dev_gdn_state_buf.get() {
            return Ok(b);
        }
        let full_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let b = Buffer::new(&self.ctx, 56 << 20, full_usage, false)?;
        let _ = self.dev_gdn_state_buf.set(b);
        Ok(self.dev_gdn_state_buf.get().unwrap())
    }

    pub(super) const GDN_SLOT_BYTES: u64 = 1_310_720;

    pub(super) fn pack_gdn_state_f16(src: &[f32], heads: usize, s: usize) -> Vec<u32> {
        let half_s = s / 2;
        let mut out = vec![0u32; heads * half_s * s];
        for h in 0..heads {
            for p in 0..half_s {
                let r0 = (h * s + p * 2) * s;
                let r1 = (h * s + p * 2 + 1) * s;
                let dst = (h * half_s + p) * s;
                for j in 0..s {
                    let lo = half::f16::from_f32(src[r0 + j]).to_bits() as u32;
                    let hi = half::f16::from_f32(src[r1 + j]).to_bits() as u32;
                    out[dst + j] = lo | (hi << 16);
                }
            }
        }
        out
    }

    pub(super) fn unpack_gdn_state_f16(src: &[u32], dst: &mut [f32], heads: usize, s: usize) {
        let half_s = s / 2;
        for h in 0..heads {
            for p in 0..half_s {
                let r0 = (h * s + p * 2) * s;
                let r1 = (h * s + p * 2 + 1) * s;
                let sbase = (h * half_s + p) * s;
                for j in 0..s {
                    let w = src[sbase + j];
                    dst[r0 + j] = half::f16::from_bits((w & 0xFFFF) as u16).to_f32();
                    dst[r1 + j] = half::f16::from_bits((w >> 16) as u16).to_f32();
                }
            }
        }
    }

    fn ensure_dev_static_buf(&self) -> Result<&Buffer> {
        if let Some(b) = self.dev_static_buf.get() {
            return Ok(b);
        }
        let full_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let b = Buffer::new(&self.ctx, 16 << 20, full_usage, false)?;
        let _ = self.dev_static_buf.set(b);
        Ok(self.dev_static_buf.get().unwrap())
    }

    fn gemm_pipeline(&self, ty: u32) -> Result<&Pipeline> {
        match ty {
            0 => self.gemm_f32.get(),
            23 => if self.flags.f16_iq4xs {
                self.gemm_iq4xs_f16.get()
            } else if self.flags.gemm_4x4 {
                self.gemm_iq4xs.get()
            } else if self.flags.mmq_conv {
                self.gemm_mmq.get()
            } else {
                self.gemm_iq4xs_8x8.get()
            },
            2 => self.gemm_q4_0.get(),
            8 => self.gemm_q8_0.get(),
            11 => self.gemm_q3k.get(),
            13 => self.gemm_q5k.get(),
            14 => self.gemm_q6k.get(),
            other => bail!("no GEMM pipeline for type {other}"),
        }
        .ok_or_else(|| anyhow!("GEMM pipeline missing"))
    }

    fn gemm_dot4_pipeline(&self, ty: u32) -> Option<&Pipeline> {
        match ty {
            2 => self.gemm_q4_0_dot4.get(),
            8 => self.gemm_q8_0_dot4.get(),
            11 => self.gemm_q3k_dot4.get(),
            12 => self.gemm_q4k_dot4.get(),
            13 => self.gemm_q5k_dot4.get(),
            14 => self.gemm_q6k_dot4.get(),
            23 => if self.flags.use_128 {
                self.gemm_iq4xs_dot4_128x64.get()
            } else {
                self.gemm_iq4xs_dot4.get()
            },
            _ => None,
        }
    }

    fn gemm_dot4_n16_pipeline(&self, ty: u32) -> Option<&Pipeline> {
        match ty {
            8 => self.gemm_q8_0_dot4_n16.get(),
            11 => self.gemm_q3k_dot4_n16.get(),
            12 => self.gemm_q4k_dot4_n16.get(),
            13 => self.gemm_q5k_dot4_n16.get(),
            14 => self.gemm_q6k_dot4_n16.get(),
            23 => self.gemm_iq4xs_dot4_n16.get(),
            _ => None,
        }
    }

    fn gemm_dot4_n128_pipeline(&self, ty: u32) -> Option<&Pipeline> {
        match ty {
            8 => self.gemm_q8_0_dot4_n128.get(),
            11 => self.gemm_q3k_dot4_n128.get(),
            12 => self.gemm_q4k_dot4_n128.get(),
            13 => self.gemm_q5k_dot4_n128.get(),
            14 => self.gemm_q6k_dot4_n128.get(),
            23 => self.gemm_iq4xs_dot4_n128.get(),
            _ => None,
        }
    }

    /// Selects the highest-throughput Dot4 GEMM pipeline and `(tile_rows, tile_tokens)`
    /// matching `(ty, rows, tokens)`.
    fn pick_gemm_dot4_pipeline(&self, ty: u32, rows: usize, tokens: usize) -> Option<(&Pipeline, u32, u32)> {
        if tokens <= 16 {
            if let Some(p16) = self.gemm_dot4_n16_pipeline(ty) {
                return Some((p16, 64, 16));
            }
        }
        if std::env::var_os("FLASHMOE_USE_N128").is_some()
            && ((tokens > 64 && rows >= 1024) || (tokens >= 512 && rows >= 512))
            && !self.flags.no_n128
        {
            if let Some(p128) = self.gemm_dot4_n128_pipeline(ty) {
                return Some((p128, 64, 128));
            }
        }
        let p64 = self.gemm_dot4_pipeline(ty)?;
        let tr = if ty == 23 && self.flags.use_128 { 128 } else { 64 };
        Some((p64, tr, 64))
    }


    fn check_freivalds_header(&self, names: &[&str], stride: usize, moe_msg: bool) -> Result<Option<usize>> {
        let mut hdr = [0u32; 2];
        self.verify_out_buf.read(&mut hdr)?;
        if hdr[0] == 0 {
            return Ok(None);
        }
        if (hdr[0] & 0x8000_0000) != 0 {
            return Ok(Some(usize::MAX));
        }
        let bit = hdr[0].trailing_zeros() as usize;
        let tok = hdr[1] as usize;
        let idx = bit.min(names.len().saturating_sub(1));
        let mut pair = [0.0f32; 2];
        let diag_idx = if bit < stride { tok * stride + bit } else { tok };
        let diag_off = 16 + diag_idx * 8;
        if (diag_off + 8) as u64 <= self.verify_out_buf.size {
            self.verify_out_buf.read_at(diag_off as u64, &mut pair)?;
        }
        let kind = if moe_msg { "MoE Freivalds" } else { "Freivalds" };
        eprintln!(
            "bitflip: {kind} check failed on '{}' tok={tok} (err={:.4}, rel={:.4})",
            names[idx], pair[0], pair[1]
        );
        Ok(Some(bit))
    }

    fn prepare_verify_multi<'a>(
        &'a self,
        use_q8: bool,
        x_buf: &Buffer,
        x_off: u64,
        x_bytes: u64,
        cols: usize,
        tokens: usize,
        targets: &[(&'a str, &Buffer, u64, u64, usize, &TensorRef)],
    ) -> Option<(&'a Pipeline, vk::DescriptorSet, [u8; 48], Vec<&'a str>, u32)> {
        let vm = if use_q8 {
            self.verify_gemm_multi_q8_pipeline.get()?
        } else {
            self.verify_gemm_multi_pipeline.get()?
        };
        let mut picked: Vec<(&'a str, &Buffer, u64, u64, usize, u64, f32)> = Vec::with_capacity(4);
        for &(name, y_buf, y_off, y_bytes, rows, t) in targets {
            if let Some(fo) = t.freivalds_offset {
                picked.push((name, y_buf, y_off, y_bytes, rows, fo, t.freivalds_norm));
                if picked.len() == 4 {
                    break;
                }
            }
        }
        let count = picked.len();
        if count == 0 || (16 + tokens * count * 8) as u64 > self.verify_out_buf.size {
            return None;
        }
        let dummy_y = BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: 4 };
        let dummy_s = BufferSlice { buffer: self.freivalds_buf.buffer, offset: 0, size: 4 };
        let mut slices = Vec::with_capacity(10);
        slices.push(BufferSlice { buffer: x_buf.buffer, offset: x_off, size: x_bytes });
        slices.push(BufferSlice {
            buffer: self.verify_out_buf.buffer,
            offset: 0,
            size: (16 + tokens * count * 8) as u64,
        });
        for i in 0..4 {
            if i < count {
                let (_, y_buf, y_off, y_bytes, _, _, _) = picked[i];
                slices.push(BufferSlice { buffer: y_buf.buffer, offset: y_off, size: y_bytes });
            } else {
                slices.push(dummy_y);
            }
        }
        for i in 0..4 {
            if i < count {
                let (_, _, _, _, _, fo, _) = picked[i];
                slices.push(BufferSlice { buffer: self.freivalds_buf.buffer, offset: fo * 4, size: (cols * 4) as u64 });
            } else {
                slices.push(dummy_s);
            }
        }
        let set = vm.prepare_ranges(&slices);
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyMultiPush {
            tokens: u32,
            cols: u32,
            count: u32,
            _pad: u32,
            rows: [u32; 4],
            norms: [f32; 4],
        }
        let mut rows = [0u32; 4];
        let mut norms = [0.0f32; 4];
        let mut names = Vec::with_capacity(count);
        for (i, &(name, _, _, _, r, _, norm)) in picked.iter().enumerate() {
            rows[i] = r as u32;
            norms[i] = norm;
            names.push(name);
        }
        let push = VerifyMultiPush { tokens: tokens as u32, cols: cols as u32, count: count as u32, _pad: 0, rows, norms };
        let mut push_bytes = [0u8; 48];
        push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
        let dispatch_x = if use_q8 { (tokens as u32).div_ceil(4) } else { tokens as u32 };
        Some((vm, set, push_bytes, names, dispatch_x))
    }


    pub fn verify_weights(&self, repair: bool) -> Result<usize> {
        self.verify_weights_matching(repair, |_| true)
    }

    pub fn verify_exps_weights(&self, max_layers: usize, repair: bool) -> Result<usize> {
        self.verify_weights_matching(repair, |name| {
            layer_index(name).is_some_and(|l| l < max_layers)
                && (name.contains("gate_exps")
                    || name.contains("up_exps")
                    || name.contains("gate_up_exps"))
        })
    }

    pub fn verify_weights_matching<F>(&self, repair: bool, pred: F) -> Result<usize>
    where
        F: Fn(&str) -> bool,
    {
        let p = self.integrity_pipeline.get().unwrap();
        let max_groups = (self.partial_buf.size / 8) as u32;
        let entries: Vec<(&String, &TensorRef)> =
            self.tensors.iter().filter(|(name, _)| pred(name)).collect();
        let mut damaged = 0usize;
        let mut idx = 0usize;

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { n_words: u32, out_offset: u32 }

        while idx < entries.len() {
            let mut end = idx;
            let mut total_groups = 0u32;
            let mut batch: Vec<(&str, &TensorRef, u32, u32, u32)> = Vec::new();
            while end < entries.len() && batch.len() < 128 {
                let (name, tensor) = entries[end];
                let words = (tensor.n_bytes / 4) as u32;
                let groups = words.div_ceil(1024);
                if !batch.is_empty() && total_groups + groups > max_groups {
                    break;
                }
                if groups > max_groups {
                    bail!("partial buffer too small for '{}'", name);
                }
                batch.push((name.as_str(), tensor, words, groups, total_groups));
                total_groups += groups;
                end += 1;
            }
            idx = end;

            let mut sets = Vec::with_capacity(batch.len());
            for &(_, tensor, words, _, _) in &batch {
                let buffer = &self.buffers[tensor.buffer_index];
                sets.push(p.prepare_ranges(&[
                    BufferSlice { buffer: buffer.buffer, offset: 0, size: (words * 4) as u64 },
                    BufferSlice { buffer: self.partial_buf.buffer, offset: 0, size: (total_groups * 8) as u64 },
                ]));
            }
            self.ctx.submit_one(|cb| {
                unsafe {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    for (i, &(_, _, words, groups, out_off)) in batch.iter().enumerate() {
                        let push = Push { n_words: words, out_offset: out_off };
                        p.bind_prepared(cb, sets[i]);
                        self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        self.ctx.device.cmd_dispatch(cb, groups, 1, 1);
                    }
                    barrier(&self.ctx, cb, self.partial_buf.buffer);
                }
                Ok(())
            })?;

            let mut partial = vec![0u32; total_groups as usize * 2];
            self.partial_buf.read(&mut partial)?;
            for &(name, tensor, _, groups, out_off) in &batch {
                let start = out_off as usize * 2;
                let end = start + groups as usize * 2;
                let mut xor = 0u32;
                let mut sum = 0u32;
                for pair in partial[start..end].chunks_exact(2) {
                    xor ^= pair[0];
                    sum = sum.wrapping_add(pair[1]);
                }
                if xor == tensor.checksum_xor && sum == tensor.checksum_sum { continue; }
                damaged += 1;
                if !repair { continue; }
                let info = self.file.find_tensor(name).unwrap();
                let bytes = self.file.tensor_bytes(info);
                self.buffers[tensor.buffer_index].write(bytes)?;
                let (nx, ns) = weight_checksum(bytes);
                if nx != tensor.checksum_xor || ns != tensor.checksum_sum { bail!("repair failed"); }
                self.file.drop_cache_range(self.file.data_offset + info.offset, info.n_bytes);
                eprintln!("integrity: repaired tensor '{name}'");
            }
        }
        Ok(damaged)
    }

    pub fn flip_byte(&self, name: &str, offset: u64) -> Result<()> {
        self.flip_mask(name, offset, 1)
    }

    pub fn flip_mask(&self, name: &str, offset: u64, mask: u8) -> Result<()> {
        let t = self.tensor(name)?;
        let b = &self.buffers[t.buffer_index];
        if offset >= b.size { bail!("offset outside buffer"); }
        let mut byte = [0u8; 1];
        b.read_at(offset, &mut byte)?;
        byte[0] ^= mask;
        b.write_at(offset, &byte)
    }
}

fn barrier(ctx: &Context, cb: vk::CommandBuffer, buffer: vk::Buffer) {
    unsafe {
        let b = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        ctx.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &[b], &[]);
    }
}


fn weight_checksum(bytes: &[u8]) -> (u32, u32) {
    let mut xor = 0u32;
    let mut sum = 0u32;
    for c in bytes.chunks_exact(4) {
        let word = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        xor ^= word;
        sum = sum.wrapping_add(word);
    }
    (xor, sum)
}

fn block_elems(ty: u32) -> usize {
    match ty { 2 | 8 => 32, _ => 256 }
}

fn layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (index, _) = rest.split_once('.')?;
    index.parse().ok()
}
