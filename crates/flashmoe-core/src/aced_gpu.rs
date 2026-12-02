use crate::aced::{sample_top_k, AcedConfig, AcedModel, AcedSession, KvCacheQuant, SimpleJsonTokenizer};
use crate::gemv::dispatch_type;
use crate::gguf::type_name;
use crate::vk::{Buffer, BufferSlice, Context, PersistentDescriptorPool, Pipeline};
use anyhow::{anyhow, bail, Result};
use ash::vk;
use ash::vk::Handle;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsPush {
    cols4: u32,
    eps: f32,
    add_delta: u32,
    write_h_out: u32,
    compute_sg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SiluMulPush {
    count4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaPush {
    head_dim: u32,
    kda_scale: f32,
    decay_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaConv4Push {
    kda_dim: u32,
    t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GateMulPush {
    count: u32,
    broadcast_stride: u32,
    mode: u32,
    alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KvAppendPush {
    mode: u32,
    pos: u32,
    kv_dim: u32,
    head_dim: u32,
    use_rope: u32,
    use_ste: u32,
    ring_cap: u32,
    rope_theta: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnStepPush {
    is_cross: u32,
    pos: u32,
    swa_window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    use_rope: u32,
    ring_cap: u32,
    causal_le: u32,
    rot_q_heads: u32,
    rot_kv_heads: u32,
    use_k_norm: u32,
    use_null_sink: u32,
    use_log_n: u32,
    train_seq_len: u32,
    rope_theta: f32,
    rms_eps: f32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoERouterPush {
    n_expert: u32,
    n_used: u32,
    n_ff_shared: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoEGuPush {
    n_ff: u32,
    cols: u32,
    qtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoEDownPush {
    rows: u32,
    cols: u32,
    n_used: u32,
    qtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnSplitPush {
    is_cross: u32,
    pos: u32,
    swa_window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    use_rope: u32,
    num_splits: u32,
    ring_cap: u32,
    causal_le: u32,
    rot_q_heads: u32,
    rot_kv_heads: u32,
    use_k_norm: u32,
    use_log_n: u32,
    train_seq_len: u32,
    rope_theta: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnGqaPush {
    is_cross: u32,
    pos: u32,
    swa_window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    use_rope: u32,
    num_splits: u32,
    ring_cap: u32,
    causal_le: u32,
    rot_q_heads: u32,
    rot_kv_heads: u32,
    use_k_norm: u32,
    use_null_sink: u32,
    use_log_n: u32,
    train_seq_len: u32,
    rope_theta: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnReducePush {
    head_dim: u32,
    num_splits: u32,
    use_null_sink: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmBatchPush {
    rows: u32,
    cols: u32,
    t: u32,
    qtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QuantizeXPush {
    tokens: u32,
    x_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmDot4Push {
    rows: u32,
    cols: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsBatchPush {
    cols4: u32,
    eps: f32,
    add_delta: u32,
    write_h_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SiluMulBatchPush {
    ffn4: u32,
    t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaBatchPush {
    head_dim: u32,
    n_heads: u32,
    t: u32,
    kda_scale: f32,
    decay_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoEGuBatchPush {
    n_ff: u32,
    cols: u32,
    n_used: u32,
    qtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoePrefillRoutePush {
    tokens: u32,
    n_expert: u32,
    n_used: u32,
    row_tiles_up: u32,
    row_tiles_dn: u32,
    off_up0: u32,
    off_up1: u32,
    off_up2: u32,
    off_up3: u32,
    off_up4: u32,
    off_dn0: u32,
    off_dn1: u32,
    off_dn2: u32,
    off_dn3: u32,
    off_dn4: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeGuGroupedPush {
    rows: u32,
    cols: u32,
    tile_offset: u32,
    reserved: u32,
    total_assigns: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeDnGroupedPush {
    rows: u32,
    cols: u32,
    tile_offset: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeScatterPush {
    tokens: u32,
    cols: u32,
    n_used: u32,
    add_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PrepCrossKPush {
    n_kv_heads: u32,
    head_dim: u32,
    use_rope: u32,
    rot_kv_heads: u32,
    use_k_norm: u32,
    rope_theta: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaPrepPush {
    head_dim: u32,
    n_heads: u32,
    kda_scale: f32,
    decay_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KdaScanPush {
    head_dim: u32,
    n_heads: u32,
    t: u32,
}

const PREFILL_CHUNK: usize = 512;

#[derive(Clone, Copy)]
struct WeightEntry {
    slice: BufferSlice,
    ty: u32,
    cols: usize,
    rows: usize,
}

enum StepOp {
    Barrier,
    Gemv {
        ty: u32,
        set: vk::DescriptorSet,
        push: GemvPush,
        gx: u32,
    },
    Rms {
        set: vk::DescriptorSet,
        push: RmsPush,
    },
    SiluMul {
        set: vk::DescriptorSet,
        push: SiluMulPush,
        gx: u32,
    },
    Kda {
        set: vk::DescriptorSet,
        push: KdaPush,
        gx: u32,
    },
    KdaPrep {
        set: vk::DescriptorSet,
        push: KdaPrepPush,
        gx: u32,
    },
    KdaScan {
        set: vk::DescriptorSet,
        push: KdaScanPush,
        gx: u32,
        gy: u32,
    },
    KdaConv4 {
        set: vk::DescriptorSet,
        push: KdaConv4Push,
        gx: u32,
    },
    GateMul {
        set: vk::DescriptorSet,
        push: GateMulPush,
        gx: u32,
    },
    KvAppend {
        set: vk::DescriptorSet,
        push: KvAppendPush,
        gx: u32,
    },
    AttnStep {
        single_set: vk::DescriptorSet,
        split_set: vk::DescriptorSet,
        reduce_set: vk::DescriptorSet,
        push: AttnStepPush,
        gx: u32,
    },
    MoERouter {
        set: vk::DescriptorSet,
        push: MoERouterPush,
    },
    MoEGu {
        set: vk::DescriptorSet,
        push: MoEGuPush,
        gx: u32,
        gy: u32,
    },
    MoEDown {
        set: vk::DescriptorSet,
        push: MoEDownPush,
        gx: u32,
    },
}

enum PrefillOp {
    Barrier,
    QuantizeQ8 {
        set: vk::DescriptorSet,
        cols: u32,
        src_buf: u64,
        src_off: u64,
    },
    Gemm {
        set: vk::DescriptorSet,
        rows: u32,
        cols: u32,
        qtype: u32,
    },
    GemmDot4 {
        set: vk::DescriptorSet,
        rows: u32,
        cols: u32,
        qtype: u32,
    },
    Rms {
        set: vk::DescriptorSet,
        push: RmsBatchPush,
    },
    SiluMul {
        set: vk::DescriptorSet,
        ffn4: u32,
    },
    Kda {
        set: vk::DescriptorSet,
        head_dim: u32,
        n_heads: u32,
        kda_scale: f32,
        decay_max: f32,
    },
    KdaPrep {
        set: vk::DescriptorSet,
        head_dim: u32,
        n_heads: u32,
        kda_scale: f32,
        decay_max: f32,
    },
    KdaScan {
        set: vk::DescriptorSet,
        head_dim: u32,
        n_heads: u32,
    },
    KdaConv4 {
        set: vk::DescriptorSet,
        kda_dim: u32,
        gx: u32,
    },
    GateMul {
        set: vk::DescriptorSet,
        per_tok_count: u32,
        broadcast_stride: u32,
        mode: u32,
        alpha: f32,
    },
    KvAppend {
        set: vk::DescriptorSet,
        push: KvAppendPush,
        gx: u32,
    },
    Attn {
        set: vk::DescriptorSet,
        push: AttnStepPush,
        gx: u32,
    },
    PrepCrossK {
        set: vk::DescriptorSet,
        push: PrepCrossKPush,
        gx: u32,
    },
    MoERouter {
        set: vk::DescriptorSet,
        push: MoERouterPush,
    },
    MoEGu {
        set: vk::DescriptorSet,
        push: MoEGuBatchPush,
        gx: u32,
        gy: u32,
    },
    MoEDown {
        set: vk::DescriptorSet,
        push: MoEDownPush,
        gx: u32,
    },
    IndirectBarrier,
    MoEGroupedRoute {
        set: vk::DescriptorSet,
        n_expert: u32,
        n_used: u32,
        row_tiles_up: u32,
        row_tiles_dn: u32,
        cap_up: u32,
        cap_dn: u32,
    },
    MoEGroupedGu {
        set: vk::DescriptorSet,
        rows: u32,
        cols: u32,
        qtype: u32,
        cap_up: u32,
        n_used: u32,
    },
    MoEGroupedDown {
        set: vk::DescriptorSet,
        rows: u32,
        cols: u32,
        qtype: u32,
        cap_dn: u32,
        n_used: u32,
    },
    MoEGroupedScatter {
        set: vk::DescriptorSet,
        cols: u32,
        n_used: u32,
    },
}

fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn whole_slice(buf: &Buffer) -> BufferSlice {
    BufferSlice {
        buffer: buf.buffer,
        offset: 0,
        size: buf.size,
    }
}

fn sub_slice(buf: &Buffer, offset: u64, size: u64) -> BufferSlice {
    BufferSlice {
        buffer: buf.buffer,
        offset,
        size,
    }
}

fn load_spv_pipeline(
    ctx: &Context,
    spv: &[u8],
    n_buffers: u32,
    push_size: u32,
    wave32: bool,
) -> Result<Pipeline> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    if wave32 {
        Pipeline::new_with_subgroup_size(ctx, &code, n_buffers, push_size, Some(32))
    } else {
        Pipeline::new(ctx, &code, n_buffers, push_size)
    }
}

fn alloc_buf(ctx: &Context, size_bytes: u64) -> Result<Buffer> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    Buffer::new(ctx, size_bytes.max(16), usage, true)
}

fn zero_buf(buf: &Buffer) -> Result<()> {
    let zeros = vec![0u8; buf.size as usize];
    buf.write(&zeros)
}

pub struct AcedGpuSession {
    pub model: AcedModel,
    pub pos: usize,
    pub max_ctx: usize,
    pub kv_quant: KvCacheQuant,
    use_q84: bool,
    _desc_pool: PersistentDescriptorPool,
    _weight_slab: Buffer,
    gemv_pipelines: HashMap<u32, Pipeline>,
    rmsnorm_pipe: Pipeline,
    silu_mul_pipe: Pipeline,
    kda_pipe: Pipeline,
    kda_conv4_pipe: Pipeline,
    gate_mul_pipe: Pipeline,
    kv_append_pipe: Pipeline,
    attn_step_pipe: Pipeline,
    attn_split_pipe: Pipeline,
    attn_reduce_pipe: Pipeline,
    moe_router_pipe: Pipeline,
    moe_gu_pipe: Pipeline,
    moe_down_pipe: Pipeline,
    gemm_batch_pipe: Pipeline,
    quantize_x_q8_1_pipe: Pipeline,
    gemm_iq4xs_dot4_pipe: Pipeline,
    gemm_iq4xs_dot4_n16_pipe: Pipeline,
    gemm_iq4xs_dot4_n128_pipe: Pipeline,
    gemm_q8_0_dot4_pipe: Pipeline,
    gemm_q8_0_dot4_n16_pipe: Pipeline,
    gemm_q8_0_dot4_n128_pipe: Pipeline,
    gemm_f32_q8x_pipe: Pipeline,
    rms_batch_pipe: Pipeline,
    silu_batch_pipe: Pipeline,
    kda_batch_pipe: Pipeline,
    kv_append_batch_pipe: Pipeline,
    attn_batch_pipe: Pipeline,
    kv_append_q84_pipe: Pipeline,
    prep_cross_k_q84_pipe: Pipeline,
    attn_batch_q84_pipe: Pipeline,
    attn_gqa_q84_pipe: Pipeline,
    kda_prep_pipe: Pipeline,
    kda_scan_pipe: Pipeline,
    moe_router_batch_pipe: Pipeline,
    moe_gu_batch_pipe: Pipeline,
    moe_down_batch_pipe: Pipeline,
    moe_prefill_route_pipe: Pipeline,
    moe_scatter_add_pipe: Pipeline,
    moe_gu_grouped: HashMap<u32, [Pipeline; 5]>,
    moe_dn_grouped: HashMap<u32, [Pipeline; 5]>,
    emb_buf: Buffer,
    _h_a: Buffer,
    _h_b: Buffer,
    _xn: Buffer,
    _q_buf: Buffer,
    _k_buf: Buffer,
    _v_buf: Buffer,
    _g_buf: Buffer,
    _beta_buf: Buffer,
    _out_gate_buf: Buffer,
    _shexp_gate_buf: Buffer,
    _attn_out: Buffer,
    _attn_split: Buffer,
    _d_attn: Buffer,
    _d_ffn: Buffer,
    _enc_ffn_gu: Buffer,
    _enc_ffn_act: Buffer,
    _kv_tmp: Buffer,
    _router_logits: Buffer,
    _shexp_gu: Buffer,
    _act_s: Buffer,
    _down_s: Buffer,
    _sel_exp: Buffer,
    _sel_w: Buffer,
    _act_exp: Buffer,
    pf_emb_buf: Buffer,
    _pf_h_a: Buffer,
    _pf_h_b: Buffer,
    pf_xn: Buffer,
    _pf_q_buf: Buffer,
    _pf_k_buf: Buffer,
    _pf_v_buf: Buffer,
    _pf_g_buf: Buffer,
    _pf_beta_buf: Buffer,
    _pf_out_gate_buf: Buffer,
    _pf_shexp_gate_buf: Buffer,
    _pf_attn_out: Buffer,
    _pf_d_attn: Buffer,
    _pf_d_ffn: Buffer,
    _pf_enc_ffn_gu: Buffer,
    _pf_enc_ffn_act: Buffer,
    _pf_kv_tmp: Buffer,
    _pf_router_logits: Buffer,
    _pf_shexp_gu: Buffer,
    _pf_act_s: Buffer,
    _pf_down_s: Buffer,
    _pf_sel_exp: Buffer,
    _pf_sel_w: Buffer,
    _pf_act_exp: Buffer,
    _pf_xq_buf: Buffer,
    _pf_moe_assign_tok: Buffer,
    _pf_moe_assign_exp: Buffer,
    _pf_moe_slot_assign: Buffer,
    _pf_moe_slot_w: Buffer,
    _pf_moe_tiles_up: Buffer,
    _pf_moe_tiles_dn: Buffer,
    pf_moe_indirect: Buffer,
    _pf_moe_act_xq: Buffer,
    _pf_moe_gu_rad: Buffer,
    _pf_moe_downs: Buffer,
    _pf_moe_err: Buffer,
    _pf_ones_buf: Buffer,
    _pf_cross_k_buf: Buffer,
    logits_buf: Buffer,
    _dummy: Buffer,
    kda_states: Vec<Buffer>,
    kda_conv_states: Vec<Buffer>,
    _enc_k_caches: Vec<Buffer>,
    _enc_v_caches: Vec<Buffer>,
    _global_k_low: Buffer,
    _global_v_low: Buffer,
    _global_k_high: Buffer,
    _global_v_high: Buffer,
    _dec_k_caches: Vec<Buffer>,
    _dec_v_caches: Vec<Buffer>,
    ops: Vec<StepOp>,
    pf_enc_ops: Vec<PrefillOp>,
    pf_dec_ops: Vec<PrefillOp>,
    lm_head_weight: WeightEntry,
    // Drop `ctx` last so all Vulkan child handles are destroyed while vk::Device is still alive.
    ctx: Context,
}

impl AcedGpuSession {
    pub fn new(model: AcedModel) -> Result<Self> {
        let max_ctx = model.cfg.context_length.min(4096);
        Self::new_with_max_ctx(model, max_ctx)
    }

    pub fn new_with_max_ctx(model: AcedModel, max_ctx: usize) -> Result<Self> {
        let kv_quant = if model.cfg.is_v2 && model.cfg.head_dim % 32 == 0 {
            KvCacheQuant::Q8kQ4v
        } else {
            KvCacheQuant::F32
        };
        Self::new_with_kv_quant(model, max_ctx, kv_quant)
    }

    pub fn new_with_kv_quant(
        model: AcedModel,
        max_ctx: usize,
        kv_quant: KvCacheQuant,
    ) -> Result<Self> {
        let cfg = &model.cfg;
        let can_q84 = cfg.head_dim % 32 == 0
            && cfg.head_dim <= 128
            && cfg.n_kv_heads > 0
            && cfg.n_heads % cfg.n_kv_heads == 0
            && (cfg.n_heads / cfg.n_kv_heads) <= 4
            && (!cfg.is_v2
                || (cfg.kv_global_heads > 0
                    && cfg.n_heads % cfg.kv_global_heads == 0
                    && (cfg.n_heads / cfg.kv_global_heads) <= 4));
        let use_q84 = kv_quant == KvCacheQuant::Q8kQ4v && can_q84;
        let eff_kv_quant = if use_q84 {
            KvCacheQuant::Q8kQ4v
        } else {
            KvCacheQuant::F32
        };
        if cfg.d_model % 4 != 0 || cfg.head_dim % 4 != 0 || cfg.head_dim > 256 {
            bail!(
                "AcedGpuSession requires d_model and head_dim <= 256 multiples of 4 (got d={}, hd={})",
                cfg.d_model,
                cfg.head_dim
            );
        }
        if cfg.n_experts > 512 || cfg.top_k > 32 {
            bail!(
                "AcedGpuSession supports n_experts <= 512, top_k <= 32 (got {}, {})",
                cfg.n_experts,
                cfg.top_k
            );
        }

        let ctx = Context::new()?;

        // 1. Collect all GPU tensors (skip token_embd.weight: CPU looks up 1 row/step).
        let mut upload_list: Vec<(String, u32, usize, usize, Vec<u8>)> = Vec::new();
        let mut needed_gemv_tys: HashSet<u32> = HashSet::new();
        for t in &model.file.tensors {
            if t.name == "token_embd.weight" {
                continue;
            }
            if t.n_dims == 1 {
                let data = model.vec(&t.name)?;
                let raw = bytemuck::cast_slice(&data).to_vec();
                upload_list.push((t.name.clone(), 0, data.len(), 1, raw));
            } else {
                let cols = t.dims[0] as usize;
                let rows = t.dims[1..t.n_dims as usize]
                    .iter()
                    .product::<u64>() as usize;
                let is_packed_exps = t.name.ends_with("ffn_gate_up_exps.weight")
                    || t.name.ends_with("ffn_down_exps.weight");
                if is_packed_exps {
                    if !matches!(t.ty, 0 | 8 | 23) {
                        bail!(
                            "tensor '{}' has unsupported MoE GPU qtype {} ({})",
                            t.name,
                            t.ty,
                            type_name(t.ty)
                        );
                    }
                } else {
                    needed_gemv_tys.insert(t.ty);
                }
                let raw = model.file.tensor_bytes(t).to_vec();
                upload_list.push((t.name.clone(), t.ty, cols, rows, raw));
            }
        }

        // Pack into a single 256-byte-aligned weight slab (+16B tail padding per tensor).
        let mut total_slab = 0u64;
        let mut offsets = Vec::with_capacity(upload_list.len());
        for (_, _, _, _, raw) in &upload_list {
            let off = total_slab;
            let sz = align_up(raw.len() as u64 + 16, 256);
            offsets.push((off, raw.len() as u64));
            total_slab += sz;
        }
        let weight_slab = alloc_buf(&ctx, total_slab)?;
        let mut weights: HashMap<String, WeightEntry> = HashMap::with_capacity(upload_list.len());
        for ((name, ty, cols, rows, raw), (off, raw_len)) in upload_list.iter().zip(offsets.iter())
        {
            // Zero tail padding then write tensor payload.
            let padded_len = align_up(*raw_len + 16, 256) as usize;
            let mut tmp = vec![0u8; padded_len.min(raw.len() + 32)];
            tmp[..raw.len()].copy_from_slice(raw);
            weight_slab.write_at(*off, &tmp)?;
            weights.insert(
                name.clone(),
                WeightEntry {
                    slice: sub_slice(&weight_slab, *off, (*raw_len + 16).min(padded_len as u64)),
                    ty: *ty,
                    cols: *cols,
                    rows: *rows,
                },
            );
        }

        // 2. Build Vulkan pipelines.
        let mut gemv_pipelines = HashMap::new();
        for &ty in &needed_gemv_tys {
            let (_, spv, _) = dispatch_type(ty)?;
            gemv_pipelines.insert(ty, load_spv_pipeline(&ctx, spv, 3, 8, true)?);
        }
        let rmsnorm_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/rmsnorm_res_f32.comp.spv")),
            7,
            size_of::<RmsPush>() as u32,
            false,
        )?;
        let silu_mul_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/silu_mul_f32.comp.spv")),
            3,
            size_of::<SiluMulPush>() as u32,
            false,
        )?;
        let kda_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kda_step.comp.spv")),
            9,
            size_of::<KdaPush>() as u32,
            false,
        )?;
        let kda_conv4_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kda_conv4.comp.spv")),
            5,
            size_of::<KdaConv4Push>() as u32,
            true,
        )?;
        let gate_mul_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_gate_mul.comp.spv")),
            2,
            size_of::<GateMulPush>() as u32,
            true,
        )?;
        let kv_append_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kv_append.comp.spv")),
            5,
            size_of::<KvAppendPush>() as u32,
            true,
        )?;
        let attn_step_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_attn_step.comp.spv")),
            8,
            size_of::<AttnStepPush>() as u32,
            false,
        )?;
        let attn_split_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_attn_split.comp.spv")),
            6,
            size_of::<AttnSplitPush>() as u32,
            false,
        )?;
        let attn_reduce_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_attn_reduce.comp.spv"
            )),
            4,
            size_of::<AttnReducePush>() as u32,
            false,
        )?;
        let moe_router_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_router_topk.comp.spv"
            )),
            7,
            size_of::<MoERouterPush>() as u32,
            true,
        )?;
        let moe_gu_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_gu_packed.comp.spv"
            )),
            4,
            size_of::<MoEGuPush>() as u32,
            true,
        )?;
        let moe_down_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_down_accum.comp.spv"
            )),
            6,
            size_of::<MoEDownPush>() as u32,
            true,
        )?;
        let gemm_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_gemm_batch.comp.spv")),
            3,
            size_of::<GemmBatchPush>() as u32,
            true,
        )?;
        let quantize_x_q8_1_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/quantize_x_q8_1.comp.spv")),
            2,
            size_of::<QuantizeXPush>() as u32,
            false,
        )?;
        let gemm_iq4xs_dot4_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemm_iq4xs_dot4.comp.spv")),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_iq4xs_dot4_n16_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/gemm_iq4xs_dot4_n16.comp.spv"
            )),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_iq4xs_dot4_n128_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/gemm_iq4xs_dot4_n128.comp.spv"
            )),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_q8_0_dot4_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemm_q8_0_dot4.comp.spv")),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_q8_0_dot4_n16_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemm_q8_0_dot4_n16.comp.spv")),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_q8_0_dot4_n128_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/gemm_q8_0_dot4_n128.comp.spv"
            )),
            3,
            size_of::<GemmDot4Push>() as u32,
            false,
        )?;
        let gemm_f32_q8x_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemm_f32_q8x.comp.spv")),
            3,
            size_of::<GemmDot4Push>() as u32,
            true,
        )?;
        let rms_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_rmsnorm_batch.comp.spv"
            )),
            5,
            size_of::<RmsBatchPush>() as u32,
            false,
        )?;
        let silu_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_silu_mul_batch.comp.spv"
            )),
            2,
            size_of::<SiluMulBatchPush>() as u32,
            false,
        )?;
        let kda_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kda_batch.comp.spv")),
            9,
            size_of::<KdaBatchPush>() as u32,
            false,
        )?;
        let kv_append_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_kv_append_batch.comp.spv"
            )),
            5,
            size_of::<KvAppendPush>() as u32,
            true,
        )?;
        let attn_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_attn_batch.comp.spv")),
            8,
            size_of::<AttnStepPush>() as u32,
            false,
        )?;
        let kv_append_q84_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_kv_append_q84.comp.spv"
            )),
            5,
            size_of::<KvAppendPush>() as u32,
            true,
        )?;
        let prep_cross_k_q84_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_prep_cross_k_q84.comp.spv"
            )),
            3,
            size_of::<PrepCrossKPush>() as u32,
            true,
        )?;
        let attn_batch_q84_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_attn_batch_q84.comp.spv"
            )),
            8,
            size_of::<AttnStepPush>() as u32,
            true,
        )?;
        let attn_gqa_q84_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_attn_gqa_q84.comp.spv"
            )),
            8,
            size_of::<AttnGqaPush>() as u32,
            true,
        )?;
        let kda_prep_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kda_prep.comp.spv")),
            6,
            size_of::<KdaPrepPush>() as u32,
            true,
        )?;
        let kda_scan_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/aced_kda_scan.comp.spv")),
            7,
            size_of::<KdaScanPush>() as u32,
            true,
        )?;
        let moe_router_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_router_batch.comp.spv"
            )),
            6,
            size_of::<MoERouterPush>() as u32,
            true,
        )?;
        let moe_gu_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_gu_batch.comp.spv"
            )),
            4,
            size_of::<MoEGuBatchPush>() as u32,
            true,
        )?;
        let moe_down_batch_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_down_batch.comp.spv"
            )),
            6,
            size_of::<MoEDownPush>() as u32,
            true,
        )?;
        let moe_prefill_route_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/shaders/aced_moe_prefill_route.comp.spv"
            )),
            9,
            size_of::<MoePrefillRoutePush>() as u32,
            true,
        )?;
        let moe_scatter_add_pipe = load_spv_pipeline(
            &ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/moe_scatter_add.comp.spv")),
            7,
            size_of::<MoeScatterPush>() as u32,
            false,
        )?;
        macro_rules! load_b5 {
            ($nb:expr, $ps:expr, $p4:expr, $p8:expr, $p16:expr, $p32:expr, $p64:expr) => {
                [
                    load_spv_pipeline(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/shaders/", $p4)), $nb, $ps, false)?,
                    load_spv_pipeline(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/shaders/", $p8)), $nb, $ps, false)?,
                    load_spv_pipeline(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/shaders/", $p16)), $nb, $ps, false)?,
                    load_spv_pipeline(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/shaders/", $p32)), $nb, $ps, false)?,
                    load_spv_pipeline(&ctx, include_bytes!(concat!(env!("OUT_DIR"), "/shaders/", $p64)), $nb, $ps, false)?,
                ]
            };
        }
        let mut moe_gu_grouped = HashMap::new();
        let mut moe_dn_grouped = HashMap::new();
        if needed_gemv_tys.contains(&23) {
            moe_gu_grouped.insert(
                23u32,
                load_b5!(
                    7,
                    size_of::<MoeGuGroupedPush>() as u32,
                    "aced_moe_gu_23_n4.spv",
                    "aced_moe_gu_23_n8.spv",
                    "aced_moe_gu_23_n16.spv",
                    "aced_moe_gu_23_n32.spv",
                    "aced_moe_gu_23_n64.spv"
                ),
            );
            moe_dn_grouped.insert(
                23u32,
                load_b5!(
                    4,
                    size_of::<MoeDnGroupedPush>() as u32,
                    "moe_dn_23_n4.spv",
                    "moe_dn_23_n8.spv",
                    "moe_dn_23_n16.spv",
                    "moe_dn_23_n32.spv",
                    "moe_dn_23_n64.spv"
                ),
            );
        }
        if needed_gemv_tys.contains(&8) {
            moe_gu_grouped.insert(
                8u32,
                load_b5!(
                    7,
                    size_of::<MoeGuGroupedPush>() as u32,
                    "aced_moe_gu_8_n4.spv",
                    "aced_moe_gu_8_n8.spv",
                    "aced_moe_gu_8_n16.spv",
                    "aced_moe_gu_8_n32.spv",
                    "aced_moe_gu_8_n64.spv"
                ),
            );
            moe_dn_grouped.insert(
                8u32,
                load_b5!(
                    4,
                    size_of::<MoeDnGroupedPush>() as u32,
                    "moe_dn_8_n4.spv",
                    "moe_dn_8_n8.spv",
                    "moe_dn_8_n16.spv",
                    "moe_dn_8_n32.spv",
                    "moe_dn_8_n64.spv"
                ),
            );
        }

        // 3. Allocate persistent scratch & KV/state buffers.
        let d = cfg.d_model as u64;
        let qd = ((cfg.n_heads * cfg.head_dim).max(cfg.kda_dim)) as u64;
        let max_kv_proj = (2 * cfg.kv_low_dim.max(cfg.kv_high_dim).max(cfg.kv_global_dim)) as u64;

        let emb_buf = alloc_buf(&ctx, d * 4)?;
        let h_a = alloc_buf(&ctx, d * 4)?;
        let h_b = alloc_buf(&ctx, d * 4)?;
        let xn = alloc_buf(&ctx, d * 4)?;
        let q_buf = alloc_buf(&ctx, qd * 4)?;
        let k_buf = alloc_buf(&ctx, qd * 4)?;
        let v_buf = alloc_buf(&ctx, qd * 4)?;
        let g_buf = alloc_buf(&ctx, qd * 4)?;
        let beta_buf = alloc_buf(&ctx, cfg.kda_heads.max(cfg.n_heads) as u64 * 4)?;
        let out_gate_buf = alloc_buf(&ctx, cfg.kda_dim.max(1) as u64 * 4)?;
        let shexp_gate_buf = alloc_buf(&ctx, 16)?;
        let attn_out = alloc_buf(&ctx, qd * 4)?;
        let attn_split = alloc_buf(&ctx, (cfg.n_heads * 32 * (cfg.head_dim + 2)) as u64 * 4)?;
        let d_attn = alloc_buf(&ctx, d * 4)?;
        let d_ffn = alloc_buf(&ctx, d * 4)?;
        let enc_ffn_gu = alloc_buf(&ctx, 2 * cfg.enc_ffn as u64 * 4)?;
        let enc_ffn_act = alloc_buf(&ctx, cfg.enc_ffn as u64 * 4)?;
        let kv_tmp = alloc_buf(&ctx, max_kv_proj * 4)?;
        let router_logits = alloc_buf(&ctx, cfg.n_experts as u64 * 4)?;
        let shexp_gu = alloc_buf(&ctx, 2 * cfg.shared_ffn.max(1) as u64 * 4)?;
        let act_s = alloc_buf(&ctx, cfg.shared_ffn.max(1) as u64 * 4)?;
        let down_s = alloc_buf(&ctx, d * 4)?;
        let sel_exp = alloc_buf(&ctx, cfg.top_k as u64 * 4)?;
        let sel_w = alloc_buf(&ctx, cfg.top_k as u64 * 4)?;
        let act_exp = alloc_buf(&ctx, (cfg.top_k * cfg.exp_ffn) as u64 * 4)?;

        let ch = PREFILL_CHUNK as u64;
        let pf_emb_buf = alloc_buf(&ctx, ch * d * 4)?;
        let pf_h_a = alloc_buf(&ctx, ch * d * 4)?;
        let pf_h_b = alloc_buf(&ctx, ch * d * 4)?;
        let pf_xn = alloc_buf(&ctx, ch * d * 4)?;
        let pf_q_buf = alloc_buf(&ctx, ch * qd * 4)?;
        let pf_k_buf = alloc_buf(&ctx, ch * qd * 4)?;
        let pf_v_buf = alloc_buf(&ctx, ch * qd * 4)?;
        let pf_g_buf = alloc_buf(&ctx, ch * qd * 4)?;
        let pf_beta_buf = alloc_buf(&ctx, ch * cfg.kda_heads.max(cfg.n_heads) as u64 * 4)?;
        let pf_out_gate_buf = alloc_buf(&ctx, ch * cfg.kda_dim.max(1) as u64 * 4)?;
        let pf_shexp_gate_buf = alloc_buf(&ctx, ch * 4)?;
        let pf_attn_out = alloc_buf(&ctx, ch * qd * 4)?;
        let pf_d_attn = alloc_buf(&ctx, ch * d * 4)?;
        let pf_d_ffn = alloc_buf(&ctx, ch * d * 4)?;
        let pf_enc_ffn_gu = alloc_buf(&ctx, ch * 2 * cfg.enc_ffn as u64 * 4)?;
        let pf_enc_ffn_act = alloc_buf(&ctx, ch * cfg.enc_ffn as u64 * 4)?;
        let pf_kv_tmp = alloc_buf(&ctx, ch * max_kv_proj * 4)?;
        let pf_router_logits = alloc_buf(&ctx, ch * cfg.n_experts as u64 * 4)?;
        let pf_shexp_gu = alloc_buf(&ctx, ch * 2 * cfg.shared_ffn.max(1) as u64 * 4)?;
        let pf_act_s = alloc_buf(&ctx, ch * cfg.shared_ffn.max(1) as u64 * 4)?;
        let pf_down_s = alloc_buf(&ctx, ch * d * 4)?;
        let pf_sel_exp = alloc_buf(&ctx, ch * cfg.top_k as u64 * 4)?;
        let pf_sel_w = alloc_buf(&ctx, ch * cfg.top_k as u64 * 4)?;
        let pf_act_exp = alloc_buf(&ctx, ch * (cfg.top_k * cfg.exp_ffn) as u64 * 4)?;
        let max_pf_cols = d
            .max(cfg.enc_ffn as u64)
            .max(cfg.exp_ffn as u64)
            .max(cfg.shared_ffn as u64)
            .max(qd);
        let pf_xq_buf = alloc_buf(&ctx, (ch * max_pf_cols.div_ceil(32) * 40).max(64))?;
        pf_shexp_gate_buf.write(&vec![1.0f32; ch as usize])?;
        let max_assigns = (ch as usize * cfg.top_k.max(1)).max(16);
        let rt_up = cfg.exp_ffn.div_ceil(64).max(1);
        let rt_dn = cfg.d_model.div_ceil(64).max(1);
        let bucket_grp_cap = cfg.n_experts.max(1) + max_assigns;
        let cap_up = (bucket_grp_cap * rt_up) as u32;
        let cap_dn = (bucket_grp_cap * rt_dn) as u32;
        let pf_moe_assign_tok = alloc_buf(&ctx, (max_assigns * 4) as u64)?;
        let pf_moe_assign_exp = alloc_buf(&ctx, (max_assigns * 4) as u64)?;
        let pf_moe_slot_assign = alloc_buf(&ctx, (max_assigns * 4) as u64)?;
        let pf_moe_slot_w = alloc_buf(&ctx, (max_assigns * 4) as u64)?;
        let pf_moe_tiles_up = alloc_buf(&ctx, (5 * cap_up as usize * 16) as u64)?;
        let pf_moe_tiles_dn = alloc_buf(&ctx, (5 * cap_dn as usize * 16) as u64)?;
        let pf_moe_indirect = Buffer::new(
            &ctx,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
            true,
        )?;
        let pf_moe_act_xq = alloc_buf(
            &ctx,
            (max_assigns * cfg.exp_ffn.div_ceil(32) * 40).max(64) as u64,
        )?;
        let pf_moe_gu_rad = alloc_buf(&ctx, (max_assigns * rt_up * 8).max(64) as u64)?;
        let pf_moe_downs = alloc_buf(&ctx, (max_assigns * cfg.d_model * 2).max(64) as u64)?;
        let pf_moe_err = alloc_buf(&ctx, 16)?;
        zero_buf(&pf_moe_err)?;
        let pf_ones_buf = alloc_buf(&ctx, ch * 4)?;
        pf_ones_buf.write(&vec![1.0f32; ch as usize])?;

        let logits_buf = Buffer::new_host_cached(
            &ctx,
            cfg.vocab_size as u64 * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let dummy = alloc_buf(&ctx, d.max(256) * 4)?;
        zero_buf(&dummy)?;

        let (k_head_bytes, v_head_bytes) = if use_q84 {
            let n_blk = cfg.head_dim / 32;
            let hdr_u32 = (n_blk + 1) / 2;
            ((hdr_u32 + n_blk * 8) * 4, (hdr_u32 + n_blk * 4) * 4)
        } else {
            (cfg.head_dim * 4, cfg.head_dim * 4)
        };
        let mut kda_states = Vec::with_capacity(cfg.enc_layers);
        let mut kda_conv_states = Vec::with_capacity(cfg.enc_layers);
        let mut enc_k_caches = Vec::with_capacity(cfg.enc_layers);
        let mut enc_v_caches = Vec::with_capacity(cfg.enc_layers);
        for i in 0..cfg.enc_layers {
            if cfg.enc_is_kda(i) {
                let st = alloc_buf(
                    &ctx,
                    (cfg.kda_heads * cfg.kda_head_dim * cfg.kda_head_dim) as u64 * 4,
                )?;
                zero_buf(&st)?;
                kda_states.push(st);
                let cs = alloc_buf(&ctx, (3 * cfg.kda_dim * 3).max(4) as u64 * 4)?;
                zero_buf(&cs)?;
                kda_conv_states.push(cs);
                enc_k_caches.push(alloc_buf(&ctx, 16)?);
                enc_v_caches.push(alloc_buf(&ctx, 16)?);
            } else {
                kda_states.push(alloc_buf(&ctx, 16)?);
                kda_conv_states.push(alloc_buf(&ctx, 16)?);
                let cap = cfg
                    .enc_swa(i)
                    .map(|w| max_ctx.min(w + PREFILL_CHUNK))
                    .unwrap_or(max_ctx);
                enc_k_caches.push(alloc_buf(&ctx, (cap * cfg.n_kv_heads * k_head_bytes) as u64)?);
                enc_v_caches.push(alloc_buf(&ctx, (cap * cfg.n_kv_heads * v_head_bytes) as u64)?);
            }
        }
        let g_low_dim = if cfg.is_v2 { cfg.kv_global_dim } else { cfg.kv_low_dim };
        let g_high_dim = if cfg.is_v2 { 1 } else { cfg.kv_high_dim.max(1) };
        let g_low_heads = (g_low_dim / cfg.head_dim).max(1);
        let g_high_heads = (g_high_dim / cfg.head_dim).max(1);
        let (gl_k_bytes, gl_v_bytes, gh_k_bytes, gh_v_bytes) = if use_q84 {
            (
                (max_ctx * g_low_heads * k_head_bytes) as u64,
                (max_ctx * g_low_heads * v_head_bytes) as u64,
                (max_ctx * g_high_heads * k_head_bytes) as u64,
                (max_ctx * g_high_heads * v_head_bytes) as u64,
            )
        } else {
            (
                (max_ctx * g_low_dim.max(1)) as u64 * 4,
                (max_ctx * g_low_dim.max(1)) as u64 * 4,
                (max_ctx * g_high_dim) as u64 * 4,
                (max_ctx * g_high_dim) as u64 * 4,
            )
        };
        let global_k_low = alloc_buf(&ctx, gl_k_bytes)?;
        let global_v_low = alloc_buf(&ctx, gl_v_bytes)?;
        let global_k_high = alloc_buf(&ctx, gh_k_bytes)?;
        let global_v_high = alloc_buf(&ctx, gh_v_bytes)?;
        let pf_cross_k_buf = alloc_buf(
            &ctx,
            if use_q84 {
                (max_ctx * g_low_heads.max(g_high_heads) * cfg.head_dim * 4).max(16) as u64
            } else {
                16
            },
        )?;

        let mut dec_k_caches = Vec::with_capacity(cfg.dec_layers);
        let mut dec_v_caches = Vec::with_capacity(cfg.dec_layers);
        for i in 0..cfg.dec_layers {
            if cfg.dec_is_cross(i) {
                dec_k_caches.push(alloc_buf(&ctx, 16)?);
                dec_v_caches.push(alloc_buf(&ctx, 16)?);
            } else {
                let cap = max_ctx.min(cfg.swa_window + PREFILL_CHUNK);
                dec_k_caches.push(alloc_buf(&ctx, (cap * cfg.n_kv_heads * k_head_bytes) as u64)?);
                dec_v_caches.push(alloc_buf(&ctx, (cap * cfg.n_kv_heads * v_head_bytes) as u64)?);
            }
        }

        // 4. Pre-build static schedule & descriptor sets once.
        let max_sets = ((cfg.enc_layers + cfg.dec_layers) * 128 + 512) as u32;
        let desc_pool = PersistentDescriptorPool::new(&ctx, max_sets, max_sets * 9)?;

        let w_of = |name: &str| -> Result<WeightEntry> {
            weights
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("missing GPU weight tensor '{name}'"))
        };
        let push_gemv =
            |ops: &mut Vec<StepOp>, name: &str, x: BufferSlice, y: BufferSlice| -> Result<()> {
                let w = w_of(name)?;
                let pipe = gemv_pipelines
                    .get(&w.ty)
                    .ok_or_else(|| anyhow!("missing GEMV pipeline for ty {}", w.ty))?;
                let set = desc_pool.alloc(pipe, &[w.slice, x, y])?;
                ops.push(StepOp::Gemv {
                    ty: w.ty,
                    set,
                    push: GemvPush {
                        rows: w.rows as u32,
                        cols: w.cols as u32,
                    },
                    gx: (w.rows as u32).div_ceil(4),
                });
                Ok(())
            };
        let push_rms = |ops: &mut Vec<StepOp>,
                            h_in: BufferSlice,
                            d_in: BufferSlice,
                            nw_name: &str,
                            h_out: BufferSlice,
                            norm_out: BufferSlice,
                            add_delta: bool,
                            write_h_out: bool|
         -> Result<()> {
            let nw = w_of(nw_name)?;
            let dum = whole_slice(&dummy);
            let set = desc_pool.alloc(
                &rmsnorm_pipe,
                &[h_in, d_in, nw.slice, h_out, norm_out, dum, dum],
            )?;
            ops.push(StepOp::Rms {
                set,
                push: RmsPush {
                    cols4: (cfg.d_model / 4) as u32,
                    eps: cfg.rms_eps,
                    add_delta: u32::from(add_delta),
                    write_h_out: u32::from(write_h_out),
                    compute_sg: 0,
                },
            });
            Ok(())
        };

        let mut ops: Vec<StepOp> = Vec::with_capacity(max_sets as usize);
        let sl_emb = whole_slice(&emb_buf);
        let sl_ha = whole_slice(&h_a);
        let sl_hb = whole_slice(&h_b);
        let sl_xn = whole_slice(&xn);
        let sl_q = whole_slice(&q_buf);
        let sl_k = whole_slice(&k_buf);
        let sl_v = whole_slice(&v_buf);
        let sl_g = whole_slice(&g_buf);
        let sl_beta = whole_slice(&beta_buf);
        let sl_aout = whole_slice(&attn_out);
        let sl_dattn = whole_slice(&d_attn);
        let sl_dffn = whole_slice(&d_ffn);
        let sl_out_gate = whole_slice(&out_gate_buf);
        let sl_shexp_gate = whole_slice(&shexp_gate_buf);
        let sl_dum = whole_slice(&dummy);
        let kda_scale = if cfg.is_v2 { (cfg.kda_head_dim as f32).sqrt().recip() } else { 1.0 };

        let kv_append_sel = if use_q84 { &kv_append_q84_pipe } else { &kv_append_pipe };
        let kv_append_batch_sel = if use_q84 { &kv_append_q84_pipe } else { &kv_append_batch_pipe };
        let attn_step_sel = if use_q84 { &attn_gqa_q84_pipe } else { &attn_step_pipe };
        let attn_batch_sel = if use_q84 { &attn_batch_q84_pipe } else { &attn_batch_pipe };
        let pf_sl_cross_k = whole_slice(&pf_cross_k_buf);

        // Emit Global KV_low projection + append helper (v1 only).
        let emit_kv_low = |ops: &mut Vec<StepOp>, src: BufferSlice| -> Result<()> {
            push_gemv(ops, "kv_low_proj.weight", src, whole_slice(&kv_tmp))?;
            ops.push(StepOp::Barrier);
            let set = desc_pool.alloc(
                kv_append_sel,
                &[
                    whole_slice(&kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_low),
                    whole_slice(&global_v_low),
                ],
            )?;
            ops.push(StepOp::KvAppend {
                set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_low_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 1,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_heads(cfg.kv_low_dim) as u32,
            });
            Ok(())
        };

        // ---- Encoder layers ----
        for i in 0..cfg.enc_layers {
            let p = format!("enc.{i}");
            let h_cur = if i == 0 {
                push_rms(
                    &mut ops,
                    sl_emb,
                    sl_dum,
                    &format!("{p}.attn_norm.weight"),
                    sl_dum,
                    sl_xn,
                    false,
                    false,
                )?;
                sl_emb
            } else {
                push_rms(
                    &mut ops,
                    sl_ha,
                    sl_dffn,
                    &format!("{p}.attn_norm.weight"),
                    sl_hb,
                    sl_xn,
                    true,
                    true,
                )?;
                sl_hb
            };
            ops.push(StepOp::Barrier);

            if !cfg.is_v2 && i > 0 && i - 1 == cfg.kv_low_layer {
                emit_kv_low(&mut ops, sl_hb)?;
                ops.push(StepOp::Barrier);
            }

            if cfg.enc_is_kda(i) {
                push_gemv(&mut ops, &format!("{p}.kda_q.weight"), sl_xn, sl_q)?;
                push_gemv(&mut ops, &format!("{p}.kda_k.weight"), sl_xn, sl_k)?;
                push_gemv(&mut ops, &format!("{p}.kda_v.weight"), sl_xn, sl_v)?;
                push_gemv(&mut ops, &format!("{p}.kda_g.weight"), sl_xn, sl_g)?;
                push_gemv(&mut ops, &format!("{p}.kda_beta.weight"), sl_xn, sl_beta)?;
                let conv_name = format!("{p}.kda_qkv_conv.weight");
                if cfg.use_kda_conv4 && weights.contains_key(&conv_name) {
                    ops.push(StepOp::Barrier);
                    let cw = w_of(&conv_name)?;
                    let cset = desc_pool.alloc(
                        &kda_conv4_pipe,
                        &[sl_q, sl_k, sl_v, cw.slice, whole_slice(&kda_conv_states[i])],
                    )?;
                    ops.push(StepOp::KdaConv4 {
                        set: cset,
                        push: KdaConv4Push {
                            kda_dim: cfg.kda_dim as u32,
                            t: 1,
                        },
                        gx: (3 * cfg.kda_dim as u32).div_ceil(64),
                    });
                }
                let og_name = format!("{p}.kda_out_gate.weight");
                let has_og = cfg.use_kda_out_gate && weights.contains_key(&og_name);
                if has_og {
                    push_gemv(&mut ops, &og_name, sl_xn, sl_out_gate)?;
                }
                ops.push(StepOp::Barrier);

                let dt_w = w_of(&format!("{p}.kda_dt_bias"))?;
                let alog_w = w_of(&format!("{p}.kda_a_log"))?;
                if cfg.kda_head_dim % 8 == 0 && cfg.kda_head_dim <= 128 {
                    let pset = desc_pool.alloc(
                        &kda_prep_pipe,
                        &[sl_q, sl_k, sl_g, sl_beta, dt_w.slice, alog_w.slice],
                    )?;
                    ops.push(StepOp::KdaPrep {
                        set: pset,
                        push: KdaPrepPush {
                            head_dim: cfg.kda_head_dim as u32,
                            n_heads: cfg.kda_heads as u32,
                            kda_scale,
                            decay_max: cfg.kda_decay_max,
                        },
                        gx: cfg.kda_heads as u32,
                    });
                    ops.push(StepOp::Barrier);
                    let sset = desc_pool.alloc(
                        &kda_scan_pipe,
                        &[
                            sl_q,
                            sl_k,
                            sl_v,
                            sl_g,
                            sl_beta,
                            whole_slice(&kda_states[i]),
                            sl_aout,
                        ],
                    )?;
                    ops.push(StepOp::KdaScan {
                        set: sset,
                        push: KdaScanPush {
                            head_dim: cfg.kda_head_dim as u32,
                            n_heads: cfg.kda_heads as u32,
                            t: 1,
                        },
                        gx: cfg.kda_heads as u32,
                        gy: (cfg.kda_head_dim / 8) as u32,
                    });
                } else {
                    let set = desc_pool.alloc(
                        &kda_pipe,
                        &[
                            sl_q,
                            sl_k,
                            sl_v,
                            sl_g,
                            sl_beta,
                            dt_w.slice,
                            alog_w.slice,
                            whole_slice(&kda_states[i]),
                            sl_aout,
                        ],
                    )?;
                    ops.push(StepOp::Kda {
                        set,
                        push: KdaPush {
                            head_dim: cfg.kda_head_dim as u32,
                            kda_scale,
                            decay_max: cfg.kda_decay_max,
                        },
                        gx: cfg.kda_heads as u32,
                    });
                }
                ops.push(StepOp::Barrier);
                if has_og {
                    let gset = desc_pool.alloc(&gate_mul_pipe, &[sl_aout, sl_out_gate])?;
                    ops.push(StepOp::GateMul {
                        set: gset,
                        push: GateMulPush {
                            count: cfg.kda_dim as u32,
                            broadcast_stride: 0,
                            mode: 0,
                            alpha: 1.0,
                        },
                        gx: (cfg.kda_dim as u32).div_ceil(256),
                    });
                    ops.push(StepOp::Barrier);
                }
                push_gemv(&mut ops, &format!("{p}.kda_o.weight"), sl_aout, sl_dattn)?;
            } else {
                push_gemv(&mut ops, &format!("{p}.attn_q.weight"), sl_xn, sl_q)?;
                push_gemv(&mut ops, &format!("{p}.attn_k.weight"), sl_xn, sl_k)?;
                push_gemv(&mut ops, &format!("{p}.attn_v.weight"), sl_xn, sl_v)?;
                push_gemv(&mut ops, &format!("{p}.attn_g.weight"), sl_xn, sl_g)?;
                ops.push(StepOp::Barrier);

                let use_rope = u32::from(cfg.enc_use_rope(i));
                let ring_cap = cfg
                    .enc_swa(i)
                    .map(|w| max_ctx.min(w + PREFILL_CHUNK))
                    .unwrap_or(0) as u32;
                let kw = w_of(&format!("{p}.attn_k_norm.weight"))?;
                let qw = w_of(&format!("{p}.attn_q_norm.weight"))?;
                let k_c = whole_slice(&enc_k_caches[i]);
                let v_c = whole_slice(&enc_v_caches[i]);
                let kv_set =
                    desc_pool.alloc(kv_append_sel, &[sl_k, sl_v, kw.slice, k_c, v_c])?;
                ops.push(StepOp::KvAppend {
                    set: kv_set,
                    push: KvAppendPush {
                        mode: 0,
                        pos: 0,
                        kv_dim: (cfg.n_kv_heads * cfg.head_dim) as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope,
                        use_ste: 0,
                        ring_cap,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                    },
                    gx: cfg.n_kv_heads as u32,
                });
                ops.push(StepOp::Barrier);

                let attn_set = desc_pool.alloc(
                    attn_step_sel,
                    &[sl_q, sl_g, qw.slice, k_c, v_c, sl_aout, sl_dum, sl_dum],
                )?;
                let split_set = if use_q84 {
                    desc_pool.alloc(
                        &attn_gqa_q84_pipe,
                        &[sl_q, sl_dum, qw.slice, k_c, v_c, whole_slice(&attn_split), sl_dum, sl_dum],
                    )?
                } else {
                    desc_pool.alloc(
                        &attn_split_pipe,
                        &[sl_q, qw.slice, k_c, v_c, whole_slice(&attn_split), sl_dum],
                    )?
                };
                let reduce_set = desc_pool.alloc(
                    &attn_reduce_pipe,
                    &[whole_slice(&attn_split), sl_g, sl_aout, sl_dum],
                )?;
                ops.push(StepOp::AttnStep {
                    single_set: attn_set,
                    split_set,
                    reduce_set,
                    push: AttnStepPush {
                        is_cross: 0,
                        pos: 0,
                        swa_window: cfg.enc_swa(i).unwrap_or(0) as u32,
                        n_heads: cfg.n_heads as u32,
                        n_kv_heads: cfg.n_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope,
                        ring_cap,
                        causal_le: 0,
                        rot_q_heads: 0,
                        rot_kv_heads: 0,
                        use_k_norm: 0,
                        use_null_sink: 0,
                        use_log_n: 0,
                        train_seq_len: cfg.train_seq_len as u32,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                        tokens: 1,
                    },
                    gx: if use_q84 { cfg.n_kv_heads } else { cfg.n_heads } as u32,
                });
                ops.push(StepOp::Barrier);
                push_gemv(&mut ops, &format!("{p}.attn_o.weight"), sl_aout, sl_dattn)?;
            }
            ops.push(StepOp::Barrier);

            push_rms(
                &mut ops,
                h_cur,
                sl_dattn,
                &format!("{p}.ffn_norm.weight"),
                sl_ha,
                sl_xn,
                true,
                true,
            )?;
            ops.push(StepOp::Barrier);

            let sl_ffn_gu = whole_slice(&enc_ffn_gu);
            push_gemv(&mut ops, &format!("{p}.ffn_gate_up.weight"), sl_xn, sl_ffn_gu)?;
            ops.push(StepOp::Barrier);

            let ffn_half_bytes = (cfg.enc_ffn * 4) as u64;
            let silu_set = desc_pool.alloc(
                &silu_mul_pipe,
                &[
                    sub_slice(&enc_ffn_gu, 0, ffn_half_bytes),
                    sub_slice(&enc_ffn_gu, ffn_half_bytes, ffn_half_bytes),
                    whole_slice(&enc_ffn_act),
                ],
            )?;
            let count4 = (cfg.enc_ffn / 4) as u32;
            ops.push(StepOp::SiluMul {
                set: silu_set,
                push: SiluMulPush { count4 },
                gx: count4.div_ceil(256),
            });
            ops.push(StepOp::Barrier);

            push_gemv(
                &mut ops,
                &format!("{p}.ffn_down.weight"),
                whole_slice(&enc_ffn_act),
                sl_dffn,
            )?;
            ops.push(StepOp::Barrier);
        }

        // ---- Enc Final Norm + Global KV (v1 dual or v2 unified) + Causal Residual Bridge ----
        let need_tail_kv_low = !cfg.is_v2 && cfg.kv_low_layer + 1 == cfg.enc_layers;
        push_rms(
            &mut ops,
            sl_ha,
            sl_dffn,
            "enc_norm.weight",
            sl_hb,
            sl_xn,
            true,
            need_tail_kv_low,
        )?;
        ops.push(StepOp::Barrier);

        let dec_in_sl = if cfg.is_v2 {
            push_gemv(&mut ops, "kv_global_proj.weight", sl_xn, whole_slice(&kv_tmp))?;
            if cfg.use_residual_bridge {
                push_gemv(&mut ops, "bridge_proj.weight", sl_xn, sl_ha)?;
            }
            ops.push(StepOp::Barrier);
            let kh_set = desc_pool.alloc(
                kv_append_sel,
                &[
                    whole_slice(&kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_low),
                    whole_slice(&global_v_low),
                ],
            )?;
            ops.push(StepOp::KvAppend {
                set: kh_set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_global_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 0,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_global_heads as u32,
            });
            if cfg.use_residual_bridge {
                ops.push(StepOp::Barrier);
                push_rms(
                    &mut ops,
                    sl_emb,
                    sl_dum,
                    "emb_norm.weight",
                    sl_dum,
                    sl_xn,
                    false,
                    false,
                )?;
                ops.push(StepOp::Barrier);
                let alpha = model.vec("bridge_emb_alpha")?[0];
                let bset = desc_pool.alloc(&gate_mul_pipe, &[sl_ha, sl_xn])?;
                ops.push(StepOp::GateMul {
                    set: bset,
                    push: GateMulPush {
                        count: cfg.d_model as u32,
                        broadcast_stride: 0,
                        mode: 1,
                        alpha,
                    },
                    gx: (cfg.d_model as u32).div_ceil(256),
                });
                ops.push(StepOp::Barrier);
                sl_ha
            } else {
                ops.push(StepOp::Barrier);
                sl_emb
            }
        } else {
            if need_tail_kv_low {
                emit_kv_low(&mut ops, sl_hb)?;
                ops.push(StepOp::Barrier);
            }

            push_gemv(&mut ops, "kv_high_proj.weight", sl_xn, whole_slice(&kv_tmp))?;
            ops.push(StepOp::Barrier);
            let kh_set = desc_pool.alloc(
                kv_append_sel,
                &[
                    whole_slice(&kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_high),
                    whole_slice(&global_v_high),
                ],
            )?;
            ops.push(StepOp::KvAppend {
                set: kh_set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_high_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 0,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_heads(cfg.kv_high_dim) as u32,
            });
            ops.push(StepOp::Barrier);
            sl_emb
        };

        // ---- Decoder layers ----
        for i in 0..cfg.dec_layers {
            let p = format!("dec.{i}");
            let h_cur = if i == 0 {
                push_rms(
                    &mut ops,
                    dec_in_sl,
                    sl_dum,
                    &format!("{p}.attn_norm.weight"),
                    sl_dum,
                    sl_xn,
                    false,
                    false,
                )?;
                dec_in_sl
            } else {
                push_rms(
                    &mut ops,
                    sl_ha,
                    sl_dffn,
                    &format!("{p}.attn_norm.weight"),
                    sl_hb,
                    sl_xn,
                    true,
                    true,
                )?;
                sl_hb
            };
            ops.push(StepOp::Barrier);

            if cfg.dec_is_cross(i) {
                push_gemv(&mut ops, &format!("{p}.cross_q.weight"), sl_xn, sl_q)?;
                push_gemv(&mut ops, &format!("{p}.cross_g.weight"), sl_xn, sl_g)?;
                ops.push(StepOp::Barrier);

                let qw = w_of(&format!("{p}.cross_q_norm.weight"))?;
                let (k_c, v_c, nkv_cross, use_rope, rot_q, rot_kv, kw_sl, use_kn, ns_sl, use_ns, causal_le, use_log_n) =
                    if cfg.is_v2 {
                        let kn_name = format!("{p}.cross_k_norm.weight");
                        let (kw_sl, use_kn) = if cfg.use_cross_k_norm && weights.contains_key(&kn_name) {
                            (w_of(&kn_name)?.slice, 1u32)
                        } else {
                            (sl_dum, 0u32)
                        };
                        let ns_name = format!("{p}.cross_null_sink");
                        let (ns_sl, use_ns) = if cfg.use_null_sink && weights.contains_key(&ns_name) {
                            (w_of(&ns_name)?.slice, 1u32)
                        } else {
                            (sl_dum, 0u32)
                        };
                        let rkv = cfg.rot_kv_heads_global() as u32;
                        let rq = cfg.rot_q_heads_global() as u32;
                        (
                            whole_slice(&global_k_low),
                            whole_slice(&global_v_low),
                            cfg.kv_global_heads,
                            u32::from(rkv > 0),
                            rq,
                            rkv,
                            kw_sl,
                            use_kn,
                            ns_sl,
                            use_ns,
                            u32::from(cfg.use_causal_le_cross),
                            u32::from(cfg.use_log_n),
                        )
                    } else {
                        let high = cfg.dec_uses_high(i);
                        let (kc, vc, nkv) = if high {
                            (
                                whole_slice(&global_k_high),
                                whole_slice(&global_v_high),
                                cfg.kv_heads(cfg.kv_high_dim),
                            )
                        } else {
                            (
                                whole_slice(&global_k_low),
                                whole_slice(&global_v_low),
                                cfg.kv_heads(cfg.kv_low_dim),
                            )
                        };
                        (kc, vc, nkv, u32::from(!high), 0u32, 0u32, sl_dum, 0u32, sl_dum, 0u32, 0u32, 0u32)
                    };
                let c_set = desc_pool.alloc(
                    attn_step_sel,
                    &[sl_q, sl_g, qw.slice, k_c, v_c, sl_aout, kw_sl, ns_sl],
                )?;
                let split_set = if use_q84 {
                    desc_pool.alloc(
                        &attn_gqa_q84_pipe,
                        &[sl_q, sl_dum, qw.slice, k_c, v_c, whole_slice(&attn_split), kw_sl, ns_sl],
                    )?
                } else {
                    desc_pool.alloc(
                        &attn_split_pipe,
                        &[sl_q, qw.slice, k_c, v_c, whole_slice(&attn_split), kw_sl],
                    )?
                };
                let reduce_set = desc_pool.alloc(
                    &attn_reduce_pipe,
                    &[whole_slice(&attn_split), sl_g, sl_aout, ns_sl],
                )?;
                ops.push(StepOp::AttnStep {
                    single_set: c_set,
                    split_set,
                    reduce_set,
                    push: AttnStepPush {
                        is_cross: 1,
                        pos: 0,
                        swa_window: 0,
                        n_heads: cfg.n_heads as u32,
                        n_kv_heads: nkv_cross as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope,
                        ring_cap: 0,
                        causal_le,
                        rot_q_heads: rot_q,
                        rot_kv_heads: rot_kv,
                        use_k_norm: use_kn,
                        use_null_sink: use_ns,
                        use_log_n,
                        train_seq_len: cfg.train_seq_len as u32,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                        tokens: 1,
                    },
                    gx: if use_q84 { nkv_cross } else { cfg.n_heads } as u32,
                });
                ops.push(StepOp::Barrier);
                push_gemv(&mut ops, &format!("{p}.cross_o.weight"), sl_aout, sl_dattn)?;
            } else {
                push_gemv(&mut ops, &format!("{p}.attn_q.weight"), sl_xn, sl_q)?;
                push_gemv(&mut ops, &format!("{p}.attn_k.weight"), sl_xn, sl_k)?;
                push_gemv(&mut ops, &format!("{p}.attn_v.weight"), sl_xn, sl_v)?;
                push_gemv(&mut ops, &format!("{p}.attn_g.weight"), sl_xn, sl_g)?;
                ops.push(StepOp::Barrier);

                let qw = w_of(&format!("{p}.attn_q_norm.weight"))?;
                let kw = w_of(&format!("{p}.attn_k_norm.weight"))?;
                let k_c = whole_slice(&dec_k_caches[i]);
                let v_c = whole_slice(&dec_v_caches[i]);
                let ring_cap = max_ctx.min(cfg.swa_window + PREFILL_CHUNK) as u32;
                let kv_set =
                    desc_pool.alloc(kv_append_sel, &[sl_k, sl_v, kw.slice, k_c, v_c])?;
                ops.push(StepOp::KvAppend {
                    set: kv_set,
                    push: KvAppendPush {
                        mode: 0,
                        pos: 0,
                        kv_dim: (cfg.n_kv_heads * cfg.head_dim) as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope: 1,
                        use_ste: 0,
                        ring_cap,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                    },
                    gx: cfg.n_kv_heads as u32,
                });
                ops.push(StepOp::Barrier);

                let a_set = desc_pool.alloc(
                    attn_step_sel,
                    &[sl_q, sl_g, qw.slice, k_c, v_c, sl_aout, sl_dum, sl_dum],
                )?;
                let split_set = if use_q84 {
                    desc_pool.alloc(
                        &attn_gqa_q84_pipe,
                        &[sl_q, sl_dum, qw.slice, k_c, v_c, whole_slice(&attn_split), sl_dum, sl_dum],
                    )?
                } else {
                    desc_pool.alloc(
                        &attn_split_pipe,
                        &[sl_q, qw.slice, k_c, v_c, whole_slice(&attn_split), sl_dum],
                    )?
                };
                let reduce_set = desc_pool.alloc(
                    &attn_reduce_pipe,
                    &[whole_slice(&attn_split), sl_g, sl_aout, sl_dum],
                )?;
                ops.push(StepOp::AttnStep {
                    single_set: a_set,
                    split_set,
                    reduce_set,
                    push: AttnStepPush {
                        is_cross: 0,
                        pos: 0,
                        swa_window: cfg.swa_window as u32,
                        n_heads: cfg.n_heads as u32,
                        n_kv_heads: cfg.n_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope: 1,
                        ring_cap,
                        causal_le: 0,
                        rot_q_heads: 0,
                        rot_kv_heads: 0,
                        use_k_norm: 0,
                        use_null_sink: 0,
                        use_log_n: 0,
                        train_seq_len: cfg.train_seq_len as u32,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                        tokens: 1,
                    },
                    gx: if use_q84 { cfg.n_kv_heads } else { cfg.n_heads } as u32,
                });
                ops.push(StepOp::Barrier);
                push_gemv(&mut ops, &format!("{p}.attn_o.weight"), sl_aout, sl_dattn)?;
            }
            ops.push(StepOp::Barrier);

            push_rms(
                &mut ops,
                h_cur,
                sl_dattn,
                &format!("{p}.ffn_norm.weight"),
                sl_ha,
                sl_xn,
                true,
                true,
            )?;
            ops.push(StepOp::Barrier);

            // MoE: Router + Shared Gate/Up
            push_gemv(
                &mut ops,
                &format!("{p}.ffn_gate_inp.weight"),
                sl_xn,
                whole_slice(&router_logits),
            )?;
            push_gemv(
                &mut ops,
                &format!("{p}.ffn_gate_up_shexp.weight"),
                sl_xn,
                whole_slice(&shexp_gu),
            )?;
            ops.push(StepOp::Barrier);

            let exp_bias_w = w_of(&format!("{p}.ffn_exp_bias"))?;
            let sh_half_bytes = (cfg.shared_ffn * 4) as u64;
            let topk_set = desc_pool.alloc(
                &moe_router_pipe,
                &[
                    whole_slice(&router_logits),
                    exp_bias_w.slice,
                    sub_slice(&shexp_gu, 0, sh_half_bytes),
                    sub_slice(&shexp_gu, sh_half_bytes, sh_half_bytes),
                    whole_slice(&sel_exp),
                    whole_slice(&sel_w),
                    whole_slice(&act_s),
                ],
            )?;
            ops.push(StepOp::MoERouter {
                set: topk_set,
                push: MoERouterPush {
                    n_expert: cfg.n_experts as u32,
                    n_used: cfg.top_k as u32,
                    n_ff_shared: cfg.shared_ffn as u32,
                },
            });
            ops.push(StepOp::Barrier);

            // Parallel: shared gate + packed top-K experts gate_up (reusing xn Q8_1) + shared down (act_s)
            let sg_name = {
                let a = format!("{p}.ffn_gate_shexp.weight");
                let b = format!("{p}.ffn_gate_inp_shexp.weight");
                if weights.contains_key(&a) { a } else { b }
            };
            let has_sg = weights.contains_key(&sg_name);
            if has_sg {
                push_gemv(&mut ops, &sg_name, sl_xn, sl_shexp_gate)?;
            }
            let gu_exps = w_of(&format!("{p}.ffn_gate_up_exps.weight"))?;
            let gu_set = desc_pool.alloc(
                &moe_gu_pipe,
                &[
                    gu_exps.slice,
                    sl_xn,
                    whole_slice(&sel_exp),
                    whole_slice(&act_exp),
                ],
            )?;
            ops.push(StepOp::MoEGu {
                set: gu_set,
                push: MoEGuPush {
                    n_ff: cfg.exp_ffn as u32,
                    cols: cfg.d_model as u32,
                    qtype: gu_exps.ty,
                },
                gx: (cfg.exp_ffn as u32).div_ceil(4),
                gy: cfg.top_k as u32,
            });
            push_gemv(
                &mut ops,
                &format!("{p}.ffn_down_shexp.weight"),
                whole_slice(&act_s),
                whole_slice(&down_s),
            )?;
            ops.push(StepOp::Barrier);

            let dn_exps = w_of(&format!("{p}.ffn_down_exps.weight"))?;
            if has_sg {
                let sg_set = desc_pool.alloc(&gate_mul_pipe, &[whole_slice(&down_s), sl_shexp_gate])?;
                ops.push(StepOp::GateMul {
                    set: sg_set,
                    push: GateMulPush {
                        count: cfg.d_model as u32,
                        broadcast_stride: cfg.d_model as u32,
                        mode: 0,
                        alpha: 1.0,
                    },
                    gx: (cfg.d_model as u32).div_ceil(256),
                });
                ops.push(StepOp::Barrier);
            }
            let dn_set = desc_pool.alloc(
                &moe_down_pipe,
                &[
                    dn_exps.slice,
                    whole_slice(&act_exp),
                    whole_slice(&sel_exp),
                    whole_slice(&sel_w),
                    whole_slice(&down_s),
                    sl_dffn,
                ],
            )?;
            ops.push(StepOp::MoEDown {
                set: dn_set,
                push: MoEDownPush {
                    rows: cfg.d_model as u32,
                    cols: cfg.exp_ffn as u32,
                    n_used: cfg.top_k as u32,
                    qtype: dn_exps.ty,
                },
                gx: (cfg.d_model as u32).div_ceil(4),
            });
            ops.push(StepOp::Barrier);
        }

        // ---- Final Decoder Norm + LM Head ----
        push_rms(
            &mut ops,
            sl_ha,
            sl_dffn,
            "dec_norm.weight",
            sl_dum,
            sl_xn,
            true,
            false,
        )?;
        ops.push(StepOp::Barrier);
        push_gemv(&mut ops, "output.weight", sl_xn, whole_slice(&logits_buf))?;

        // ---- 5. Pre-build batched prefill schedule (pf_enc_ops + pf_dec_ops for Suffix-Only Prefill) ----
        let mut pf_enc_ops: Vec<PrefillOp> = Vec::with_capacity(max_sets as usize / 2);
        let mut pf_dec_ops: Vec<PrefillOp> = Vec::with_capacity(max_sets as usize / 2);
        let pf_sl_emb = whole_slice(&pf_emb_buf);
        let pf_sl_ha = whole_slice(&pf_h_a);
        let pf_sl_hb = whole_slice(&pf_h_b);
        let pf_sl_xn = whole_slice(&pf_xn);
        let pf_sl_q = whole_slice(&pf_q_buf);
        let pf_sl_k = whole_slice(&pf_k_buf);
        let pf_sl_v = whole_slice(&pf_v_buf);
        let pf_sl_g = whole_slice(&pf_g_buf);
        let pf_sl_beta = whole_slice(&pf_beta_buf);
        let pf_sl_out_gate = whole_slice(&pf_out_gate_buf);
        let pf_sl_shexp_gate = whole_slice(&pf_shexp_gate_buf);
        let pf_sl_aout = whole_slice(&pf_attn_out);
        let pf_sl_dattn = whole_slice(&pf_d_attn);
        let pf_sl_dffn = whole_slice(&pf_d_ffn);

        let pf_sl_xq = whole_slice(&pf_xq_buf);
        let push_gemm = |pf_ops: &mut Vec<PrefillOp>, name: &str, x: BufferSlice, y: BufferSlice| -> Result<()> {
            let w = w_of(name)?;
            let can_dot4 = (w.ty == 23 && w.cols % 256 == 0)
                || (w.ty == 8 && w.cols % 64 == 0)
                || (w.ty == 0 && w.cols % 32 == 0);
            if can_dot4 {
                let src_buf = x.buffer.as_raw();
                let src_off = x.offset;
                let cols = w.cols as u32;
                let mut cur_xq: Option<(u64, u64, u32)> = None;
                for prev in pf_ops.iter().rev() {
                    match prev {
                        PrefillOp::Barrier => break,
                        PrefillOp::QuantizeQ8 {
                            src_buf: sb,
                            src_off: so,
                            cols: sc,
                            ..
                        } => {
                            cur_xq = Some((*sb, *so, *sc));
                            break;
                        }
                        _ => {}
                    }
                }
                if cur_xq != Some((src_buf, src_off, cols)) {
                    if cur_xq.is_some() {
                        pf_ops.push(PrefillOp::Barrier);
                    }
                    let qset = desc_pool.alloc(&quantize_x_q8_1_pipe, &[x, pf_sl_xq])?;
                    pf_ops.push(PrefillOp::QuantizeQ8 {
                        set: qset,
                        cols,
                        src_buf,
                        src_off,
                    });
                    pf_ops.push(PrefillOp::Barrier);
                }
                let set = desc_pool.alloc(&gemm_iq4xs_dot4_pipe, &[w.slice, pf_sl_xq, y])?;
                pf_ops.push(PrefillOp::GemmDot4 {
                    set,
                    rows: w.rows as u32,
                    cols,
                    qtype: w.ty,
                });
                return Ok(());
            }
            let set = desc_pool.alloc(&gemm_batch_pipe, &[w.slice, x, y])?;
            pf_ops.push(PrefillOp::Gemm {
                set,
                rows: w.rows as u32,
                cols: w.cols as u32,
                qtype: w.ty,
            });
            Ok(())
        };
        let push_rms_b = |pf_ops: &mut Vec<PrefillOp>,
                          h_in: BufferSlice,
                          d_in: BufferSlice,
                          nw_name: &str,
                          h_out: BufferSlice,
                          norm_out: BufferSlice,
                          add_delta: bool,
                          write_h_out: bool|
         -> Result<()> {
            let nw = w_of(nw_name)?;
            let set = desc_pool.alloc(&rms_batch_pipe, &[h_in, d_in, nw.slice, h_out, norm_out])?;
            pf_ops.push(PrefillOp::Rms {
                set,
                push: RmsBatchPush {
                    cols4: (cfg.d_model / 4) as u32,
                    eps: cfg.rms_eps,
                    add_delta: u32::from(add_delta),
                    write_h_out: u32::from(write_h_out),
                },
            });
            Ok(())
        };
        let emit_pf_kv_low = |pf_ops: &mut Vec<PrefillOp>, src: BufferSlice| -> Result<()> {
            push_gemm(pf_ops, "kv_low_proj.weight", src, whole_slice(&pf_kv_tmp))?;
            pf_ops.push(PrefillOp::Barrier);
            let set = desc_pool.alloc(
                kv_append_batch_sel,
                &[
                    whole_slice(&pf_kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_low),
                    whole_slice(&global_v_low),
                ],
            )?;
            pf_ops.push(PrefillOp::KvAppend {
                set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_low_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 1,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_heads(cfg.kv_low_dim) as u32,
            });
            Ok(())
        };

        for i in 0..cfg.enc_layers {
            let p = format!("enc.{i}");
            let h_cur = if i == 0 {
                push_rms_b(
                    &mut pf_enc_ops,
                    pf_sl_emb,
                    sl_dum,
                    &format!("{p}.attn_norm.weight"),
                    sl_dum,
                    pf_sl_xn,
                    false,
                    false,
                )?;
                pf_sl_emb
            } else {
                push_rms_b(
                    &mut pf_enc_ops,
                    pf_sl_ha,
                    pf_sl_dffn,
                    &format!("{p}.attn_norm.weight"),
                    pf_sl_hb,
                    pf_sl_xn,
                    true,
                    true,
                )?;
                pf_sl_hb
            };
            pf_enc_ops.push(PrefillOp::Barrier);

            if !cfg.is_v2 && i > 0 && i - 1 == cfg.kv_low_layer {
                emit_pf_kv_low(&mut pf_enc_ops, pf_sl_hb)?;
                pf_enc_ops.push(PrefillOp::Barrier);
            }

            if cfg.enc_is_kda(i) {
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_q.weight"), pf_sl_xn, pf_sl_q)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_k.weight"), pf_sl_xn, pf_sl_k)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_v.weight"), pf_sl_xn, pf_sl_v)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_g.weight"), pf_sl_xn, pf_sl_g)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_beta.weight"), pf_sl_xn, pf_sl_beta)?;
                let conv_name = format!("{p}.kda_qkv_conv.weight");
                if cfg.use_kda_conv4 && weights.contains_key(&conv_name) {
                    pf_enc_ops.push(PrefillOp::Barrier);
                    let cw = w_of(&conv_name)?;
                    let cset = desc_pool.alloc(
                        &kda_conv4_pipe,
                        &[pf_sl_q, pf_sl_k, pf_sl_v, cw.slice, whole_slice(&kda_conv_states[i])],
                    )?;
                    pf_enc_ops.push(PrefillOp::KdaConv4 {
                        set: cset,
                        kda_dim: cfg.kda_dim as u32,
                        gx: (3 * cfg.kda_dim as u32).div_ceil(64),
                    });
                }
                let og_name = format!("{p}.kda_out_gate.weight");
                let has_og = cfg.use_kda_out_gate && weights.contains_key(&og_name);
                if has_og {
                    push_gemm(&mut pf_enc_ops, &og_name, pf_sl_xn, pf_sl_out_gate)?;
                }
                pf_enc_ops.push(PrefillOp::Barrier);

                let dt_w = w_of(&format!("{p}.kda_dt_bias"))?;
                let alog_w = w_of(&format!("{p}.kda_a_log"))?;
                if cfg.kda_head_dim % 8 == 0 && cfg.kda_head_dim <= 128 {
                    let pset = desc_pool.alloc(
                        &kda_prep_pipe,
                        &[
                            pf_sl_q,
                            pf_sl_k,
                            pf_sl_g,
                            pf_sl_beta,
                            dt_w.slice,
                            alog_w.slice,
                        ],
                    )?;
                    pf_enc_ops.push(PrefillOp::KdaPrep {
                        set: pset,
                        head_dim: cfg.kda_head_dim as u32,
                        n_heads: cfg.kda_heads as u32,
                        kda_scale,
                        decay_max: cfg.kda_decay_max,
                    });
                    pf_enc_ops.push(PrefillOp::Barrier);
                    let sset = desc_pool.alloc(
                        &kda_scan_pipe,
                        &[
                            pf_sl_q,
                            pf_sl_k,
                            pf_sl_v,
                            pf_sl_g,
                            pf_sl_beta,
                            whole_slice(&kda_states[i]),
                            pf_sl_aout,
                        ],
                    )?;
                    pf_enc_ops.push(PrefillOp::KdaScan {
                        set: sset,
                        head_dim: cfg.kda_head_dim as u32,
                        n_heads: cfg.kda_heads as u32,
                    });
                } else {
                    let set = desc_pool.alloc(
                        &kda_batch_pipe,
                        &[
                            pf_sl_q,
                            pf_sl_k,
                            pf_sl_v,
                            pf_sl_g,
                            pf_sl_beta,
                            dt_w.slice,
                            alog_w.slice,
                            whole_slice(&kda_states[i]),
                            pf_sl_aout,
                        ],
                    )?;
                    pf_enc_ops.push(PrefillOp::Kda {
                        set,
                        head_dim: cfg.kda_head_dim as u32,
                        n_heads: cfg.kda_heads as u32,
                        kda_scale,
                        decay_max: cfg.kda_decay_max,
                    });
                }
                pf_enc_ops.push(PrefillOp::Barrier);
                if has_og {
                    let gset = desc_pool.alloc(&gate_mul_pipe, &[pf_sl_aout, pf_sl_out_gate])?;
                    pf_enc_ops.push(PrefillOp::GateMul {
                        set: gset,
                        per_tok_count: cfg.kda_dim as u32,
                        broadcast_stride: 0,
                        mode: 0,
                        alpha: 1.0,
                    });
                    pf_enc_ops.push(PrefillOp::Barrier);
                }
                push_gemm(&mut pf_enc_ops, &format!("{p}.kda_o.weight"), pf_sl_aout, pf_sl_dattn)?;
            } else {
                push_gemm(&mut pf_enc_ops, &format!("{p}.attn_q.weight"), pf_sl_xn, pf_sl_q)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.attn_k.weight"), pf_sl_xn, pf_sl_k)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.attn_v.weight"), pf_sl_xn, pf_sl_v)?;
                push_gemm(&mut pf_enc_ops, &format!("{p}.attn_g.weight"), pf_sl_xn, pf_sl_g)?;
                pf_enc_ops.push(PrefillOp::Barrier);

                let use_rope = u32::from(cfg.enc_use_rope(i));
                let ring_cap = cfg
                    .enc_swa(i)
                    .map(|w| max_ctx.min(w + PREFILL_CHUNK))
                    .unwrap_or(0) as u32;
                let kw = w_of(&format!("{p}.attn_k_norm.weight"))?;
                let qw = w_of(&format!("{p}.attn_q_norm.weight"))?;
                let k_c = whole_slice(&enc_k_caches[i]);
                let v_c = whole_slice(&enc_v_caches[i]);
                let kv_set = desc_pool.alloc(
                    kv_append_batch_sel,
                    &[pf_sl_k, pf_sl_v, kw.slice, k_c, v_c],
                )?;
                pf_enc_ops.push(PrefillOp::KvAppend {
                    set: kv_set,
                    push: KvAppendPush {
                        mode: 0,
                        pos: 0,
                        kv_dim: (cfg.n_kv_heads * cfg.head_dim) as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope,
                        use_ste: 0,
                        ring_cap,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                    },
                    gx: cfg.n_kv_heads as u32,
                });
                pf_enc_ops.push(PrefillOp::Barrier);

                let a_set = desc_pool.alloc(
                    attn_batch_sel,
                    &[pf_sl_q, pf_sl_g, qw.slice, k_c, v_c, pf_sl_aout, sl_dum, sl_dum],
                )?;
                pf_enc_ops.push(PrefillOp::Attn {
                    set: a_set,
                    push: AttnStepPush {
                        is_cross: 0,
                        pos: 0,
                        swa_window: cfg.enc_swa(i).unwrap_or(0) as u32,
                        n_heads: cfg.n_heads as u32,
                        n_kv_heads: cfg.n_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope,
                        ring_cap,
                        causal_le: 0,
                        rot_q_heads: 0,
                        rot_kv_heads: 0,
                        use_k_norm: 0,
                        use_null_sink: 0,
                        use_log_n: 0,
                        train_seq_len: cfg.train_seq_len as u32,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                        tokens: 1,
                    },
                    gx: if use_q84 { cfg.n_kv_heads } else { cfg.n_heads } as u32,
                });
                pf_enc_ops.push(PrefillOp::Barrier);
                push_gemm(&mut pf_enc_ops, &format!("{p}.attn_o.weight"), pf_sl_aout, pf_sl_dattn)?;
            }
            pf_enc_ops.push(PrefillOp::Barrier);

            push_rms_b(
                &mut pf_enc_ops,
                h_cur,
                pf_sl_dattn,
                &format!("{p}.ffn_norm.weight"),
                pf_sl_ha,
                pf_sl_xn,
                true,
                true,
            )?;
            pf_enc_ops.push(PrefillOp::Barrier);

            let pf_sl_ffn_gu = whole_slice(&pf_enc_ffn_gu);
            let pf_sl_ffn_act = whole_slice(&pf_enc_ffn_act);
            push_gemm(&mut pf_enc_ops, &format!("{p}.ffn_gate_up.weight"), pf_sl_xn, pf_sl_ffn_gu)?;
            pf_enc_ops.push(PrefillOp::Barrier);

            let silu_set = desc_pool.alloc(&silu_batch_pipe, &[pf_sl_ffn_gu, pf_sl_ffn_act])?;
            pf_enc_ops.push(PrefillOp::SiluMul {
                set: silu_set,
                ffn4: (cfg.enc_ffn / 4) as u32,
            });
            pf_enc_ops.push(PrefillOp::Barrier);

            push_gemm(&mut pf_enc_ops, &format!("{p}.ffn_down.weight"), pf_sl_ffn_act, pf_sl_dffn)?;
            pf_enc_ops.push(PrefillOp::Barrier);
        }

        push_rms_b(
            &mut pf_enc_ops,
            pf_sl_ha,
            pf_sl_dffn,
            "enc_norm.weight",
            pf_sl_hb,
            pf_sl_xn,
            true,
            need_tail_kv_low,
        )?;
        pf_enc_ops.push(PrefillOp::Barrier);

        let pf_dec_in_sl = if cfg.is_v2 {
            push_gemm(&mut pf_enc_ops, "kv_global_proj.weight", pf_sl_xn, whole_slice(&pf_kv_tmp))?;
            pf_enc_ops.push(PrefillOp::Barrier);
            let pf_kh_set = desc_pool.alloc(
                kv_append_batch_sel,
                &[
                    whole_slice(&pf_kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_low),
                    whole_slice(&global_v_low),
                ],
            )?;
            pf_enc_ops.push(PrefillOp::KvAppend {
                set: pf_kh_set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_global_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 0,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_global_heads as u32,
            });
            pf_enc_ops.push(PrefillOp::Barrier);

            if cfg.use_residual_bridge {
                push_gemm(&mut pf_dec_ops, "bridge_proj.weight", pf_sl_xn, pf_sl_ha)?;
                pf_dec_ops.push(PrefillOp::Barrier);
                push_rms_b(
                    &mut pf_dec_ops,
                    pf_sl_emb,
                    sl_dum,
                    "emb_norm.weight",
                    sl_dum,
                    pf_sl_xn,
                    false,
                    false,
                )?;
                pf_dec_ops.push(PrefillOp::Barrier);
                let alpha = model.vec("bridge_emb_alpha")?[0];
                let bset = desc_pool.alloc(&gate_mul_pipe, &[pf_sl_ha, pf_sl_xn])?;
                pf_dec_ops.push(PrefillOp::GateMul {
                    set: bset,
                    per_tok_count: cfg.d_model as u32,
                    broadcast_stride: 0,
                    mode: 1,
                    alpha,
                });
                pf_dec_ops.push(PrefillOp::Barrier);
                pf_sl_ha
            } else {
                pf_sl_emb
            }
        } else {
            if need_tail_kv_low {
                emit_pf_kv_low(&mut pf_enc_ops, pf_sl_hb)?;
                pf_enc_ops.push(PrefillOp::Barrier);
            }

            push_gemm(&mut pf_enc_ops, "kv_high_proj.weight", pf_sl_xn, whole_slice(&pf_kv_tmp))?;
            pf_enc_ops.push(PrefillOp::Barrier);
            let pf_kh_set = desc_pool.alloc(
                kv_append_batch_sel,
                &[
                    whole_slice(&pf_kv_tmp),
                    sl_dum,
                    sl_dum,
                    whole_slice(&global_k_high),
                    whole_slice(&global_v_high),
                ],
            )?;
            pf_enc_ops.push(PrefillOp::KvAppend {
                set: pf_kh_set,
                push: KvAppendPush {
                    mode: 1,
                    pos: 0,
                    kv_dim: cfg.kv_high_dim as u32,
                    head_dim: cfg.head_dim as u32,
                    use_rope: 0,
                    use_ste: u32::from(cfg.use_kv_ste),
                    ring_cap: 0,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                },
                gx: cfg.kv_heads(cfg.kv_high_dim) as u32,
            });
            pf_enc_ops.push(PrefillOp::Barrier);
            pf_sl_emb
        };

        for i in 0..cfg.dec_layers {
            let p = format!("dec.{i}");
            let h_cur = if i == 0 {
                push_rms_b(
                    &mut pf_dec_ops,
                    pf_dec_in_sl,
                    sl_dum,
                    &format!("{p}.attn_norm.weight"),
                    sl_dum,
                    pf_sl_xn,
                    false,
                    false,
                )?;
                pf_dec_in_sl
            } else {
                push_rms_b(
                    &mut pf_dec_ops,
                    pf_sl_ha,
                    pf_sl_dffn,
                    &format!("{p}.attn_norm.weight"),
                    pf_sl_hb,
                    pf_sl_xn,
                    true,
                    true,
                )?;
                pf_sl_hb
            };
            pf_dec_ops.push(PrefillOp::Barrier);

            if cfg.dec_is_cross(i) {
                push_gemm(&mut pf_dec_ops, &format!("{p}.cross_q.weight"), pf_sl_xn, pf_sl_q)?;
                push_gemm(&mut pf_dec_ops, &format!("{p}.cross_g.weight"), pf_sl_xn, pf_sl_g)?;
                pf_dec_ops.push(PrefillOp::Barrier);

                let qw = w_of(&format!("{p}.cross_q_norm.weight"))?;
                let (k_c, v_c, nkv_cross, use_rope, rot_q, rot_kv, kw_sl, use_kn, ns_sl, use_ns, causal_le, use_log_n) =
                    if cfg.is_v2 {
                        let kn_name = format!("{p}.cross_k_norm.weight");
                        let (kw_sl, use_kn) = if cfg.use_cross_k_norm && weights.contains_key(&kn_name) {
                            (w_of(&kn_name)?.slice, 1u32)
                        } else {
                            (sl_dum, 0u32)
                        };
                        let ns_name = format!("{p}.cross_null_sink");
                        let (ns_sl, use_ns) = if cfg.use_null_sink && weights.contains_key(&ns_name) {
                            (w_of(&ns_name)?.slice, 1u32)
                        } else {
                            (sl_dum, 0u32)
                        };
                        let rkv = cfg.rot_kv_heads_global() as u32;
                        let rq = cfg.rot_q_heads_global() as u32;
                        (
                            whole_slice(&global_k_low),
                            whole_slice(&global_v_low),
                            cfg.kv_global_heads,
                            u32::from(rkv > 0),
                            rq,
                            rkv,
                            kw_sl,
                            use_kn,
                            ns_sl,
                            use_ns,
                            u32::from(cfg.use_causal_le_cross),
                            u32::from(cfg.use_log_n),
                        )
                    } else {
                        let high = cfg.dec_uses_high(i);
                        let (kc, vc, nkv) = if high {
                            (
                                whole_slice(&global_k_high),
                                whole_slice(&global_v_high),
                                cfg.kv_heads(cfg.kv_high_dim),
                            )
                        } else {
                            (
                                whole_slice(&global_k_low),
                                whole_slice(&global_v_low),
                                cfg.kv_heads(cfg.kv_low_dim),
                            )
                        };
                        (kc, vc, nkv, u32::from(!high), 0u32, 0u32, sl_dum, 0u32, sl_dum, 0u32, 0u32, 0u32)
                    };
                if use_q84 {
                    let prep_set = desc_pool.alloc(
                        &prep_cross_k_q84_pipe,
                        &[k_c, kw_sl, pf_sl_cross_k],
                    )?;
                    pf_dec_ops.push(PrefillOp::PrepCrossK {
                        set: prep_set,
                        push: PrepCrossKPush {
                            n_kv_heads: nkv_cross as u32,
                            head_dim: cfg.head_dim as u32,
                            use_rope,
                            rot_kv_heads: rot_kv,
                            use_k_norm: use_kn,
                            rope_theta: cfg.rope_theta,
                            rms_eps: cfg.rms_eps,
                        },
                        gx: nkv_cross as u32,
                    });
                    pf_dec_ops.push(PrefillOp::Barrier);
                    let c_set = desc_pool.alloc(
                        &attn_batch_q84_pipe,
                        &[pf_sl_q, pf_sl_g, qw.slice, sl_dum, v_c, pf_sl_aout, pf_sl_cross_k, ns_sl],
                    )?;
                    pf_dec_ops.push(PrefillOp::Attn {
                        set: c_set,
                        push: AttnStepPush {
                            is_cross: 1,
                            pos: 0,
                            swa_window: 0,
                            n_heads: cfg.n_heads as u32,
                            n_kv_heads: nkv_cross as u32,
                            head_dim: cfg.head_dim as u32,
                            use_rope,
                            ring_cap: 0,
                            causal_le,
                            rot_q_heads: rot_q,
                            rot_kv_heads: rot_kv,
                            use_k_norm: 0,
                            use_null_sink: use_ns,
                            use_log_n,
                            train_seq_len: cfg.train_seq_len as u32,
                            rope_theta: cfg.rope_theta,
                            rms_eps: cfg.rms_eps,
                            tokens: 1,
                        },
                        gx: nkv_cross as u32,
                    });
                } else {
                    let c_set = desc_pool.alloc(
                        &attn_batch_pipe,
                        &[pf_sl_q, pf_sl_g, qw.slice, k_c, v_c, pf_sl_aout, kw_sl, ns_sl],
                    )?;
                    pf_dec_ops.push(PrefillOp::Attn {
                        set: c_set,
                        push: AttnStepPush {
                            is_cross: 1,
                            pos: 0,
                            swa_window: 0,
                            n_heads: cfg.n_heads as u32,
                            n_kv_heads: nkv_cross as u32,
                            head_dim: cfg.head_dim as u32,
                            use_rope,
                            ring_cap: 0,
                            causal_le,
                            rot_q_heads: rot_q,
                            rot_kv_heads: rot_kv,
                            use_k_norm: use_kn,
                            use_null_sink: use_ns,
                            use_log_n,
                            train_seq_len: cfg.train_seq_len as u32,
                            rope_theta: cfg.rope_theta,
                            rms_eps: cfg.rms_eps,
                            tokens: 1,
                        },
                        gx: cfg.n_heads as u32,
                    });
                }
                pf_dec_ops.push(PrefillOp::Barrier);
                push_gemm(&mut pf_dec_ops, &format!("{p}.cross_o.weight"), pf_sl_aout, pf_sl_dattn)?;
            } else {
                push_gemm(&mut pf_dec_ops, &format!("{p}.attn_q.weight"), pf_sl_xn, pf_sl_q)?;
                push_gemm(&mut pf_dec_ops, &format!("{p}.attn_k.weight"), pf_sl_xn, pf_sl_k)?;
                push_gemm(&mut pf_dec_ops, &format!("{p}.attn_v.weight"), pf_sl_xn, pf_sl_v)?;
                push_gemm(&mut pf_dec_ops, &format!("{p}.attn_g.weight"), pf_sl_xn, pf_sl_g)?;
                pf_dec_ops.push(PrefillOp::Barrier);

                let qw = w_of(&format!("{p}.attn_q_norm.weight"))?;
                let kw = w_of(&format!("{p}.attn_k_norm.weight"))?;
                let k_c = whole_slice(&dec_k_caches[i]);
                let v_c = whole_slice(&dec_v_caches[i]);
                let ring_cap = max_ctx.min(cfg.swa_window + PREFILL_CHUNK) as u32;
                let kv_set = desc_pool.alloc(
                    kv_append_batch_sel,
                    &[pf_sl_k, pf_sl_v, kw.slice, k_c, v_c],
                )?;
                pf_dec_ops.push(PrefillOp::KvAppend {
                    set: kv_set,
                    push: KvAppendPush {
                        mode: 0,
                        pos: 0,
                        kv_dim: (cfg.n_kv_heads * cfg.head_dim) as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope: 1,
                        use_ste: 0,
                        ring_cap,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                    },
                    gx: cfg.n_kv_heads as u32,
                });
                pf_dec_ops.push(PrefillOp::Barrier);

                let a_set = desc_pool.alloc(
                    attn_batch_sel,
                    &[pf_sl_q, pf_sl_g, qw.slice, k_c, v_c, pf_sl_aout, sl_dum, sl_dum],
                )?;
                pf_dec_ops.push(PrefillOp::Attn {
                    set: a_set,
                    push: AttnStepPush {
                        is_cross: 0,
                        pos: 0,
                        swa_window: cfg.swa_window as u32,
                        n_heads: cfg.n_heads as u32,
                        n_kv_heads: cfg.n_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        use_rope: 1,
                        ring_cap,
                        causal_le: 0,
                        rot_q_heads: 0,
                        rot_kv_heads: 0,
                        use_k_norm: 0,
                        use_null_sink: 0,
                        use_log_n: 0,
                        train_seq_len: cfg.train_seq_len as u32,
                        rope_theta: cfg.rope_theta,
                        rms_eps: cfg.rms_eps,
                        tokens: 1,
                    },
                    gx: if use_q84 { cfg.n_kv_heads } else { cfg.n_heads } as u32,
                });
                pf_dec_ops.push(PrefillOp::Barrier);
                push_gemm(&mut pf_dec_ops, &format!("{p}.attn_o.weight"), pf_sl_aout, pf_sl_dattn)?;
            }
            pf_dec_ops.push(PrefillOp::Barrier);

            push_rms_b(
                &mut pf_dec_ops,
                h_cur,
                pf_sl_dattn,
                &format!("{p}.ffn_norm.weight"),
                pf_sl_ha,
                pf_sl_xn,
                true,
                true,
            )?;
            pf_dec_ops.push(PrefillOp::Barrier);

            let exp_bias_w = w_of(&format!("{p}.ffn_exp_bias"))?;
            let gu_exps = w_of(&format!("{p}.ffn_gate_up_exps.weight"))?;
            let dn_exps = w_of(&format!("{p}.ffn_down_exps.weight"))?;
            let sg_name = {
                let a = format!("{p}.ffn_gate_shexp.weight");
                let b = format!("{p}.ffn_gate_inp_shexp.weight");
                if weights.contains_key(&a) { a } else { b }
            };
            let has_sg = weights.contains_key(&sg_name);
            let can_grouped_moe = cfg.exp_ffn % 128 == 0
                && cfg.d_model % 128 == 0
                && cfg.shared_ffn % 4 == 0
                && cfg.n_experts <= 256
                && cfg.top_k <= 16
                && moe_gu_grouped.contains_key(&gu_exps.ty)
                && moe_dn_grouped.contains_key(&dn_exps.ty);

            if can_grouped_moe {
                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_gate_inp.weight"),
                    pf_sl_xn,
                    whole_slice(&pf_router_logits),
                )?;
                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_gate_up_shexp.weight"),
                    pf_sl_xn,
                    whole_slice(&pf_shexp_gu),
                )?;
                if has_sg {
                    push_gemm(&mut pf_dec_ops, &sg_name, pf_sl_xn, pf_sl_shexp_gate)?;
                }
                pf_dec_ops.push(PrefillOp::Barrier);

                let route_set = desc_pool.alloc(
                    &moe_prefill_route_pipe,
                    &[
                        whole_slice(&pf_router_logits),
                        whole_slice(&pf_moe_assign_tok),
                        whole_slice(&pf_moe_assign_exp),
                        whole_slice(&pf_moe_slot_assign),
                        whole_slice(&pf_moe_slot_w),
                        whole_slice(&pf_moe_tiles_up),
                        whole_slice(&pf_moe_tiles_dn),
                        whole_slice(&pf_moe_indirect),
                        exp_bias_w.slice,
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEGroupedRoute {
                    set: route_set,
                    n_expert: cfg.n_experts as u32,
                    n_used: cfg.top_k as u32,
                    row_tiles_up: rt_up as u32,
                    row_tiles_dn: rt_dn as u32,
                    cap_up,
                    cap_dn,
                });
                let silu_set = desc_pool.alloc(
                    &silu_batch_pipe,
                    &[whole_slice(&pf_shexp_gu), whole_slice(&pf_act_s)],
                )?;
                pf_dec_ops.push(PrefillOp::SiluMul {
                    set: silu_set,
                    ffn4: (cfg.shared_ffn / 4) as u32,
                });
                pf_dec_ops.push(PrefillOp::IndirectBarrier);

                let gu_pipe_ref = &moe_gu_grouped[&gu_exps.ty][0];
                let gu_set = desc_pool.alloc(
                    gu_pipe_ref,
                    &[
                        gu_exps.slice,
                        gu_exps.slice,
                        pf_sl_xq,
                        whole_slice(&pf_moe_tiles_up),
                        whole_slice(&pf_moe_assign_tok),
                        whole_slice(&pf_moe_act_xq),
                        whole_slice(&pf_moe_gu_rad),
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEGroupedGu {
                    set: gu_set,
                    rows: cfg.exp_ffn as u32,
                    cols: cfg.d_model as u32,
                    qtype: gu_exps.ty,
                    cap_up,
                    n_used: cfg.top_k as u32,
                });
                pf_dec_ops.push(PrefillOp::Barrier);

                let dn_pipe_ref = &moe_dn_grouped[&dn_exps.ty][0];
                let dn_set = desc_pool.alloc(
                    dn_pipe_ref,
                    &[
                        dn_exps.slice,
                        whole_slice(&pf_moe_act_xq),
                        whole_slice(&pf_moe_tiles_dn),
                        whole_slice(&pf_moe_downs),
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEGroupedDown {
                    set: dn_set,
                    rows: cfg.d_model as u32,
                    cols: cfg.exp_ffn as u32,
                    qtype: dn_exps.ty,
                    cap_dn,
                    n_used: cfg.top_k as u32,
                });
                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_down_shexp.weight"),
                    whole_slice(&pf_act_s),
                    whole_slice(&pf_down_s),
                )?;
                pf_dec_ops.push(PrefillOp::Barrier);
                if has_sg {
                    let sg_set =
                        desc_pool.alloc(&gate_mul_pipe, &[whole_slice(&pf_down_s), pf_sl_shexp_gate])?;
                    pf_dec_ops.push(PrefillOp::GateMul {
                        set: sg_set,
                        per_tok_count: cfg.d_model as u32,
                        broadcast_stride: cfg.d_model as u32,
                        mode: 0,
                        alpha: 1.0,
                    });
                    pf_dec_ops.push(PrefillOp::Barrier);
                }

                let scat_set = desc_pool.alloc(
                    &moe_scatter_add_pipe,
                    &[
                        whole_slice(&pf_moe_downs),
                        whole_slice(&pf_moe_slot_assign),
                        whole_slice(&pf_moe_slot_w),
                        whole_slice(&pf_down_s),
                        whole_slice(&pf_ones_buf),
                        pf_sl_dffn,
                        whole_slice(&pf_moe_err),
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEGroupedScatter {
                    set: scat_set,
                    cols: cfg.d_model as u32,
                    n_used: cfg.top_k as u32,
                });
            } else {
                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_gate_inp.weight"),
                    pf_sl_xn,
                    whole_slice(&pf_router_logits),
                )?;
                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_gate_up_shexp.weight"),
                    pf_sl_xn,
                    whole_slice(&pf_shexp_gu),
                )?;
                pf_dec_ops.push(PrefillOp::Barrier);

                let topk_set = desc_pool.alloc(
                    &moe_router_batch_pipe,
                    &[
                        whole_slice(&pf_router_logits),
                        exp_bias_w.slice,
                        whole_slice(&pf_shexp_gu),
                        whole_slice(&pf_sel_exp),
                        whole_slice(&pf_sel_w),
                        whole_slice(&pf_act_s),
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoERouter {
                    set: topk_set,
                    push: MoERouterPush {
                        n_expert: cfg.n_experts as u32,
                        n_used: cfg.top_k as u32,
                        n_ff_shared: cfg.shared_ffn as u32,
                    },
                });
                pf_dec_ops.push(PrefillOp::Barrier);

                push_gemm(
                    &mut pf_dec_ops,
                    &format!("{p}.ffn_down_shexp.weight"),
                    whole_slice(&pf_act_s),
                    whole_slice(&pf_down_s),
                )?;
                if has_sg {
                    push_gemm(&mut pf_dec_ops, &sg_name, pf_sl_xn, pf_sl_shexp_gate)?;
                }
                let gu_set = desc_pool.alloc(
                    &moe_gu_batch_pipe,
                    &[
                        gu_exps.slice,
                        pf_sl_xn,
                        whole_slice(&pf_sel_exp),
                        whole_slice(&pf_act_exp),
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEGu {
                    set: gu_set,
                    push: MoEGuBatchPush {
                        n_ff: cfg.exp_ffn as u32,
                        cols: cfg.d_model as u32,
                        n_used: cfg.top_k as u32,
                        qtype: gu_exps.ty,
                    },
                    gx: (cfg.exp_ffn as u32).div_ceil(4),
                    gy: cfg.top_k as u32,
                });
                pf_dec_ops.push(PrefillOp::Barrier);
                if has_sg {
                    let sg_set =
                        desc_pool.alloc(&gate_mul_pipe, &[whole_slice(&pf_down_s), pf_sl_shexp_gate])?;
                    pf_dec_ops.push(PrefillOp::GateMul {
                        set: sg_set,
                        per_tok_count: cfg.d_model as u32,
                        broadcast_stride: cfg.d_model as u32,
                        mode: 0,
                        alpha: 1.0,
                    });
                    pf_dec_ops.push(PrefillOp::Barrier);
                }

                let dn_set = desc_pool.alloc(
                    &moe_down_batch_pipe,
                    &[
                        dn_exps.slice,
                        whole_slice(&pf_act_exp),
                        whole_slice(&pf_sel_exp),
                        whole_slice(&pf_sel_w),
                        whole_slice(&pf_down_s),
                        pf_sl_dffn,
                    ],
                )?;
                pf_dec_ops.push(PrefillOp::MoEDown {
                    set: dn_set,
                    push: MoEDownPush {
                        rows: cfg.d_model as u32,
                        cols: cfg.exp_ffn as u32,
                        n_used: cfg.top_k as u32,
                        qtype: dn_exps.ty,
                    },
                    gx: (cfg.d_model as u32).div_ceil(4),
                });
            }
            pf_dec_ops.push(PrefillOp::Barrier);
        }

        push_rms_b(
            &mut pf_dec_ops,
            pf_sl_ha,
            pf_sl_dffn,
            "dec_norm.weight",
            sl_dum,
            pf_sl_xn,
            true,
            false,
        )?;
        let lm_head_weight = w_of("output.weight")?;

        Ok(Self {
            model,
            pos: 0,
            max_ctx,
            kv_quant: eff_kv_quant,
            use_q84,
            _desc_pool: desc_pool,
            _weight_slab: weight_slab,
            gemv_pipelines,
            rmsnorm_pipe,
            silu_mul_pipe,
            kda_pipe,
            kda_conv4_pipe,
            gate_mul_pipe,
            kv_append_pipe,
            attn_step_pipe,
            attn_split_pipe,
            attn_reduce_pipe,
            moe_router_pipe,
            moe_gu_pipe,
            moe_down_pipe,
            gemm_batch_pipe,
            quantize_x_q8_1_pipe,
            gemm_iq4xs_dot4_pipe,
            gemm_iq4xs_dot4_n16_pipe,
            gemm_iq4xs_dot4_n128_pipe,
            gemm_q8_0_dot4_pipe,
            gemm_q8_0_dot4_n16_pipe,
            gemm_q8_0_dot4_n128_pipe,
            gemm_f32_q8x_pipe,
            rms_batch_pipe,
            silu_batch_pipe,
            kda_batch_pipe,
            kv_append_batch_pipe,
            attn_batch_pipe,
            kv_append_q84_pipe,
            prep_cross_k_q84_pipe,
            attn_batch_q84_pipe,
            attn_gqa_q84_pipe,
            kda_prep_pipe,
            kda_scan_pipe,
            moe_router_batch_pipe,
            moe_gu_batch_pipe,
            moe_down_batch_pipe,
            moe_prefill_route_pipe,
            moe_scatter_add_pipe,
            moe_gu_grouped,
            moe_dn_grouped,
            emb_buf,
            _h_a: h_a,
            _h_b: h_b,
            _xn: xn,
            _q_buf: q_buf,
            _k_buf: k_buf,
            _v_buf: v_buf,
            _g_buf: g_buf,
            _beta_buf: beta_buf,
            _out_gate_buf: out_gate_buf,
            _shexp_gate_buf: shexp_gate_buf,
            _attn_out: attn_out,
            _attn_split: attn_split,
            _d_attn: d_attn,
            _d_ffn: d_ffn,
            _enc_ffn_gu: enc_ffn_gu,
            _enc_ffn_act: enc_ffn_act,
            _kv_tmp: kv_tmp,
            _router_logits: router_logits,
            _shexp_gu: shexp_gu,
            _act_s: act_s,
            _down_s: down_s,
            _sel_exp: sel_exp,
            _sel_w: sel_w,
            _act_exp: act_exp,
            pf_emb_buf,
            _pf_h_a: pf_h_a,
            _pf_h_b: pf_h_b,
            pf_xn,
            _pf_q_buf: pf_q_buf,
            _pf_k_buf: pf_k_buf,
            _pf_v_buf: pf_v_buf,
            _pf_g_buf: pf_g_buf,
            _pf_beta_buf: pf_beta_buf,
            _pf_out_gate_buf: pf_out_gate_buf,
            _pf_shexp_gate_buf: pf_shexp_gate_buf,
            _pf_attn_out: pf_attn_out,
            _pf_d_attn: pf_d_attn,
            _pf_d_ffn: pf_d_ffn,
            _pf_enc_ffn_gu: pf_enc_ffn_gu,
            _pf_enc_ffn_act: pf_enc_ffn_act,
            _pf_kv_tmp: pf_kv_tmp,
            _pf_router_logits: pf_router_logits,
            _pf_shexp_gu: pf_shexp_gu,
            _pf_act_s: pf_act_s,
            _pf_down_s: pf_down_s,
            _pf_sel_exp: pf_sel_exp,
            _pf_sel_w: pf_sel_w,
            _pf_act_exp: pf_act_exp,
            _pf_xq_buf: pf_xq_buf,
            _pf_moe_assign_tok: pf_moe_assign_tok,
            _pf_moe_assign_exp: pf_moe_assign_exp,
            _pf_moe_slot_assign: pf_moe_slot_assign,
            _pf_moe_slot_w: pf_moe_slot_w,
            _pf_moe_tiles_up: pf_moe_tiles_up,
            _pf_moe_tiles_dn: pf_moe_tiles_dn,
            pf_moe_indirect,
            _pf_moe_act_xq: pf_moe_act_xq,
            _pf_moe_gu_rad: pf_moe_gu_rad,
            _pf_moe_downs: pf_moe_downs,
            _pf_moe_err: pf_moe_err,
            _pf_ones_buf: pf_ones_buf,
            _pf_cross_k_buf: pf_cross_k_buf,
            logits_buf,
            _dummy: dummy,
            kda_states,
            kda_conv_states,
            _enc_k_caches: enc_k_caches,
            _enc_v_caches: enc_v_caches,
            _global_k_low: global_k_low,
            _global_v_low: global_v_low,
            _global_k_high: global_k_high,
            _global_v_high: global_v_high,
            _dec_k_caches: dec_k_caches,
            _dec_v_caches: dec_v_caches,
            ops,
            pf_enc_ops,
            pf_dec_ops,
            lm_head_weight,
            ctx,
        })
    }

    pub fn cfg(&self) -> &AcedConfig {
        &self.model.cfg
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        for (i, st) in self.kda_states.iter().enumerate() {
            if self.model.cfg.enc_is_kda(i) {
                zero_buf(st)?;
                zero_buf(&self.kda_conv_states[i])?;
            }
        }
        Ok(())
    }

    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        if self.pos >= self.max_ctx {
            bail!(
                "AcedGpuSession context limit exceeded (pos {} >= max_ctx {})",
                self.pos,
                self.max_ctx
            );
        }
        let emb = self.model.embed(&[token])?;
        self.emb_buf.write(&emb)?;

        let cur_pos = self.pos as u32;
        let ops = &self.ops;
        let gemv_pipelines = &self.gemv_pipelines;
        let rmsnorm_pipe = &self.rmsnorm_pipe;
        let silu_mul_pipe = &self.silu_mul_pipe;
        let kda_pipe = &self.kda_pipe;
        let kda_prep_pipe = &self.kda_prep_pipe;
        let kda_scan_pipe = &self.kda_scan_pipe;
        let kda_conv4_pipe = &self.kda_conv4_pipe;
        let gate_mul_pipe = &self.gate_mul_pipe;
        let kv_append_pipe = if self.use_q84 {
            &self.kv_append_q84_pipe
        } else {
            &self.kv_append_pipe
        };
        let use_q84 = self.use_q84;
        let attn_step_pipe = &self.attn_step_pipe;
        let attn_split_pipe = &self.attn_split_pipe;
        let attn_gqa_q84_pipe = &self.attn_gqa_q84_pipe;
        let attn_reduce_pipe = &self.attn_reduce_pipe;
        let moe_router_pipe = &self.moe_router_pipe;
        let moe_gu_pipe = &self.moe_gu_pipe;
        let moe_down_pipe = &self.moe_down_pipe;
        let device = &self.ctx.device;

        let timing_this_step = std::env::var_os("FLASHMOE_TIMING").is_some() && self.pos == 512;
        let q_count = (ops.len() + 1) as u32;
        let qpool = if timing_this_step {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(q_count);
            Some(unsafe { device.create_query_pool(&info, None) }?)
        } else {
            None
        };

        self.ctx.submit_one(|cb| unsafe {
            if let Some(qp) = qpool {
                device.cmd_reset_query_pool(cb, qp, 0, q_count);
            }
            let bind_dispatch =
                |pipe: &Pipeline, set: vk::DescriptorSet, push: &[u8], gx: u32, gy: u32| {
                    device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    pipe.bind_prepared(cb, set);
                    device.cmd_push_constants(
                        cb,
                        pipe.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        push,
                    );
                    device.cmd_dispatch(cb, gx, gy, 1);
                };
            let barrier_compute = || {
                let mem = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mem],
                    &[],
                    &[],
                );
            };

            if let Some(qp) = qpool {
                device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
            }
            for (op_idx, op) in ops.iter().enumerate() {
                match op {
                    StepOp::Barrier => barrier_compute(),
                    StepOp::Gemv { ty, set, push, gx } => {
                        bind_dispatch(&gemv_pipelines[ty], *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::Rms { set, push } => {
                        bind_dispatch(rmsnorm_pipe, *set, bytemuck::bytes_of(push), 1, 1);
                    }
                    StepOp::SiluMul { set, push, gx } => {
                        bind_dispatch(silu_mul_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::Kda { set, push, gx } => {
                        bind_dispatch(kda_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::KdaPrep { set, push, gx } => {
                        bind_dispatch(kda_prep_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::KdaScan { set, push, gx, gy } => {
                        bind_dispatch(kda_scan_pipe, *set, bytemuck::bytes_of(push), *gx, *gy);
                    }
                    StepOp::KdaConv4 { set, push, gx } => {
                        bind_dispatch(kda_conv4_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::GateMul { set, push, gx } => {
                        bind_dispatch(gate_mul_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                    StepOp::KvAppend { set, push, gx } => {
                        let mut p = *push;
                        p.pos = cur_pos;
                        bind_dispatch(kv_append_pipe, *set, bytemuck::bytes_of(&p), *gx, 1);
                    }
                    StepOp::AttnStep {
                        single_set,
                        split_set,
                        reduce_set,
                        push,
                        gx,
                    } => {
                        let j_len = if push.is_cross != 0 {
                            if push.causal_le != 0 {
                                cur_pos + 1
                            } else {
                                cur_pos.max(1)
                            }
                        } else if push.swa_window == 0 {
                            cur_pos + 1
                        } else {
                            (cur_pos + 1).min(push.swa_window)
                        };
                        if use_q84 {
                            let num_splits = if j_len <= 128 {
                                1
                            } else {
                                (j_len / 128).clamp(2, 32)
                            };
                            let gp = AttnGqaPush {
                                is_cross: push.is_cross,
                                pos: cur_pos,
                                swa_window: push.swa_window,
                                n_heads: push.n_heads,
                                n_kv_heads: push.n_kv_heads,
                                head_dim: push.head_dim,
                                use_rope: push.use_rope,
                                num_splits,
                                ring_cap: push.ring_cap,
                                causal_le: push.causal_le,
                                rot_q_heads: push.rot_q_heads,
                                rot_kv_heads: push.rot_kv_heads,
                                use_k_norm: push.use_k_norm,
                                use_null_sink: push.use_null_sink,
                                use_log_n: push.use_log_n,
                                train_seq_len: push.train_seq_len,
                                rope_theta: push.rope_theta,
                                rms_eps: push.rms_eps,
                            };
                            if num_splits == 1 {
                                bind_dispatch(
                                    attn_gqa_q84_pipe,
                                    *single_set,
                                    bytemuck::bytes_of(&gp),
                                    *gx,
                                    1,
                                );
                            } else {
                                bind_dispatch(
                                    attn_gqa_q84_pipe,
                                    *split_set,
                                    bytemuck::bytes_of(&gp),
                                    *gx,
                                    num_splits,
                                );
                                barrier_compute();
                                let rp = AttnReducePush {
                                    head_dim: push.head_dim,
                                    num_splits,
                                    use_null_sink: push.use_null_sink,
                                };
                                bind_dispatch(
                                    attn_reduce_pipe,
                                    *reduce_set,
                                    bytemuck::bytes_of(&rp),
                                    push.n_heads,
                                    1,
                                );
                            }
                        } else if j_len <= 128 {
                            let mut p = *push;
                            p.pos = cur_pos;
                            bind_dispatch(attn_step_pipe, *single_set, bytemuck::bytes_of(&p), *gx, 1);
                        } else {
                            let num_splits = (j_len / 128).clamp(2, 32);
                            let sp = AttnSplitPush {
                                is_cross: push.is_cross,
                                pos: cur_pos,
                                swa_window: push.swa_window,
                                n_heads: push.n_heads,
                                n_kv_heads: push.n_kv_heads,
                                head_dim: push.head_dim,
                                use_rope: push.use_rope,
                                num_splits,
                                ring_cap: push.ring_cap,
                                causal_le: push.causal_le,
                                rot_q_heads: push.rot_q_heads,
                                rot_kv_heads: push.rot_kv_heads,
                                use_k_norm: push.use_k_norm,
                                use_log_n: push.use_log_n,
                                train_seq_len: push.train_seq_len,
                                rope_theta: push.rope_theta,
                                rms_eps: push.rms_eps,
                            };
                            bind_dispatch(
                                attn_split_pipe,
                                *split_set,
                                bytemuck::bytes_of(&sp),
                                *gx,
                                num_splits,
                            );
                            barrier_compute();
                            let rp = AttnReducePush {
                                head_dim: push.head_dim,
                                num_splits,
                                use_null_sink: push.use_null_sink,
                            };
                            bind_dispatch(
                                attn_reduce_pipe,
                                *reduce_set,
                                bytemuck::bytes_of(&rp),
                                *gx,
                                1,
                            );
                        }
                    }
                    StepOp::MoERouter { set, push } => {
                        bind_dispatch(moe_router_pipe, *set, bytemuck::bytes_of(push), 1, 1);
                    }
                    StepOp::MoEGu { set, push, gx, gy } => {
                        bind_dispatch(moe_gu_pipe, *set, bytemuck::bytes_of(push), *gx, *gy);
                    }
                    StepOp::MoEDown { set, push, gx } => {
                        bind_dispatch(moe_down_pipe, *set, bytemuck::bytes_of(push), *gx, 1);
                    }
                }
                if let Some(qp) = qpool {
                    device.cmd_write_timestamp(
                        cb,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        qp,
                        (op_idx + 1) as u32,
                    );
                }
            }

            let host_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_barrier],
                &[],
                &[],
            );
            Ok(())
        })?;

        if let Some(qp) = qpool {
            let mut raw = vec![0u64; q_count as usize];
            unsafe {
                device.get_query_pool_results(
                    qp,
                    0,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                device.destroy_query_pool(qp, None);
            }
            let period_ms = unsafe {
                self.ctx
                    .instance
                    .get_physical_device_properties(self.ctx.physical_device)
                    .limits
                    .timestamp_period
            } as f64
                * 1e-6;
            let mut cats = [0.0f64; 9];
            for (idx, op) in ops.iter().enumerate() {
                let dt = (raw[idx + 1].saturating_sub(raw[idx])) as f64 * period_ms;
                let ci = match op {
                    StepOp::Barrier => 0,
                    StepOp::Gemv { .. } => 1,
                    StepOp::Rms { .. } | StepOp::SiluMul { .. } | StepOp::GateMul { .. } => 2,
                    StepOp::Kda { .. }
                    | StepOp::KdaPrep { .. }
                    | StepOp::KdaScan { .. }
                    | StepOp::KdaConv4 { .. } => 3,
                    StepOp::KvAppend { .. } => 4,
                    StepOp::AttnStep { .. } => 5,
                    StepOp::MoERouter { .. } => 6,
                    StepOp::MoEGu { .. } => 7,
                    StepOp::MoEDown { .. } => 8,
                };
                cats[ci] += dt;
            }
            let tot: f64 = cats.iter().sum();
            eprintln!(
                "[ACED step timing pos={}] total={tot:.2}ms | barrier={:.2} gemv={:.2} elem={:.2} kda={:.2} kv={:.2} attn={:.2} moe_r={:.2} moe_gu={:.2} moe_dn={:.2}",
                self.pos, cats[0], cats[1], cats[2], cats[3], cats[4], cats[5], cats[6], cats[7], cats[8]
            );
        }

        self.pos += 1;
        let mut logits = vec![0.0f32; self.model.cfg.vocab_size];
        self.logits_buf.read(&mut logits)?;
        Ok(logits)
    }

    pub fn prefill(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("prefill requires at least one token");
        }
        if tokens.len() == 1 {
            return self.step(tokens[0]);
        }
        if self.pos + tokens.len() > self.max_ctx {
            bail!(
                "AcedGpuSession context limit exceeded (pos {} + {} > max_ctx {})",
                self.pos,
                tokens.len(),
                self.max_ctx
            );
        }

        let mut last_t = 0usize;
        let is_v2 = self.model.cfg.is_v2;
        let swa_window = self.model.cfg.swa_window;
        let device = &self.ctx.device;
        let pf_enc_ops = &self.pf_enc_ops;
        let pf_dec_ops = &self.pf_dec_ops;
        let gemm_batch_pipe = &self.gemm_batch_pipe;
        let quantize_x_q8_1_pipe = &self.quantize_x_q8_1_pipe;
        let gemm_iq4xs_dot4_pipe = &self.gemm_iq4xs_dot4_pipe;
        let gemm_iq4xs_dot4_n16_pipe = &self.gemm_iq4xs_dot4_n16_pipe;
        let gemm_iq4xs_dot4_n128_pipe = &self.gemm_iq4xs_dot4_n128_pipe;
        let gemm_q8_0_dot4_pipe = &self.gemm_q8_0_dot4_pipe;
        let gemm_q8_0_dot4_n16_pipe = &self.gemm_q8_0_dot4_n16_pipe;
        let gemm_q8_0_dot4_n128_pipe = &self.gemm_q8_0_dot4_n128_pipe;
        let gemm_f32_q8x_pipe = &self.gemm_f32_q8x_pipe;
        let rms_batch_pipe = &self.rms_batch_pipe;
        let silu_batch_pipe = &self.silu_batch_pipe;
        let kda_batch_pipe = &self.kda_batch_pipe;
        let kda_prep_pipe = &self.kda_prep_pipe;
        let kda_scan_pipe = &self.kda_scan_pipe;
        let kda_conv4_pipe = &self.kda_conv4_pipe;
        let gate_mul_pipe = &self.gate_mul_pipe;
        let kv_append_batch_pipe = if self.use_q84 {
            &self.kv_append_q84_pipe
        } else {
            &self.kv_append_batch_pipe
        };
        let prep_cross_k_q84_pipe = &self.prep_cross_k_q84_pipe;
        let attn_batch_pipe = if self.use_q84 {
            &self.attn_batch_q84_pipe
        } else {
            &self.attn_batch_pipe
        };
        let moe_router_batch_pipe = &self.moe_router_batch_pipe;
        let moe_gu_batch_pipe = &self.moe_gu_batch_pipe;
        let moe_down_batch_pipe = &self.moe_down_batch_pipe;
        let moe_prefill_route_pipe = &self.moe_prefill_route_pipe;
        let moe_scatter_add_pipe = &self.moe_scatter_add_pipe;
        let moe_gu_grouped = &self.moe_gu_grouped;
        let moe_dn_grouped = &self.moe_dn_grouped;
        let pf_moe_indirect_buf = self.pf_moe_indirect.buffer;

        let timing_pf = std::env::var_os("FLASHMOE_TIMING").is_some();
        let n_chunks = tokens.len().div_ceil(PREFILL_CHUNK);
        for (c_idx, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let t = chunk.len() as u32;
            last_t = chunk.len();
            let pos0 = self.pos as u32;
            let emb = self.model.embed(chunk)?;
            self.pf_emb_buf.write(&emb)?;

            // Suffix-Only Prefill for ACED v2: earlier chunks (> swa_window from end) only run encoder!
            let remaining_after = tokens.len() - (c_idx * PREFILL_CHUNK + chunk.len());
            let run_dec = !is_v2 || c_idx + 1 == n_chunks || remaining_after < swa_window;
            let op_cnt = pf_enc_ops.len() + if run_dec { pf_dec_ops.len() } else { 0 };
            let q_count = (op_cnt + 1) as u32;
            let qpool = if timing_pf {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(q_count);
                Some(unsafe { device.create_query_pool(&info, None) }?)
            } else {
                None
            };

            self.ctx.submit_one(|cb| unsafe {
                if let Some(qp) = qpool {
                    device.cmd_reset_query_pool(cb, qp, 0, q_count);
                }
                let bind_dispatch =
                    |pipe: &Pipeline, set: vk::DescriptorSet, push: &[u8], gx: u32, gy: u32, gz: u32| {
                        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                        pipe.bind_prepared(cb, set);
                        device.cmd_push_constants(
                            cb,
                            pipe.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push,
                        );
                        device.cmd_dispatch(cb, gx, gy, gz);
                    };

                let exec_list = if run_dec {
                    pf_enc_ops.iter().chain(pf_dec_ops.iter())
                } else {
                    pf_enc_ops.iter().chain([].iter())
                };

                if let Some(qp) = qpool {
                    device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
                }
                for (op_idx, op) in exec_list.enumerate() {
                    match op {
                        PrefillOp::Barrier => {
                            let mem = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                                );
                            device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[mem],
                                &[],
                                &[],
                            );
                        }
                        PrefillOp::QuantizeQ8 { set, cols, .. } => {
                            let xb = cols / 32;
                            let p = QuantizeXPush {
                                tokens: t,
                                x_blocks: xb,
                            };
                            bind_dispatch(
                                quantize_x_q8_1_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                xb,
                                t.div_ceil(8),
                                1,
                            );
                        }
                        PrefillOp::GemmDot4 {
                            set,
                            rows,
                            cols,
                            qtype,
                        } => {
                            let p = GemmDot4Push {
                                rows: *rows,
                                cols: *cols,
                                tokens: t,
                            };
                            let (pipe, gx, gy) = match *qtype {
                                23 => {
                                    if t <= 16 {
                                        (gemm_iq4xs_dot4_n16_pipe, rows.div_ceil(64), t.div_ceil(16))
                                    } else if t > 64 {
                                        (gemm_iq4xs_dot4_n128_pipe, rows.div_ceil(64), t.div_ceil(128))
                                    } else {
                                        (gemm_iq4xs_dot4_pipe, rows.div_ceil(64), t.div_ceil(64))
                                    }
                                }
                                8 => {
                                    if t <= 16 {
                                        (gemm_q8_0_dot4_n16_pipe, rows.div_ceil(64), t.div_ceil(16))
                                    } else if t > 64 {
                                        (gemm_q8_0_dot4_n128_pipe, rows.div_ceil(64), t.div_ceil(128))
                                    } else {
                                        (gemm_q8_0_dot4_pipe, rows.div_ceil(64), t.div_ceil(64))
                                    }
                                }
                                0 => (gemm_f32_q8x_pipe, rows.div_ceil(32), t.div_ceil(64)),
                                _ => unreachable!(),
                            };
                            bind_dispatch(pipe, *set, bytemuck::bytes_of(&p), gx, gy, 1);
                        }
                        PrefillOp::Gemm {
                            set,
                            rows,
                            cols,
                            qtype,
                        } => {
                            let p = GemmBatchPush {
                                rows: *rows,
                                cols: *cols,
                                t,
                                qtype: *qtype,
                            };
                            bind_dispatch(
                                gemm_batch_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                rows.div_ceil(4),
                                t.div_ceil(8),
                                1,
                            );
                        }
                        PrefillOp::Rms { set, push } => {
                            bind_dispatch(rms_batch_pipe, *set, bytemuck::bytes_of(push), t, 1, 1);
                        }
                        PrefillOp::SiluMul { set, ffn4 } => {
                            let p = SiluMulBatchPush { ffn4: *ffn4, t };
                            bind_dispatch(
                                silu_batch_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                (t * *ffn4).div_ceil(256),
                                1,
                                1,
                            );
                        }
                        PrefillOp::Kda {
                            set,
                            head_dim,
                            n_heads,
                            kda_scale,
                            decay_max,
                        } => {
                            let p = KdaBatchPush {
                                head_dim: *head_dim,
                                n_heads: *n_heads,
                                t,
                                kda_scale: *kda_scale,
                                decay_max: *decay_max,
                            };
                            bind_dispatch(kda_batch_pipe, *set, bytemuck::bytes_of(&p), *n_heads, 1, 1);
                        }
                        PrefillOp::KdaPrep {
                            set,
                            head_dim,
                            n_heads,
                            kda_scale,
                            decay_max,
                        } => {
                            let p = KdaPrepPush {
                                head_dim: *head_dim,
                                n_heads: *n_heads,
                                kda_scale: *kda_scale,
                                decay_max: *decay_max,
                            };
                            bind_dispatch(kda_prep_pipe, *set, bytemuck::bytes_of(&p), *n_heads, t, 1);
                        }
                        PrefillOp::KdaScan {
                            set,
                            head_dim,
                            n_heads,
                        } => {
                            let p = KdaScanPush {
                                head_dim: *head_dim,
                                n_heads: *n_heads,
                                t,
                            };
                            bind_dispatch(
                                kda_scan_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                *n_heads,
                                *head_dim / 8,
                                1,
                            );
                        }
                        PrefillOp::KdaConv4 { set, kda_dim, gx } => {
                            let p = KdaConv4Push { kda_dim: *kda_dim, t };
                            bind_dispatch(kda_conv4_pipe, *set, bytemuck::bytes_of(&p), *gx, 1, 1);
                        }
                        PrefillOp::GateMul {
                            set,
                            per_tok_count,
                            broadcast_stride,
                            mode,
                            alpha,
                        } => {
                            let count = t * *per_tok_count;
                            let p = GateMulPush {
                                count,
                                broadcast_stride: *broadcast_stride,
                                mode: *mode,
                                alpha: *alpha,
                            };
                            bind_dispatch(
                                gate_mul_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                count.div_ceil(256),
                                1,
                                1,
                            );
                        }
                        PrefillOp::KvAppend { set, push, gx } => {
                            let mut p = *push;
                            p.pos = pos0;
                            bind_dispatch(
                                kv_append_batch_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                *gx,
                                t,
                                1,
                            );
                        }
                        PrefillOp::PrepCrossK { set, push, gx } => {
                            bind_dispatch(
                                prep_cross_k_q84_pipe,
                                *set,
                                bytemuck::bytes_of(push),
                                *gx,
                                pos0 + t,
                                1,
                            );
                        }
                        PrefillOp::Attn { set, push, gx } => {
                            let mut p = *push;
                            p.pos = pos0;
                            p.tokens = t;
                            let gy = if self.use_q84 { t.div_ceil(2) } else { t };
                            bind_dispatch(attn_batch_pipe, *set, bytemuck::bytes_of(&p), *gx, gy, 1);
                        }
                        PrefillOp::MoERouter { set, push } => {
                            bind_dispatch(
                                moe_router_batch_pipe,
                                *set,
                                bytemuck::bytes_of(push),
                                t,
                                1,
                                1,
                            );
                        }
                        PrefillOp::MoEGu { set, push, gx, gy } => {
                            bind_dispatch(moe_gu_batch_pipe, *set, bytemuck::bytes_of(push), *gx, *gy, t);
                        }
                        PrefillOp::MoEDown { set, push, gx } => {
                            bind_dispatch(
                                moe_down_batch_pipe,
                                *set,
                                bytemuck::bytes_of(push),
                                *gx,
                                t,
                                1,
                            );
                        }
                        PrefillOp::IndirectBarrier => {
                            let mem = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::SHADER_READ
                                        | vk::AccessFlags::SHADER_WRITE
                                        | vk::AccessFlags::INDIRECT_COMMAND_READ,
                                );
                            device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER
                                    | vk::PipelineStageFlags::DRAW_INDIRECT,
                                vk::DependencyFlags::empty(),
                                &[mem],
                                &[],
                                &[],
                            );
                        }
                        PrefillOp::MoEGroupedRoute {
                            set,
                            n_expert,
                            n_used,
                            row_tiles_up,
                            row_tiles_dn,
                            cap_up,
                            cap_dn,
                        } => {
                            let p = MoePrefillRoutePush {
                                tokens: t,
                                n_expert: *n_expert,
                                n_used: *n_used,
                                row_tiles_up: *row_tiles_up,
                                row_tiles_dn: *row_tiles_dn,
                                off_up0: 0,
                                off_up1: *cap_up,
                                off_up2: *cap_up * 2,
                                off_up3: *cap_up * 3,
                                off_up4: *cap_up * 4,
                                off_dn0: 0,
                                off_dn1: *cap_dn,
                                off_dn2: *cap_dn * 2,
                                off_dn3: *cap_dn * 3,
                                off_dn4: *cap_dn * 4,
                                reserved: 0,
                            };
                            bind_dispatch(moe_prefill_route_pipe, *set, bytemuck::bytes_of(&p), 1, 1, 1);
                        }
                        PrefillOp::MoEGroupedGu {
                            set,
                            rows,
                            cols,
                            qtype,
                            cap_up,
                            n_used,
                        } => {
                            let pipes = &moe_gu_grouped[qtype];
                            for (bi, pipe) in pipes.iter().enumerate() {
                                let p = MoeGuGroupedPush {
                                    rows: *rows,
                                    cols: *cols,
                                    tile_offset: (bi as u32) * *cap_up,
                                    reserved: t,
                                    total_assigns: t * *n_used,
                                };
                                device.cmd_bind_pipeline(
                                    cb,
                                    vk::PipelineBindPoint::COMPUTE,
                                    pipe.pipeline,
                                );
                                pipe.bind_prepared(cb, *set);
                                device.cmd_push_constants(
                                    cb,
                                    pipe.layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    0,
                                    bytemuck::bytes_of(&p),
                                );
                                device.cmd_dispatch_indirect(
                                    cb,
                                    pf_moe_indirect_buf,
                                    (bi as u64) * 16,
                                );
                            }
                        }
                        PrefillOp::MoEGroupedDown {
                            set,
                            rows,
                            cols,
                            qtype,
                            cap_dn,
                            n_used,
                        } => {
                            let pipes = &moe_dn_grouped[qtype];
                            for (bi, pipe) in pipes.iter().enumerate() {
                                let p = MoeDnGroupedPush {
                                    rows: *rows,
                                    cols: *cols,
                                    tile_offset: (bi as u32) * *cap_dn,
                                    reserved: t * *n_used,
                                };
                                device.cmd_bind_pipeline(
                                    cb,
                                    vk::PipelineBindPoint::COMPUTE,
                                    pipe.pipeline,
                                );
                                pipe.bind_prepared(cb, *set);
                                device.cmd_push_constants(
                                    cb,
                                    pipe.layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    0,
                                    bytemuck::bytes_of(&p),
                                );
                                device.cmd_dispatch_indirect(
                                    cb,
                                    pf_moe_indirect_buf,
                                    (5 + bi as u64) * 16,
                                );
                            }
                        }
                        PrefillOp::MoEGroupedScatter { set, cols, n_used } => {
                            let p = MoeScatterPush {
                                tokens: t,
                                cols: *cols,
                                n_used: *n_used,
                                add_base: 1,
                            };
                            bind_dispatch(
                                moe_scatter_add_pipe,
                                *set,
                                bytemuck::bytes_of(&p),
                                t,
                                (cols / 4).div_ceil(256),
                                1,
                            );
                        }
                    }
                    if let Some(qp) = qpool {
                        device.cmd_write_timestamp(
                            cb,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            qp,
                            (op_idx + 1) as u32,
                        );
                    }
                }
                Ok(())
            })?;
            if let Some(qp) = qpool {
                let mut raw = vec![0u64; q_count as usize];
                unsafe {
                    device.get_query_pool_results(
                        qp,
                        0,
                        &mut raw,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )?;
                    device.destroy_query_pool(qp, None);
                }
                let period_ms = unsafe {
                    self.ctx
                        .instance
                        .get_physical_device_properties(self.ctx.physical_device)
                        .limits
                        .timestamp_period
                } as f64
                    * 1e-6;
                let mut cats = [0.0f64; 12];
                let exec_list2 = if run_dec {
                    pf_enc_ops.iter().chain(pf_dec_ops.iter())
                } else {
                    pf_enc_ops.iter().chain([].iter())
                };
                for (idx, op) in exec_list2.enumerate() {
                    let dt = (raw[idx + 1].saturating_sub(raw[idx])) as f64 * period_ms;
                    let ci = match op {
                        PrefillOp::Barrier | PrefillOp::IndirectBarrier => 0,
                        PrefillOp::QuantizeQ8 { .. } => 9,
                        PrefillOp::GemmDot4 { qtype: 8, .. } => 10,
                        PrefillOp::GemmDot4 { qtype: 0, .. } | PrefillOp::Gemm { .. } => 11,
                        PrefillOp::GemmDot4 { .. } => 1,
                        PrefillOp::Rms { .. } | PrefillOp::SiluMul { .. } | PrefillOp::GateMul { .. } => 2,
                        PrefillOp::Kda { .. }
                        | PrefillOp::KdaPrep { .. }
                        | PrefillOp::KdaScan { .. }
                        | PrefillOp::KdaConv4 { .. } => 3,
                        PrefillOp::KvAppend { .. } => 4,
                        PrefillOp::Attn { .. } | PrefillOp::PrepCrossK { .. } => 5,
                        PrefillOp::MoERouter { .. } | PrefillOp::MoEGroupedRoute { .. } => 6,
                        PrefillOp::MoEGu { .. } | PrefillOp::MoEGroupedGu { .. } => 7,
                        PrefillOp::MoEDown { .. }
                        | PrefillOp::MoEGroupedDown { .. }
                        | PrefillOp::MoEGroupedScatter { .. } => 8,
                    };
                    cats[ci] += dt;
                }
                let tot: f64 = cats.iter().sum();
                eprintln!(
                    "[ACED pf chunk={c_idx} t={t} dec={run_dec}] total={tot:.2}ms | barrier={:.2} gemm_iq4={:.2} gemm_q8={:.2} gemm_f32={:.2} quant={:.2} elem={:.2} kda={:.2} kv={:.2} attn={:.2} moe_r={:.2} moe_gu={:.2} moe_dn={:.2}",
                    cats[0], cats[1], cats[10], cats[11], cats[9], cats[2], cats[3], cats[4], cats[5], cats[6], cats[7], cats[8]
                );
            }
            self.pos += chunk.len();
        }

        // Compute logits once for the last token of the prompt.
        let d_bytes = (self.model.cfg.d_model * 4) as u64;
        let last_xn = sub_slice(&self.pf_xn, (last_t - 1) as u64 * d_bytes, d_bytes);
        let lm_pipe = &self.gemv_pipelines[&self.lm_head_weight.ty];
        let lm_set = lm_pipe.prepare_ranges(&[
            self.lm_head_weight.slice,
            last_xn,
            whole_slice(&self.logits_buf),
        ]);
        let lm_push = GemvPush {
            rows: self.lm_head_weight.rows as u32,
            cols: self.lm_head_weight.cols as u32,
        };
        let lm_gx = lm_push.rows.div_ceil(4);
        self.ctx.submit_one(|cb| unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, lm_pipe.pipeline);
            lm_pipe.bind_prepared(cb, lm_set);
            device.cmd_push_constants(
                cb,
                lm_pipe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&lm_push),
            );
            device.cmd_dispatch(cb, lm_gx, 1, 1);
            let host_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_barrier],
                &[],
                &[],
            );
            Ok(())
        })?;

        let mut logits = vec![0.0f32; self.model.cfg.vocab_size];
        self.logits_buf.read(&mut logits)?;
        Ok(logits)
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

pub fn gpu_parity_cli(path: &Path, tokens: &[usize]) -> Result<()> {
    if tokens.is_empty() {
        bail!("--tokens must not be empty");
    }
    let started = std::time::Instant::now();
    let cpu_model = AcedModel::open(path)?;
    let mut cpu_sess = AcedSession::new(cpu_model)?;
    let cpu_logits = cpu_sess.prefill(tokens)?;

    let gpu_model = AcedModel::open(path)?;
    let mut gpu_sess = AcedGpuSession::new(gpu_model)?;
    let gpu_logits = gpu_sess.prefill(tokens)?;

    if std::env::var_os("FLASHMOE_ACED_TRACE").is_some() {
        let mut g_kda = vec![0.0f32; gpu_sess.kda_states[0].size as usize / 4];
        gpu_sess.kda_states[0].read(&mut g_kda)?;
        let c_kda = cpu_sess.debug_kda_state(0);
        let d_kda = max_abs(&g_kda, c_kda);

        let mut g_kl = vec![0.0f32; tokens.len() * gpu_sess.model.cfg.kv_low_dim];
        gpu_sess._global_k_low.read_at(0, &mut g_kl)?;
        let d_kl = max_abs(&g_kl, cpu_sess.debug_global_k_low());

        let mut g_vl = vec![0.0f32; tokens.len() * gpu_sess.model.cfg.kv_low_dim];
        gpu_sess._global_v_low.read_at(0, &mut g_vl)?;
        let d_vl = max_abs(&g_vl, cpu_sess.debug_global_v_low());

        let mut g_kh = vec![0.0f32; tokens.len() * gpu_sess.model.cfg.kv_high_dim];
        gpu_sess._global_k_high.read_at(0, &mut g_kh)?;
        let d_kh = max_abs(&g_kh, cpu_sess.debug_global_k_high());

        let mut g_vh = vec![0.0f32; tokens.len() * gpu_sess.model.cfg.kv_high_dim];
        gpu_sess._global_v_high.read_at(0, &mut g_vh)?;
        let d_vh = max_abs(&g_vh, cpu_sess.debug_global_v_high());

        eprintln!(
            "TRACE kda0={d_kda:.6e} k_low={d_kl:.6e} v_low={d_vl:.6e} k_high={d_kh:.6e} v_high={d_vh:.6e}"
        );
    }

    let mut max_diff = 0.0f32;
    let mut mean_diff = 0.0f64;
    for (&a, &b) in cpu_logits.iter().zip(gpu_logits.iter()) {
        let d = (a - b).abs();
        max_diff = max_diff.max(d);
        mean_diff += d as f64;
    }
    mean_diff /= cpu_logits.len() as f64;
    let top1_cpu = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let top1_gpu = gpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    println!(
        "aced gpu parity: tokens={:?} max_abs_diff={:.6e} mean_abs_diff={:.6e} top1_cpu={} top1_gpu={} match={} ({:.2}s)",
        tokens,
        max_diff,
        mean_diff,
        top1_cpu,
        top1_gpu,
        top1_cpu == top1_gpu,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn gpu_gen_cli(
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
    let load_t0 = std::time::Instant::now();
    let model = AcedModel::open(path)?;
    let mut sess = AcedGpuSession::new(model)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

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
        "aced gpu load {:.1}ms | prefill {} tok in {:.1}ms ({:.2} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
        load_ms,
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

pub fn gpu_bench_cli(path: &Path, prefill_len: usize, decode_len: usize) -> Result<()> {
    if prefill_len == 0 {
        bail!("--prefill must be > 0");
    }
    let total_ctx = prefill_len + decode_len;
    let load_t0 = std::time::Instant::now();
    let model = AcedModel::open(path)?;
    let vocab = model.cfg.vocab_size;
    let mut sess = AcedGpuSession::new_with_max_ctx(model, total_ctx)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let prompt: Vec<usize> = (0..prefill_len).map(|i| 1 + (i % (vocab - 1).max(1))).collect();
    let pf_t0 = std::time::Instant::now();
    let mut logits = sess.prefill(&prompt)?;
    let pf_s = pf_t0.elapsed().as_secs_f64().max(1e-9);

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let dec_t0 = std::time::Instant::now();
    for _ in 0..decode_len {
        let next = sample_top_k(&logits, 0.0, 20, &mut rng);
        logits = sess.step(next)?;
    }
    let dec_s = dec_t0.elapsed().as_secs_f64().max(1e-9);

    println!(
        "aced gpu bench (ctx={}): load {:.1}ms | prefill {} tok in {:.2}s ({:.2} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
        total_ctx,
        load_ms,
        prefill_len,
        pf_s,
        prefill_len as f64 / pf_s,
        decode_len,
        dec_s,
        decode_len as f64 / dec_s
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aced::{tests::write_synthetic_aced_v2_gguf, KvCacheQuant};

    #[test]
    fn aced_v2_gpu_vs_cpu_parity() {
        if crate::vk::Context::new().is_err() {
            // Headless environment without Vulkan ICD: skip GPU test gracefully.
            return;
        }
        let dir = std::env::temp_dir().join("flashmoe_aced_v2_gpu_test.gguf");
        write_synthetic_aced_v2_gguf(&dir).unwrap();

        let tokens = vec![1usize, 5, 12, 7, 3, 19, 42, 8, 2, 11];
        let cpu_model = AcedModel::open(&dir).unwrap();
        let mut cpu_sess = AcedSession::new_with_kv_quant(cpu_model, KvCacheQuant::F32).unwrap();
        let _ = cpu_sess.prefill(&tokens[..tokens.len() - 1]).unwrap();
        let cpu_last = cpu_sess.step(*tokens.last().unwrap()).unwrap();

        let gpu_model = AcedModel::open(&dir).unwrap();
        let mut gpu_sess = AcedGpuSession::new_with_kv_quant(
            gpu_model,
            4096,
            KvCacheQuant::F32,
        ).unwrap();
        let _ = gpu_sess.prefill(&tokens[..tokens.len() - 1]).unwrap();
        let gpu_last = gpu_sess.step(*tokens.last().unwrap()).unwrap();

        let diff = max_abs(&cpu_last, &gpu_last);
        assert!(diff < 1e-3, "ACED v2 F32 GPU vs CPU parity diff too high: {diff}");

        // Also verify CQAT Q8kQ4v GPU vs CPU Q8kQ4v parity
        let cpu_q84_m = AcedModel::open(&dir).unwrap();
        let mut cpu_q84 = AcedSession::new_with_kv_quant(cpu_q84_m, KvCacheQuant::Q8kQ4v).unwrap();
        let _ = cpu_q84.prefill(&tokens[..tokens.len() - 1]).unwrap();
        let cpu_q84_last = cpu_q84.step(*tokens.last().unwrap()).unwrap();

        let gpu_q84_m = AcedModel::open(&dir).unwrap();
        let mut gpu_q84 = AcedGpuSession::new(gpu_q84_m).unwrap();
        let _ = gpu_q84.prefill(&tokens[..tokens.len() - 1]).unwrap();
        let gpu_q84_last = gpu_q84.step(*tokens.last().unwrap()).unwrap();

        let q84_diff = max_abs(&cpu_q84_last, &gpu_q84_last);
        let _ = std::fs::remove_file(&dir);
        eprintln!("ACED v2 Q8kQ4v GPU vs CPU diff = {q84_diff:.6e}");
        assert!(q84_diff < 0.25, "ACED v2 Q8kQ4v GPU vs CPU diff too high: {q84_diff}");
    }
}
