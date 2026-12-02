use super::*;
use crate::backend::{DecodeAttnStatic, DecodeLayerSpec};
use anyhow::{bail, Result};
use ash::vk;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AddNormPush {
    tokens: u32,
    cols: u32,
    eps: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmPush {
    rows: u32,
    cols: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VerifyGemmPush {
    rows: u32,
    cols: u32,
    tokens: u32,
    norm: f32,
    target_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvPush {
    tokens: u32,
    channels: u32,
    qkv_stride: u32,
    kernel: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WyPush {
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    channels: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanPush {
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    scale: f32,
    zero_init: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GatePush {
    tokens: u32,
    heads: u32,
    eps: f32,
    write_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PrepPush {
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    kv_len: u32,
    prev_len: u32,
    half_rot: u32,
    base_pos: u32,
    q_scale: f32,
    eps: f32,
    write_new: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlashPush {
    tokens: u32,
    kv_len: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    kv_stride: u32,
    group: u32,
    base_pos: u32,
    use_gate: u32,
    write_xq: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SiluQ8Push {
    tokens: u32,
    x_blocks: u32,
    write_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RoutePush {
    tokens: u32,
    n_expert: u32,
    n_used: u32,
    row_tiles_up: u32,
    row_tiles_dn: u32,
    off_up: [u32; 5],
    off_dn: [u32; 5],
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeGuPush {
    rows: u32,
    cols: u32,
    tile_offset: u32,
    tokens: u32,
    total_assigns: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoePush {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VerifyMoePush {
    tokens: u32,
    rows_out: u32,
    cols_ff: u32,
    n_used: u32,
    add_base: u32,
    cols_in: u32,
    r_tiles: u32,
    check_gu: u32,
}

struct GdnSubRec<'a> {
    gdn_slot: usize,
    zero_conv_off: Option<(u64, u64)>,
    multi: PreparedMulti<'a>,
    conv_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    conv_set: vk::DescriptorSet,
    conv_push: ConvPush,
    wy_set: vk::DescriptorSet,
    wy_push: WyPush,
    scan_set: vk::DescriptorSet,
    scan_push: ScanPush,
    gate_set: vk::DescriptorSet,
    gate_push: GatePush,
    gset: vk::DescriptorSet,
    gp_out: &'a Pipeline,
    tr_out: u32,
    tt_out: u32,
    out_rows: u32,
    vset: Option<vk::DescriptorSet>,
    vpush: VerifyGemmPush,
    off_conv: u64,
    sz_conv: u64,
    off_qn: u64,
    off_rec: u64,
    sz_rec: u64,
    xq_out_off: u64,
    xq_bytes: u64,
    out_off: u64,
    out_bytes: u64,
    channels: usize,
    heads: usize,
    needs_f32: bool,
    has_v_multi: bool,
}

struct AttnSubRec<'a> {
    multi: PreparedMulti<'a>,
    prep_set: vk::DescriptorSet,
    prep_push: PrepPush,
    flash_set: vk::DescriptorSet,
    flash_push: FlashPush,
    gset: vk::DescriptorSet,
    gp_out: &'a Pipeline,
    tr_out: u32,
    tt_out: u32,
    out_rows: u32,
    vset: Option<vk::DescriptorSet>,
    vpush: VerifyGemmPush,
    k_cache: BufferSlice,
    v_cache: BufferSlice,
    prep_bytes: u64,
    xq_out_off: u64,
    xq_bytes: u64,
    out_off: u64,
    out_bytes: u64,
    heads: usize,
    kv_heads: usize,
    has_v_multi: bool,
}

enum SubLayerRec<'a> {
    Gdn(GdnSubRec<'a>),
    Attn(AttnSubRec<'a>),
}

struct MoeRec<'a> {
    an: PreparedAddNorm,
    dot_r: bool,
    dot_g: bool,
    dot_u: bool,
    dot_d: bool,
    p_r: &'a Pipeline,
    tr_r: u32,
    tt_r: u32,
    r_set: vk::DescriptorSet,
    pr: GemmPush,
    p_g: &'a Pipeline,
    tr_g: u32,
    tt_g: u32,
    g_set: vk::DescriptorSet,
    p_u: &'a Pipeline,
    tr_u: u32,
    tt_u: u32,
    u_set: vk::DescriptorSet,
    pg: GemmPush,
    smq_set: vk::DescriptorSet,
    smq_push: SiluQ8Push,
    shexp_xq_off: u64,
    shexp_xq_bytes: u64,
    write_act_f32: bool,
    act_off: u64,
    act_bytes: u64,
    v_multi: Option<(&'a Pipeline, vk::DescriptorSet, [u8; 48], u32)>,
    p_d: &'a Pipeline,
    tr_d: u32,
    tt_d: u32,
    d_set: vk::DescriptorSet,
    pd: GemmPush,
    vp_d: &'a Pipeline,
    vs_d: Option<vk::DescriptorSet>,
    vd_push: VerifyGemmPush,
    route_set: vk::DescriptorSet,
    route_push: RoutePush,
    gu_pipes: [&'a Pipeline; 5],
    gu_sets: [vk::DescriptorSet; 5],
    gu_pushes: [MoeGuPush; 5],
    dn_pipes: [&'a Pipeline; 5],
    dn_sets: [vk::DescriptorSet; 5],
    dn_pushes: [MoePush; 5],
    scat_set: vk::DescriptorSet,
    push_scat: MoePush,
    v_moe: Option<(&'a Pipeline, vk::DescriptorSet, VerifyMoePush)>,
    meta_bytes: u64,
    off_ind: u64,
    router_bytes: u64,
    sm_total: u64,
    sg_off: u64,
    sg_bytes: u64,
    down_bytes: u64,
    act_xq_bytes: u64,
    mmq_used: u64,
    h_src_slot: usize,
    h_dst_slot: usize,
    d_src_slot: usize,
    d_dst_slot: usize,
}

struct ChunkLayerRec<'a> {
    an_a: PreparedAddNorm,
    h_a_src_slot: Option<usize>,
    h_a_dst_slot: usize,
    d_a_src_slot: Option<usize>,
    aux_copy: Option<(usize, vk::BufferCopy)>,
    sub: SubLayerRec<'a>,
    moe: MoeRec<'a>,
}

fn bar(
    buf: vk::Buffer,
    offset: u64,
    size: u64,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buf)
        .offset(offset)
        .size(size)
}

fn emit_bars(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    bars: &[vk::BufferMemoryBarrier<'_>],
) {
    if !bars.is_empty() {
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                bars,
                &[],
            );
        }
    }
}

impl Runtime {
    fn prepare_add_norm_static(
        &self,
        init_from_f32_x: bool,
        h_src_slot: usize,
        h_dst_slot: usize,
        d_src_slot: usize,
        add_prev: bool,
        tokens: usize,
        n_embd: usize,
        eps: f32,
        nw_off: u64,
        shw_off: Option<u64>,
        xq_dst_buf: &Buffer,
        sg_off: u64,
        write_f32: bool,
    ) -> Result<PreparedAddNorm> {
        let static_buf = self.dev_static_buf.get().unwrap();
        let h_bytes = (tokens * n_embd * 4) as u64;
        let nw_bytes = (n_embd * 4) as u64;
        let xq_bytes = ((tokens * (n_embd / 32)) as u64) * 40;
        let p = self.add_rmsnorm_q8_1.get().unwrap();
        let h_in_slice = if init_from_f32_x {
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: h_bytes }
        } else {
            BufferSlice {
                buffer: self.dev_hidden_buf.buffer,
                offset: (h_src_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            }
        };
        let d_in_slice = if add_prev {
            BufferSlice {
                buffer: self.dev_delta_buf.buffer,
                offset: (d_src_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            }
        } else {
            BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: 16 }
        };
        let has_shexp = shw_off.is_some();
        let shw_slice = match shw_off {
            Some(off) => BufferSlice { buffer: static_buf.buffer, offset: off, size: nw_bytes },
            None => BufferSlice { buffer: static_buf.buffer, offset: nw_off, size: 16 },
        };
        let sg_slice = if has_shexp {
            BufferSlice { buffer: self.py_buf.buffer, offset: sg_off, size: (tokens * 4) as u64 }
        } else {
            BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: 16 }
        };
        let set = p.prepare_ranges(&[
            h_in_slice,
            d_in_slice,
            BufferSlice { buffer: static_buf.buffer, offset: nw_off, size: nw_bytes },
            shw_slice,
            BufferSlice {
                buffer: self.dev_hidden_buf.buffer,
                offset: (h_dst_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes },
            BufferSlice { buffer: xq_dst_buf.buffer, offset: 0, size: xq_bytes },
            sg_slice,
        ]);
        let flags = (if add_prev { 1 } else { 0 })
            | (if has_shexp { 2 } else { 0 })
            | (if write_f32 { 4 } else { 0 });
        let push_val = AddNormPush {
            tokens: tokens as u32,
            cols: n_embd as u32,
            eps,
            flags,
        };
        let mut push = [0u8; 16];
        push.copy_from_slice(bytemuck::bytes_of(&push_val));
        Ok(PreparedAddNorm {
            set,
            push,
            xq_buf: xq_dst_buf.buffer,
            xq_bytes,
            write_f32,
            h_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_gpu(
        &self,
        chunk_x: &[f32],
        specs: &[DecodeLayerSpec],
        moe_ks: &[usize],
        gdn_dirty: &mut [bool],
        gdn_gpu_valid: &mut [bool],
        gdn_parity: &mut [usize],
        kv_gpu_valid: &mut [bool],
        kv_prev_len: usize,
        tokens: usize,
        n_embd: usize,
        eps: f32,
        no_shexp: bool,
        aux_capture: Option<([usize; 3], usize, usize, &mut [Vec<f32>; 3])>,
    ) -> Result<Option<(usize, usize)>> {
        if tokens == 0
            || specs.is_empty()
            || moe_ks.len() != specs.len()
            || gdn_dirty.len() != specs.len()
            || gdn_gpu_valid.len() != specs.len()
            || gdn_parity.len() != specs.len()
            || kv_gpu_valid.len() != specs.len()
            || chunk_x.len() != tokens * n_embd
            || self.flags.no_gpu_residual
            || self.flags.no_gpu_gdn
            || self.flags.no_gpu_attn
            || self.flags.no_gpu_moe
            || self.flags.no_grouped_moe
            || self.flags.no_moe_stage1
            || !self.flags.allow_dot4()
            || !self.supports_gpu_residual(tokens, n_embd)
        {
            return Ok(None);
        }

        let (
            Some(static_buf),
            Some(p_route),
            Some(p_conv),
            Some(p_wy),
            Some(p_scan),
            Some(p_gate),
            Some(p_prep),
            Some(p_flash),
            Some(vp_q8),
            Some(spq),
            Some(scat),
        ) = (
            self.dev_static_buf.get(),
            self.moe_prefill_route.get(),
            self.gdn_conv_silu.get(),
            self.gdn_chunk_wy.get(),
            self.gdn_chunk_scan.get(),
            self.gdn_gate_norm.get(),
            self.attn_prep_q8_pipeline.get(),
            self.flash_attn_q8_pipeline.get(),
            self.verify_gemm_q8_pipeline.get(),
            self.silu_mul_q8_1.get(),
            self.moe_scatter_add.get(),
        ) else {
            return Ok(None);
        };
        let Some(vp_f32) = self.verify_gemm_pipeline.get() else {
            return Ok(None);
        };
        if self.quantize_x_q8_1.get().is_none() || self.add_rmsnorm_q8_1.get().is_none() {
            return Ok(None);
        }

        let gdn_buf = self.ensure_dev_gdn_buf()?;
        let kv_buf = self.ensure_dev_kv_buf()?;
        let h_bytes = (tokens * n_embd * 4) as u64;
        let h_xq_bytes = ((tokens * (n_embd / 32)) as u64) * 40;
        let row_tiles_dn = n_embd.div_ceil(64);
        let aux_cfg = aux_capture.as_ref().map(|(layers, local, cnt, _)| (*layers, *local, *cnt));
        let tail_bytes = aux_cfg.map(|(_, _, cnt)| (cnt * n_embd * 4) as u64).unwrap_or(0);
        if tail_bytes * 3 > self.sm_p_buf.size {
            return Ok(None);
        }

        let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
        let do_verify = tokens >= 16 && !self.flags.no_verify;
        if do_verify && ((16 + tokens * 8) as u64) > self.verify_out_buf.size {
            return Ok(None);
        }

        let mut h_slot = 0usize;
        let mut d_slot = 0usize;
        let mut recs: Vec<ChunkLayerRec<'_>> = Vec::with_capacity(specs.len());
        let mut any_verify = false;

        for (layer_idx, spec) in specs.iter().enumerate() {
            let il = spec.il;
            let h_next_a = 1 - h_slot;
            let d_next_a = 1 - d_slot;
            let init_x = il == 0;
            let add_prev_a = il > 0;

            let (sub, nw_a_needs_f32, an_a_write_xq) = match spec.kind {
                DecodeAttnStatic::Gdn {
                    gdn_slot, cw_off, dt_off, sa_off, sn_off, heads, kv_heads, s, kernel, channels,
                } => {
                    let state_is_zero = !gdn_dirty[il];
                    if !state_is_zero && !gdn_gpu_valid[il] {
                        return Ok(None);
                    }
                    let hist_len = kernel.saturating_sub(1);
                    let z_rows = heads * s;
                    let state_elems = heads * s * s;
                    if (channels & 3) != 0 || (z_rows & 3) != 0 || s != 128 || s % 32 != 0 || heads != 32 || channels % 32 != 0 {
                        return Ok(None);
                    }
                    let qkv_name = self.tensor(&format!("blk.{il}.attn_qkv.weight"))?.name.as_str();
                    let z_name = self.tensor(&format!("blk.{il}.attn_gate.weight"))?.name.as_str();
                    let beta_name = self.tensor(&format!("blk.{il}.ssm_beta.weight"))?.name.as_str();
                    let alpha_name = self.tensor(&format!("blk.{il}.ssm_alpha.weight"))?.name.as_str();
                    let out_name = format!("blk.{il}.ssm_out.weight");
                    let t_out = self.tensor(&out_name)?;
                    if t_out.n_in != z_rows || t_out.n_in % 64 != 0 || !matches!(t_out.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23) {
                        return Ok(None);
                    }
                    let Some((gp_out, tr_out, tt_out)) = self.pick_gemm_dot4_pipeline(t_out.ty, t_out.n_rows, tokens) else {
                        return Ok(None);
                    };
                    let gated_bytes = (tokens * z_rows * 4) as u64;
                    let xq_bytes = ((tokens * (z_rows / 32)) as u64) * 40;
                    let out_bytes = (tokens * t_out.n_rows * 4) as u64;
                    let state_bytes = (state_elems * 2) as u64;
                    let tail_tokens = tokens.min(hist_len);
                    let tail_bytes_g = (tail_tokens * channels * 4) as u64;
                    let conv_bytes = (hist_len * channels * 4) as u64;
                    let slot_off = (gdn_slot as u64) * Self::GDN_SLOT_BYTES;
                    if state_bytes + 2 * conv_bytes > Self::GDN_SLOT_BYTES || slot_off + Self::GDN_SLOT_BYTES > gdn_buf.size {
                        return Ok(None);
                    }
                    let conv0_off = slot_off + state_bytes;
                    let conv1_off = conv0_off + conv_bytes;
                    let (conv_in_off, conv_out_off) = if gdn_parity[il] == 0 {
                        (conv0_off, conv1_off)
                    } else {
                        (conv1_off, conv0_off)
                    };

                    let num_chunks = tokens.div_ceil(32);
                    let sz_conv = (tokens * channels * 2) as u64;
                    let sz_qn = (kv_heads * tokens * s * 2) as u64;
                    let sz_kn = sz_qn;
                    let sz_w = (heads * tokens * s * 2) as u64;
                    let sz_u = sz_w;
                    let sz_ai = (heads * num_chunks * 32 * 32 * 2) as u64;
                    let sz_gcs = (heads * tokens * 4) as u64;
                    let sz_rec = (tokens * heads * s * 4) as u64;
                    let off_conv = 0u64;
                    let off_qn = align256(off_conv + sz_conv);
                    let off_kn = align256(off_qn + sz_qn);
                    let off_w = align256(off_kn + sz_kn);
                    let off_u = align256(off_w + sz_w);
                    let off_ai = align256(off_u + sz_u);
                    let off_gcs = align256(off_ai + sz_ai);
                    let off_rec = align256(off_gcs + sz_gcs);
                    let total_mmq = off_rec + sz_rec;
                    let out_off = (d_next_a as u64) * GPU_RES_SLOT_BYTES;
                    if total_mmq > self.mmq_buf.size
                        || gated_bytes > self.px_buf.size
                        || out_off + out_bytes > self.dev_delta_buf.size
                        || xq_bytes > self.xq_buf.size
                    {
                        return Ok(None);
                    }

                    let Some(multi) = self.prepare_gemm_multi_to_buf(
                        &[],
                        tokens,
                        &self.dev_y_buf,
                        &[
                            (qkv_name, 0, channels),
                            (z_name, 0, z_rows),
                            (beta_name, 0, heads),
                            (alpha_name, 0, heads),
                        ],
                        true,
                    )? else {
                        return Ok(None);
                    };

                    let xq_out_off = if !multi.needs_f32 && multi.v_multi.is_some() && align256(multi.xq_bytes) + xq_bytes <= self.xq_buf.size {
                        align256(multi.xq_bytes)
                    } else {
                        0
                    };

                    let qkv_off = (multi.y_offsets[0] * 4) as u64;
                    let qkv_size = (tokens * channels * 4) as u64;
                    let z_off = (multi.y_offsets[1] * 4) as u64;
                    let z_size = (tokens * z_rows * 4) as u64;
                    let beta_off = (multi.y_offsets[2] * 4) as u64;
                    let beta_size = (tokens * heads * 4) as u64;
                    let alpha_off = (multi.y_offsets[3] * 4) as u64;
                    let alpha_size = (tokens * heads * 4) as u64;

                    let sz_cw = (channels * kernel * 4) as u64;
                    let sz_dt = (heads * 4) as u64;
                    let sz_sa = (heads * 4) as u64;
                    let sz_sn = (s * 4) as u64;

                    let conv_set = p_conv.prepare_ranges(&[
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: qkv_off, size: qkv_size },
                        BufferSlice { buffer: gdn_buf.buffer, offset: conv_in_off, size: conv_bytes.max(16) },
                        BufferSlice { buffer: static_buf.buffer, offset: cw_off, size: sz_cw },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_conv, size: sz_conv },
                    ]);
                    let wy_set = p_wy.prepare_ranges(&[
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_conv, size: sz_conv },
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: beta_off, size: beta_size },
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: alpha_off, size: alpha_size },
                        BufferSlice { buffer: static_buf.buffer, offset: dt_off, size: sz_dt },
                        BufferSlice { buffer: static_buf.buffer, offset: sa_off, size: sz_sa },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_qn, size: sz_qn },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_kn, size: sz_kn },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_w, size: sz_w },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_u, size: sz_u },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_ai, size: sz_ai },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gcs, size: sz_gcs },
                    ]);
                    let scan_set = p_scan.prepare_ranges(&[
                        BufferSlice { buffer: gdn_buf.buffer, offset: slot_off, size: state_bytes },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_qn, size: sz_qn },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_kn, size: sz_kn },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_w, size: sz_w },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_u, size: sz_u },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_ai, size: sz_ai },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gcs, size: sz_gcs },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_rec, size: sz_rec },
                    ]);
                    let gate_set = p_gate.prepare_ranges(&[
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_rec, size: sz_rec },
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: z_off, size: z_size },
                        BufferSlice { buffer: static_buf.buffer, offset: sn_off, size: sz_sn },
                        BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: gated_bytes },
                        BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: 4 },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                    ]);
                    let gset = gp_out.prepare_ranges(&[
                        BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                        BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off, size: out_bytes },
                    ]);
                    let multi_v_count = multi.v_multi.as_ref().map(|v| v.3.len()).unwrap_or(0);
                    let has_v_multi = multi.v_multi.is_some();
                    if has_v_multi {
                        any_verify = true;
                    }
                    let vset = if do_verify {
                        t_out.freivalds_offset.map(|off| {
                            any_verify = true;
                            vp_q8.prepare_ranges(&[
                                BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off, size: out_bytes },
                                BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                                BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t_out.n_in * 4) as u64 },
                                BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                            ])
                        })
                    } else {
                        None
                    };
                    let vpush = VerifyGemmPush {
                        rows: t_out.n_rows as u32,
                        cols: z_rows as u32,
                        tokens: tokens as u32,
                        norm: t_out.freivalds_norm,
                        target_mask: 1u32 << multi_v_count,
                    };
                    let tail_src_off = qkv_off + ((tokens - tail_tokens) * channels * 4) as u64;
                    let mut conv_copies = Vec::new();
                    if conv_bytes > 0 {
                        if tokens >= hist_len {
                            conv_copies.push((
                                self.dev_y_buf.buffer,
                                vk::BufferCopy { src_offset: tail_src_off, dst_offset: conv_out_off, size: conv_bytes },
                            ));
                        } else {
                            let keep_bytes = ((hist_len - tokens) * channels * 4) as u64;
                            if keep_bytes > 0 {
                                conv_copies.push((
                                    gdn_buf.buffer,
                                    vk::BufferCopy {
                                        src_offset: conv_in_off + (tokens * channels * 4) as u64,
                                        dst_offset: conv_out_off,
                                        size: keep_bytes,
                                    },
                                ));
                            }
                            if tail_bytes_g > 0 {
                                conv_copies.push((
                                    self.dev_y_buf.buffer,
                                    vk::BufferCopy {
                                        src_offset: qkv_off,
                                        dst_offset: conv_out_off + keep_bytes,
                                        size: tail_bytes_g,
                                    },
                                ));
                            }
                        }
                    }
                    let zero_conv_off = if state_is_zero && conv_bytes > 0 {
                        Some((conv_in_off, conv_bytes))
                    } else {
                        None
                    };
                    let needs_f32 = multi.needs_f32;
                    (
                        SubLayerRec::Gdn(GdnSubRec {
                            gdn_slot,
                            zero_conv_off,
                            multi,
                            conv_copies,
                            conv_set,
                            conv_push: ConvPush { tokens: tokens as u32, channels: channels as u32, qkv_stride: channels as u32, kernel: kernel as u32 },
                            wy_set,
                            wy_push: WyPush { tokens: tokens as u32, heads: heads as u32, kv_heads: kv_heads as u32, channels: channels as u32, eps },
                            scan_set,
                            scan_push: ScanPush { tokens: tokens as u32, heads: heads as u32, kv_heads: kv_heads as u32, scale: 1.0f32 / (s as f32).sqrt(), zero_init: u32::from(state_is_zero) },
                            gate_set,
                            gate_push: GatePush { tokens: tokens as u32, heads: heads as u32, eps, write_f32: 0 },
                            gset,
                            gp_out,
                            tr_out,
                            tt_out,
                            out_rows: t_out.n_rows as u32,
                            vset,
                            vpush,
                            off_conv,
                            sz_conv,
                            off_qn,
                            off_rec,
                            sz_rec,
                            xq_out_off,
                            xq_bytes,
                            out_off,
                            out_bytes,
                            channels,
                            heads,
                            needs_f32,
                            has_v_multi,
                        }),
                        needs_f32,
                        true,
                    )
                }
                DecodeAttnStatic::Attn {
                    kv_slot, q_norm_off, q_norm_sz, k_norm_off, k_norm_sz, inv_freq_off, inv_freq_sz, kv_stride, heads, kv_heads, dim, half_rot,
                } => {
                    if dim == 0 || dim > 256 || dim % 32 != 0 || half_rot * 2 > dim || (kv_prev_len > 0 && !kv_gpu_valid[il]) || kv_prev_len + tokens > kv_stride {
                        return Ok(None);
                    }
                    let q_name = self.tensor(&format!("blk.{il}.attn_q.weight"))?.name.as_str();
                    let k_name = self.tensor(&format!("blk.{il}.attn_k.weight"))?.name.as_str();
                    let v_name = self.tensor(&format!("blk.{il}.attn_v.weight"))?.name.as_str();
                    let out_name = format!("blk.{il}.attn_output.weight");
                    let t_out = self.tensor(&out_name)?;
                    let prep_elems = heads * dim;
                    if t_out.n_in != prep_elems || t_out.n_in % 64 != 0 || !matches!(t_out.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23) {
                        return Ok(None);
                    }
                    let Some((gp_out, tr_out, tt_out)) = self.pick_gemm_dot4_pipeline(t_out.ty, t_out.n_rows, tokens) else {
                        return Ok(None);
                    };
                    let row_u32 = crate::forward::kv_row_u32(dim);
                    let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
                    let slot_bytes = head_kv_bytes * 2;
                    let slot_off = (kv_slot as u64) * slot_bytes;
                    let prep_bytes = (tokens * prep_elems * 4) as u64;
                    let xq_bytes = ((tokens * (prep_elems / 32)) as u64) * 40;
                    let out_bytes = (tokens * t_out.n_rows * 4) as u64;
                    let out_off = (d_next_a as u64) * GPU_RES_SLOT_BYTES;
                    if slot_off + slot_bytes > kv_buf.size
                        || prep_bytes > self.attn_q_buf.size
                        || prep_bytes > self.attn_g_buf.size
                        || prep_bytes > self.px_buf.size
                        || xq_bytes > self.xq_buf.size
                        || out_off + out_bytes > self.dev_delta_buf.size
                    {
                        return Ok(None);
                    }

                    let q_rows = heads * dim * 2;
                    let kv_rows = kv_heads * dim;
                    let Some(multi) = self.prepare_gemm_multi_to_buf(
                        &[],
                        tokens,
                        &self.dev_y_buf,
                        &[
                            (q_name, 0, q_rows),
                            (k_name, 0, kv_rows),
                            (v_name, 0, kv_rows),
                        ],
                        true,
                    )? else {
                        return Ok(None);
                    };
                    let qg_off = (multi.y_offsets[0] * 4) as u64;
                    let qg_bytes = (tokens * q_rows * 4) as u64;
                    let k_raw_off = (multi.y_offsets[1] * 4) as u64;
                    let kv_raw_bytes = (tokens * kv_rows * 4) as u64;
                    let v_raw_off = (multi.y_offsets[2] * 4) as u64;
                    let k_cache = BufferSlice { buffer: kv_buf.buffer, offset: slot_off, size: head_kv_bytes };
                    let v_cache = BufferSlice { buffer: kv_buf.buffer, offset: slot_off + head_kv_bytes, size: head_kv_bytes };
                    let prep_set = p_prep.prepare_ranges(&[
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_bytes },
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: k_raw_off, size: kv_raw_bytes },
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: v_raw_off, size: kv_raw_bytes },
                        BufferSlice { buffer: static_buf.buffer, offset: q_norm_off, size: q_norm_sz },
                        BufferSlice { buffer: static_buf.buffer, offset: k_norm_off, size: k_norm_sz },
                        BufferSlice { buffer: static_buf.buffer, offset: inv_freq_off, size: inv_freq_sz },
                        BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
                        BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
                        k_cache,
                        v_cache,
                        BufferSlice { buffer: self.f32_y_buf.buffer, offset: 0, size: 16 },
                        BufferSlice { buffer: self.f32_y_buf.buffer, offset: 0, size: 16 },
                    ]);
                    let xq_out_off = if !multi.needs_f32 && multi.v_multi.is_some() && align256(multi.xq_bytes) + xq_bytes <= self.xq_buf.size {
                        align256(multi.xq_bytes)
                    } else {
                        0
                    };
                    let flash_set = p_flash.prepare_ranges(&[
                        BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
                        k_cache,
                        v_cache,
                        BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_bytes },
                        BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                    ]);
                    let gset = gp_out.prepare_ranges(&[
                        BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                        BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off, size: out_bytes },
                    ]);
                    let multi_v_count = multi.v_multi.as_ref().map(|v| v.3.len()).unwrap_or(0);
                    let has_v_multi = multi.v_multi.is_some();
                    if has_v_multi {
                        any_verify = true;
                    }
                    let vset = if do_verify {
                        t_out.freivalds_offset.map(|off| {
                            any_verify = true;
                            vp_q8.prepare_ranges(&[
                                BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off, size: out_bytes },
                                BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                                BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t_out.n_in * 4) as u64 },
                                BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                            ])
                        })
                    } else {
                        None
                    };
                    let kv_len = kv_prev_len + tokens;
                    let needs_f32 = multi.needs_f32;
                    (
                        SubLayerRec::Attn(AttnSubRec {
                            multi,
                            prep_set,
                            prep_push: PrepPush {
                                tokens: tokens as u32,
                                heads: heads as u32,
                                kv_heads: kv_heads as u32,
                                dim: dim as u32,
                                kv_len: kv_stride as u32,
                                prev_len: kv_prev_len as u32,
                                half_rot: half_rot as u32,
                                base_pos: kv_prev_len as u32,
                                q_scale: 1.0f32 / (dim as f32).sqrt(),
                                eps,
                                write_new: 2u32,
                            },
                            flash_set,
                            flash_push: FlashPush {
                                tokens: tokens as u32,
                                kv_len: kv_len as u32,
                                heads: heads as u32,
                                kv_heads: kv_heads as u32,
                                dim: dim as u32,
                                kv_stride: kv_stride as u32,
                                group: (heads / kv_heads) as u32,
                                base_pos: kv_prev_len as u32,
                                use_gate: 2,
                                write_xq: 1,
                            },
                            gset,
                            gp_out,
                            tr_out,
                            tt_out,
                            out_rows: t_out.n_rows as u32,
                            vset,
                            vpush: VerifyGemmPush {
                                rows: t_out.n_rows as u32,
                                cols: prep_elems as u32,
                                tokens: tokens as u32,
                                norm: t_out.freivalds_norm,
                                target_mask: 1u32 << multi_v_count,
                            },
                            k_cache,
                            v_cache,
                            prep_bytes,
                            xq_out_off,
                            xq_bytes,
                            out_off,
                            out_bytes,
                            heads,
                            kv_heads,
                            has_v_multi,
                        }),
                        needs_f32,
                        true,
                    )
                }
            };
            let _ = an_a_write_xq;

            let an_a = self.prepare_add_norm_static(
                init_x, h_slot, h_next_a, d_slot, add_prev_a, tokens, n_embd, eps,
                spec.attn_norm_off, None, &self.xq_buf, 0, nw_a_needs_f32,
            )?;
            let aux_copy = aux_cfg.and_then(|(layers, local, cnt)| {
                layers.iter().position(|&l| l == il).map(|slot_i| {
                    let cp = vk::BufferCopy {
                        src_offset: (h_next_a as u64) * GPU_RES_SLOT_BYTES + (local * n_embd * 4) as u64,
                        dst_offset: (slot_i as u64) * tail_bytes,
                        size: tail_bytes,
                    };
                    let _ = cnt;
                    (slot_i, cp)
                })
            });

            let h_slot_b = h_next_a;
            let d_slot_b = d_next_a;
            let h_next_b = 1 - h_slot_b;
            let d_next_b = 1 - d_slot_b;

            // Sub-layer B: MoE with GPU routing
            let n_expert = spec.n_expert;
            let n_ff = spec.n_ff;
            let n_used = moe_ks[layer_idx];
            if n_expert > 256 || n_used == 0 || n_used > 16 || n_ff % 128 != 0 {
                return Ok(None);
            }
            let router_name = format!("blk.{il}.ffn_gate_inp.weight");
            let gate_s_name = format!("blk.{il}.ffn_gate_shexp.weight");
            let up_s_name = format!("blk.{il}.ffn_up_shexp.weight");
            let down_s_name = format!("blk.{il}.ffn_down_shexp.weight");
            let gate_e_name = format!("blk.{il}.ffn_gate_exps.weight");
            let up_e_name = format!("blk.{il}.ffn_up_exps.weight");
            let down_e_name = format!("blk.{il}.ffn_down_exps.weight");

            let (t_r, t_gs, t_us, t_ds, t_ge, t_ue, t_de) = (
                self.tensor(&router_name)?,
                self.tensor(&gate_s_name)?,
                self.tensor(&up_s_name)?,
                self.tensor(&down_s_name)?,
                self.tensor(&gate_e_name)?,
                self.tensor(&up_e_name)?,
                self.tensor(&down_e_name)?,
            );
            if t_ge.ty != t_ue.ty || t_ge.n_in != n_embd || t_de.n_in != n_ff {
                return Ok(None);
            }
            let pick_pipe = |t: &TensorRef| -> Option<(&Pipeline, u32, u32, bool)> {
                if t.ty == 0 && t.n_in % 32 == 0 {
                    if let Some(p_rq8) = self.gemm_f32_q8x.get() {
                        return Some((p_rq8, 32, 64, true));
                    }
                }
                if t.ty != 0 && t.n_in % 64 == 0 {
                    if let Some((p, tr, tt)) = self.pick_gemm_dot4_pipeline(t.ty, t.n_rows, tokens) {
                        return Some((p, tr, tt, true));
                    }
                }
                self.gemm_pipeline(t.ty).ok().map(|p| (p, 64, 64, false))
            };
            let (
                Some((p_r, tr_r, tt_r, dot_r)),
                Some((p_g, tr_g, tt_g, dot_g)),
                Some((p_u, tr_u, tt_u, dot_u)),
                Some((p_d, tr_d, tt_d, dot_d)),
            ) = (pick_pipe(t_r), pick_pipe(t_gs), pick_pipe(t_us), pick_pipe(t_ds))
            else {
                return Ok(None);
            };
            let (
                Some(gu4), Some(gu8), Some(gu16), Some(gu32), Some(gu64),
                Some(dn4), Some(dn8), Some(dn16), Some(dn32), Some(dn64),
            ) = (
                self.moe_gu_n4.get(&t_ge.ty), self.moe_gu_n8.get(&t_ge.ty), self.moe_gu_n16.get(&t_ge.ty),
                self.moe_gu_n32.get(&t_ge.ty), self.moe_gu_n64.get(&t_ge.ty),
                self.moe_dn_n4.get(&t_de.ty), self.moe_dn_n8.get(&t_de.ty), self.moe_dn_n16.get(&t_de.ty),
                self.moe_dn_n32.get(&t_de.ty), self.moe_dn_n64.get(&t_de.ty),
            ) else {
                return Ok(None);
            };

            let total_assigns = tokens * n_used;
            let row_tiles_up = n_ff.div_ceil(64);
            let max_c = [
                n_expert.min(total_assigns).max(1),
                n_expert.min(total_assigns / 5).max(1),
                n_expert.min(total_assigns / 9).max(1),
                n_expert.min(total_assigns / 17).max(1),
                (total_assigns / 33).max(1),
            ];
            let mut off_up = [0u32; 5];
            let mut off_dn = [0u32; 5];
            let mut tu_tiles = 0usize;
            let mut td_tiles = 0usize;
            for bi in 0..5 {
                off_up[bi] = tu_tiles as u32;
                off_dn[bi] = td_tiles as u32;
                tu_tiles += max_c[bi] * row_tiles_up;
                td_tiles += max_c[bi] * row_tiles_dn;
            }
            let sz_assign = (total_assigns * 4) as u64;
            let off_at = 0u64;
            let off_ae = align256(off_at + sz_assign);
            let off_sa = align256(off_ae + sz_assign);
            let off_sw = align256(off_sa + sz_assign);
            let off_tu = align256(off_sw + sz_assign);
            let sz_tu = (tu_tiles * 16) as u64;
            let off_td = align256(off_tu + sz_tu);
            let sz_td = (td_tiles * 16) as u64;
            let off_ind = align256(off_td + sz_td);
            let sz_ind = 160u64;
            let meta_bytes = off_ind + sz_ind;

            let act_bytes = (tokens * n_ff * 4) as u64;
            let act_off = align256(h_bytes);
            let gs_bytes = act_bytes;
            let us_off = align256(gs_bytes);
            let sm_total = us_off + gs_bytes;
            let router_bytes = (tokens * n_expert * 4) as u64;
            let sg_off = align256(router_bytes);
            let sg_bytes = if !no_shexp { (tokens * 4) as u64 } else { 0 };
            let down_bytes = h_bytes;
            let act_xq_bytes = ((total_assigns * (n_ff / 32)) as u64) * 40;
            let shexp_xq_bytes = ((tokens * (n_ff / 32)) as u64) * 40;
            let shexp_xq_off = if align256(act_xq_bytes) + shexp_xq_bytes <= self.xq_buf.size {
                align256(act_xq_bytes)
            } else {
                0
            };
            let downs_bytes = (total_assigns * n_embd * 2) as u64;
            let off_gu_rad = align256(downs_bytes);
            let gu_rad_bytes = ((total_assigns * row_tiles_up * 2 * 4) as u64).max(4);
            let mmq_used = off_gu_rad + gu_rad_bytes;
            let out_off_b = (d_next_b as u64) * GPU_RES_SLOT_BYTES;

            if act_off + act_bytes > self.px_buf.size
                || h_xq_bytes > self.attn_g_buf.size
                || shexp_xq_off + shexp_xq_bytes > self.xq_buf.size
                || act_xq_bytes > self.xq_buf.size
                || sm_total > self.sm_s_buf.size
                || sg_off + sg_bytes > self.py_buf.size
                || down_bytes > self.f32_x_buf.size
                || meta_bytes > self.f32_w_buf.size
                || mmq_used > self.mmq_buf.size
                || out_off_b + h_bytes > self.dev_delta_buf.size
            {
                return Ok(None);
            }

            let all_dot_h = dot_r && dot_g && dot_u;
            let need_f32_b = !all_dot_h;
            let an_b = self.prepare_add_norm_static(
                false, h_slot_b, h_next_b, d_slot_b, true, tokens, n_embd, eps,
                spec.post_norm_off, (!no_shexp).then_some(spec.sg_w_off),
                &self.attn_g_buf, sg_off, need_f32_b,
            )?;

            let r_set = p_r.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t_r.buffer_index].buffer, offset: 0, size: t_r.n_bytes },
                if dot_r { BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes } } else { BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes } },
                BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: router_bytes },
            ]);
            let g_set = p_g.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t_gs.buffer_index].buffer, offset: 0, size: t_gs.n_bytes },
                if dot_g { BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes } } else { BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes } },
                BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: gs_bytes },
            ]);
            let u_set = p_u.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t_us.buffer_index].buffer, offset: 0, size: t_us.n_bytes },
                if dot_u { BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes } } else { BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes } },
                BufferSlice { buffer: self.sm_s_buf.buffer, offset: us_off, size: gs_bytes },
            ]);
            let smq_set = spq.prepare_ranges(&[
                BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: gs_bytes },
                BufferSlice { buffer: self.sm_s_buf.buffer, offset: us_off, size: gs_bytes },
                BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes },
                BufferSlice { buffer: self.xq_buf.buffer, offset: shexp_xq_off, size: shexp_xq_bytes },
            ]);
            let d_set = p_d.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t_ds.buffer_index].buffer, offset: 0, size: t_ds.n_bytes },
                if dot_d { BufferSlice { buffer: self.xq_buf.buffer, offset: shexp_xq_off, size: shexp_xq_bytes } } else { BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes } },
                BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: down_bytes },
            ]);
            let v_multi = if do_verify {
                self.prepare_verify_multi(
                    all_dot_h,
                    if all_dot_h { &self.attn_g_buf } else { &self.px_buf },
                    0,
                    if all_dot_h { h_xq_bytes } else { h_bytes },
                    n_embd,
                    tokens,
                    &[
                        (t_r.name.as_str(), &self.py_buf, 0, router_bytes, n_expert, t_r),
                        (t_gs.name.as_str(), &self.sm_s_buf, 0, gs_bytes, n_ff, t_gs),
                        (t_us.name.as_str(), &self.sm_s_buf, us_off, gs_bytes, n_ff, t_us),
                    ],
                )
                .map(|(p, s, push, _, gx)| {
                    any_verify = true;
                    (p, s, push, gx)
                })
            } else {
                None
            };
            let vp_d = if dot_d { vp_q8 } else { vp_f32 };
            let vs_d = if do_verify {
                t_ds.freivalds_offset.map(|fo| {
                    any_verify = true;
                    vp_d.prepare_ranges(&[
                        BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: down_bytes },
                        if dot_d { BufferSlice { buffer: self.xq_buf.buffer, offset: shexp_xq_off, size: shexp_xq_bytes } } else { BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes } },
                        BufferSlice { buffer: self.freivalds_buf.buffer, offset: fo * 4, size: (t_ds.n_in * 4) as u64 },
                        BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                    ])
                })
            } else {
                None
            };

            let route_set = p_route.prepare_ranges(&[
                BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: router_bytes },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_at, size: sz_assign },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_ae, size: sz_assign },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_assign },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sw, size: sz_assign },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_tu, size: sz_tu },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_td, size: sz_td },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_ind, size: sz_ind },
            ]);
            let route_push = RoutePush {
                tokens: tokens as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                row_tiles_up: row_tiles_up as u32,
                row_tiles_dn: row_tiles_dn as u32,
                off_up,
                off_dn,
                reserved: 0,
            };

            let gu_ranges = [
                BufferSlice { buffer: self.buffers[t_ge.buffer_index].buffer, offset: 0, size: t_ge.n_bytes },
                BufferSlice { buffer: self.buffers[t_ue.buffer_index].buffer, offset: 0, size: t_ue.n_bytes },
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_tu, size: sz_tu },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_at, size: sz_assign },
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
                BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gu_rad, size: gu_rad_bytes },
            ];
            let gu_pipes = [gu4, gu8, gu16, gu32, gu64];
            let gu_sets = std::array::from_fn(|bi| gu_pipes[bi].prepare_ranges(&gu_ranges));
            let gu_pushes = std::array::from_fn(|bi| MoeGuPush {
                rows: n_ff as u32,
                cols: n_embd as u32,
                tile_offset: off_up[bi],
                tokens: tokens as u32,
                total_assigns: total_assigns as u32,
            });

            let dn_ranges = [
                BufferSlice { buffer: self.buffers[t_de.buffer_index].buffer, offset: 0, size: t_de.n_bytes },
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_td, size: sz_td },
                BufferSlice { buffer: self.mmq_buf.buffer, offset: 0, size: downs_bytes },
            ];
            let dn_pipes = [dn4, dn8, dn16, dn32, dn64];
            let dn_sets = std::array::from_fn(|bi| dn_pipes[bi].prepare_ranges(&dn_ranges));
            let dn_pushes = std::array::from_fn(|bi| MoePush {
                a: n_embd as u32,
                b: n_ff as u32,
                c: off_dn[bi],
                d: total_assigns as u32,
            });

            let add_base = !no_shexp;
            let scat_set = scat.prepare_ranges(&[
                BufferSlice { buffer: self.mmq_buf.buffer, offset: 0, size: downs_bytes },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_assign },
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sw, size: sz_assign },
                BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: down_bytes },
                BufferSlice {
                    buffer: self.py_buf.buffer,
                    offset: if add_base { sg_off } else { 0 },
                    size: if add_base { sg_bytes } else { 16 },
                },
                BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off_b, size: h_bytes },
                BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: 4 },
            ]);
            let v_moe = if do_verify {
                match (self.verify_moe_pipeline.get(), t_de.freivalds_offset) {
                    (Some(vp_moe), Some(fo)) => {
                        let n_exp_down = t_de.n_rows / n_embd;
                        let s_down_bytes = (n_exp_down * n_ff * 4) as u64;
                        let check_gu = gate_e_name != up_e_name
                            && t_ge.freivalds_offset.is_some()
                            && t_ue.freivalds_offset.is_some();
                        let (sg_e, su_e) = if check_gu {
                            let s_gu_bytes = (n_exp_down * n_embd * 4) as u64;
                            (
                                BufferSlice { buffer: self.freivalds_buf.buffer, offset: t_ge.freivalds_offset.unwrap() * 4, size: s_gu_bytes },
                                BufferSlice { buffer: self.freivalds_buf.buffer, offset: t_ue.freivalds_offset.unwrap() * 4, size: s_gu_bytes },
                            )
                        } else {
                            let d = BufferSlice { buffer: self.freivalds_buf.buffer, offset: 0, size: 4 };
                            (d, d)
                        };
                        any_verify = true;
                        let set = vp_moe.prepare_ranges(&[
                            BufferSlice { buffer: self.dev_delta_buf.buffer, offset: out_off_b, size: h_bytes },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: down_bytes },
                            BufferSlice { buffer: self.py_buf.buffer, offset: if add_base { sg_off } else { 0 }, size: if add_base { sg_bytes } else { 16 } },
                            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_assign },
                            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sw, size: sz_assign },
                            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_ae, size: sz_assign },
                            BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
                            BufferSlice { buffer: self.freivalds_buf.buffer, offset: fo * 4, size: s_down_bytes },
                            BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                            BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
                            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gu_rad, size: gu_rad_bytes },
                            sg_e,
                            su_e,
                        ]);
                        Some((
                            vp_moe,
                            set,
                            VerifyMoePush {
                                tokens: tokens as u32,
                                rows_out: n_embd as u32,
                                cols_ff: n_ff as u32,
                                n_used: n_used as u32,
                                add_base: u32::from(add_base),
                                cols_in: n_embd as u32,
                                r_tiles: row_tiles_up as u32,
                                check_gu: u32::from(check_gu),
                            },
                        ))
                    }
                    _ => None,
                }
            } else {
                None
            };

            recs.push(ChunkLayerRec {
                an_a,
                h_a_src_slot: (!init_x).then_some(h_slot),
                h_a_dst_slot: h_next_a,
                d_a_src_slot: add_prev_a.then_some(d_slot),
                aux_copy,
                sub,
                moe: MoeRec {
                    an: an_b,
                    dot_r,
                    dot_g,
                    dot_u,
                    dot_d,
                    p_r,
                    tr_r,
                    tt_r,
                    r_set,
                    pr: GemmPush { rows: n_expert as u32, cols: n_embd as u32, tokens: tokens as u32 },
                    p_g,
                    tr_g,
                    tt_g,
                    g_set,
                    p_u,
                    tr_u,
                    tt_u,
                    u_set,
                    pg: GemmPush { rows: n_ff as u32, cols: n_embd as u32, tokens: tokens as u32 },
                    smq_set,
                    smq_push: SiluQ8Push { tokens: tokens as u32, x_blocks: (n_ff / 32) as u32, write_f32: u32::from(!dot_d) },
                    shexp_xq_off,
                    shexp_xq_bytes,
                    write_act_f32: !dot_d,
                    act_off,
                    act_bytes,
                    v_multi,
                    p_d,
                    tr_d,
                    tt_d,
                    d_set,
                    pd: GemmPush { rows: n_embd as u32, cols: n_ff as u32, tokens: tokens as u32 },
                    vp_d,
                    vs_d,
                    vd_push: VerifyGemmPush {
                        rows: n_embd as u32,
                        cols: n_ff as u32,
                        tokens: tokens as u32,
                        norm: t_ds.freivalds_norm,
                        target_mask: 8,
                    },
                    route_set,
                    route_push,
                    gu_pipes,
                    gu_sets,
                    gu_pushes,
                    dn_pipes,
                    dn_sets,
                    dn_pushes,
                    scat_set,
                    push_scat: MoePush {
                        a: tokens as u32,
                        b: n_embd as u32,
                        c: n_used as u32,
                        d: u32::from(add_base),
                    },
                    v_moe,
                    meta_bytes,
                    off_ind,
                    router_bytes,
                    sm_total,
                    sg_off,
                    sg_bytes,
                    down_bytes,
                    act_xq_bytes,
                    mmq_used,
                    h_src_slot: h_slot_b,
                    h_dst_slot: h_next_b,
                    d_src_slot: d_slot_b,
                    d_dst_slot: d_next_b,
                },
            });
            h_slot = h_next_b;
            d_slot = d_next_b;
        }

        self.f32_x_buf.write(chunk_x)?;
        self.verify_out_buf.write(&[0u32, u32::MAX])?;
        let dev = &self.ctx.device;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let xfer = vk::PipelineStageFlags::TRANSFER;
        let prof_ts = std::env::var_os("FLASHMOE_PROFILE_PREFILL").is_some();
        let q_stride = 8usize;
        let q_count = (recs.len() * q_stride) as u32;
        let qpool = if prof_ts {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(q_count);
            Some(unsafe { dev.create_query_pool(&info, None) }?)
        } else {
            None
        };

        let max_cb_layers = if tokens > 512 && kv_prev_len + tokens > 12_288 {
            10
        } else if tokens > 512 && kv_prev_len + tokens > 3_072 {
            20
        } else {
            recs.len().max(1)
        };

        for cb_start in (0..recs.len()).step_by(max_cb_layers) {
            let cb_end = (cb_start + max_cb_layers).min(recs.len());
            let is_last_cb = cb_end == recs.len();
            self.ctx.submit_one(|cb| {
                let mut cb_has_aux = false;
                unsafe {
                    if cb_start == 0 {
                        if let Some(qp) = qpool {
                            dev.cmd_reset_query_pool(cb, qp, 0, q_count);
                        }
                    }
                    let ts = |idx: u32| {
                        if let Some(qp) = qpool {
                            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, idx);
                        }
                    };
                    for local_i in 0..(cb_end - cb_start) {
                        let l_i = cb_start + local_i;
                        let rec = &recs[l_i];
                        let qb = (l_i * q_stride) as u32;
                        ts(qb);
                        if local_i > 0 {
                            let prev_m = &recs[l_i - 1].moe;
                            let mut pre_a = Vec::with_capacity(6);
                            if let Some(ds) = rec.d_a_src_slot {
                                pre_a.push(bar(self.dev_delta_buf.buffer, (ds as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ));
                            }
                            pre_a.push(bar(self.dev_hidden_buf.buffer, (rec.h_a_dst_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            pre_a.push(bar(self.xq_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            if prev_m.write_act_f32 || rec.an_a.write_f32 {
                                pre_a.push(bar(self.px_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            }
                            if prev_m.v_moe.is_none() && (rec.h_a_src_slot.is_some()) {
                                // h_src was already finished in previous MoE add_norm
                            }
                            emit_bars(dev, cb, compute, compute, &pre_a);
                        }

                        self.record_add_norm(cb, &rec.an_a, tokens);
                        if let Some((_, cp)) = rec.aux_copy {
                            cb_has_aux = true;
                            let bh = bar(self.dev_hidden_buf.buffer, cp.src_offset, cp.size, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ);
                            emit_bars(dev, cb, compute, xfer, &[bh]);
                            dev.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.sm_p_buf.buffer, &[cp]);
                        }

                    match &rec.sub {
                        SubLayerRec::Gdn(g) => {
                            self.record_gemm_multi(cb, &self.dev_y_buf, &g.multi);
                            ts(qb + 1);
                            if let Some((conv_in_off, conv_bytes)) = g.zero_conv_off {
                                dev.cmd_fill_buffer(cb, gdn_buf.buffer, conv_in_off, conv_bytes, 0);
                                let b0 = bar(gdn_buf.buffer, conv_in_off, conv_bytes, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ);
                                emit_bars(dev, cb, xfer, compute | xfer, &[b0]);
                            }
                            for (src_buf, cp) in &g.conv_copies {
                                dev.cmd_copy_buffer(cb, *src_buf, gdn_buf.buffer, &[*cp]);
                            }
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_conv.pipeline);
                            p_conv.bind_prepared(cb, g.conv_set);
                            dev.cmd_push_constants(cb, p_conv.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g.conv_push));
                            dev.cmd_dispatch(cb, (g.channels as u32).div_ceil(64), (tokens as u32).div_ceil(16), 1);

                            let b_conv = bar(self.mmq_buf.buffer, g.off_conv, g.sz_conv, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                            emit_bars(dev, cb, compute, compute, &[b_conv]);

                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_wy.pipeline);
                            p_wy.bind_prepared(cb, g.wy_set);
                            dev.cmd_push_constants(cb, p_wy.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g.wy_push));
                            dev.cmd_dispatch(cb, g.heads as u32, tokens.div_ceil(32) as u32, 1);

                            let b_wy = bar(self.mmq_buf.buffer, g.off_qn, g.off_rec - g.off_qn, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                            emit_bars(dev, cb, compute, compute, &[b_wy]);

                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_scan.pipeline);
                            p_scan.bind_prepared(cb, g.scan_set);
                            dev.cmd_push_constants(cb, p_scan.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g.scan_push));
                            dev.cmd_dispatch(cb, 2, g.heads as u32, 1);

                            let mut post_scan = vec![bar(self.mmq_buf.buffer, g.off_rec, g.sz_rec, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ)];
                            if g.needs_f32 && g.has_v_multi {
                                post_scan.push(bar(self.px_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            }
                            if g.xq_out_off == 0 && g.has_v_multi {
                                post_scan.push(bar(self.xq_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            }
                            emit_bars(dev, cb, compute, compute, &post_scan);

                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_gate.pipeline);
                            p_gate.bind_prepared(cb, g.gate_set);
                            dev.cmd_push_constants(cb, p_gate.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g.gate_push));
                            dev.cmd_dispatch(cb, (tokens as u32).div_ceil(4), g.heads as u32, 1);

                            let b_xq = bar(self.xq_buf.buffer, g.xq_out_off, g.xq_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                            let mut post_gate = vec![b_xq];
                            let d_war = bar(self.dev_delta_buf.buffer, g.out_off, g.out_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE);
                            post_gate.push(d_war);
                            emit_bars(dev, cb, compute, compute, &post_gate);
                            ts(qb + 2);

                            let g_push = GemmPush { rows: g.out_rows, cols: (g.heads * 128) as u32, tokens: tokens as u32 };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, g.gp_out.pipeline);
                            g.gp_out.bind_prepared(cb, g.gset);
                            dev.cmd_push_constants(cb, g.gp_out.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g_push));
                            dev.cmd_dispatch(cb, g.out_rows.div_ceil(g.tr_out), (tokens as u32).div_ceil(g.tt_out), 1);

                            if let Some(vs) = g.vset {
                                let bv = bar(self.dev_delta_buf.buffer, g.out_off, g.out_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                                emit_bars(dev, cb, compute, compute, &[bv]);
                                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_q8.pipeline);
                                vp_q8.bind_prepared(cb, vs);
                                dev.cmd_push_constants(cb, vp_q8.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g.vpush));
                                dev.cmd_dispatch(cb, (tokens as u32).div_ceil(4), 1, 1);
                            }
                            ts(qb + 3);
                            let _ = g.gdn_slot;
                        }
                        SubLayerRec::Attn(a) => {
                            self.record_gemm_multi(cb, &self.dev_y_buf, &a.multi);
                            ts(qb + 1);
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep.pipeline);
                            p_prep.bind_prepared(cb, a.prep_set);
                            dev.cmd_push_constants(cb, p_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&a.prep_push));
                            dev.cmd_dispatch(cb, tokens as u32, (a.heads + a.kv_heads) as u32, 1);

                            let mut b_prep = vec![
                                bar(self.attn_q_buf.buffer, 0, a.prep_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                                bar(a.k_cache.buffer, a.k_cache.offset, a.k_cache.size, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                                bar(a.v_cache.buffer, a.v_cache.offset, a.v_cache.size, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                            ];
                            if a.xq_out_off == 0 && a.has_v_multi {
                                b_prep.push(bar(self.xq_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE));
                            }
                            emit_bars(dev, cb, compute, compute, &b_prep);

                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_flash.pipeline);
                            p_flash.bind_prepared(cb, a.flash_set);
                            dev.cmd_push_constants(cb, p_flash.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&a.flash_push));
                            dev.cmd_dispatch(cb, a.heads as u32, (tokens as u32).div_ceil(32), 1);

                            let b_flash = [
                                bar(self.xq_buf.buffer, a.xq_out_off, a.xq_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                                bar(self.dev_delta_buf.buffer, a.out_off, a.out_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                            ];
                            emit_bars(dev, cb, compute, compute, &b_flash);
                            ts(qb + 2);

                            let g_push = GemmPush { rows: a.out_rows, cols: (a.heads * a.prep_push.dim as usize) as u32, tokens: tokens as u32 };
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, a.gp_out.pipeline);
                            a.gp_out.bind_prepared(cb, a.gset);
                            dev.cmd_push_constants(cb, a.gp_out.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&g_push));
                            dev.cmd_dispatch(cb, a.out_rows.div_ceil(a.tr_out), (tokens as u32).div_ceil(a.tt_out), 1);

                            if let Some(vs) = a.vset {
                                let bv = bar(self.dev_delta_buf.buffer, a.out_off, a.out_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                                emit_bars(dev, cb, compute, compute, &[bv]);
                                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_q8.pipeline);
                                vp_q8.bind_prepared(cb, vs);
                                dev.cmd_push_constants(cb, vp_q8.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&a.vpush));
                                dev.cmd_dispatch(cb, (tokens as u32).div_ceil(4), 1, 1);
                            }
                            ts(qb + 3);
                        }
                    }

                    // Sub-layer B: MoE
                    let m = &rec.moe;
                    let mut pre_b = vec![
                        bar(self.dev_delta_buf.buffer, (m.d_src_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.dev_hidden_buf.buffer, (m.h_src_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.dev_hidden_buf.buffer, (m.h_dst_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                        bar(self.attn_g_buf.buffer, 0, h_xq_bytes, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_WRITE),
                        bar(self.py_buf.buffer, 0, m.sg_off + m.sg_bytes, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_WRITE),
                    ];
                    if rec.aux_copy.is_some() {
                        emit_bars(dev, cb, compute | xfer, compute, &pre_b);
                    } else {
                        emit_bars(dev, cb, compute, compute, &pre_b);
                    }
                    let _ = &mut pre_b;

                    self.record_add_norm(cb, &m.an, tokens);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.p_r.pipeline);
                    m.p_r.bind_prepared(cb, m.r_set);
                    dev.cmd_push_constants(cb, m.p_r.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.pr));
                    dev.cmd_dispatch(cb, m.pr.rows.div_ceil(m.tr_r), (tokens as u32).div_ceil(m.tt_r), 1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.p_g.pipeline);
                    m.p_g.bind_prepared(cb, m.g_set);
                    dev.cmd_push_constants(cb, m.p_g.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.pg));
                    dev.cmd_dispatch(cb, m.pg.rows.div_ceil(m.tr_g), (tokens as u32).div_ceil(m.tt_g), 1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.p_u.pipeline);
                    m.p_u.bind_prepared(cb, m.u_set);
                    dev.cmd_push_constants(cb, m.p_u.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.pg));
                    dev.cmd_dispatch(cb, m.pg.rows.div_ceil(m.tr_u), (tokens as u32).div_ceil(m.tt_u), 1);

                    let mut mid_s1 = vec![
                        bar(self.sm_s_buf.buffer, 0, m.sm_total, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.py_buf.buffer, 0, m.router_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.xq_buf.buffer, m.shexp_xq_off, m.shexp_xq_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                    ];
                    if local_i > 0 {
                        mid_s1.push(bar(self.f32_w_buf.buffer, 0, m.meta_bytes, vk::AccessFlags::SHADER_READ | vk::AccessFlags::INDIRECT_COMMAND_READ, vk::AccessFlags::SHADER_WRITE));
                    }
                    let src_s1 = if local_i > 0 { compute | vk::PipelineStageFlags::DRAW_INDIRECT } else { compute };
                    emit_bars(dev, cb, src_s1, compute, &mid_s1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_route.pipeline);
                    p_route.bind_prepared(cb, m.route_set);
                    dev.cmd_push_constants(cb, p_route.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.route_push));
                    dev.cmd_dispatch(cb, 1, 1, 1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, spq.pipeline);
                    spq.bind_prepared(cb, m.smq_set);
                    dev.cmd_push_constants(cb, spq.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.smq_push));
                    dev.cmd_dispatch(cb, m.smq_push.x_blocks, (tokens as u32).div_ceil(8), 1);

                    if let Some((vm, vm_set, ref vm_push, vm_gx)) = m.v_multi {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vm.pipeline);
                        vm.bind_prepared(cb, vm_set);
                        dev.cmd_push_constants(cb, vm.layout, vk::ShaderStageFlags::COMPUTE, 0, vm_push);
                        dev.cmd_dispatch(cb, vm_gx, 1, 1);
                    }

                    let mut act_bars = vec![
                        bar(self.xq_buf.buffer, m.shexp_xq_off, m.shexp_xq_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.f32_x_buf.buffer, 0, m.down_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                    ];
                    if m.write_act_f32 {
                        act_bars.push(bar(self.px_buf.buffer, m.act_off, m.act_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ));
                    }
                    emit_bars(dev, cb, compute, compute, &act_bars);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.p_d.pipeline);
                    m.p_d.bind_prepared(cb, m.d_set);
                    dev.cmd_push_constants(cb, m.p_d.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.pd));
                    dev.cmd_dispatch(cb, m.pd.rows.div_ceil(m.tr_d), (tokens as u32).div_ceil(m.tt_d), 1);

                    let pre_gu = [
                        bar(self.f32_w_buf.buffer, 0, m.meta_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::INDIRECT_COMMAND_READ),
                        bar(self.mmq_buf.buffer, 0, m.mmq_used, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                        bar(self.xq_buf.buffer, 0, m.act_xq_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                    ];
                    emit_bars(dev, cb, compute, compute | vk::PipelineStageFlags::DRAW_INDIRECT, &pre_gu);
                    ts(qb + 4);

                    for bi in 0..5 {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.gu_pipes[bi].pipeline);
                        m.gu_pipes[bi].bind_prepared(cb, m.gu_sets[bi]);
                        dev.cmd_push_constants(cb, m.gu_pipes[bi].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.gu_pushes[bi]));
                        dev.cmd_dispatch_indirect(cb, self.f32_w_buf.buffer, m.off_ind + (bi as u64) * 16);
                    }

                    let b_act = bar(self.xq_buf.buffer, 0, m.act_xq_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    emit_bars(dev, cb, compute, compute, &[b_act]);
                    ts(qb + 5);

                    for bi in 0..5 {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.dn_pipes[bi].pipeline);
                        m.dn_pipes[bi].bind_prepared(cb, m.dn_sets[bi]);
                        dev.cmd_push_constants(cb, m.dn_pipes[bi].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.dn_pushes[bi]));
                        dev.cmd_dispatch_indirect(cb, self.f32_w_buf.buffer, m.off_ind + 80 + (bi as u64) * 16);
                    }

                    let pre_scat = [
                        bar(self.mmq_buf.buffer, 0, m.mmq_used, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.f32_x_buf.buffer, 0, m.down_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        bar(self.dev_delta_buf.buffer, (m.d_dst_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE),
                    ];
                    emit_bars(dev, cb, compute, compute, &pre_scat);
                    ts(qb + 6);

                    if let Some(vs) = m.vs_d {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.vp_d.pipeline);
                        m.vp_d.bind_prepared(cb, vs);
                        dev.cmd_push_constants(cb, m.vp_d.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.vd_push));
                        dev.cmd_dispatch(cb, if m.dot_d { (tokens as u32).div_ceil(4) } else { tokens as u32 }, 1, 1);
                    }

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, scat.pipeline);
                    scat.bind_prepared(cb, m.scat_set);
                    dev.cmd_push_constants(cb, scat.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&m.push_scat));
                    dev.cmd_dispatch(cb, tokens as u32, (n_embd as u32).div_ceil(4).div_ceil(256), 1);

                    if let Some((vp_moe, vs_moe, ref push_vm)) = m.v_moe {
                        let b_out = bar(self.dev_delta_buf.buffer, (m.d_dst_slot as u64) * GPU_RES_SLOT_BYTES, h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        emit_bars(dev, cb, compute, compute, &[b_out]);
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_moe.pipeline);
                        vp_moe.bind_prepared(cb, vs_moe);
                        dev.cmd_push_constants(cb, vp_moe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(push_vm));
                        dev.cmd_dispatch(cb, tokens as u32, 1, 1);
                    }
                    ts(qb + 7);
                    let _ = (m.dot_r, m.dot_g, m.dot_u);
                }
                if cb_has_aux {
                    barrier(&self.ctx, cb, self.sm_p_buf.buffer);
                }
                if is_last_cb {
                    barrier(&self.ctx, cb, self.verify_out_buf.buffer);
                }
            }
            Ok(())
        })?;
        }

        let mut hdr = [0u32; 2];
        self.verify_out_buf.read(&mut hdr)?;
        if let Some(qp) = qpool {
            let mut raw = vec![0u64; q_count as usize];
            unsafe {
                dev.get_query_pool_results(
                    qp,
                    0,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                dev.destroy_query_pool(qp, None);
            }
            let period_ms = unsafe {
                self.ctx.instance.get_physical_device_properties(self.ctx.physical_device).limits.timestamp_period
            } as f64 * 1e-6;
            let mut sums = [0.0f64; 7];
            for idx in 0..recs.len() {
                let b = idx * q_stride;
                for s in 0..7 {
                    sums[s] += (raw[b + s + 1].saturating_sub(raw[b + s])) as f64 * period_ms;
                }
            }
            eprintln!(
                "[prefill T={tokens}] proj={:.1}ms seq={:.1}ms out={:.1}ms moe_pre={:.1}ms gu={:.1}ms dn={:.1}ms scat+v={:.1}ms sum={:.1}ms",
                sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums.iter().sum::<f64>(),
            );
        }
        if hdr[0] != 0 {
            self.verify_weights(true)?;
            bail!("hardware bitflip or NaN detected during chunk prefill (mask=0x{:x}, tok={}); repaired weights", hdr[0], hdr[1]);
        }

        for spec in specs {
            let il = spec.il;
            match spec.kind {
                DecodeAttnStatic::Gdn { kernel, .. } => {
                    gdn_dirty[il] = true;
                    gdn_gpu_valid[il] = true;
                    if kernel > 1 {
                        gdn_parity[il] = 1 - gdn_parity[il];
                    }
                }
                DecodeAttnStatic::Attn { .. } => {
                    kv_gpu_valid[il] = true;
                }
            }
        }
        if let Some((_, _, _, slots)) = aux_capture {
            for (slot_i, slot) in slots.iter_mut().enumerate() {
                if !slot.is_empty() {
                    self.sm_p_buf.read_at((slot_i as u64) * tail_bytes, slot)?;
                }
            }
        }
        let _ = any_verify;
        Ok(Some((h_slot, d_slot)))
    }
}
