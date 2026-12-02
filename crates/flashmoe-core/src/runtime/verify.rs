use super::*;
use crate::backend::{DecodeAttnStatic, DecodeLayerSpec};
use anyhow::{bail, Result};
use ash::vk;

pub const MAX_VERIFY_K: usize = 5;
const GDN_SLOT_BYTES: u64 = Runtime::GDN_SLOT_BYTES;
const PACKED_GDN_SLOT_BYTES: u64 = 1_146_880;
const MAX_GDN_BANKS: usize = 5;

type VerifyDispatch = ([vk::Pipeline; MAX_VERIFY_K], vk::PipelineLayout, vk::DescriptorSet);

enum VerifyAttnPlan {
    Attn {
        qkv_gemvs: Vec<(VerifyDispatch, u32, u32, bool)>,
        prep_k: vk::DescriptorSet,
        attn_verify: vk::DescriptorSet,
        attn_split: vk::DescriptorSet,
        attn_reduce: vk::DescriptorSet,
        out_gemv: (VerifyDispatch, u32, u32, bool),
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
    },
    Gdn {
        il: usize,
        qkv_gemvs: Vec<(VerifyDispatch, u32, u32, bool)>,
        steps: [vk::DescriptorSet; MAX_GDN_BANKS],
        out_gemv: (VerifyDispatch, u32, u32, bool),
        heads: usize,
        kv_heads: usize,
        s: usize,
        kernel: usize,
        channels: usize,
        off_cw_f: u32,
        off_dt_f: u32,
        off_sa_f: u32,
        off_sn_f: u32,
    },
}

struct VerifyLayerPlan {
    add_norm_attn: vk::DescriptorSet,
    attn_needs_f32: bool,
    attn: VerifyAttnPlan,
    add_norm_moe: vk::DescriptorSet,
    moe_needs_f32: bool,
    router_gemv: (VerifyDispatch, u32, u32, bool),
    gate_s_gemv: (VerifyDispatch, u32, u32, bool),
    up_s_gemv: (VerifyDispatch, u32, u32, bool),
    silu_s: vk::DescriptorSet,
    down_s_gemv: (VerifyDispatch, u32, u32, bool),
    moe_route: vk::DescriptorSet,
    moe_gu_k1: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    moe_gu_km: [vk::Pipeline; 4],
    moe_dn_k1: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    moe_dn_km: [vk::Pipeline; 4],
    moe_reduce: vk::DescriptorSet,
    n_expert: usize,
    n_ff: usize,
    n_used: usize,
}

pub(super) struct VerifyCache {
    _pool: crate::vk::PersistentDescriptorPool,
    specs_len: usize,
    first_kv_stride: usize,
    out_norm_off: u64,
    out_norm_sz: u64,
    n_embd: usize,
    vocab: usize,
    h_final_off: u64,
    plans: Vec<VerifyLayerPlan>,
    rms_final: vk::DescriptorSet,
    head: (VerifyDispatch, u32, u32, bool),
    embed_disp: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    argmax_set: vk::DescriptorSet,
    topk_set: Option<vk::DescriptorSet>,
    xq_h_bytes: u64,
    xq_moe_bytes: u64,
    px_h_bytes: u64,
    px_ag_bytes: u64,
    px_down_part_bytes: u64,
    dev_y_max_bytes: u64,
    logits_bytes: u64,
    moe_meta_off: u64,
    moe_ind_dn_off: u64,
}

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
struct GemvKPush {
    rows: u32,
    cols: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GdnVerifyPush {
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    channels: u32,
    kernel: u32,
    zero_init: u32,
    scale: f32,
    eps: f32,
    off_cw: u32,
    off_dt: u32,
    off_sa: u32,
    off_sn: u32,
    in_conv_off_f: u32,
    out_conv_off_f: u32,
    parent_packed: u32,
    out_bank_packed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPrepKPush {
    pos03: [u32; 4],
    pos47: [u32; 4],
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    kv_len: u32,
    prev_len: u32,
    half_rot: u32,
    q_scale: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnVerifyPush {
    tokens: u32,
    prev_len: u32,
    kv_start: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    kv_stride: u32,
    group: u32,
    scale: f32,
    anc_packed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeRoutePush {
    tokens: u32,
    n_expert: u32,
    n_used: u32,
    n_ff_tiles: u32,
    n_embd_tiles: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeDnPush {
    rows: u32,
    cols: u32,
    tokens: u32,
    total_assigns: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EmbedPush {
    cols: u32,
    out_off4: u32,
    indirect_mask: u32,
    top4_word_off: u32,
    toks: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoeReducePush {
    n_embd: u32,
    n_used: u32,
    no_shexp: u32,
}

impl Runtime {
    fn gdn_bank_slice(
        gdn_buf: &Buffer,
        mmq_buf: &Buffer,
        bank: usize,
        gdn_slot: usize,
        gdn_slots_total: usize,
    ) -> BufferSlice {
        if bank == 0 {
            BufferSlice {
                buffer: gdn_buf.buffer,
                offset: (gdn_slot as u64) * GDN_SLOT_BYTES,
                size: GDN_SLOT_BYTES,
            }
        } else {
            let bank_stride = (gdn_slots_total as u64) * PACKED_GDN_SLOT_BYTES;
            let offset = ((bank - 1) as u64) * bank_stride + (gdn_slot as u64) * PACKED_GDN_SLOT_BYTES;
            BufferSlice {
                buffer: mmq_buf.buffer,
                offset,
                size: PACKED_GDN_SLOT_BYTES,
            }
        }
    }

    pub fn sync_gdn_bank_to_zero(
        &self,
        active_bank: usize,
        specs: &[DecodeLayerSpec],
        gdn_parity: &mut [usize],
    ) -> Result<()> {
        if active_bank == 0 || specs.is_empty() {
            return Ok(());
        }
        let gdn_slots_total = specs
            .iter()
            .filter(|s| matches!(s.kind, DecodeAttnStatic::Gdn { .. }))
            .count();
        if gdn_slots_total == 0 {
            return Ok(());
        }
        let gdn_buf = self.ensure_dev_gdn_buf()?;
        let bank_stride = (gdn_slots_total as u64) * PACKED_GDN_SLOT_BYTES;
        let bank_off = ((active_bank - 1) as u64) * bank_stride;
        self.ctx.submit_one(|cb| {
            unsafe {
                for spec in specs {
                    if let DecodeAttnStatic::Gdn { gdn_slot, .. } = spec.kind {
                        let src_off = bank_off + (gdn_slot as u64) * PACKED_GDN_SLOT_BYTES;
                        let dst_off = (gdn_slot as u64) * GDN_SLOT_BYTES;
                        let region = vk::BufferCopy::default()
                            .src_offset(src_off)
                            .dst_offset(dst_off)
                            .size(PACKED_GDN_SLOT_BYTES);
                        self.ctx.device.cmd_copy_buffer(cb, self.mmq_buf.buffer, gdn_buf.buffer, &[region]);
                    }
                }
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(gdn_buf.buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                self.ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[b],
                    &[],
                );
            }
            Ok(())
        })?;
        for p in gdn_parity.iter_mut() {
            *p = 0;
        }
        Ok(())
    }

    pub fn commit_kv_branch(
        &self,
        specs: &[DecodeLayerSpec],
        kv_prev_len: usize,
        chosen_nodes: &[usize],
    ) -> Result<()> {
        let mut need_copy = false;
        for (dst_idx, &src_node) in chosen_nodes.iter().enumerate() {
            if src_node != dst_idx {
                need_copy = true;
                break;
            }
        }
        if !need_copy {
            return Ok(());
        }
        let kv_buf = self.ensure_dev_kv_buf()?;
        self.ctx.submit_one(|cb| {
            unsafe {
                let mut regions = Vec::new();
                for spec in specs {
                    if let DecodeAttnStatic::Attn {
                        kv_slot,
                        kv_stride,
                        kv_heads,
                        dim,
                        ..
                    } = spec.kind
                    {
                        let row_u32 = crate::forward::kv_row_u32(dim);
                        let row_bytes = (row_u32 * 4) as u64;
                        let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
                        let slot_off = (kv_slot as u64) * head_kv_bytes * 2;
                        for (dst_idx, &src_node) in chosen_nodes.iter().enumerate() {
                            if src_node == dst_idx {
                                continue;
                            }
                            for kh in 0..kv_heads {
                                let kh_off = (kh * kv_stride * row_u32 * 4) as u64;
                                let src_row = kh_off + ((kv_prev_len + src_node) as u64) * row_bytes;
                                let dst_row = kh_off + ((kv_prev_len + dst_idx) as u64) * row_bytes;
                                regions.push(vk::BufferCopy::default().src_offset(slot_off + src_row).dst_offset(slot_off + dst_row).size(row_bytes));
                                regions.push(vk::BufferCopy::default().src_offset(slot_off + head_kv_bytes + src_row).dst_offset(slot_off + head_kv_bytes + dst_row).size(row_bytes));
                            }
                        }
                    }
                }
                if !regions.is_empty() {
                    self.ctx.device.cmd_copy_buffer(cb, kv_buf.buffer, kv_buf.buffer, &regions);
                    let b = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(kv_buf.buffer)
                        .offset(0)
                        .size(vk::WHOLE_SIZE);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[b],
                        &[],
                    );
                }
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch_gpu(
        &self,
        x_embeds: &[f32],
        specs: &[DecodeLayerSpec],
        positions: &[usize],
        parents: &[i32],
        out_banks: &[u8],
        kv_prev_len: usize,
        gdn_zero: &[bool],
        gdn_parity: &[usize],
        active_gdn_bank: usize,
        out_norm_off: u64,
        out_norm_sz: u64,
        eps: f32,
        no_shexp: bool,
        logits_out: Option<&mut [f32]>,
        argmax_out: Option<&mut [usize]>,
        topk_out: Option<(&mut [(usize, f32)], usize)>,
        hidden_out: Option<&mut [f32]>,
        aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        self.verify_batch_gpu_inner(
            None,
            x_embeds,
            specs,
            positions,
            parents,
            out_banks,
            kv_prev_len,
            gdn_zero,
            gdn_parity,
            active_gdn_bank,
            out_norm_off,
            out_norm_sz,
            eps,
            no_shexp,
            logits_out,
            argmax_out,
            topk_out,
            hidden_out,
            aux_capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch_tokens_gpu(
        &self,
        tokens: &[usize],
        specs: &[DecodeLayerSpec],
        positions: &[usize],
        parents: &[i32],
        out_banks: &[u8],
        kv_prev_len: usize,
        gdn_zero: &[bool],
        gdn_parity: &[usize],
        active_gdn_bank: usize,
        out_norm_off: u64,
        out_norm_sz: u64,
        eps: f32,
        no_shexp: bool,
        logits_out: Option<&mut [f32]>,
        argmax_out: Option<&mut [usize]>,
        topk_out: Option<(&mut [(usize, f32)], usize)>,
        hidden_out: Option<&mut [f32]>,
        aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        self.verify_batch_gpu_inner(
            Some(tokens),
            &[],
            specs,
            positions,
            parents,
            out_banks,
            kv_prev_len,
            gdn_zero,
            gdn_parity,
            active_gdn_bank,
            out_norm_off,
            out_norm_sz,
            eps,
            no_shexp,
            logits_out,
            argmax_out,
            topk_out,
            hidden_out,
            aux_capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_batch_gpu_inner(
        &self,
        tokens_opt: Option<&[usize]>,
        x_embeds: &[f32],
        specs: &[DecodeLayerSpec],
        positions: &[usize],
        parents: &[i32],
        out_banks: &[u8],
        kv_prev_len: usize,
        gdn_zero: &[bool],
        gdn_parity: &[usize],
        active_gdn_bank: usize,
        out_norm_off: u64,
        out_norm_sz: u64,
        eps: f32,
        no_shexp: bool,
        logits_out: Option<&mut [f32]>,
        argmax_out: Option<&mut [usize]>,
        topk_out: Option<(&mut [(usize, f32)], usize)>,
        hidden_out: Option<&mut [f32]>,
        mut aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        let k = positions.len();
        if k == 0
            || k > MAX_VERIFY_K
            || specs.is_empty()
            || self.flags.no_gpu_decode
            || self.flags.no_gpu_residual
            || self.flags.no_gpu_gdn
            || self.flags.no_gpu_attn
            || self.flags.no_gpu_moe
        {
            return Ok(false);
        }
        if parents.len() != k || out_banks.len() != k {
            bail!("verify_batch_gpu tree length mismatch");
        }
        let n_embd = (out_norm_sz / 4) as usize;
        if let Some(toks) = tokens_opt {
            if toks.len() != k {
                bail!("verify_batch_tokens_gpu len mismatch");
            }
        } else if x_embeds.len() != k * n_embd {
            bail!("verify_batch_gpu embed len mismatch");
        }
        let (
            Some(p_add_norm),
            Some(p_silu_q8),
            Some(p_gemv_f32),
            Some(p_gdn_v),
            Some(p_prep_k),
            Some(p_attn_v),
            Some(p_attn_split),
            Some(p_attn_reduce),
            Some(p_moe_route),
            Some(p_moe_reduce),
            Some(p_argmax),
        ) = (
            self.add_rmsnorm_q8_1.get(),
            self.silu_mul_q8_1.get(),
            self.gemv_k_f32.get(),
            self.gdn_verify_step.get(),
            self.attn_prep_k_q8.get(),
            self.attn_verify_q8.get(),
            self.attn_verify_q8_split.get(),
            self.attn_verify_q8_reduce.get(),
            self.moe_verify_route.get(),
            self.moe_verify_reduce.get(),
            self.argmax_k.get(),
        ) else {
            return Ok(false);
        };
        let Some(static_buf) = self.dev_static_buf.get() else {
            return Ok(false);
        };
        let t_head = self.tensor("output.weight")?;
        if t_head.n_in != n_embd {
            return Ok(false);
        }
        let gdn_buf = self.ensure_dev_gdn_buf()?;
        let kv_buf = self.ensure_dev_kv_buf()?;
        let gdn_slots_total = specs
            .iter()
            .filter(|s| matches!(s.kind, DecodeAttnStatic::Gdn { .. }))
            .count();
        if (gdn_slots_total as u64) * GDN_SLOT_BYTES > gdn_buf.size
            || (MAX_GDN_BANKS - 1) as u64 * (gdn_slots_total as u64) * PACKED_GDN_SLOT_BYTES > self.mmq_buf.size
        {
            return Ok(false);
        }

        let first_kv_stride = specs
            .iter()
            .find_map(|s| match s.kind {
                DecodeAttnStatic::Attn { kv_stride, .. } => Some(kv_stride),
                _ => None,
            })
            .unwrap_or(0);
        if first_kv_stride > 0 && kv_prev_len + k > first_kv_stride {
            return Ok(false);
        }

        let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
        let mut cache_guard = self.verify_cache.lock().unwrap();
        let cache_hit = cache_guard.as_ref().is_some_and(|c| {
            c.specs_len == specs.len()
                && c.first_kv_stride == first_kv_stride
                && c.out_norm_off == out_norm_off
                && c.out_norm_sz == out_norm_sz
                && c.n_embd == n_embd
        });

        if !cache_hit {
            *cache_guard = None;
            let pool = crate::vk::PersistentDescriptorPool::new(&self.ctx, 2048, 16384)?;
            let alloc_k = |pipes: [vk::Pipeline; MAX_VERIFY_K], lay: vk::PipelineLayout, ref_p: &Pipeline, ranges: &[BufferSlice]| -> Result<VerifyDispatch> {
                Ok((pipes, lay, pool.alloc(ref_p, ranges)?))
            };
            let pick_gemv_k = |t: &TensorRef, xq_slice: BufferSlice, f32_slice: BufferSlice, y_slice: BufferSlice| -> Option<(VerifyDispatch, u32, u32, bool)> {
                if t.ty == 0 {
                    if t.n_in % 32 == 0 && self.gemv_k_f32_q8.len() == MAX_VERIFY_K {
                        let pipes = [
                            self.gemv_k_f32_q8[0].pipeline,
                            self.gemv_k_f32_q8[1].pipeline,
                            self.gemv_k_f32_q8[2].pipeline,
                            self.gemv_k_f32_q8[3].pipeline,
                            self.gemv_k_f32_q8[4].pipeline,
                        ];
                        let s = alloc_k(pipes, self.gemv_k_f32_q8[0].layout, &self.gemv_k_f32_q8[0], &[
                            BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                            xq_slice,
                            y_slice,
                        ]).ok()?;
                        Some((s, t.n_rows as u32, t.n_in as u32, false))
                    } else {
                        let s = alloc_k([p_gemv_f32.pipeline; MAX_VERIFY_K], p_gemv_f32.layout, p_gemv_f32, &[
                            BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                            f32_slice,
                            y_slice,
                        ]).ok()?;
                        Some((s, t.n_rows as u32, t.n_in as u32, true))
                    }
                } else {
                    let p1 = self.gemv_k_q8_k1.get(&t.ty)?;
                    let p2 = self.gemv_k_q8_k2.get(&t.ty)?;
                    let p3 = self.gemv_k_q8_k3.get(&t.ty)?;
                    let p4 = self.gemv_k_q8_k4.get(&t.ty)?;
                    let p5 = self.gemv_k_q8.get(&t.ty)?;
                    let pipes = [p1.pipeline, p2.pipeline, p3.pipeline, p4.pipeline, p5.pipeline];
                    let s = alloc_k(pipes, p5.layout, p5, &[
                        BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                        xq_slice,
                        y_slice,
                    ]).ok()?;
                    Some((s, t.n_rows as u32, t.n_in as u32, false))
                }
            };

            let xq_h_bytes = (MAX_VERIFY_K * (n_embd / 32) * 40) as u64;
            let xq_h_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_h_bytes };
            let px_h_bytes = (MAX_VERIFY_K * n_embd * 4) as u64;
            let px_h_slice = BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: px_h_bytes };
            let h_bytes = px_h_bytes;
            let h_slices = [
                BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: 0, size: h_bytes },
                BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: GPU_RES_SLOT_BYTES, size: h_bytes },
            ];
            let d_slice = BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: h_bytes };
            let sg_slice = BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: 256 };
            let moe_meta_off = 256u64;
            let moe_ind_dn_off = 256u64 + 16u64;
            let moe_meta_slice = BufferSlice { buffer: self.sm_s_buf.buffer, offset: moe_meta_off, size: 16384 };

            let max_n_ff = specs.iter().map(|s| s.n_ff).max().unwrap_or(512);
            let max_n_used = specs.iter().map(|s| s.n_used).max().unwrap_or(8);
            let max_assigns = MAX_VERIFY_K * max_n_used;
            let px_ag_off = 1u64 << 20;
            let px_act_s_off = 2u64 << 20;
            let px_down_part_off = 4u64 << 20;
            let xq_shexp_off = 1u64 << 20;
            let xq_moe_off = 2u64 << 20;

            let max_ag_dim = specs.iter().map(|s| match s.kind {
                DecodeAttnStatic::Attn { heads, dim, .. } => heads * dim,
                DecodeAttnStatic::Gdn { heads, s, .. } => heads * s,
            }).max().unwrap_or(4096);
            let px_ag_bytes = (MAX_VERIFY_K * max_ag_dim * 4) as u64;
            let px_act_s_bytes = (MAX_VERIFY_K * max_n_ff * 4) as u64;
            let px_down_part_bytes = (max_assigns * n_embd * 4) as u64;
            let xq_shexp_bytes = (MAX_VERIFY_K * (max_n_ff / 32) * 40) as u64;
            let xq_moe_bytes = (max_assigns * (max_n_ff / 32) * 40) as u64;

            let px_ag_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_ag_off, size: px_ag_bytes };
            let px_act_s_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_act_s_off, size: px_act_s_bytes };
            let px_down_part_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_down_part_off, size: px_down_part_bytes };
            let xq_shexp_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: xq_shexp_off, size: xq_shexp_bytes };
            let xq_moe_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: xq_moe_off, size: xq_moe_bytes };

            let mut dev_y_max_bytes = 0u64;
            let mut plans = Vec::with_capacity(specs.len());

            for (idx, spec) in specs.iter().enumerate() {
                let il = spec.il;
                let h_in = idx & 1;
                let h_mid = 1 - h_in;

                let (attn, attn_needs_f32) = match spec.kind {
                    DecodeAttnStatic::Attn {
                        kv_slot,
                        q_norm_off,
                        q_norm_sz,
                        k_norm_off,
                        k_norm_sz,
                        inv_freq_off,
                        inv_freq_sz,
                        kv_stride,
                        heads,
                        kv_heads,
                        dim,
                        half_rot,
                    } => {
                        let t_q = self.tensor(&format!("blk.{il}.attn_q.weight"))?;
                        let t_k = self.tensor(&format!("blk.{il}.attn_k.weight"))?;
                        let t_v = self.tensor(&format!("blk.{il}.attn_v.weight"))?;
                        let t_o = self.tensor(&format!("blk.{il}.attn_output.weight"))?;
                        let qg_sz = (MAX_VERIFY_K * t_q.n_rows * 4) as u64;
                        let k_sz = (MAX_VERIFY_K * t_k.n_rows * 4) as u64;
                        let v_sz = (MAX_VERIFY_K * t_v.n_rows * 4) as u64;
                        let q_off = 0u64;
                        let k_off = align256(q_off + qg_sz);
                        let v_off = align256(k_off + k_sz);
                        let y_tot = v_off + v_sz;
                        let o_off = align256(y_tot);
                        let g_off = align256(o_off + (MAX_VERIFY_K * heads * dim * 4) as u64);
                        let q_out_sz = (MAX_VERIFY_K * heads * dim * 4) as u64;
                        dev_y_max_bytes = dev_y_max_bytes.max(g_off + q_out_sz);
                        if g_off + q_out_sz > self.dev_y_buf.size {
                            return Ok(false);
                        }
                        let q_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: q_off, size: qg_sz };
                        let k_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: k_off, size: k_sz };
                        let v_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: v_off, size: v_sz };
                        let q_norm_out_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: o_off, size: q_out_sz };
                        let g_out_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: g_off, size: q_out_sz };

                        let gq = pick_gemv_k(t_q, xq_h_slice, px_h_slice, q_y_slice).ok_or_else(|| anyhow!("missing attn_q pipeline"))?;
                        let gk = pick_gemv_k(t_k, xq_h_slice, px_h_slice, k_y_slice).ok_or_else(|| anyhow!("missing attn_k pipeline"))?;
                        let gv = pick_gemv_k(t_v, xq_h_slice, px_h_slice, v_y_slice).ok_or_else(|| anyhow!("missing attn_v pipeline"))?;
                        let attn_needs_f32 = gq.3 || gk.3 || gv.3;
                        let xq_attn_bytes = (MAX_VERIFY_K * (t_o.n_in / 32) * 40) as u64;
                        let xq_attn_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_attn_bytes };
                        let go = pick_gemv_k(t_o, xq_attn_slice, px_ag_slice, d_slice).ok_or_else(|| anyhow!("missing attn_output pipeline"))?;

                        let row_u32 = crate::forward::kv_row_u32(dim);
                        let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
                        let slot_off = (kv_slot as u64) * head_kv_bytes * 2;
                        let k_cache_slice = BufferSlice { buffer: kv_buf.buffer, offset: slot_off, size: head_kv_bytes };
                        let v_cache_slice = BufferSlice { buffer: kv_buf.buffer, offset: slot_off + head_kv_bytes, size: head_kv_bytes };

                        let prep_k = pool.alloc(p_prep_k, &[
                            q_y_slice,
                            k_y_slice,
                            v_y_slice,
                            BufferSlice { buffer: static_buf.buffer, offset: q_norm_off, size: q_norm_sz },
                            BufferSlice { buffer: static_buf.buffer, offset: k_norm_off, size: k_norm_sz },
                            BufferSlice { buffer: static_buf.buffer, offset: inv_freq_off, size: inv_freq_sz },
                            q_norm_out_slice,
                            g_out_slice,
                            k_cache_slice,
                            v_cache_slice,
                        ])?;
                        let attn_verify = pool.alloc(p_attn_v, &[
                            q_norm_out_slice,
                            k_cache_slice,
                            v_cache_slice,
                            g_out_slice,
                            px_ag_slice,
                            xq_attn_slice,
                        ])?;
                        let split_slice = BufferSlice {
                            buffer: self.attn_split_buf.buffer,
                            offset: 0,
                            size: self.attn_split_buf.size,
                        };
                        let attn_split = pool.alloc(p_attn_split, &[
                            q_norm_out_slice,
                            k_cache_slice,
                            v_cache_slice,
                            split_slice,
                        ])?;
                        let attn_reduce = pool.alloc(p_attn_reduce, &[
                            split_slice,
                            g_out_slice,
                            px_ag_slice,
                            xq_attn_slice,
                        ])?;
                        (
                            VerifyAttnPlan::Attn {
                                qkv_gemvs: vec![gq, gk, gv],
                                prep_k,
                                attn_verify,
                                attn_split,
                                attn_reduce,
                                out_gemv: go,
                                kv_stride,
                                heads,
                                kv_heads,
                                dim,
                                half_rot,
                            },
                            attn_needs_f32,
                        )
                    }
                    DecodeAttnStatic::Gdn {
                        gdn_slot,
                        cw_off,
                        dt_off,
                        sa_off,
                        sn_off,
                        heads,
                        kv_heads,
                        s,
                        kernel,
                        channels,
                    } => {
                        let t_qkv = self.tensor(&format!("blk.{il}.attn_qkv.weight"))?;
                        let t_z = self.tensor(&format!("blk.{il}.attn_gate.weight"))?;
                        let t_b = self.tensor(&format!("blk.{il}.ssm_beta.weight"))?;
                        let t_a = self.tensor(&format!("blk.{il}.ssm_alpha.weight"))?;
                        let t_out = self.tensor(&format!("blk.{il}.ssm_out.weight"))?;
                        let z_rows = heads * s;
                        let qkv_sz = (MAX_VERIFY_K * channels * 4) as u64;
                        let z_sz = (MAX_VERIFY_K * z_rows * 4) as u64;
                        let ba_sz = (MAX_VERIFY_K * heads * 4) as u64;
                        let qkv_off = 0u64;
                        let z_off = align256(qkv_off + qkv_sz);
                        let b_off = align256(z_off + z_sz);
                        let a_off = align256(b_off + ba_sz);
                        dev_y_max_bytes = dev_y_max_bytes.max(a_off + ba_sz);
                        if a_off + ba_sz > self.dev_y_buf.size {
                            return Ok(false);
                        }
                        let y_qkv = BufferSlice { buffer: self.dev_y_buf.buffer, offset: qkv_off, size: qkv_sz };
                        let y_z = BufferSlice { buffer: self.dev_y_buf.buffer, offset: z_off, size: z_sz };
                        let y_b = BufferSlice { buffer: self.dev_y_buf.buffer, offset: b_off, size: ba_sz };
                        let y_a = BufferSlice { buffer: self.dev_y_buf.buffer, offset: a_off, size: ba_sz };

                        let gqkv = pick_gemv_k(t_qkv, xq_h_slice, px_h_slice, y_qkv).ok_or_else(|| anyhow!("missing gdn qkv"))?;
                        let gz = pick_gemv_k(t_z, xq_h_slice, px_h_slice, y_z).ok_or_else(|| anyhow!("missing gdn z"))?;
                        let gb = pick_gemv_k(t_b, xq_h_slice, px_h_slice, y_b).ok_or_else(|| anyhow!("missing gdn beta"))?;
                        let ga = pick_gemv_k(t_a, xq_h_slice, px_h_slice, y_a).ok_or_else(|| anyhow!("missing gdn alpha"))?;
                        let attn_needs_f32 = gqkv.3 || gz.3 || gb.3 || ga.3;

                        let xq_gdn_bytes = (MAX_VERIFY_K * (z_rows / 32) * 40) as u64;
                        let xq_gdn_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_gdn_bytes };
                        let gout = pick_gemv_k(t_out, xq_gdn_slice, px_ag_slice, d_slice).ok_or_else(|| anyhow!("missing ssm_out"))?;

                        let mut steps = [vk::DescriptorSet::null(); MAX_GDN_BANKS];
                        let static_all = BufferSlice { buffer: static_buf.buffer, offset: 0, size: static_buf.size };
                        for bank_in in 0..MAX_GDN_BANKS {
                            let s_in = Self::gdn_bank_slice(gdn_buf, &self.mmq_buf, bank_in, gdn_slot, gdn_slots_total);
                            let s_o0 = Self::gdn_bank_slice(gdn_buf, &self.mmq_buf, (bank_in + 1) % MAX_GDN_BANKS, gdn_slot, gdn_slots_total);
                            let s_o1 = Self::gdn_bank_slice(gdn_buf, &self.mmq_buf, (bank_in + 2) % MAX_GDN_BANKS, gdn_slot, gdn_slots_total);
                            let s_o2 = Self::gdn_bank_slice(gdn_buf, &self.mmq_buf, (bank_in + 3) % MAX_GDN_BANKS, gdn_slot, gdn_slots_total);
                            let s_o3 = Self::gdn_bank_slice(gdn_buf, &self.mmq_buf, (bank_in + 4) % MAX_GDN_BANKS, gdn_slot, gdn_slots_total);
                            steps[bank_in] = pool.alloc(p_gdn_v, &[
                                y_qkv, y_z, y_b, y_a, static_all,
                                s_in, s_o0, s_o1, s_o2, s_o3,
                                px_ag_slice, xq_gdn_slice,
                            ])?;
                        }
                        (
                            VerifyAttnPlan::Gdn {
                                il,
                                qkv_gemvs: vec![gqkv, gz, gb, ga],
                                steps,
                                out_gemv: gout,
                                heads,
                                kv_heads,
                                s,
                                kernel,
                                channels,
                                off_cw_f: (cw_off / 4) as u32,
                                off_dt_f: (dt_off / 4) as u32,
                                off_sa_f: (sa_off / 4) as u32,
                                off_sn_f: (sn_off / 4) as u32,
                            },
                            attn_needs_f32,
                        )
                    }
                };

                let dummy_sh = BufferSlice { buffer: static_buf.buffer, offset: spec.post_norm_off, size: spec.post_norm_sz };
                let sh_slice = if spec.sg_w_sz > 0 {
                    BufferSlice { buffer: static_buf.buffer, offset: spec.sg_w_off, size: spec.sg_w_sz }
                } else {
                    dummy_sh
                };
                let add_norm_attn = pool.alloc(p_add_norm, &[
                    h_slices[h_in],
                    d_slice,
                    BufferSlice { buffer: static_buf.buffer, offset: spec.attn_norm_off, size: spec.attn_norm_sz },
                    dummy_sh,
                    h_slices[h_in],
                    px_h_slice,
                    xq_h_slice,
                    sg_slice,
                ])?;
                let add_norm_moe = pool.alloc(p_add_norm, &[
                    h_slices[h_in],
                    d_slice,
                    BufferSlice { buffer: static_buf.buffer, offset: spec.post_norm_off, size: spec.post_norm_sz },
                    sh_slice,
                    h_slices[h_mid],
                    px_h_slice,
                    xq_h_slice,
                    sg_slice,
                ])?;

                let t_r = self.tensor(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                let t_gs = self.tensor(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
                let t_us = self.tensor(&format!("blk.{il}.ffn_up_shexp.weight"))?;
                let t_ds = self.tensor(&format!("blk.{il}.ffn_down_shexp.weight"))?;
                let t_g = self.tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
                let t_u = self.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
                let t_d = self.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
                let Some(p_vgu_k1) = self.moe_v_gu_k1.get(&t_g.ty) else { return Ok(false); };
                let Some(p_vgu_km2) = self.moe_v_gu_km[0].get(&t_g.ty) else { return Ok(false); };
                let Some(p_vgu_km3) = self.moe_v_gu_km[1].get(&t_g.ty) else { return Ok(false); };
                let Some(p_vgu_km4) = self.moe_v_gu_km[2].get(&t_g.ty) else { return Ok(false); };
                let Some(p_vgu_km5) = self.moe_v_gu_km[3].get(&t_g.ty) else { return Ok(false); };
                let Some(p_vdn_k1) = self.moe_v_dn_k1.get(&t_d.ty) else { return Ok(false); };
                let Some(p_vdn_km2) = self.moe_v_dn_km[0].get(&t_d.ty) else { return Ok(false); };
                let Some(p_vdn_km3) = self.moe_v_dn_km[1].get(&t_d.ty) else { return Ok(false); };
                let Some(p_vdn_km4) = self.moe_v_dn_km[2].get(&t_d.ty) else { return Ok(false); };
                let Some(p_vdn_km5) = self.moe_v_dn_km[3].get(&t_d.ty) else { return Ok(false); };
                if t_g.ty != t_u.ty {
                    return Ok(false);
                }

                let r_off = 0u64;
                let r_sz = (MAX_VERIFY_K * spec.n_expert * 4) as u64;
                let gs_off = align256(r_off + r_sz);
                let gs_sz = (MAX_VERIFY_K * spec.n_ff * 4) as u64;
                let us_off = align256(gs_off + gs_sz);
                let ds_off = align256(us_off + gs_sz);
                let ds_sz = (MAX_VERIFY_K * n_embd * 4) as u64;
                dev_y_max_bytes = dev_y_max_bytes.max(ds_off + ds_sz);
                if ds_off + ds_sz > self.dev_y_buf.size {
                    return Ok(false);
                }

                let y_r = BufferSlice { buffer: self.dev_y_buf.buffer, offset: r_off, size: r_sz };
                let y_gs = BufferSlice { buffer: self.dev_y_buf.buffer, offset: gs_off, size: gs_sz };
                let y_us = BufferSlice { buffer: self.dev_y_buf.buffer, offset: us_off, size: gs_sz };
                let y_ds = BufferSlice { buffer: self.dev_y_buf.buffer, offset: ds_off, size: ds_sz };

                let router_gemv = pick_gemv_k(t_r, xq_h_slice, px_h_slice, y_r).ok_or_else(|| anyhow!("missing router gemv_k"))?;
                let gate_s_gemv = pick_gemv_k(t_gs, xq_h_slice, px_h_slice, y_gs).ok_or_else(|| anyhow!("missing gate_s gemv_k"))?;
                let up_s_gemv = pick_gemv_k(t_us, xq_h_slice, px_h_slice, y_us).ok_or_else(|| anyhow!("missing up_s gemv_k"))?;
                let moe_needs_f32 = router_gemv.3 || gate_s_gemv.3 || up_s_gemv.3;

                let silu_s = pool.alloc(p_silu_q8, &[y_gs, y_us, px_act_s_slice, xq_shexp_slice])?;
                let down_s_gemv = pick_gemv_k(t_ds, xq_shexp_slice, px_act_s_slice, y_ds).ok_or_else(|| anyhow!("missing down_s gemv_k"))?;

                let moe_route = pool.alloc(p_moe_route, &[y_r, moe_meta_slice])?;
                let moe_gu_set = pool.alloc(p_vgu_k1, &[
                    BufferSlice { buffer: self.buffers[t_g.buffer_index].buffer, offset: 0, size: t_g.n_bytes },
                    BufferSlice { buffer: self.buffers[t_u.buffer_index].buffer, offset: 0, size: t_u.n_bytes },
                    xq_h_slice,
                    moe_meta_slice,
                    xq_moe_slice,
                ])?;
                let moe_gu_k1 = (p_vgu_k1.pipeline, p_vgu_k1.layout, moe_gu_set);
                let moe_gu_km = [p_vgu_km2.pipeline, p_vgu_km3.pipeline, p_vgu_km4.pipeline, p_vgu_km5.pipeline];
                let moe_dn_set = pool.alloc(p_vdn_k1, &[
                    BufferSlice { buffer: self.buffers[t_d.buffer_index].buffer, offset: 0, size: t_d.n_bytes },
                    xq_moe_slice,
                    moe_meta_slice,
                    px_down_part_slice,
                ])?;
                let moe_dn_k1 = (p_vdn_k1.pipeline, p_vdn_k1.layout, moe_dn_set);
                let moe_dn_km = [p_vdn_km2.pipeline, p_vdn_km3.pipeline, p_vdn_km4.pipeline, p_vdn_km5.pipeline];
                let moe_reduce = pool.alloc(p_moe_reduce, &[px_down_part_slice, y_ds, sg_slice, d_slice])?;

                plans.push(VerifyLayerPlan {
                    add_norm_attn,
                    attn_needs_f32,
                    attn,
                    add_norm_moe,
                    moe_needs_f32,
                    router_gemv,
                    gate_s_gemv,
                    up_s_gemv,
                    silu_s,
                    down_s_gemv,
                    moe_route,
                    moe_gu_k1,
                    moe_gu_km,
                    moe_dn_k1,
                    moe_dn_km,
                    moe_reduce,
                    n_expert: spec.n_expert,
                    n_ff: spec.n_ff,
                    n_used: spec.n_used,
                });
            }

            let h_slot_last = specs.len() & 1;
            let logits_bytes = (MAX_VERIFY_K * t_head.n_rows * 4) as u64;
            let h_final_off = align256(logits_bytes);
            if h_final_off + h_bytes > self.py_buf.size {
                return Ok(false);
            }
            let logits_slice = BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: logits_bytes };
            let h_final_slice = BufferSlice { buffer: self.py_buf.buffer, offset: h_final_off, size: h_bytes };
            let dummy_sh = BufferSlice { buffer: static_buf.buffer, offset: out_norm_off, size: out_norm_sz };
            let rms_final = pool.alloc(p_add_norm, &[
                h_slices[h_slot_last],
                d_slice,
                BufferSlice { buffer: static_buf.buffer, offset: out_norm_off, size: out_norm_sz },
                dummy_sh,
                h_final_slice,
                px_h_slice,
                xq_h_slice,
                sg_slice,
            ])?;
            let head = pick_gemv_k(t_head, xq_h_slice, px_h_slice, logits_slice).ok_or_else(|| anyhow!("missing head gemv_k"))?;
            let embed_disp = if n_embd % 256 == 0 {
                self.tensor("token_embd.weight").ok().and_then(|t_emb| {
                    let p_emb = self.embed_dequant.get(&t_emb.ty)?;
                    let set = pool.alloc(p_emb, &[
                        BufferSlice { buffer: self.buffers[t_emb.buffer_index].buffer, offset: 0, size: t_emb.n_bytes },
                        BufferSlice { buffer: self.sm_p_buf.buffer, offset: 0, size: 256 },
                        BufferSlice { buffer: self.sm_p_buf.buffer, offset: 0, size: 256 },
                        BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: 0, size: h_bytes },
                    ]).ok()?;
                    Some((p_emb.pipeline, p_emb.layout, set))
                })
            } else {
                None
            };
            let argmax_set = pool.alloc(p_argmax, &[
                logits_slice,
                BufferSlice { buffer: self.sm_p_buf.buffer, offset: 0, size: (MAX_VERIFY_K * 4) as u64 },
            ])?;
            let topk_set = if let Some(p_tv) = self.topk_verify.get() {
                Some(pool.alloc(p_tv, &[
                    logits_slice,
                    BufferSlice { buffer: self.sm_p_buf.buffer, offset: 0, size: (MAX_VERIFY_K * 32 * 8) as u64 },
                ])?)
            } else {
                None
            };

            *cache_guard = Some(VerifyCache {
                _pool: pool,
                specs_len: specs.len(),
                first_kv_stride,
                out_norm_off,
                out_norm_sz,
                n_embd,
                vocab: t_head.n_rows,
                h_final_off,
                plans,
                rms_final,
                head,
                embed_disp,
                argmax_set,
                topk_set,
                xq_h_bytes,
                xq_moe_bytes,
                px_h_bytes,
                px_ag_bytes,
                px_down_part_bytes,
                dev_y_max_bytes,
                logits_bytes,
                moe_meta_off,
                moe_ind_dn_off,
            });
        }

        let cache = cache_guard.as_ref().unwrap();
        let ku = k as u32;
        if let Some(ref l) = logits_out {
            if l.len() != k * cache.vocab {
                bail!("verify_batch_gpu logits_out len mismatch");
            }
        }
        if let Some(ref a) = argmax_out {
            if a.len() != k {
                bail!("verify_batch_gpu argmax_out len mismatch");
            }
        }
        if let Some(ref h) = hidden_out {
            if h.len() != k * n_embd {
                bail!("verify_batch_gpu hidden_out len mismatch");
            }
        }

        if let Some((ref t_buf, top_m)) = topk_out {
            if top_m == 0 || top_m > 32 || t_buf.len() != k * top_m || cache.topk_set.is_none() || self.topk_verify.get().is_none() {
                return Ok(false);
            }
        }
        let mut pos03 = [0u32; 4];
        let mut pos47 = [0u32; 4];
        for (i, &p) in positions.iter().enumerate() {
            if i < 4 {
                pos03[i] = p as u32;
            } else {
                pos47[i - 4] = p as u32;
            }
        }
        let mut parent_packed = 0u32;
        let mut out_bank_packed = 0u32;
        let mut anc_packed = 0u32;
        let mut anc_masks = [0u32; MAX_VERIFY_K];
        for i in 0..k {
            let p = parents[i];
            let enc_p = if p < 0 { 15u32 } else { (p as u32) & 0xFu32 };
            parent_packed |= enc_p << (i * 4);
            let ob = out_banks[i];
            let enc_ob = if ob < 4 { ob as u32 } else { 15u32 };
            out_bank_packed |= enc_ob << (i * 4);
            let mut m = 1u32 << i;
            if p >= 0 {
                m |= anc_masks[p as usize];
            }
            anc_masks[i] = m;
            anc_packed |= (m & 0x3Fu32) << (i * 6);
        }

        if tokens_opt.is_some() && cache.embed_disp.is_none() {
            return Ok(false);
        }
        if tokens_opt.is_none() {
            self.x_buf.write(x_embeds)?;
        }
        let cur_bank = active_gdn_bank;
        let want_logits = logits_out.is_some();
        let want_argmax = argmax_out.is_some();
        let topk_m = topk_out.as_ref().map(|&(_, m)| m).unwrap_or(0);
        let want_topk = topk_m > 0;
        let want_head = want_logits || want_argmax || want_topk;
        let aux_layers_opt = aux_capture.as_ref().map(|(l, _)| *l);
        let mut read_aux_host = false;
        if let Some((_, ref aux)) = aux_capture {
            if !aux.is_empty() {
                if aux.len() != k * 3 * n_embd {
                    bail!("verify_batch_gpu aux_capture len mismatch");
                }
                read_aux_host = true;
            }
        }
        const AUX_CAPTURE_OFFSET: u64 = 65536;
        static PROF_TS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_ts = *PROF_TS.get_or_init(|| std::env::var_os("FLASHMOE_PROFILE_VERIFY").is_some());
        let q_stride = 8usize;
        let q_count = (cache.plans.len() * q_stride + 2) as u32;
        let qpool = if prof_ts {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(q_count);
            Some(unsafe { self.ctx.device.create_query_pool(&info, None) }?)
        } else {
            None
        };

        self.ctx.submit_one(|cb| {
            let dev = &self.ctx.device;
            let embed_bytes = (k * n_embd * 4) as u64;
            if let Some(qp) = qpool {
                unsafe { dev.cmd_reset_query_pool(cb, qp, 0, q_count); }
            }
            let ts = |idx: u32| {
                if let Some(qp) = qpool {
                    unsafe { dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, idx); }
                }
            };
            if let Some(toks) = tokens_opt {
                let (e_pipe, e_lay, e_set) = cache.embed_disp.unwrap();
                let mut tok_arr = [0u32; 5];
                for (i, &t) in toks.iter().enumerate() {
                    tok_arr[i] = t as u32;
                }
                let e_push = EmbedPush {
                    cols: n_embd as u32,
                    out_off4: 0,
                    indirect_mask: 0,
                    top4_word_off: 0,
                    toks: tok_arr,
                };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, e_pipe);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, e_lay, 0, &[e_set], &[]);
                    dev.cmd_push_constants(cb, e_lay, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&e_push));
                    dev.cmd_dispatch(cb, (n_embd / 256) as u32, ku, 1);
                    let b_emb = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(0)
                        .size(embed_bytes);
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[b_emb],
                        &[],
                    );
                }
            } else {
                unsafe {
                    let copy_emb = vk::BufferCopy::default().src_offset(0).dst_offset(0).size(embed_bytes);
                    dev.cmd_copy_buffer(cb, self.x_buf.buffer, self.dev_hidden_buf.buffer, &[copy_emb]);
                    let b_emb = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(0)
                        .size(embed_bytes);
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[b_emb],
                        &[],
                    );
                }
            }
            let bar_buf = |buf: vk::Buffer, offset: u64, size: u64, src: vk::AccessFlags, dst: vk::AccessFlags| {
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buf)
                    .offset(offset)
                    .size(size);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[b],
                        &[],
                    );
                }
            };
            let run_gemv = |disp: &(VerifyDispatch, u32, u32, bool)| {
                let ((pipes, layout, set), rows, cols, is_f32) = *disp;
                let pipe = pipes[(k - 1).min(MAX_VERIFY_K - 1)];
                let push = GemvKPush { rows, cols, tokens: ku };
                let div = if is_f32 { 4 } else { 8 };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    dev.cmd_dispatch(cb, rows.div_ceil(div), 1, 1);
                }
            };

            for (idx, plan) in cache.plans.iter().enumerate() {
                let qb = (idx * q_stride) as u32;
                ts(qb);
                let h_in_off = ((idx & 1) as u64) * GPU_RES_SLOT_BYTES;
                let an_flags = ((idx > 0) as u32) | if plan.attn_needs_f32 { 4 } else { 0 };
                let an_push = AddNormPush { tokens: ku, cols: n_embd as u32, eps, flags: an_flags };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[plan.add_norm_attn], &[]);
                    dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&an_push));
                    dev.cmd_dispatch(cb, ku, 1, 1);
                }
                if plan.attn_needs_f32 {
                    let bx = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.xq_buf.buffer).offset(0).size(cache.xq_h_bytes);
                    let bp = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.px_buf.buffer).offset(0).size(cache.px_h_bytes);
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[bx, bp], &[],
                        );
                    }
                } else {
                    bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                }
                if let Some(aux_layers) = aux_layers_opt {
                    if let Some(aux_slot) = aux_layers.iter().position(|&l| l == idx) {
                        let aux_bytes = (k * n_embd * 4) as u64;
                        let b_aux = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(h_in_off)
                            .size(aux_bytes);
                        let cp = vk::BufferCopy::default()
                            .src_offset(h_in_off)
                            .dst_offset(AUX_CAPTURE_OFFSET + (aux_slot as u64) * aux_bytes)
                            .size(aux_bytes);
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(), &[], &[b_aux], &[],
                            );
                            dev.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.sm_p_buf.buffer, &[cp]);
                        }
                    }
                }

                match &plan.attn {
                    VerifyAttnPlan::Attn {
                        qkv_gemvs,
                        prep_k,
                        attn_verify,
                        attn_split,
                        attn_reduce,
                        out_gemv,
                        kv_stride,
                        heads,
                        kv_heads,
                        dim,
                        half_rot,
                        ..
                    } => {
                        for g in qkv_gemvs {
                            run_gemv(g);
                        }
                        bar_buf(self.dev_y_buf.buffer, 0, cache.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        ts(qb + 1);
                        let prep_push = AttnPrepKPush {
                            pos03,
                            pos47,
                            tokens: ku,
                            heads: *heads as u32,
                            kv_heads: *kv_heads as u32,
                            dim: *dim as u32,
                            kv_len: *kv_stride as u32,
                            prev_len: kv_prev_len as u32,
                            half_rot: *half_rot as u32,
                            q_scale: 1.0,
                            eps,
                        };
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.pipeline);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.layout, 0, &[*prep_k], &[]);
                            dev.cmd_push_constants(cb, p_prep_k.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&prep_push));
                            dev.cmd_dispatch(cb, ku, (*heads + *kv_heads) as u32, 1);
                        }
                        let b_kv = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(kv_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE);
                        let b_y = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_y_buf.buffer)
                            .offset(0)
                            .size(cache.dev_y_max_bytes);
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &[b_kv, b_y], &[],
                            );
                        }
                        let attn_push = AttnVerifyPush {
                            tokens: ku,
                            prev_len: kv_prev_len as u32,
                            kv_start: 0,
                            heads: *heads as u32,
                            kv_heads: *kv_heads as u32,
                            dim: *dim as u32,
                            kv_stride: *kv_stride as u32,
                            group: (*heads / *kv_heads) as u32,
                            scale: 1.0f32 / (*dim as f32).sqrt(),
                            anc_packed: anc_packed | if out_gemv.3 { 0 } else { 0x8000_0000u32 },
                        };
                        if kv_prev_len >= 256 {
                            #[repr(C)]
                            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                            struct AttnReducePush {
                                tokens: u32,
                                num_splits: u32,
                                heads: u32,
                                dim: u32,
                                anc_packed: u32,
                            }
                            let num_splits = ((kv_prev_len / 256).clamp(3, 15).div_ceil(3) * 3) as u32;
                            let red_push = AttnReducePush {
                                tokens: ku,
                                num_splits,
                                heads: *heads as u32,
                                dim: *dim as u32,
                                anc_packed: attn_push.anc_packed,
                            };
                            unsafe {
                                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_split.pipeline);
                                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_split.layout, 0, &[*attn_split], &[]);
                                dev.cmd_push_constants(cb, p_attn_split.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&attn_push));
                                dev.cmd_dispatch(cb, *heads as u32, num_splits, 1);
                            }
                            bar_buf(self.attn_split_buf.buffer, 0, self.attn_split_buf.size, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                            unsafe {
                                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_reduce.pipeline);
                                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_reduce.layout, 0, &[*attn_reduce], &[]);
                                dev.cmd_push_constants(cb, p_attn_reduce.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&red_push));
                                dev.cmd_dispatch(cb, *heads as u32, 1, 1);
                            }
                        } else {
                            unsafe {
                                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.pipeline);
                                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.layout, 0, &[*attn_verify], &[]);
                                dev.cmd_push_constants(cb, p_attn_v.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&attn_push));
                                dev.cmd_dispatch(cb, *heads as u32, 1, 1);
                            }
                        }
                        if out_gemv.3 {
                            let b_xq = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.xq_buf.buffer)
                                .offset(0)
                                .size(cache.xq_h_bytes * 2);
                            let b_px = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.px_buf.buffer)
                                .offset(1u64 << 20)
                                .size(cache.px_ag_bytes);
                            unsafe {
                                dev.cmd_pipeline_barrier(
                                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                    vk::DependencyFlags::empty(), &[], &[b_xq, b_px], &[],
                                );
                            }
                        } else {
                            bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes * 2, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        }
                        ts(qb + 2);
                        run_gemv(out_gemv);
                    }
                    VerifyAttnPlan::Gdn {
                        il,
                        qkv_gemvs,
                        steps,
                        out_gemv,
                        heads,
                        kv_heads,
                        s,
                        kernel,
                        channels,
                        off_cw_f,
                        off_dt_f,
                        off_sa_f,
                        off_sn_f,
                    } => {
                        for g in qkv_gemvs {
                            run_gemv(g);
                        }
                        bar_buf(self.dev_y_buf.buffer, 0, cache.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        ts(qb + 1);
                        let state_u32s = (*heads * *s * *s / 2) as u32;
                        let parity = if cur_bank == 0 { *gdn_parity.get(*il).unwrap_or(&0) } else { 0 };
                        let in_conv_off_f = state_u32s + (parity * (*kernel - 1) * *channels) as u32;
                        let zero_bit = if *gdn_zero.get(*il).unwrap_or(&false) { 1u32 } else { 0u32 };
                        let gdn_push = GdnVerifyPush {
                            tokens: ku,
                            heads: *heads as u32,
                            kv_heads: *kv_heads as u32,
                            channels: *channels as u32,
                            kernel: *kernel as u32,
                            zero_init: zero_bit | if out_gemv.3 { 2 } else { 0 },
                            scale: 1.0f32 / (*s as f32).sqrt(),
                            eps,
                            off_cw: *off_cw_f,
                            off_dt: *off_dt_f,
                            off_sa: *off_sa_f,
                            off_sn: *off_sn_f,
                            in_conv_off_f,
                            out_conv_off_f: state_u32s,
                            parent_packed,
                            out_bank_packed,
                        };
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_gdn_v.pipeline);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_gdn_v.layout, 0, &[steps[cur_bank]], &[]);
                            dev.cmd_push_constants(cb, p_gdn_v.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gdn_push));
                            dev.cmd_dispatch(cb, *heads as u32, 1, 1);
                        }
                        if out_gemv.3 {
                            let b_xq = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.xq_buf.buffer)
                                .offset(0)
                                .size(cache.xq_h_bytes * 2);
                            let b_px = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.px_buf.buffer)
                                .offset(1u64 << 20)
                                .size(cache.px_ag_bytes);
                            unsafe {
                                dev.cmd_pipeline_barrier(
                                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                    vk::DependencyFlags::empty(), &[], &[b_xq, b_px], &[],
                                );
                            }
                        } else {
                            bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes * 2, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        }
                        ts(qb + 2);
                        run_gemv(out_gemv);
                    }
                }
                // Wait for delta write + hidden write before MoE add_rmsnorm
                let b_d = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_delta_buf.buffer)
                    .offset(0)
                    .size(cache.px_h_bytes);
                let b_h = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_hidden_buf.buffer)
                    .offset(h_in_off)
                    .size(cache.px_h_bytes);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_d, b_h], &[],
                    );
                }
                ts(qb + 3);

                let moe_an_flags = 1u32
                    | if !no_shexp { 2 } else { 0 }
                    | if plan.moe_needs_f32 { 4 } else { 0 };
                let moe_an_push = AddNormPush { tokens: ku, cols: n_embd as u32, eps, flags: moe_an_flags };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[plan.add_norm_moe], &[]);
                    dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&moe_an_push));
                    dev.cmd_dispatch(cb, ku, 1, 1);
                }
                if plan.moe_needs_f32 {
                    let bx = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.xq_buf.buffer).offset(0).size(cache.xq_h_bytes);
                    let bp = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.px_buf.buffer).offset(0).size(cache.px_h_bytes);
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[bx, bp], &[],
                        );
                    }
                } else {
                    bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                }

                run_gemv(&plan.router_gemv);
                run_gemv(&plan.gate_s_gemv);
                run_gemv(&plan.up_s_gemv);
                bar_buf(self.dev_y_buf.buffer, 0, cache.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                ts(qb + 4);

                let silu_push = [ku, (plan.n_ff / 32) as u32, 0u32];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_silu_q8.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_silu_q8.layout, 0, &[plan.silu_s], &[]);
                    dev.cmd_push_constants(cb, p_silu_q8.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&silu_push));
                    dev.cmd_dispatch(cb, (plan.n_ff / 32) as u32, ku.div_ceil(8), 1);
                }
                let route_push = MoeRoutePush {
                    tokens: ku,
                    n_expert: plan.n_expert as u32,
                    n_used: plan.n_used as u32,
                    n_ff_tiles: (plan.n_ff as u32).div_ceil(32),
                    n_embd_tiles: (n_embd as u32).div_ceil(8),
                };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_moe_route.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_moe_route.layout, 0, &[plan.moe_route], &[]);
                    dev.cmd_push_constants(cb, p_moe_route.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&route_push));
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                let b_xs = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(1u64 << 20)
                    .size((MAX_VERIFY_K * (plan.n_ff / 32) * 40) as u64);
                let b_meta = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::INDIRECT_COMMAND_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_s_buf.buffer)
                    .offset(cache.moe_meta_off)
                    .size(16384);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[b_xs, b_meta],
                        &[],
                    );
                }

                run_gemv(&plan.down_s_gemv);
                let total_assigns = (k * plan.n_used) as u32;
                let gu_push = MoeDnPush { rows: plan.n_ff as u32, cols: n_embd as u32, tokens: ku, total_assigns };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_gu_k1.0);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_gu_k1.1, 0, &[plan.moe_gu_k1.2], &[]);
                    dev.cmd_push_constants(cb, plan.moe_gu_k1.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gu_push));
                    dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_meta_off);
                    if k >= 2 {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_gu_km[k - 2]);
                        dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_meta_off + 8192);
                    }
                }
                bar_buf(self.xq_buf.buffer, 2u64 << 20, cache.xq_moe_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                ts(qb + 5);

                let dn_push = MoeDnPush { rows: n_embd as u32, cols: plan.n_ff as u32, tokens: ku, total_assigns };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_dn_k1.0);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_dn_k1.1, 0, &[plan.moe_dn_k1.2], &[]);
                    dev.cmd_push_constants(cb, plan.moe_dn_k1.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&dn_push));
                    dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_ind_dn_off);
                    if k >= 2 {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, plan.moe_dn_km[k - 2]);
                        dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_meta_off + 8208);
                    }
                }
                let b_dp = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.px_buf.buffer)
                    .offset(4u64 << 20)
                    .size(cache.px_down_part_bytes);
                let b_ds = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_y_buf.buffer)
                    .offset(0)
                    .size(cache.dev_y_max_bytes);
                let b_sg = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_s_buf.buffer)
                    .offset(0)
                    .size(256);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_dp, b_ds, b_sg], &[],
                    );
                }
                ts(qb + 6);

                let red_push = MoeReducePush { n_embd: n_embd as u32, n_used: plan.n_used as u32, no_shexp: if no_shexp { 1 } else { 0 } };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_moe_reduce.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_moe_reduce.layout, 0, &[plan.moe_reduce], &[]);
                    dev.cmd_push_constants(cb, p_moe_reduce.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&red_push));
                    dev.cmd_dispatch(cb, (n_embd as u32).div_ceil(64), ku, 1);
                }

                let next_in_off = (((idx + 1) & 1) as u64) * GPU_RES_SLOT_BYTES;
                let b_delta_end = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_delta_buf.buffer)
                    .offset(0)
                    .size(cache.px_h_bytes);
                let b_h_next = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_hidden_buf.buffer)
                    .offset(next_in_off)
                    .size(cache.px_h_bytes);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_delta_end, b_h_next], &[],
                    );
                }
                ts(qb + 7);
            }
            let q_tail = (cache.plans.len() * q_stride) as u32;
            ts(q_tail);

            let rms_push = AddNormPush {
                tokens: ku,
                cols: n_embd as u32,
                eps,
                flags: 1u32 | if cache.head.3 { 4 } else { 0 },
            };
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[cache.rms_final], &[]);
                dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&rms_push));
                dev.cmd_dispatch(cb, ku, 1, 1);
            }
            if hidden_out.is_some() {
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            if want_head {
                bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                if cache.head.3 {
                    bar_buf(self.px_buf.buffer, 0, cache.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                }
                run_gemv(&cache.head);
                if want_argmax {
                    bar_buf(self.py_buf.buffer, 0, cache.logits_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    let am_push = cache.vocab as u32;
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_argmax.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_argmax.layout, 0, &[cache.argmax_set], &[]);
                        dev.cmd_push_constants(cb, p_argmax.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&am_push));
                        dev.cmd_dispatch(cb, ku, 1, 1);
                    }
                    barrier(&self.ctx, cb, self.sm_p_buf.buffer);
                }
                if want_topk {
                    bar_buf(self.py_buf.buffer, 0, cache.logits_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    let p_tv = self.topk_verify.get().unwrap();
                    let tv_set = cache.topk_set.unwrap();
                    let tv_push = [cache.vocab as u32, topk_m as u32];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_tv.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_tv.layout, 0, &[tv_set], &[]);
                        dev.cmd_push_constants(cb, p_tv.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&tv_push));
                        dev.cmd_dispatch(cb, ku, 1, 1);
                    }
                    barrier(&self.ctx, cb, self.sm_p_buf.buffer);
                }
                if want_logits {
                    barrier(&self.ctx, cb, self.py_buf.buffer);
                }
                ts(q_tail + 1);
            }
            if read_aux_host {
                let b_host = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_p_buf.buffer)
                    .offset(AUX_CAPTURE_OFFSET)
                    .size((3 * k * n_embd * 4) as u64);
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(), &[], &[b_host], &[],
                    );
                }
            }
            Ok(())
        })?;

        if let Some(qp) = qpool {
            let mut raw = vec![0u64; q_count as usize];
            unsafe {
                self.ctx.device.get_query_pool_results(
                    qp,
                    0,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                self.ctx.device.destroy_query_pool(qp, None);
            }
            let period_ms = unsafe {
                self.ctx.instance.get_physical_device_properties(self.ctx.physical_device).limits.timestamp_period
            } as f64 * 1e-6;
            let mut sums = [0.0f64; 7];
            for idx in 0..cache.plans.len() {
                let b = idx * q_stride;
                for s in 0..7 {
                    sums[s] += (raw[b + s + 1].saturating_sub(raw[b + s])) as f64 * period_ms;
                }
            }
            let q_tail = cache.plans.len() * q_stride;
            let head_ms = (raw[q_tail + 1].saturating_sub(raw[q_tail])) as f64 * period_ms;
            eprintln!(
                "[verify K={k}] qkv={:.2}ms seq={:.2}ms out={:.2}ms moe_pre={:.2}ms gu+ds={:.2}ms dn={:.2}ms red={:.2}ms head={:.2}ms total={:.2}ms",
                sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], head_ms,
                sums.iter().sum::<f64>() + head_ms,
            );
        }

        if let Some(l) = logits_out {
            self.py_buf.read_at(0, l)?;
        }
        if let Some(a) = argmax_out {
            let mut tmp = vec![0u32; k];
            self.sm_p_buf.read_at(0, &mut tmp)?;
            for i in 0..k {
                a[i] = tmp[i] as usize;
            }
        }
        if let Some((t_buf, m)) = topk_out {
            let mut tmp = vec![0u32; k * m * 2];
            self.sm_p_buf.read_at(0, &mut tmp)?;
            for i in 0..(k * m) {
                t_buf[i] = (tmp[i * 2] as usize, f32::from_bits(tmp[i * 2 + 1]));
            }
        }
        if let Some(h) = hidden_out {
            self.py_buf.read_at(cache.h_final_off, h)?;
        }
        if let Some((_, aux_out)) = aux_capture.as_mut() {
            if read_aux_host {
                let slot_elems = k * n_embd;
                let mut staged = vec![0.0f32; 3 * slot_elems];
                self.sm_p_buf.read_at(AUX_CAPTURE_OFFSET, &mut staged)?;
                for t in 0..k {
                    for slot in 0..3 {
                        let src = slot * slot_elems + t * n_embd;
                        let dst = t * 3 * n_embd + slot * n_embd;
                        aux_out[dst..dst + n_embd].copy_from_slice(&staged[src..src + n_embd]);
                    }
                }
            }
        }
        Ok(true)
    }
}
