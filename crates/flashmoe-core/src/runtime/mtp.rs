use super::*;
use crate::backend::{DecodeAttnStatic, MtpLayerSpec};
use anyhow::{anyhow, bail, Result};
use ash::vk;

const SHORTLIST_OFFSET_BYTES: u64 = 16384;
const SHORTLIST_MAX_IDS: usize = 32768;
const MTP_TOP4_OFFSET_BYTES: u64 = 256;
const MTP_H40_OFFSET_BYTES: u64 = 512;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MtpPrepPush {
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShortlistGemvPush {
    n_short: u32,
    cols: u32,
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
struct MoeReducePush {
    n_embd: u32,
    n_used: u32,
    no_shexp: u32,
}

pub(super) struct MtpGpuCache {
    _pool: crate::vk::PersistentDescriptorPool,
    il: usize,
    kv_stride: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    half_rot: usize,
    n_embd: usize,
    n_expert: usize,
    n_ff: usize,
    n_used: usize,
    vocab: usize,
    enorm_off: u64,
    hnorm_off: u64,
    shared_head_norm_off: u64,
    mtp_prep: vk::DescriptorSet,
    eh_gemv: (CachedDispatch, u32, u32, bool),
    add_norm_attn: vk::DescriptorSet,
    attn_needs_f32: bool,
    q_gemv: (CachedDispatch, u32, u32, bool),
    k_gemv: (CachedDispatch, u32, u32, bool),
    v_gemv: (CachedDispatch, u32, u32, bool),
    prep_k: vk::DescriptorSet,
    attn_verify: vk::DescriptorSet,
    out_gemv: (CachedDispatch, u32, u32, bool),
    add_norm_moe: vk::DescriptorSet,
    moe_needs_f32: bool,
    router_gemv: (CachedDispatch, u32, u32, bool),
    gate_s_gemv: (CachedDispatch, u32, u32, bool),
    up_s_gemv: (CachedDispatch, u32, u32, bool),
    silu_s: vk::DescriptorSet,
    down_s_gemv: (CachedDispatch, u32, u32, bool),
    moe_route: vk::DescriptorSet,
    moe_gu: CachedDispatch,
    moe_dn: CachedDispatch,
    moe_reduce: vk::DescriptorSet,
    shared_head_norm: vk::DescriptorSet,
    head_needs_f32: bool,
    shortlist_gemv: Option<CachedDispatch>,
    shortlist_topk: vk::DescriptorSet,
    full_head_gemv: (CachedDispatch, u32, u32, bool),
    argmax_full: vk::DescriptorSet,
    eh_in_px_off: u64,
    xq_2h_off: u64,
    xq_2h_bytes: u64,
    xq_h_bytes: u64,
    xq_moe_bytes: u64,
    px_h_bytes: u64,
    px_ag_bytes: u64,
    px_down_part_bytes: u64,
    dev_y_max_bytes: u64,
    moe_meta_off: u64,
    moe_ind_dn_off: u64,
}

impl Runtime {
    pub fn py_buf_head_sample(&self, idx: usize, out: &mut [f32; 4]) -> Result<()> {
        let mut z = [0.0f32; 1];
        let mut r = [0.0f32; 1];
        self.py_buf.read_at(0, &mut z)?;
        self.py_buf.read_at((idx * 4) as u64, &mut r)?;
        out[0] = z[0];
        out[1] = r[0];
        Ok(())
    }

    pub fn upload_mtp_shortlist(&self, ids: &[u32]) -> Result<()> {
        if ids.len() > SHORTLIST_MAX_IDS {
            bail!("MTP shortlist {} exceeds max {}", ids.len(), SHORTLIST_MAX_IDS);
        }
        let end_off = SHORTLIST_OFFSET_BYTES + (ids.len() * 4) as u64;
        if end_off > self.sm_p_buf.size {
            bail!("MTP shortlist exceeds sm_p_buf size");
        }
        self.sm_p_buf.write_at(SHORTLIST_OFFSET_BYTES, ids)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_gpu(
        &self,
        spec: &MtpLayerSpec,
        catchup_eh: &[f32],
        catchup_pos0: usize,
        cur_e: &[f32],
        cur_h: &[f32],
        cur_pos: usize,
        kv_start: usize,
        n_short: usize,
        eps: f32,
        no_shexp: bool,
        want_h40: bool,
        h40_out: Option<&mut [f32]>,
        top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        if self.flags.no_gpu_decode
            || self.flags.no_gpu_residual
            || self.flags.no_gpu_attn
            || self.flags.no_gpu_moe
        {
            return Ok(false);
        }
        let DecodeAttnStatic::Attn {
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
        } = spec.layer.kind
        else {
            return Ok(false);
        };
        let n_embd = (spec.enorm_sz / 4) as usize;
        if cur_e.len() != n_embd || cur_h.len() != n_embd {
            bail!("mtp_draft_gpu input length mismatch");
        }
        if catchup_eh.len() % (2 * n_embd) != 0 {
            bail!("mtp_draft_gpu catchup length mismatch");
        }
        let catchup_n = catchup_eh.len() / (2 * n_embd);
        if cur_pos >= kv_stride || catchup_pos0 + catchup_n > kv_stride {
            return Ok(false);
        }

        let (
            Some(p_mtp_prep),
            Some(p_add_norm),
            Some(p_silu_q8),
            Some(p_gemv_f32),
            Some(p_prep_k),
            Some(p_attn_v),
            Some(p_moe_route),
            Some(p_moe_reduce),
            Some(p_sl_topk),
            Some(p_argmax),
        ) = (
            self.mtp_prep.get(),
            self.add_rmsnorm_q8_1.get(),
            self.silu_mul_q8_1.get(),
            self.gemv_k_f32.get(),
            self.attn_prep_k_q8.get(),
            self.attn_verify_q8.get(),
            self.moe_verify_route.get(),
            self.moe_verify_reduce.get(),
            self.shortlist_topk.get(),
            self.argmax_k.get(),
        ) else {
            return Ok(false);
        };
        let Some(static_buf) = self.dev_static_buf.get() else {
            return Ok(false);
        };
        let kv_buf = self.ensure_dev_kv_buf()?;
        let row_u32 = crate::forward::kv_row_u32(dim);
        let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
        if ((kv_slot + 1) as u64) * head_kv_bytes * 2 > kv_buf.size {
            return Ok(false);
        }

        let il = spec.layer.il;
        let mut cache_guard = self.mtp_cache.lock().unwrap();
        let cache_hit = cache_guard.as_ref().is_some_and(|c| {
            c.il == il
                && c.kv_stride == kv_stride
                && c.n_embd == n_embd
                && c.enorm_off == spec.enorm_off
                && c.hnorm_off == spec.hnorm_off
                && c.shared_head_norm_off == spec.shared_head_norm_off
        });

        if !cache_hit {
            *cache_guard = None;
            let t_eh = self.tensor(&format!("blk.{il}.nextn.eh_proj.weight"))?;
            if t_eh.ty == 0 || t_eh.n_in != 2 * n_embd || t_eh.n_rows != n_embd {
                return Ok(false);
            }
            let t_head = self.tensor("output.weight")?;
            if t_head.n_in != n_embd {
                return Ok(false);
            }

            let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
            let pool = crate::vk::PersistentDescriptorPool::new(&self.ctx, 256, 2048)?;
            let alloc_disp = |p: &Pipeline, ranges: &[BufferSlice]| -> Result<CachedDispatch> {
                Ok((p.pipeline, p.layout, pool.alloc(p, ranges)?))
            };
            let pick_gemv_k = |t: &TensorRef, xq_slice: BufferSlice, f32_slice: BufferSlice, y_slice: BufferSlice| -> Option<(CachedDispatch, u32, u32, bool)> {
                if t.ty == 0 {
                    let s = alloc_disp(p_gemv_f32, &[
                        BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                        f32_slice,
                        y_slice,
                    ]).ok()?;
                    Some((s, t.n_rows as u32, t.n_in as u32, true))
                } else {
                    let p = self.gemv_k_q8_k2.get(&t.ty)?;
                    let s = alloc_disp(p, &[
                        BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                        xq_slice,
                        y_slice,
                    ]).ok()?;
                    Some((s, t.n_rows as u32, t.n_in as u32, false))
                }
            };

            let xq_h_bytes = ((n_embd / 32) * 40) as u64;
            let xq_2h_off = 3u64 << 20;
            let xq_2h_bytes = ((2 * n_embd / 32) * 40) as u64;
            let xq_h_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_h_bytes };
            let xq_2h_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: xq_2h_off, size: xq_2h_bytes };

            let px_h_bytes = (n_embd * 4) as u64;
            let px_h_slice = BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: px_h_bytes };
            let eh_in_px_off = 8u64 << 20;
            let e_in_slice = BufferSlice { buffer: self.px_buf.buffer, offset: eh_in_px_off, size: px_h_bytes };
            let h_in_slice = BufferSlice { buffer: self.px_buf.buffer, offset: eh_in_px_off + px_h_bytes, size: px_h_bytes };

            let h0_slice = BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: 0, size: px_h_bytes };
            let h1_slice = BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: GPU_RES_SLOT_BYTES, size: px_h_bytes };
            let d_slice = BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: px_h_bytes };
            let sg_slice = BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: 256 };
            let moe_meta_off = 256u64;
            let moe_ind_dn_off = 256u64 + 16u64;
            let moe_meta_slice = BufferSlice { buffer: self.sm_s_buf.buffer, offset: moe_meta_off, size: 16384 };

            let n_ff = spec.layer.n_ff;
            let n_used = spec.layer.n_used;
            let n_expert = spec.layer.n_expert;
            let px_ag_off = 1u64 << 20;
            let px_act_s_off = 2u64 << 20;
            let px_down_part_off = 4u64 << 20;
            let xq_shexp_off = 1u64 << 20;
            let xq_moe_off = 2u64 << 20;

            let px_ag_bytes = (heads * dim * 4) as u64;
            let px_act_s_bytes = (n_ff * 4) as u64;
            let px_down_part_bytes = (n_used * n_embd * 4) as u64;
            let xq_shexp_bytes = ((n_ff / 32) * 40) as u64;
            let xq_moe_bytes = (n_used * (n_ff / 32) * 40) as u64;

            let px_ag_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_ag_off, size: px_ag_bytes };
            let px_act_s_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_act_s_off, size: px_act_s_bytes };
            let px_down_part_slice = BufferSlice { buffer: self.px_buf.buffer, offset: px_down_part_off, size: px_down_part_bytes };
            let xq_shexp_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: xq_shexp_off, size: xq_shexp_bytes };
            let xq_moe_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: xq_moe_off, size: xq_moe_bytes };

            let mtp_prep = pool.alloc(p_mtp_prep, &[
                e_in_slice,
                h_in_slice,
                BufferSlice { buffer: static_buf.buffer, offset: spec.enorm_off, size: spec.enorm_sz },
                BufferSlice { buffer: static_buf.buffer, offset: spec.hnorm_off, size: spec.hnorm_sz },
                xq_2h_slice,
            ])?;
            let eh_gemv = pick_gemv_k(t_eh, xq_2h_slice, px_h_slice, h0_slice).ok_or_else(|| anyhow!("missing eh_proj gemv_k"))?;

            let add_norm_attn = pool.alloc(p_add_norm, &[
                h0_slice,
                d_slice,
                BufferSlice { buffer: static_buf.buffer, offset: spec.layer.attn_norm_off, size: spec.layer.attn_norm_sz },
                BufferSlice { buffer: static_buf.buffer, offset: spec.layer.sg_w_off, size: spec.layer.sg_w_sz },
                h1_slice,
                px_h_slice,
                xq_h_slice,
                sg_slice,
            ])?;

            let t_q = self.tensor(&format!("blk.{il}.attn_q.weight"))?;
            let t_k = self.tensor(&format!("blk.{il}.attn_k.weight"))?;
            let t_v = self.tensor(&format!("blk.{il}.attn_v.weight"))?;
            let t_o = self.tensor(&format!("blk.{il}.attn_output.weight"))?;
            let qg_sz = (t_q.n_rows * 4) as u64;
            let k_sz = (t_k.n_rows * 4) as u64;
            let v_sz = (t_v.n_rows * 4) as u64;
            let q_off = 0u64;
            let k_off = align256(q_off + qg_sz);
            let v_off = align256(k_off + k_sz);
            let o_off = align256(v_off + v_sz);
            let g_off = align256(o_off + (heads * dim * 4) as u64);
            let q_out_sz = (heads * dim * 4) as u64;
            let mut dev_y_max_bytes = g_off + q_out_sz;
            let q_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: q_off, size: qg_sz };
            let k_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: k_off, size: k_sz };
            let v_y_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: v_off, size: v_sz };
            let q_norm_out_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: o_off, size: q_out_sz };
            let g_out_slice = BufferSlice { buffer: self.dev_y_buf.buffer, offset: g_off, size: q_out_sz };

            let q_gemv = pick_gemv_k(t_q, xq_h_slice, px_h_slice, q_y_slice).ok_or_else(|| anyhow!("missing blk.{il}.attn_q"))?;
            let k_gemv = pick_gemv_k(t_k, xq_h_slice, px_h_slice, k_y_slice).ok_or_else(|| anyhow!("missing blk.{il}.attn_k"))?;
            let v_gemv = pick_gemv_k(t_v, xq_h_slice, px_h_slice, v_y_slice).ok_or_else(|| anyhow!("missing blk.{il}.attn_v"))?;
            let attn_needs_f32 = q_gemv.3 || k_gemv.3 || v_gemv.3;

            let xq_attn_bytes = ((t_o.n_in / 32) * 40) as u64;
            let xq_attn_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_attn_bytes };
            let out_gemv = pick_gemv_k(t_o, xq_attn_slice, px_ag_slice, d_slice).ok_or_else(|| anyhow!("missing blk.{il}.attn_output"))?;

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

            let add_norm_moe = pool.alloc(p_add_norm, &[
                h1_slice,
                d_slice,
                BufferSlice { buffer: static_buf.buffer, offset: spec.layer.post_norm_off, size: spec.layer.post_norm_sz },
                BufferSlice { buffer: static_buf.buffer, offset: spec.layer.sg_w_off, size: spec.layer.sg_w_sz },
                h0_slice,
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

            let p_vgu = self.moe_v_gu_k2.get(&t_g.ty).ok_or_else(|| anyhow!("missing moe_v_gu_k2 {}", t_g.ty))?;
            let p_vdn = self.moe_v_dn_k2.get(&t_d.ty).ok_or_else(|| anyhow!("missing moe_v_dn_k2 {}", t_d.ty))?;
            if t_u.ty != t_g.ty {
                bail!("blk.{il} gate/up quant type mismatch");
            }

            let r_sz = (n_expert * 4) as u64;
            let gs_sz = (n_ff * 4) as u64;
            let r_off = 0u64;
            let gs_off = align256(r_off + r_sz);
            let us_off = align256(gs_off + gs_sz);
            let ds_off = align256(us_off + gs_sz);
            let ds_sz = (n_embd * 4) as u64;
            dev_y_max_bytes = dev_y_max_bytes.max(ds_off + ds_sz);
            if dev_y_max_bytes > self.dev_y_buf.size {
                return Ok(false);
            }

            let y_r = BufferSlice { buffer: self.dev_y_buf.buffer, offset: r_off, size: r_sz };
            let y_gs = BufferSlice { buffer: self.dev_y_buf.buffer, offset: gs_off, size: gs_sz };
            let y_us = BufferSlice { buffer: self.dev_y_buf.buffer, offset: us_off, size: gs_sz };
            let y_ds = BufferSlice { buffer: self.dev_y_buf.buffer, offset: ds_off, size: ds_sz };

            let router_gemv = pick_gemv_k(t_r, xq_h_slice, px_h_slice, y_r).ok_or_else(|| anyhow!("missing blk.{il}.router"))?;
            let gate_s_gemv = pick_gemv_k(t_gs, xq_h_slice, px_h_slice, y_gs).ok_or_else(|| anyhow!("missing blk.{il}.gate_s"))?;
            let up_s_gemv = pick_gemv_k(t_us, xq_h_slice, px_h_slice, y_us).ok_or_else(|| anyhow!("missing blk.{il}.up_s"))?;
            let moe_needs_f32 = router_gemv.3 || gate_s_gemv.3 || up_s_gemv.3;

            let silu_s = pool.alloc(p_silu_q8, &[y_gs, y_us, px_act_s_slice, xq_shexp_slice])?;
            let down_s_gemv = pick_gemv_k(t_ds, xq_shexp_slice, px_act_s_slice, y_ds).ok_or_else(|| anyhow!("missing blk.{il}.down_s"))?;

            let moe_route = pool.alloc(p_moe_route, &[y_r, moe_meta_slice])?;
            let moe_gu = alloc_disp(p_vgu, &[
                BufferSlice { buffer: self.buffers[t_g.buffer_index].buffer, offset: 0, size: t_g.n_bytes },
                BufferSlice { buffer: self.buffers[t_u.buffer_index].buffer, offset: 0, size: t_u.n_bytes },
                xq_h_slice,
                moe_meta_slice,
                xq_moe_slice,
            ])?;
            let moe_dn = alloc_disp(p_vdn, &[
                BufferSlice { buffer: self.buffers[t_d.buffer_index].buffer, offset: 0, size: t_d.n_bytes },
                xq_moe_slice,
                moe_meta_slice,
                px_down_part_slice,
            ])?;
            let moe_reduce = pool.alloc(p_moe_reduce, &[px_down_part_slice, y_ds, sg_slice, d_slice])?;

            let shared_head_norm = pool.alloc(p_add_norm, &[
                h0_slice,
                d_slice,
                BufferSlice { buffer: static_buf.buffer, offset: spec.shared_head_norm_off, size: spec.shared_head_norm_sz },
                BufferSlice { buffer: static_buf.buffer, offset: spec.shared_head_norm_off, size: spec.shared_head_norm_sz },
                h1_slice,
                px_h_slice,
                xq_h_slice,
                sg_slice,
            ])?;

            let logits_bytes = (t_head.n_rows * 4) as u64;
            let logits_slice = BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: logits_bytes };
            let sl_logits_slice = BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: (SHORTLIST_MAX_IDS * 4) as u64 };
            let sl_ids_slice = BufferSlice { buffer: self.sm_p_buf.buffer, offset: SHORTLIST_OFFSET_BYTES, size: (SHORTLIST_MAX_IDS * 4) as u64 };
            let sl_out_slice = BufferSlice { buffer: self.sm_p_buf.buffer, offset: MTP_TOP4_OFFSET_BYTES, size: 36 };

            let shortlist_gemv = if let Some(p_sl) = self.shortlist_gemv.get(&t_head.ty) {
                Some(alloc_disp(p_sl, &[
                    BufferSlice { buffer: self.buffers[t_head.buffer_index].buffer, offset: 0, size: t_head.n_bytes },
                    xq_h_slice,
                    sl_ids_slice,
                    sl_logits_slice,
                ])?)
            } else {
                None
            };
            let shortlist_topk = pool.alloc(p_sl_topk, &[sl_logits_slice, sl_ids_slice, sl_out_slice])?;
            let full_head_gemv = pick_gemv_k(t_head, xq_h_slice, px_h_slice, logits_slice).ok_or_else(|| anyhow!("missing head gemv_k"))?;
            let argmax_full = pool.alloc(p_argmax, &[logits_slice, sl_out_slice])?;

            *cache_guard = Some(MtpGpuCache {
                _pool: pool,
                il,
                kv_stride,
                heads,
                kv_heads,
                dim,
                half_rot,
                n_embd,
                n_expert,
                n_ff,
                n_used,
                vocab: t_head.n_rows,
                enorm_off: spec.enorm_off,
                hnorm_off: spec.hnorm_off,
                shared_head_norm_off: spec.shared_head_norm_off,
                mtp_prep,
                eh_gemv,
                add_norm_attn,
                attn_needs_f32,
                q_gemv,
                k_gemv,
                v_gemv,
                prep_k,
                attn_verify,
                out_gemv,
                add_norm_moe,
                moe_needs_f32,
                router_gemv,
                gate_s_gemv,
                up_s_gemv,
                silu_s,
                down_s_gemv,
                moe_route,
                moe_gu,
                moe_dn,
                moe_reduce,
                shared_head_norm,
                head_needs_f32: full_head_gemv.3,
                shortlist_gemv,
                shortlist_topk,
                full_head_gemv,
                argmax_full,
                eh_in_px_off,
                xq_2h_off,
                xq_2h_bytes,
                xq_h_bytes,
                xq_moe_bytes,
                px_h_bytes,
                px_ag_bytes,
                px_down_part_bytes,
                dev_y_max_bytes,
                moe_meta_off,
                moe_ind_dn_off,
            });
        }

        let cache = cache_guard.as_ref().unwrap();
        if let Some(ref h40) = h40_out {
            if h40.len() != n_embd {
                bail!("mtp_draft_gpu h40_out length mismatch");
            }
        }
        let max_pairs_in_xbuf = (self.x_buf.size as usize / (2 * n_embd * 4)).max(1);
        let pair_stride_bytes = (2 * n_embd * 4) as u64;

        // Chunk catch-up tokens if needed, always running the draft token inside the final batch.
        let total_steps = catchup_n + 1;
        let mut step_idx = 0usize;
        while step_idx < total_steps {
            let chunk_end = (step_idx + max_pairs_in_xbuf).min(total_steps);
            let mut staged: Vec<f32> = Vec::with_capacity((chunk_end - step_idx) * 2 * n_embd);
            for s in step_idx..chunk_end {
                if s < catchup_n {
                    let off = s * 2 * n_embd;
                    staged.extend_from_slice(&catchup_eh[off..off + 2 * n_embd]);
                } else {
                    staged.extend_from_slice(cur_e);
                    staged.extend_from_slice(cur_h);
                }
            }
            self.x_buf.write(&staged)?;

            self.ctx.submit_one(|cb| {
                let dev = &self.ctx.device;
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
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b], &[],
                        );
                    }
                };
                let run_gemv = |disp: &(CachedDispatch, u32, u32, bool)| {
                    let ((pipe, layout, set), rows, cols, is_f32) = *disp;
                    let push = GemvKPush { rows, cols, tokens: 1 };
                    let div = if is_f32 { 4 } else { 8 };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        dev.cmd_dispatch(cb, rows.div_ceil(div), 1, 1);
                    }
                };

                for s in step_idx..chunk_end {
                    let local_i = s - step_idx;
                    let is_draft = s == catchup_n;
                    let step_pos = if is_draft { cur_pos } else { catchup_pos0 + s };

                    unsafe {
                        let copy_eh = vk::BufferCopy::default()
                            .src_offset((local_i as u64) * pair_stride_bytes)
                            .dst_offset(cache.eh_in_px_off)
                            .size(pair_stride_bytes);
                        dev.cmd_copy_buffer(cb, self.x_buf.buffer, self.px_buf.buffer, &[copy_eh]);
                        let b_eh = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.px_buf.buffer)
                            .offset(cache.eh_in_px_off)
                            .size(pair_stride_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_eh], &[],
                        );
                    }

                    let prep_push = MtpPrepPush { dim: n_embd as u32, eps };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_mtp_prep.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_mtp_prep.layout, 0, &[cache.mtp_prep], &[]);
                        dev.cmd_push_constants(cb, p_mtp_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&prep_push));
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                    bar_buf(self.xq_buf.buffer, cache.xq_2h_off, cache.xq_2h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

                    run_gemv(&cache.eh_gemv);
                    bar_buf(self.dev_hidden_buf.buffer, 0, cache.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

                    let an_flags = if cache.attn_needs_f32 { 4 } else { 0 };
                    let an_push = AddNormPush { tokens: 1, cols: n_embd as u32, eps, flags: an_flags };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[cache.add_norm_attn], &[]);
                        dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&an_push));
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                    bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    if cache.attn_needs_f32 {
                        bar_buf(self.px_buf.buffer, 0, cache.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    }

                    if is_draft {
                        run_gemv(&cache.q_gemv);
                    }
                    run_gemv(&cache.k_gemv);
                    run_gemv(&cache.v_gemv);
                    bar_buf(self.dev_y_buf.buffer, 0, cache.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

                    let mut pos03 = [0u32; 4];
                    pos03[0] = step_pos as u32;
                    let prep_k_push = AttnPrepKPush {
                        pos03,
                        pos47: [0u32; 4],
                        tokens: 1,
                        heads: cache.heads as u32,
                        kv_heads: cache.kv_heads as u32,
                        dim: cache.dim as u32,
                        kv_len: cache.kv_stride as u32,
                        prev_len: step_pos as u32,
                        half_rot: cache.half_rot as u32,
                        q_scale: 1.0,
                        eps,
                    };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.layout, 0, &[cache.prep_k], &[]);
                        dev.cmd_push_constants(cb, p_prep_k.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&prep_k_push));
                        dev.cmd_dispatch(cb, 1, (cache.heads + cache.kv_heads) as u32, 1);
                    }

                    if !is_draft {
                        let b_kv = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(kv_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE);
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &[b_kv], &[],
                            );
                        }
                        continue;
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
                        tokens: 1,
                        prev_len: cur_pos as u32,
                        kv_start: kv_start.min(cur_pos) as u32,
                        heads: cache.heads as u32,
                        kv_heads: cache.kv_heads as u32,
                        dim: cache.dim as u32,
                        kv_stride: cache.kv_stride as u32,
                        group: (cache.heads / cache.kv_heads) as u32,
                        scale: 1.0f32 / (cache.dim as f32).sqrt(),
                        anc_packed: 1,
                    };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.layout, 0, &[cache.attn_verify], &[]);
                        dev.cmd_push_constants(cb, p_attn_v.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&attn_push));
                        dev.cmd_dispatch(cb, cache.heads as u32, 1, 1);
                    }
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
                    run_gemv(&cache.out_gemv);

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
                        .offset(GPU_RES_SLOT_BYTES)
                        .size(cache.px_h_bytes);
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_d, b_h], &[],
                        );
                    }

                    let moe_an_flags = 1u32
                        | if !no_shexp { 2 } else { 0 }
                        | if cache.moe_needs_f32 { 4 } else { 0 };
                    let moe_an_push = AddNormPush { tokens: 1, cols: n_embd as u32, eps, flags: moe_an_flags };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[cache.add_norm_moe], &[]);
                        dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&moe_an_push));
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                    bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    if cache.moe_needs_f32 {
                        bar_buf(self.px_buf.buffer, 0, cache.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    }

                    run_gemv(&cache.router_gemv);
                    run_gemv(&cache.gate_s_gemv);
                    run_gemv(&cache.up_s_gemv);
                    bar_buf(self.dev_y_buf.buffer, 0, cache.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

                    let silu_push = [1u32, (cache.n_ff / 32) as u32, 0u32];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_silu_q8.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_silu_q8.layout, 0, &[cache.silu_s], &[]);
                        dev.cmd_push_constants(cb, p_silu_q8.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&silu_push));
                        dev.cmd_dispatch(cb, (cache.n_ff / 32) as u32, 1, 1);
                    }
                    let route_push = MoeRoutePush {
                        tokens: 1,
                        n_expert: cache.n_expert as u32,
                        n_used: cache.n_used as u32,
                        n_ff_tiles: (cache.n_ff as u32).div_ceil(32),
                        n_embd_tiles: (n_embd as u32).div_ceil(8),
                    };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_moe_route.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_moe_route.layout, 0, &[cache.moe_route], &[]);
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
                        .size(((cache.n_ff / 32) * 40) as u64);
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
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                            vk::DependencyFlags::empty(), &[], &[b_xs, b_meta], &[],
                        );
                    }
                    run_gemv(&cache.down_s_gemv);

                    let gu_push = MoeDnPush { rows: cache.n_ff as u32, cols: n_embd as u32, tokens: 1, total_assigns: cache.n_used as u32 };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, cache.moe_gu.0);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, cache.moe_gu.1, 0, &[cache.moe_gu.2], &[]);
                        dev.cmd_push_constants(cb, cache.moe_gu.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gu_push));
                        dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_meta_off);
                    }
                    bar_buf(self.xq_buf.buffer, 2u64 << 20, cache.xq_moe_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

                    let dn_push = MoeDnPush { rows: n_embd as u32, cols: cache.n_ff as u32, tokens: 1, total_assigns: cache.n_used as u32 };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, cache.moe_dn.0);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, cache.moe_dn.1, 0, &[cache.moe_dn.2], &[]);
                        dev.cmd_push_constants(cb, cache.moe_dn.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&dn_push));
                        dev.cmd_dispatch_indirect(cb, self.sm_s_buf.buffer, cache.moe_ind_dn_off);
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

                    let red_push = MoeReducePush { n_embd: n_embd as u32, n_used: cache.n_used as u32, no_shexp: if no_shexp { 1 } else { 0 } };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_moe_reduce.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_moe_reduce.layout, 0, &[cache.moe_reduce], &[]);
                        dev.cmd_push_constants(cb, p_moe_reduce.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&red_push));
                        dev.cmd_dispatch(cb, (n_embd as u32).div_ceil(64), 1, 1);
                    }

                    let b_dend = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_delta_buf.buffer)
                        .offset(0)
                        .size(cache.px_h_bytes);
                    let b_h0 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(0)
                        .size(cache.px_h_bytes);
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_dend, b_h0], &[],
                        );
                    }

                    let use_shortlist = cache.shortlist_gemv.is_some() && n_short > 0 && n_short <= SHORTLIST_MAX_IDS;
                    let sh_flags = 1u32 | if !use_shortlist && cache.head_needs_f32 { 4 } else { 0 };
                    let sh_push = AddNormPush { tokens: 1, cols: n_embd as u32, eps, flags: sh_flags };
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[cache.shared_head_norm], &[]);
                        dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&sh_push));
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                    bar_buf(self.xq_buf.buffer, 0, cache.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    if !use_shortlist && cache.head_needs_f32 {
                        bar_buf(self.px_buf.buffer, 0, cache.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                    }

                    if want_h40 {
                        let b_h1 = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(cache.px_h_bytes);
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(), &[], &[b_h1], &[],
                            );
                            let cp = vk::BufferCopy::default()
                                .src_offset(GPU_RES_SLOT_BYTES)
                                .dst_offset(MTP_H40_OFFSET_BYTES)
                                .size(cache.px_h_bytes);
                            dev.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.sm_p_buf.buffer, &[cp]);
                        }
                    }

                    if use_shortlist {
                        let sl_gemv = cache.shortlist_gemv.unwrap();
                        let sl_push = ShortlistGemvPush { n_short: n_short as u32, cols: n_embd as u32 };
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, sl_gemv.0);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, sl_gemv.1, 0, &[sl_gemv.2], &[]);
                            dev.cmd_push_constants(cb, sl_gemv.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&sl_push));
                            dev.cmd_dispatch(cb, (n_short as u32).div_ceil(4), 1, 1);
                        }
                        bar_buf(self.py_buf.buffer, 0, (n_short * 4) as u64, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        let topk_push = n_short as u32;
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_sl_topk.pipeline);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_sl_topk.layout, 0, &[cache.shortlist_topk], &[]);
                            dev.cmd_push_constants(cb, p_sl_topk.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&topk_push));
                            dev.cmd_dispatch(cb, 1, 1, 1);
                        }
                    } else {
                        run_gemv(&cache.full_head_gemv);
                        bar_buf(self.py_buf.buffer, 0, (cache.vocab * 4) as u64, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                        let am_push = cache.vocab as u32;
                        unsafe {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_argmax.pipeline);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_argmax.layout, 0, &[cache.argmax_full], &[]);
                            dev.cmd_push_constants(cb, p_argmax.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&am_push));
                            dev.cmd_dispatch(cb, 1, 1, 1);
                        }
                    }

                    let b_out = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.sm_p_buf.buffer)
                        .offset(MTP_TOP4_OFFSET_BYTES)
                        .size(MTP_H40_OFFSET_BYTES - MTP_TOP4_OFFSET_BYTES + cache.px_h_bytes);
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::HOST,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[b_out],
                            &[],
                        );
                    }
                }
                Ok(())
            })?;

            step_idx = chunk_end;
        }

        if let Some(h40) = h40_out {
            if want_h40 {
                self.sm_p_buf.read_at(MTP_H40_OFFSET_BYTES, h40)?;
            }
        }
        let use_shortlist = cache.shortlist_gemv.is_some() && n_short > 0 && n_short <= SHORTLIST_MAX_IDS;
        if use_shortlist {
            let mut raw = [0u32; 9];
            self.sm_p_buf.read_at(MTP_TOP4_OFFSET_BYTES, &mut raw)?;
            let p_top1 = f32::from_bits(raw[8]).clamp(0.0, 1.0);
            let l0 = f32::from_bits(raw[1]);
            for k in 0..4 {
                let lk = f32::from_bits(raw[k * 2 + 1]);
                let pk = if k == 0 { p_top1 } else { p_top1 * (lk - l0).exp() };
                top4_out[k] = (raw[k * 2] as usize, pk);
            }
        } else {
            let mut tok0 = [0u32; 1];
            self.sm_p_buf.read_at(MTP_TOP4_OFFSET_BYTES, &mut tok0)?;
            top4_out[0] = (tok0[0] as usize, 1.0);
            for k in 1..4 {
                top4_out[k] = (tok0[0] as usize, 0.0);
            }
        }
        Ok(true)
    }
}
