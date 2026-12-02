use super::*;
use crate::eagle3::Eagle3Config;
use crate::forward::kv_row_u32;
use crate::gguf::GgufFile;
use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::path::Path;

const MTP_TOP4_OFFSET_BYTES: u64 = 256;
const MTP_H40_OFFSET_BYTES: u64 = 4096;
const MTP_CHAIN_TOP4_OFFSET: u64 = 32768;
const AUX_CAPTURE_OFFSET: u64 = 65536;
const MAX_EAGLE_STORE_SLOTS: usize = 32;
const STAGE_PX_OFFSET: u64 = 16 << 20;
const FC_BATCH_OUT_OFFSET: u64 = 65536;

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
struct QuantPush {
    tokens: u32,
    x_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MtpPrepPush {
    dim: u32,
    eps: f32,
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

type CachedDispatch = (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet);

pub struct Eagle3Gpu {
    pub cfg: Eagle3Config,
    pub d2t: Vec<u32>,
    _weight_buf: Buffer,
    _static_buf: Buffer,
    _d2t_buf: Buffer,
    pub(super) aux_store_buf: Buffer,
    pub kv_buf: Buffer,
    _ids_buf: Buffer,
    _pool: crate::vk::PersistentDescriptorPool,
    embed_disp: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    pub(super) kv_stride: usize,
    half_rot: usize,
    _q_off: u64,
    k_off: u64,
    _v_off: u64,
    dev_y_max_bytes: u64,
    xq_fc_bytes: u64,
    xq_2h_bytes: u64,
    xq_h_bytes: u64,
    xq_ff_bytes: u64,
    pub(super) px_fc_bytes: u64,
    pub(super) px_h_bytes: u64,
    _px_ff_bytes: u64,
    fc_quant: vk::DescriptorSet,
    fc_gemv: (CachedDispatch, u32, u32),
    fc_batch: Option<([vk::Pipeline; 4], vk::PipelineLayout, vk::DescriptorSet, vk::DescriptorSet, u32, u32)>,
    mtp_prep: vk::DescriptorSet,
    q_gemv: (CachedDispatch, u32, u32),
    k_gemv: (CachedDispatch, u32, u32),
    v_gemv: (CachedDispatch, u32, u32),
    prep_k: vk::DescriptorSet,
    attn_verify: vk::DescriptorSet,
    attn_split: vk::DescriptorSet,
    attn_reduce: vk::DescriptorSet,
    o_gemv: (CachedDispatch, u32, u32),
    add_norm_attn: vk::DescriptorSet,
    gate_gemv: (CachedDispatch, u32, u32),
    up_gemv: (CachedDispatch, u32, u32),
    silu_set: vk::DescriptorSet,
    down_gemv: (CachedDispatch, u32, u32),
    add_norm_final: vk::DescriptorSet,
    head_gemv: (CachedDispatch, u32, u32),
    topk_set: vk::DescriptorSet,
}

impl Runtime {
    pub fn has_eagle3(&self) -> bool {
        self.eagle3.get().is_some()
    }

    pub fn has_eagle3_gpu_chain(&self) -> bool {
        self.eagle3.get().is_some_and(|e| e.embed_disp.is_some())
    }

    pub fn eagle3_aux_layers(&self) -> Option<[usize; 3]> {
        self.eagle3.get().map(|e| e.cfg.aux_layers)
    }

    pub fn load_eagle3(&self, path: &Path, max_ctx: usize) -> Result<()> {
        if self.eagle3.get().is_some() {
            return Ok(());
        }
        let file = GgufFile::open(path)?;
        let cfg = Eagle3Config::from_gguf(&file)?;
        if cfg.n_embd != self.config.n_embd as usize {
            bail!(
                "eagle3 n_embd {} != target n_embd {}",
                cfg.n_embd,
                self.config.n_embd
            );
        }

        let d2t_t = file
            .find_tensor("d2t")
            .ok_or_else(|| anyhow!("missing d2t tensor in eagle3 gguf"))?;
        let d2t_bytes = file.tensor_bytes(d2t_t);
        if d2t_bytes.len() != cfg.draft_vocab * 4 {
            bail!("unexpected d2t len {} vs {}", d2t_bytes.len(), cfg.draft_vocab * 4);
        }
        let mut d2t = Vec::with_capacity(cfg.draft_vocab);
        for chunk in d2t_bytes.chunks_exact(4) {
            d2t.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let weight_names = [
            "fc.weight",
            "midlayer.self_attn.q_proj.weight",
            "midlayer.self_attn.k_proj.weight",
            "midlayer.self_attn.v_proj.weight",
            "midlayer.self_attn.o_proj.weight",
            "midlayer.mlp.gate_proj.weight",
            "midlayer.mlp.up_proj.weight",
            "midlayer.mlp.down_proj.weight",
            "lm_head.weight",
        ];
        let mut total_w_bytes = 0u64;
        let mut w_meta: Vec<(&str, u64, u64, u32, u32, u32)> = Vec::with_capacity(weight_names.len());
        for &wname in &weight_names {
            let t = file
                .find_tensor(wname)
                .ok_or_else(|| anyhow!("missing '{wname}' in eagle3 gguf"))?;
            let off = total_w_bytes;
            total_w_bytes = (off + t.n_bytes).div_ceil(256) * 256;
            w_meta.push((wname, off, t.n_bytes, t.ty, t.n_rows() as u32, t.dims[0] as u32));
        }

        let full_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let weight_buf = Buffer::new(&self.ctx, total_w_bytes, full_usage, true)?;
        for (idx, &(wname, off, _, _, _, _)) in w_meta.iter().enumerate() {
            let _ = idx;
            let t = file.find_tensor(wname).unwrap();
            let src = file.tensor_bytes(t);
            let mut tmp = vec![0u32; src.len().div_ceil(4)];
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), tmp.as_mut_ptr() as *mut u8, src.len());
            }
            weight_buf.write_at(off, &tmp)?;
        }

        let norm_names = [
            "midlayer.input_layernorm.weight",
            "midlayer.hidden_norm.weight",
            "midlayer.post_attention_layernorm.weight",
            "norm.weight",
        ];
        let half_rot = cfg.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half_rot)
            .map(|i| {
                let exp = (2 * i) as f32 / cfg.head_dim as f32;
                cfg.rope_base.powf(-exp)
            })
            .collect();
        let mut static_f32: Vec<f32> = Vec::with_capacity(4 * cfg.n_embd + half_rot);
        for &nname in &norm_names {
            let t = file
                .find_tensor(nname)
                .ok_or_else(|| anyhow!("missing '{nname}' in eagle3 gguf"))?;
            let raw = file.tensor_bytes(t);
            if raw.len() != cfg.n_embd * 4 {
                bail!("unexpected norm size for '{nname}'");
            }
            for c in raw.chunks_exact(4) {
                static_f32.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        let rope_off = (4 * cfg.n_embd * 4) as u64;
        static_f32.extend_from_slice(&inv_freq);

        let static_bytes = (static_f32.len() * 4) as u64;
        let static_buf = Buffer::new(&self.ctx, static_bytes, full_usage, false)?;
        let d2t_bytes = (d2t.len() * 4) as u64;
        let d2t_buf = Buffer::new(&self.ctx, d2t_bytes, full_usage, false)?;
        let aux_store_buf = Buffer::new(
            &self.ctx,
            (MAX_EAGLE_STORE_SLOTS * 3 * cfg.n_embd * 4) as u64,
            full_usage,
            false,
        )?;
        self.x_buf.write(&static_f32)?;
        self.px_buf.write(&d2t)?;
        self.ctx.submit_one(|cb| {
            unsafe {
                let cp_s = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: static_bytes };
                let cp_d = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: d2t_bytes };
                self.ctx.device.cmd_copy_buffer(cb, self.x_buf.buffer, static_buf.buffer, &[cp_s]);
                self.ctx.device.cmd_copy_buffer(cb, self.px_buf.buffer, d2t_buf.buffer, &[cp_d]);
            }
            Ok(())
        })?;

        let row_u32 = kv_row_u32(cfg.head_dim);
        let kv_stride = max_ctx.max(256);
        let head_kv_bytes = (cfg.n_head_kv * kv_stride * row_u32 * 4) as u64;
        let kv_buf = Buffer::new(&self.ctx, 2 * head_kv_bytes, full_usage, false)?;

        let ids: Vec<u32> = (0..cfg.draft_vocab as u32).collect();
        let ids_bytes = (ids.len() * 4) as u64;
        let ids_buf = Buffer::new(&self.ctx, ids_bytes, full_usage, true)?;
        ids_buf.write(&ids)?;

        let (
            Some(p_quant),
            Some(p_mtp_prep),
            Some(p_prep_k),
            Some(p_attn_v),
            Some(p_attn_split),
            Some(p_attn_reduce),
            Some(p_add_norm),
            Some(p_silu_q8),
            Some(p_sl_topk),
        ) = (
            self.quantize_x_q8_1.get(),
            self.mtp_prep.get(),
            self.eagle_prep_k.get(),
            self.eagle_verify.get(),
            self.attn_verify_q8_split.get(),
            self.eagle_verify_reduce.get(),
            self.add_rmsnorm_q8_1.get(),
            self.silu_mul_q8_1.get(),
            self.shortlist_topk_p1.get(),
        ) else {
            bail!("missing required GPU pipelines for EAGLE-3");
        };

        let pool = crate::vk::PersistentDescriptorPool::new(&self.ctx, 128, 1024)?;
        let alloc_gemv = |idx: usize, xq_slice: BufferSlice, y_slice: BufferSlice| -> Result<(CachedDispatch, u32, u32)> {
            let (_, off, n_bytes, ty, rows, cols) = w_meta[idx];
            let p = self
                .gemv_k_q8_k1
                .get(&ty)
                .ok_or_else(|| anyhow!("missing gemv_k_k2 for ty {ty}"))?;
            let set = pool.alloc(p, &[
                BufferSlice { buffer: weight_buf.buffer, offset: off, size: n_bytes },
                xq_slice,
                y_slice,
            ])?;
            Ok(((p.pipeline, p.layout, set), rows, cols))
        };

        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let q_sz = (cfg.n_head * cfg.head_dim * 4) as u64;
        let kv_sz = (cfg.n_head_kv * cfg.head_dim * 4) as u64;
        let q_off = 0u64;
        let k_off = q_off + q_sz;
        let v_off = k_off + kv_sz;
        let g_sz = (n_ff * 4) as u64;
        let g_off = 0u64;
        let u_off = g_off + g_sz;
        let dev_y_max_bytes = (v_off + kv_sz).max(u_off + g_sz);

        let xq_fc_bytes = ((3 * n_embd / 32) * 40) as u64;
        let xq_2h_bytes = ((2 * n_embd / 32) * 40) as u64;
        let xq_h_bytes = ((n_embd / 32) * 40) as u64;
        let xq_ff_bytes = ((n_ff / 32) * 40) as u64;
        let px_fc_bytes = (3 * n_embd * 4) as u64;
        let px_h_bytes = (n_embd * 4) as u64;
        let px_ff_bytes = (n_ff * 4) as u64;

        let xq_fc_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_fc_bytes };
        let xq_2h_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_2h_bytes };
        let xq_h_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_h_bytes };
        let xq_ff_slice = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_ff_bytes };

        let h0_slice = BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: 0, size: px_h_bytes };
        let h1_slice = BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: GPU_RES_SLOT_BYTES, size: px_h_bytes };
        let d_slice = BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: px_h_bytes };
        let px_fc_slice = BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: px_fc_bytes };
        let px_h_slice = BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: px_h_bytes };
        let px_act_slice = BufferSlice { buffer: self.px_buf.buffer, offset: 2u64 << 20, size: px_ff_bytes };
        let sg_slice = BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: 256 };

        let y_q = BufferSlice { buffer: self.dev_y_buf.buffer, offset: q_off, size: q_sz };
        let y_k = BufferSlice { buffer: self.dev_y_buf.buffer, offset: k_off, size: kv_sz };
        let y_v = BufferSlice { buffer: self.dev_y_buf.buffer, offset: v_off, size: kv_sz };
        let y_g = BufferSlice { buffer: self.dev_y_buf.buffer, offset: g_off, size: g_sz };
        let y_u = BufferSlice { buffer: self.dev_y_buf.buffer, offset: u_off, size: g_sz };

        let fc_quant = pool.alloc(p_quant, &[px_fc_slice, xq_fc_slice])?;
        let fc_gemv = alloc_gemv(0, xq_fc_slice, h0_slice)?;
        let fc_batch = (|| {
            let (_, off, n_bytes, ty, rows, cols) = w_meta[0];
            let p2 = self.gemv_k_q8_k2.get(&ty)?;
            let p3 = self.gemv_k_q8_k3.get(&ty)?;
            let p4 = self.gemv_k_q8_k4.get(&ty)?;
            let p5 = self.gemv_k_q8.get(&ty)?;
            let px_fc_k5 = BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: 5 * px_fc_bytes };
            let xq_fc_k5 = BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: 5 * xq_fc_bytes };
            let fc_out_k5 = BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: FC_BATCH_OUT_OFFSET, size: 5 * px_h_bytes };
            let qset = pool.alloc(p_quant, &[px_fc_k5, xq_fc_k5]).ok()?;
            let gset = pool.alloc(p5, &[
                BufferSlice { buffer: weight_buf.buffer, offset: off, size: n_bytes },
                xq_fc_k5,
                fc_out_k5,
            ]).ok()?;
            Some(([p2.pipeline, p3.pipeline, p4.pipeline, p5.pipeline], p5.layout, qset, gset, rows, cols))
        })();

        let in_ln_slice = BufferSlice { buffer: static_buf.buffer, offset: 0, size: px_h_bytes };
        let hid_ln_slice = BufferSlice { buffer: static_buf.buffer, offset: px_h_bytes, size: px_h_bytes };
        let post_ln_slice = BufferSlice { buffer: static_buf.buffer, offset: 2 * px_h_bytes, size: px_h_bytes };
        let norm_slice = BufferSlice { buffer: static_buf.buffer, offset: 3 * px_h_bytes, size: px_h_bytes };
        let rope_slice = BufferSlice { buffer: static_buf.buffer, offset: rope_off, size: (half_rot * 4) as u64 };

        let mtp_prep = pool.alloc(p_mtp_prep, &[h1_slice, h0_slice, in_ln_slice, hid_ln_slice, xq_2h_slice])?;
        let q_gemv = alloc_gemv(1, xq_2h_slice, y_q)?;
        let k_gemv = alloc_gemv(2, xq_2h_slice, y_k)?;
        let v_gemv = alloc_gemv(3, xq_2h_slice, y_v)?;

        let aq_slice = BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: q_sz };
        let ag_slice = BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: q_sz };
        let ao_slice = BufferSlice { buffer: self.attn_o_buf.buffer, offset: 0, size: q_sz };
        let kc_slice = BufferSlice { buffer: kv_buf.buffer, offset: 0, size: head_kv_bytes };
        let vc_slice = BufferSlice { buffer: kv_buf.buffer, offset: head_kv_bytes, size: head_kv_bytes };

        let prep_k = pool.alloc(p_prep_k, &[
            y_q, y_k, y_v, in_ln_slice, in_ln_slice, rope_slice, aq_slice, ag_slice, kc_slice, vc_slice,
        ])?;
        let attn_verify = pool.alloc(p_attn_v, &[
            aq_slice, kc_slice, vc_slice, ag_slice, ao_slice, xq_2h_slice,
        ])?;
        let split_slice = BufferSlice {
            buffer: self.attn_split_buf.buffer,
            offset: 0,
            size: self.attn_split_buf.size,
        };
        let attn_split = pool.alloc(p_attn_split, &[
            aq_slice, kc_slice, vc_slice, split_slice,
        ])?;
        let attn_reduce = pool.alloc(p_attn_reduce, &[
            split_slice, ag_slice, ao_slice, xq_2h_slice,
        ])?;
        let o_gemv = alloc_gemv(4, xq_2h_slice, d_slice)?;

        let add_norm_attn = pool.alloc(p_add_norm, &[
            h0_slice, d_slice, post_ln_slice, post_ln_slice, h0_slice, px_h_slice, xq_h_slice, sg_slice,
        ])?;
        let gate_gemv = alloc_gemv(5, xq_h_slice, y_g)?;
        let up_gemv = alloc_gemv(6, xq_h_slice, y_u)?;
        let silu_set = pool.alloc(p_silu_q8, &[y_g, y_u, px_act_slice, xq_ff_slice])?;
        let down_gemv = alloc_gemv(7, xq_ff_slice, d_slice)?;
        let add_norm_final = pool.alloc(p_add_norm, &[
            h0_slice, d_slice, norm_slice, norm_slice, h1_slice, px_h_slice, xq_h_slice, sg_slice,
        ])?;

        let logits_bytes = (cfg.draft_vocab * 4) as u64;
        let logits_slice = BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: logits_bytes };
        let ids_slice = BufferSlice { buffer: ids_buf.buffer, offset: 0, size: ids_bytes };
        let topk_out_slice = BufferSlice { buffer: self.sm_p_buf.buffer, offset: MTP_TOP4_OFFSET_BYTES, size: 3584 };
        let head_gemv = alloc_gemv(8, xq_h_slice, logits_slice)?;
        let topk_set = pool.alloc(p_sl_topk, &[logits_slice, ids_slice, topk_out_slice])?;
        let embed_disp = if n_embd % 256 == 0 {
            self.tensor("token_embd.weight").ok().and_then(|t_emb| {
                let p_emb = self.embed_dequant.get(&t_emb.ty)?;
                let chain_top4_slice = BufferSlice {
                    buffer: self.sm_p_buf.buffer,
                    offset: MTP_CHAIN_TOP4_OFFSET,
                    size: 512,
                };
                let d2t_slice = BufferSlice { buffer: d2t_buf.buffer, offset: 0, size: d2t_bytes };
                let set = pool.alloc(p_emb, &[
                    BufferSlice { buffer: self.buffers[t_emb.buffer_index].buffer, offset: 0, size: t_emb.n_bytes },
                    chain_top4_slice,
                    d2t_slice,
                    h1_slice,
                ]).ok()?;
                Some((p_emb.pipeline, p_emb.layout, set))
            })
        } else {
            None
        };

        let _ = self.eagle3.set(Eagle3Gpu {
            cfg,
            d2t,
            _weight_buf: weight_buf,
            _static_buf: static_buf,
            _d2t_buf: d2t_buf,
            aux_store_buf,
            kv_buf,
            _ids_buf: ids_buf,
            _pool: pool,
            embed_disp,
            kv_stride,
            half_rot,
            _q_off: q_off,
            k_off,
            _v_off: v_off,
            dev_y_max_bytes,
            xq_fc_bytes,
            xq_2h_bytes,
            xq_h_bytes,
            xq_ff_bytes,
            px_fc_bytes,
            px_h_bytes,
            _px_ff_bytes: px_ff_bytes,
            fc_quant,
            fc_gemv,
            fc_batch,
            mtp_prep,
            q_gemv,
            k_gemv,
            v_gemv,
            prep_k,
            attn_verify,
            attn_split,
            attn_reduce,
            o_gemv,
            add_norm_attn,
            gate_gemv,
            up_gemv,
            silu_set,
            down_gemv,
            add_norm_final,
            head_gemv,
            topk_set,
        });
        eprintln!("eagle3: loaded drafter ({:.1} MiB weights)", total_w_bytes as f64 / (1024.0 * 1024.0));
        Ok(())
    }

    fn decode_top4_record(e3: &Eagle3Gpu, raw: &[u32], out: &mut [(usize, f32); 4]) {
        let p_top1 = f32::from_bits(raw[8]).clamp(0.0, 1.0);
        let l0 = f32::from_bits(raw[1]);
        for k in 0..4 {
            let draft_id = (raw[k * 2] as usize).min(e3.d2t.len() - 1);
            let target_id = e3.d2t[draft_id] as usize;
            let lk = f32::from_bits(raw[k * 2 + 1]);
            let pk = if k == 0 { p_top1 } else { p_top1 * (lk - l0).exp() };
            out[k] = (target_id, pk);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_eagle3_step(
        &self,
        cb: vk::CommandBuffer,
        e3: &Eagle3Gpu,
        step_pos: usize,
        kv_start: usize,
        is_draft: bool,
        is_3x: bool,
        p_quant: &Pipeline,
        p_mtp_prep: &Pipeline,
        p_prep_k: &Pipeline,
        p_attn_v: &Pipeline,
        p_add_norm: &Pipeline,
        p_silu: &Pipeline,
        p_topk_p1: &Pipeline,
        p_topk_p2: &Pipeline,
    ) {
        let dev = &self.ctx.device;
        let n_embd = e3.cfg.n_embd;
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
        let run_gemv = |disp: &(CachedDispatch, u32, u32)| {
            let ((pipe, layout, set), rows, cols) = *disp;
            let push = GemvKPush { rows, cols, tokens: 1 };
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                dev.cmd_dispatch(cb, rows.div_ceil(8), 1, 1);
            }
        };

        if is_3x {
            let qpush = QuantPush { tokens: 1, x_blocks: (3 * n_embd / 32) as u32 };
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_quant.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_quant.layout, 0, &[e3.fc_quant], &[]);
                dev.cmd_push_constants(cb, p_quant.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&qpush));
                dev.cmd_dispatch(cb, qpush.x_blocks, 1, 1);
            }
            bar_buf(self.xq_buf.buffer, 0, e3.xq_fc_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
            run_gemv(&e3.fc_gemv);
            bar_buf(self.dev_hidden_buf.buffer, 0, e3.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
        }

        let mp_push = MtpPrepPush { dim: n_embd as u32, eps: e3.cfg.rms_eps };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_mtp_prep.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_mtp_prep.layout, 0, &[e3.mtp_prep], &[]);
            dev.cmd_push_constants(cb, p_mtp_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&mp_push));
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
        bar_buf(self.xq_buf.buffer, 0, e3.xq_2h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        if is_draft {
            run_gemv(&e3.q_gemv);
        }
        run_gemv(&e3.k_gemv);
        run_gemv(&e3.v_gemv);
        bar_buf(self.dev_y_buf.buffer, 0, e3.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        let mut pos03 = [0u32; 4];
        pos03[0] = step_pos as u32;
        let pk_push = AttnPrepKPush {
            pos03,
            pos47: [0u32; 4],
            tokens: 1,
            heads: e3.cfg.n_head as u32,
            kv_heads: e3.cfg.n_head_kv as u32,
            dim: e3.cfg.head_dim as u32,
            kv_len: e3.kv_stride as u32,
            prev_len: step_pos as u32,
            half_rot: e3.half_rot as u32,
            q_scale: 1.0,
            eps: e3.cfg.rms_eps,
        };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_prep_k.layout, 0, &[e3.prep_k], &[]);
            dev.cmd_push_constants(cb, p_prep_k.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pk_push));
            dev.cmd_dispatch(cb, 1, (e3.cfg.n_head + e3.cfg.n_head_kv) as u32, 1);
        }

        if !is_draft {
            bar_buf(e3.kv_buf.buffer, 0, vk::WHOLE_SIZE, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            return;
        }

        let b_kv = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(e3.kv_buf.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let b_aq = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.attn_q_buf.buffer)
            .offset(0)
            .size(e3.k_off);
        unsafe {
            dev.cmd_pipeline_barrier(
                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(), &[], &[b_kv, b_aq], &[],
            );
        }

        let kv_start_clamped = kv_start.min(step_pos);
        let eff_len = step_pos.saturating_sub(kv_start_clamped);
        let av_push = AttnVerifyPush {
            tokens: 1,
            prev_len: step_pos as u32,
            kv_start: kv_start_clamped as u32,
            heads: e3.cfg.n_head as u32,
            kv_heads: e3.cfg.n_head_kv as u32,
            dim: e3.cfg.head_dim as u32,
            kv_stride: e3.kv_stride as u32,
            group: (e3.cfg.n_head / e3.cfg.n_head_kv) as u32,
            scale: 1.0 / (e3.cfg.head_dim as f32).sqrt(),
            anc_packed: 1 | 0x8000_0000u32,
        };
        if eff_len >= 256 {
            if let (Some(p_split), Some(p_red)) = (self.attn_verify_q8_split.get(), self.eagle_verify_reduce.get()) {
                #[repr(C)]
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                struct AttnReducePush {
                    tokens: u32,
                    num_splits: u32,
                    heads: u32,
                    dim: u32,
                    anc_packed: u32,
                }
                let num_splits = ((eff_len / 256).clamp(3, 15).div_ceil(3) * 3) as u32;
                let red_push = AttnReducePush {
                    tokens: 1,
                    num_splits,
                    heads: e3.cfg.n_head as u32,
                    dim: e3.cfg.head_dim as u32,
                    anc_packed: av_push.anc_packed,
                };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_split.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_split.layout, 0, &[e3.attn_split], &[]);
                    dev.cmd_push_constants(cb, p_split.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&av_push));
                    dev.cmd_dispatch(cb, e3.cfg.n_head as u32, num_splits, 1);
                }
                bar_buf(self.attn_split_buf.buffer, 0, self.attn_split_buf.size, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_red.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_red.layout, 0, &[e3.attn_reduce], &[]);
                    dev.cmd_push_constants(cb, p_red.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&red_push));
                    dev.cmd_dispatch(cb, e3.cfg.n_head as u32, 1, 1);
                }
            } else {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.layout, 0, &[e3.attn_verify], &[]);
                    dev.cmd_push_constants(cb, p_attn_v.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&av_push));
                    dev.cmd_dispatch(cb, e3.cfg.n_head as u32, 1, 1);
                }
            }
        } else {
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_attn_v.layout, 0, &[e3.attn_verify], &[]);
                dev.cmd_push_constants(cb, p_attn_v.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&av_push));
                dev.cmd_dispatch(cb, e3.cfg.n_head as u32, 1, 1);
            }
        }
        bar_buf(self.xq_buf.buffer, 0, e3.xq_2h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        run_gemv(&e3.o_gemv);
        bar_buf(self.dev_delta_buf.buffer, 0, e3.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        let an_push = AddNormPush { tokens: 1, cols: n_embd as u32, eps: e3.cfg.rms_eps, flags: 1 };
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[e3.add_norm_attn], &[]);
            dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&an_push));
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
        let b_xq_a = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.xq_buf.buffer)
            .offset(0)
            .size(e3.xq_h_bytes);
        let b_h0_a = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.dev_hidden_buf.buffer)
            .offset(0)
            .size(e3.px_h_bytes);
        unsafe {
            dev.cmd_pipeline_barrier(
                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(), &[], &[b_xq_a, b_h0_a], &[],
            );
        }

        run_gemv(&e3.gate_gemv);
        run_gemv(&e3.up_gemv);
        bar_buf(self.dev_y_buf.buffer, 0, e3.dev_y_max_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        let silu_push = [1u32, (e3.cfg.n_ff / 32) as u32, 0u32];
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_silu.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_silu.layout, 0, &[e3.silu_set], &[]);
            dev.cmd_push_constants(cb, p_silu.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&silu_push));
            dev.cmd_dispatch(cb, (e3.cfg.n_ff / 32) as u32, 1, 1);
        }
        bar_buf(self.xq_buf.buffer, 0, e3.xq_ff_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        run_gemv(&e3.down_gemv);
        bar_buf(self.dev_delta_buf.buffer, 0, e3.px_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_add_norm.layout, 0, &[e3.add_norm_final], &[]);
            dev.cmd_push_constants(cb, p_add_norm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&an_push));
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
        bar_buf(self.xq_buf.buffer, 0, e3.xq_h_bytes, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        run_gemv(&e3.head_gemv);
        bar_buf(self.py_buf.buffer, 0, (e3.cfg.draft_vocab * 4) as u64, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);

        let topk_push = e3.cfg.draft_vocab as u32;
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_topk_p1.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_topk_p1.layout, 0, &[e3.topk_set], &[]);
            dev.cmd_push_constants(cb, p_topk_p1.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&topk_push));
            dev.cmd_dispatch(cb, 64, 1, 1);
        }
        bar_buf(self.sm_p_buf.buffer, MTP_TOP4_OFFSET_BYTES, 3584, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_topk_p2.pipeline);
            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_topk_p2.layout, 0, &[e3.topk_set], &[]);
            dev.cmd_push_constants(cb, p_topk_p2.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&topk_push));
            dev.cmd_dispatch(cb, 1, 1, 1);
        }
    }

    pub fn flush_eagle3_aux_gpu(&self, ops: &[(usize, usize, usize)]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let Some(e3) = self.eagle3.get() else {
            return Ok(());
        };
        let px_h = e3.px_h_bytes;
        let px_fc = e3.px_fc_bytes;
        self.ctx.submit_one(|cb| {
            let mut regions = Vec::with_capacity(ops.len() * 3);
            for &(dst_slot, verify_k, verify_node) in ops {
                if dst_slot >= MAX_EAGLE_STORE_SLOTS {
                    bail!("eagle3 store slot {dst_slot} out of range");
                }
                for s in 0..3 {
                    let src_offset = AUX_CAPTURE_OFFSET + ((s * verify_k + verify_node) as u64) * px_h;
                    let dst_offset = (dst_slot as u64) * px_fc + (s as u64) * px_h;
                    regions.push(vk::BufferCopy { src_offset, dst_offset, size: px_h });
                }
            }
            unsafe {
                self.ctx.device.cmd_copy_buffer(cb, self.sm_p_buf.buffer, e3.aux_store_buf.buffer, &regions);
            }
            Ok(())
        })
    }

    pub fn read_eagle3_step_h1(&self, step_idx: usize, out: &mut [f32]) -> Result<()> {
        let Some(e3) = self.eagle3.get() else {
            bail!("eagle3 not loaded");
        };
        self.sm_p_buf.read_at(MTP_H40_OFFSET_BYTES + (step_idx as u64) * e3.px_h_bytes, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_draft_chain_gpu(
        &self,
        catchup_f32: &[f32],
        catchup_gpu: &[(usize, crate::backend::EagleAuxRef)],
        catchup_pos0: usize,
        cur_tok: usize,
        cur_aux_f32: &[f32],
        cur_aux_gpu: Option<crate::backend::EagleAuxRef>,
        cur_pos: usize,
        kv_start: usize,
        n_steps: usize,
        top4s_out: &mut [[(usize, f32); 4]],
    ) -> Result<bool> {
        let Some(e3) = self.eagle3.get() else {
            return Ok(false);
        };
        let Some((e_pipe, e_lay, e_set)) = e3.embed_disp else {
            return Ok(false);
        };
        let n_embd = e3.cfg.n_embd;
        let stride_catchup = 4 * n_embd;
        if n_steps == 0 || n_steps > 4 || top4s_out.len() != n_steps || cur_pos + n_steps > e3.kv_stride {
            return Ok(false);
        }
        if !catchup_f32.is_empty() && (!catchup_gpu.is_empty() || !catchup_f32.len().is_multiple_of(stride_catchup)) {
            bail!("eagle3_draft_chain_gpu invalid catchup input");
        }
        let use_f32_init = !cur_aux_f32.is_empty();
        if use_f32_init {
            if cur_aux_f32.len() != 3 * n_embd || cur_aux_gpu.is_some() {
                bail!("eagle3_draft_chain_gpu invalid cur_aux_f32");
            }
        } else if cur_aux_gpu.is_none() {
            return Ok(false);
        }

        let (Some(p_quant), Some(p_mtp_prep), Some(p_prep_k), Some(p_attn_v), Some(p_add_norm), Some(p_silu), Some(p_topk_p1), Some(p_topk_p2)) = (
            self.quantize_x_q8_1.get(),
            self.mtp_prep.get(),
            self.eagle_prep_k.get(),
            self.eagle_verify.get(),
            self.add_rmsnorm_q8_1.get(),
            self.silu_mul_q8_1.get(),
            self.shortlist_topk_p1.get(),
            self.shortlist_topk_p2.get(),
        ) else {
            return Ok(false);
        };

        let f32_catchup_n = catchup_f32.len() / stride_catchup;
        if f32_catchup_n > 0 || use_f32_init {
            let need_stage = ((catchup_f32.len() + cur_aux_f32.len()) * 4) as u64;
            if STAGE_PX_OFFSET + need_stage > self.px_buf.size {
                return Ok(false);
            }
            let mut staged = Vec::with_capacity(catchup_f32.len() + cur_aux_f32.len());
            staged.extend_from_slice(catchup_f32);
            staged.extend_from_slice(cur_aux_f32);
            self.px_buf.write_at(STAGE_PX_OFFSET, &staged)?;
        }

        self.ctx.submit_one(|cb| {
            let dev = &self.ctx.device;
            let bar_prev_compute_before_load = || unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[],
                );
            };
            let copy_aux_to_px0 = |aux_ref: crate::backend::EagleAuxRef| unsafe {
                match aux_ref {
                    crate::backend::EagleAuxRef::Store(slot) => {
                        let cp = vk::BufferCopy {
                            src_offset: (slot as u64) * e3.px_fc_bytes,
                            dst_offset: 0,
                            size: e3.px_fc_bytes,
                        };
                        dev.cmd_copy_buffer(cb, e3.aux_store_buf.buffer, self.px_buf.buffer, &[cp]);
                    }
                    crate::backend::EagleAuxRef::Verify { k, node } => {
                        let regions = [
                            vk::BufferCopy {
                                src_offset: AUX_CAPTURE_OFFSET + (node as u64) * e3.px_h_bytes,
                                dst_offset: 0,
                                size: e3.px_h_bytes,
                            },
                            vk::BufferCopy {
                                src_offset: AUX_CAPTURE_OFFSET + ((k + node) as u64) * e3.px_h_bytes,
                                dst_offset: e3.px_h_bytes,
                                size: e3.px_h_bytes,
                            },
                            vk::BufferCopy {
                                src_offset: AUX_CAPTURE_OFFSET + ((2 * k + node) as u64) * e3.px_h_bytes,
                                dst_offset: 2 * e3.px_h_bytes,
                                size: e3.px_h_bytes,
                            },
                        ];
                        dev.cmd_copy_buffer(cb, self.sm_p_buf.buffer, self.px_buf.buffer, &regions);
                    }
                }
            };
            let dispatch_embed = |tok_opt: Option<usize>, indirect_step: u32| {
                let push = EmbedPush {
                    cols: n_embd as u32,
                    out_off4: 0,
                    indirect_mask: if tok_opt.is_none() { 1 } else { 0 },
                    top4_word_off: indirect_step * 16,
                    toks: [tok_opt.unwrap_or(0) as u32, 0, 0, 0, 0],
                };
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, e_pipe);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, e_lay, 0, &[e_set], &[]);
                    dev.cmd_push_constants(cb, e_lay, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    dev.cmd_dispatch(cb, (n_embd / 256) as u32, 1, 1);
                }
            };
            let bar_px0_and_e = |e_from_compute: bool| unsafe {
                let b_px = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.px_buf.buffer)
                    .offset(0)
                    .size(e3.px_fc_bytes);
                let b_e = vk::BufferMemoryBarrier::default()
                    .src_access_mask(if e_from_compute { vk::AccessFlags::SHADER_WRITE } else { vk::AccessFlags::TRANSFER_WRITE })
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_hidden_buf.buffer)
                    .offset(GPU_RES_SLOT_BYTES)
                    .size(e3.px_h_bytes);
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER | if e_from_compute { vk::PipelineStageFlags::COMPUTE_SHADER } else { vk::PipelineStageFlags::empty() },
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[b_px, b_e],
                    &[],
                );
            };

            let mut did_step = false;
            let total_in = f32_catchup_n + catchup_gpu.len() + 1;
            let use_batched_fc = total_in >= 2 && total_in <= 5 && e3.fc_batch.is_some();
            if use_batched_fc {
                let (pipes, fc_lay, fc_qset, fc_gset, fc_rows, fc_cols) = e3.fc_batch.unwrap();
                let copy_aux_to_px_at = |aux_ref: crate::backend::EagleAuxRef, dst_off: u64| unsafe {
                    match aux_ref {
                        crate::backend::EagleAuxRef::Store(slot) => {
                            let cp = vk::BufferCopy {
                                src_offset: (slot as u64) * e3.px_fc_bytes,
                                dst_offset: dst_off,
                                size: e3.px_fc_bytes,
                            };
                            dev.cmd_copy_buffer(cb, e3.aux_store_buf.buffer, self.px_buf.buffer, &[cp]);
                        }
                        crate::backend::EagleAuxRef::Verify { k, node } => {
                            let regions = [
                                vk::BufferCopy {
                                    src_offset: AUX_CAPTURE_OFFSET + (node as u64) * e3.px_h_bytes,
                                    dst_offset: dst_off,
                                    size: e3.px_h_bytes,
                                },
                                vk::BufferCopy {
                                    src_offset: AUX_CAPTURE_OFFSET + ((k + node) as u64) * e3.px_h_bytes,
                                    dst_offset: dst_off + e3.px_h_bytes,
                                    size: e3.px_h_bytes,
                                },
                                vk::BufferCopy {
                                    src_offset: AUX_CAPTURE_OFFSET + ((2 * k + node) as u64) * e3.px_h_bytes,
                                    dst_offset: dst_off + 2 * e3.px_h_bytes,
                                    size: e3.px_h_bytes,
                                },
                            ];
                            dev.cmd_copy_buffer(cb, self.sm_p_buf.buffer, self.px_buf.buffer, &regions);
                        }
                    }
                };
                let mut stage_off = STAGE_PX_OFFSET;
                let mut dst_i = 0u64;
                for _ in 0..f32_catchup_n {
                    let h_off = stage_off + e3.px_h_bytes;
                    stage_off = h_off + e3.px_fc_bytes;
                    unsafe {
                        dev.cmd_copy_buffer(
                            cb,
                            self.px_buf.buffer,
                            self.px_buf.buffer,
                            &[vk::BufferCopy { src_offset: h_off, dst_offset: dst_i * e3.px_fc_bytes, size: e3.px_fc_bytes }],
                        );
                    }
                    dst_i += 1;
                }
                for &(_, aux_ref) in catchup_gpu {
                    copy_aux_to_px_at(aux_ref, dst_i * e3.px_fc_bytes);
                    dst_i += 1;
                }
                if use_f32_init {
                    unsafe {
                        dev.cmd_copy_buffer(
                            cb,
                            self.px_buf.buffer,
                            self.px_buf.buffer,
                            &[vk::BufferCopy { src_offset: stage_off, dst_offset: dst_i * e3.px_fc_bytes, size: e3.px_fc_bytes }],
                        );
                    }
                } else {
                    copy_aux_to_px_at(cur_aux_gpu.unwrap(), dst_i * e3.px_fc_bytes);
                }
                let ku = total_in as u32;
                let xb = (3 * n_embd / 32) as u32;
                let qpush = QuantPush { tokens: ku, x_blocks: xb };
                let fc_push = GemvKPush { rows: fc_rows, cols: fc_cols, tokens: ku };
                unsafe {
                    let b_px_all = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.px_buf.buffer)
                        .offset(0)
                        .size((total_in as u64) * e3.px_fc_bytes);
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_px_all], &[],
                    );
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_quant.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p_quant.layout, 0, &[fc_qset], &[]);
                    dev.cmd_push_constants(cb, p_quant.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&qpush));
                    dev.cmd_dispatch(cb, xb, ku.div_ceil(8), 1);

                    let b_xq_all = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.xq_buf.buffer)
                        .offset(0)
                        .size((total_in as u64) * e3.xq_fc_bytes);
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_xq_all], &[],
                    );
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipes[total_in - 2]);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fc_lay, 0, &[fc_gset], &[]);
                    dev.cmd_push_constants(cb, fc_lay, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&fc_push));
                    dev.cmd_dispatch(cb, fc_rows.div_ceil(8), 1, 1);

                    let b_fc_done = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(FC_BATCH_OUT_OFFSET)
                        .size((total_in as u64) * e3.px_h_bytes);
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(), &[], &[b_fc_done], &[],
                    );
                }

                let mut fc_i = 0u64;
                let mut e_stage_off = STAGE_PX_OFFSET;
                for s in 0..f32_catchup_n {
                    if did_step {
                        bar_prev_compute_before_load();
                    }
                    let e_off = e_stage_off;
                    e_stage_off = e_off + e3.px_h_bytes + e3.px_fc_bytes;
                    unsafe {
                        dev.cmd_copy_buffer(
                            cb,
                            self.px_buf.buffer,
                            self.dev_hidden_buf.buffer,
                            &[vk::BufferCopy { src_offset: e_off, dst_offset: GPU_RES_SLOT_BYTES, size: e3.px_h_bytes }],
                        );
                        dev.cmd_copy_buffer(
                            cb,
                            self.dev_hidden_buf.buffer,
                            self.dev_hidden_buf.buffer,
                            &[vk::BufferCopy { src_offset: FC_BATCH_OUT_OFFSET + fc_i * e3.px_h_bytes, dst_offset: 0, size: e3.px_h_bytes }],
                        );
                        let b_h0 = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(0)
                            .size(e3.px_h_bytes);
                        let b_e = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_h0, b_e], &[],
                        );
                    }
                    self.record_eagle3_step(cb, e3, catchup_pos0 + s, kv_start, false, false, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
                    did_step = true;
                    fc_i += 1;
                }
                for (s, &(tok_id, _)) in catchup_gpu.iter().enumerate() {
                    if did_step {
                        bar_prev_compute_before_load();
                    }
                    unsafe {
                        dev.cmd_copy_buffer(
                            cb,
                            self.dev_hidden_buf.buffer,
                            self.dev_hidden_buf.buffer,
                            &[vk::BufferCopy { src_offset: FC_BATCH_OUT_OFFSET + fc_i * e3.px_h_bytes, dst_offset: 0, size: e3.px_h_bytes }],
                        );
                    }
                    dispatch_embed(Some(tok_id), 0);
                    unsafe {
                        let b_h0 = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(0)
                            .size(e3.px_h_bytes);
                        let b_e = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_h0, b_e], &[],
                        );
                    }
                    self.record_eagle3_step(cb, e3, catchup_pos0 + f32_catchup_n + s, kv_start, false, false, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
                    did_step = true;
                    fc_i += 1;
                }
                if did_step {
                    bar_prev_compute_before_load();
                }
                unsafe {
                    dev.cmd_copy_buffer(
                        cb,
                        self.dev_hidden_buf.buffer,
                        self.dev_hidden_buf.buffer,
                        &[vk::BufferCopy { src_offset: FC_BATCH_OUT_OFFSET + fc_i * e3.px_h_bytes, dst_offset: 0, size: e3.px_h_bytes }],
                    );
                }
                dispatch_embed(Some(cur_tok), 0);
                unsafe {
                    let b_h0 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(0)
                        .size(e3.px_h_bytes);
                    let b_e = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(GPU_RES_SLOT_BYTES)
                        .size(e3.px_h_bytes);
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_h0, b_e], &[],
                    );
                }
                self.record_eagle3_step(cb, e3, cur_pos, kv_start, true, false, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
            } else {
                let mut stage_off = STAGE_PX_OFFSET;
                for s in 0..f32_catchup_n {
                    if did_step {
                        bar_prev_compute_before_load();
                    }
                    let e_off = stage_off;
                    let h_off = e_off + e3.px_h_bytes;
                    stage_off = h_off + e3.px_fc_bytes;
                    unsafe {
                        dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.dev_hidden_buf.buffer, &[vk::BufferCopy { src_offset: e_off, dst_offset: GPU_RES_SLOT_BYTES, size: e3.px_h_bytes }]);
                        dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.px_buf.buffer, &[vk::BufferCopy { src_offset: h_off, dst_offset: 0, size: e3.px_fc_bytes }]);
                    }
                    bar_px0_and_e(false);
                    self.record_eagle3_step(cb, e3, catchup_pos0 + s, kv_start, false, true, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
                    did_step = true;
                }
                for (s, &(tok_id, aux_ref)) in catchup_gpu.iter().enumerate() {
                    if did_step {
                        bar_prev_compute_before_load();
                    }
                    copy_aux_to_px0(aux_ref);
                    dispatch_embed(Some(tok_id), 0);
                    bar_px0_and_e(true);
                    self.record_eagle3_step(cb, e3, catchup_pos0 + f32_catchup_n + s, kv_start, false, true, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
                    did_step = true;
                }

                if did_step {
                    bar_prev_compute_before_load();
                }
                if use_f32_init {
                    unsafe {
                        dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.px_buf.buffer, &[vk::BufferCopy { src_offset: stage_off, dst_offset: 0, size: e3.px_fc_bytes }]);
                    }
                } else {
                    copy_aux_to_px0(cur_aux_gpu.unwrap());
                }
                dispatch_embed(Some(cur_tok), 0);
                bar_px0_and_e(true);
                self.record_eagle3_step(cb, e3, cur_pos, kv_start, true, true, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
            }

            for step in 0..n_steps {
                let save_h1 = step + 1 < n_steps;
                unsafe {
                    let b_t4 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.sm_p_buf.buffer)
                        .offset(MTP_TOP4_OFFSET_BYTES)
                        .size(36);
                    if save_h1 {
                        let b_h1 = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(), &[], &[b_t4, b_h1], &[],
                        );
                    } else {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(), &[], &[b_t4], &[],
                        );
                    }
                    dev.cmd_copy_buffer(
                        cb,
                        self.sm_p_buf.buffer,
                        self.sm_p_buf.buffer,
                        &[vk::BufferCopy {
                            src_offset: MTP_TOP4_OFFSET_BYTES,
                            dst_offset: MTP_CHAIN_TOP4_OFFSET + (step as u64) * 64,
                            size: 36,
                        }],
                    );
                    if save_h1 {
                        dev.cmd_copy_buffer(
                            cb,
                            self.dev_hidden_buf.buffer,
                            self.dev_hidden_buf.buffer,
                            &[vk::BufferCopy {
                                src_offset: GPU_RES_SLOT_BYTES,
                                dst_offset: 0,
                                size: e3.px_h_bytes,
                            }],
                        );
                        dev.cmd_copy_buffer(
                            cb,
                            self.dev_hidden_buf.buffer,
                            self.sm_p_buf.buffer,
                            &[vk::BufferCopy {
                                src_offset: GPU_RES_SLOT_BYTES,
                                dst_offset: MTP_H40_OFFSET_BYTES + (step as u64) * e3.px_h_bytes,
                                size: e3.px_h_bytes,
                            }],
                        );
                        let b_h0 = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(0)
                            .size(e3.px_h_bytes);
                        let b_h1_war = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::empty())
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        let b_ct = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.sm_p_buf.buffer)
                            .offset(MTP_CHAIN_TOP4_OFFSET + (step as u64) * 64)
                            .size(36);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_h0, b_h1_war, b_ct], &[],
                        );
                        dispatch_embed(None, step as u32);
                        let b_e_ready = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(), &[], &[b_e_ready], &[],
                        );
                        self.record_eagle3_step(cb, e3, cur_pos + step + 1, kv_start, true, false, p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2);
                    }
                }
            }

            let mut host_bars = vec![
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_p_buf.buffer)
                    .offset(MTP_CHAIN_TOP4_OFFSET)
                    .size((n_steps as u64) * 64),
            ];
            if n_steps > 1 {
                host_bars.push(
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.sm_p_buf.buffer)
                        .offset(MTP_H40_OFFSET_BYTES)
                        .size(((n_steps - 1) as u64) * e3.px_h_bytes),
                );
            }
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &host_bars,
                    &[],
                );
            }
            Ok(())
        })?;

        let mut raw = vec![0u32; n_steps * 16];
        self.sm_p_buf.read_at(MTP_CHAIN_TOP4_OFFSET, &mut raw)?;
        for s in 0..n_steps {
            Self::decode_top4_record(e3, &raw[s * 16..s * 16 + 9], &mut top4s_out[s]);
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eagle3_draft_gpu(
        &self,
        catchup_e_aux: &[f32], // catchup_n * (n_embd + 3 * n_embd)
        catchup_pos0: usize,
        cur_e: &[f32],
        cur_h_or_aux: &[f32], // either 3*n_embd (first step from target) or n_embd (rollout step)
        cur_pos: usize,
        kv_start: usize,
        want_h_next: bool,
        mut h_next_out: Option<&mut [f32]>,
        top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        let Some(e3) = self.eagle3.get() else {
            return Ok(false);
        };
        let n_embd = e3.cfg.n_embd;
        let stride_catchup = 4 * n_embd;
        if cur_e.len() != n_embd || !catchup_e_aux.len().is_multiple_of(stride_catchup) {
            bail!("eagle3_draft_gpu input length mismatch");
        }
        let (cur_is_3x, cur_h_on_gpu) = if cur_h_or_aux.len() == 3 * n_embd {
            (true, false)
        } else if cur_h_or_aux.len() == n_embd {
            (false, false)
        } else if cur_h_or_aux.is_empty() {
            (false, true)
        } else {
            bail!("eagle3_draft_gpu cur_h len {} invalid", cur_h_or_aux.len());
        };
        let catchup_n = catchup_e_aux.len() / stride_catchup;
        let total_steps = catchup_n + 1;
        if cur_pos >= e3.kv_stride {
            return Ok(false);
        }

        let (Some(p_quant), Some(p_mtp_prep), Some(p_prep_k), Some(p_attn_v), Some(p_add_norm), Some(p_silu), Some(p_topk_p1), Some(p_topk_p2)) = (
            self.quantize_x_q8_1.get(),
            self.mtp_prep.get(),
            self.eagle_prep_k.get(),
            self.eagle_verify.get(),
            self.add_rmsnorm_q8_1.get(),
            self.silu_mul_q8_1.get(),
            self.shortlist_topk_p1.get(),
            self.shortlist_topk_p2.get(),
        ) else {
            return Ok(false);
        };

        // Stage all (e, h/aux) inputs into px_buf[STAGE_PX_OFFSET..].
        let need_stage = ((catchup_n * 4 + 1 + cur_h_or_aux.len() / n_embd) * n_embd * 4) as u64;
        if STAGE_PX_OFFSET + need_stage > self.px_buf.size {
            return Ok(false);
        }
        let mut staged: Vec<f32> = Vec::with_capacity(catchup_e_aux.len() + cur_e.len() + cur_h_or_aux.len());
        staged.extend_from_slice(catchup_e_aux);
        staged.extend_from_slice(cur_e);
        staged.extend_from_slice(cur_h_or_aux);
        self.px_buf.write_at(STAGE_PX_OFFSET, &staged)?;

        self.ctx.submit_one(|cb| {
            let dev = &self.ctx.device;

            let mut cur_stage_off = STAGE_PX_OFFSET;
            for s in 0..total_steps {
                let is_draft = s == catchup_n;
                let step_pos = if is_draft { cur_pos } else { catchup_pos0 + s };
                let step_is_3x = if is_draft { cur_is_3x } else { true };
                let step_h_on_gpu = is_draft && cur_h_on_gpu;
                let e_off = cur_stage_off;
                let h_off = e_off + e3.px_h_bytes;
                cur_stage_off = h_off + if step_h_on_gpu { 0 } else if step_is_3x { e3.px_fc_bytes } else { e3.px_h_bytes };

                unsafe {
                    if step_h_on_gpu {
                        let cp_h = vk::BufferCopy { src_offset: GPU_RES_SLOT_BYTES, dst_offset: 0, size: e3.px_h_bytes };
                        dev.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.dev_hidden_buf.buffer, &[cp_h]);
                        let b_war = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.dev_hidden_buf.buffer)
                            .offset(GPU_RES_SLOT_BYTES)
                            .size(e3.px_h_bytes);
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(), &[], &[b_war], &[],
                        );
                    }
                    let cp_e = vk::BufferCopy { src_offset: e_off, dst_offset: GPU_RES_SLOT_BYTES, size: e3.px_h_bytes };
                    dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.dev_hidden_buf.buffer, &[cp_e]);
                    if !step_h_on_gpu {
                        if step_is_3x {
                            let cp_fc = vk::BufferCopy { src_offset: h_off, dst_offset: 0, size: e3.px_fc_bytes };
                            dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.px_buf.buffer, &[cp_fc]);
                        } else {
                            let cp_h = vk::BufferCopy { src_offset: h_off, dst_offset: 0, size: e3.px_h_bytes };
                            dev.cmd_copy_buffer(cb, self.px_buf.buffer, self.dev_hidden_buf.buffer, &[cp_h]);
                        }
                    }
                    let b_tr = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(if step_is_3x { self.px_buf.buffer } else { self.dev_hidden_buf.buffer })
                        .offset(0)
                        .size(if step_is_3x { e3.px_fc_bytes } else { e3.px_h_bytes });
                    let b_e = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(GPU_RES_SLOT_BYTES)
                        .size(e3.px_h_bytes);
                    dev.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_tr, b_e], &[],
                    );
                }

                self.record_eagle3_step(
                    cb, e3, step_pos, kv_start, is_draft, step_is_3x,
                    p_quant, p_mtp_prep, p_prep_k, p_attn_v, p_add_norm, p_silu, p_topk_p1, p_topk_p2,
                );
                if !is_draft {
                    continue;
                }

                if want_h_next {
                    let b_h1 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(GPU_RES_SLOT_BYTES)
                        .size(e3.px_h_bytes);
                    let cp = vk::BufferCopy { src_offset: GPU_RES_SLOT_BYTES, dst_offset: MTP_H40_OFFSET_BYTES, size: e3.px_h_bytes };
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(), &[], &[b_h1], &[],
                        );
                        dev.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.sm_p_buf.buffer, &[cp]);
                    }
                }

                let b_out = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_p_buf.buffer)
                    .offset(MTP_TOP4_OFFSET_BYTES)
                    .size(MTP_H40_OFFSET_BYTES - MTP_TOP4_OFFSET_BYTES + e3.px_h_bytes);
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

        if let Some(h_out) = h_next_out.as_mut() {
            if want_h_next {
                self.sm_p_buf.read_at(MTP_H40_OFFSET_BYTES, h_out)?;
            }
        }
        let mut raw = [0u32; 9];
        self.sm_p_buf.read_at(MTP_TOP4_OFFSET_BYTES, &mut raw)?;
        Self::decode_top4_record(e3, &raw, top4_out);
        Ok(true)
    }
}
