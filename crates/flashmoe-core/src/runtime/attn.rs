use super::*;
use anyhow::{bail, Result};
use ash::vk;

impl Runtime {
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_batch_into(
        &self,
        q_scaled: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        gate: Option<&[f32]>,
        tokens: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        stride: usize,
        base_pos: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if out.len() != tokens * heads * dim {
            bail!("attention_flash_batch_into shape mismatch");
        }
        if tokens == 0 || kv_len == 0 {
            out.fill(0.0);
            return Ok(());
        }
        let kv_total_bytes = (kv_heads * kv_len * dim * 4) as u64;
        if dim > 256
            || dim % 2 != 0
            || kv_total_bytes > self.attn_k_buf.size
            || kv_total_bytes > self.attn_v_buf.size
            || self.flash_attn_pipeline.get().is_none()
        {
            let v = self.attention_flash_batch_legacy(
                q_scaled, k_cache, v_cache, gate, tokens, kv_len, heads, kv_heads, dim, stride, base_pos,
            )?;
            out.copy_from_slice(&v);
            return Ok(());
        }

        for kvh in 0..kv_heads {
            let src = kvh * stride * dim;
            let len = kv_len * dim;
            let dst_off = (kvh * len * 4) as u64;
            self.attn_k_buf.write_at(dst_off, &k_cache[src..src + len])?;
            self.attn_v_buf.write_at(dst_off, &v_cache[src..src + len])?;
        }

        let p = self.flash_attn_pipeline.get().unwrap();
        let group = (heads / kv_heads) as u32;
        let row_floats = heads * dim;
        let max_q_tokens = ((self.attn_q_buf.size / 4) as usize / row_floats)
            .min((self.attn_o_buf.size / 4) as usize / row_floats)
            .min(if gate.is_some() { (self.attn_g_buf.size / 4) as usize / row_floats } else { tokens })
            .clamp(1, tokens);

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push {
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

        let mut t0 = 0usize;
        while t0 < tokens {
            let t1 = (t0 + max_q_tokens).min(tokens);
            let cnt = t1 - t0;
            let off = t0 * row_floats;
            let len = cnt * row_floats;
            let bytes = (len * 4) as u64;
            self.attn_q_buf.write(&q_scaled[off..off + len])?;
            let (g_size, use_gate) = if let Some(g) = gate {
                self.attn_g_buf.write(&g[off..off + len])?;
                (bytes, 1u32)
            } else {
                (4u64, 0u32)
            };

            let set = p.prepare_ranges(&[
                BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: bytes },
                BufferSlice { buffer: self.attn_k_buf.buffer, offset: 0, size: kv_total_bytes },
                BufferSlice { buffer: self.attn_v_buf.buffer, offset: 0, size: kv_total_bytes },
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: g_size },
                BufferSlice { buffer: self.attn_o_buf.buffer, offset: 0, size: bytes },
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: 16 },
            ]);
            let push = Push {
                tokens: cnt as u32,
                kv_len: kv_len as u32,
                heads: heads as u32,
                kv_heads: kv_heads as u32,
                dim: dim as u32,
                kv_stride: kv_len as u32,
                group,
                base_pos: (base_pos + t0) as u32,
                use_gate,
                write_xq: 0,
            };
            self.ctx.submit_one(|cb| {
                unsafe {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    p.bind_prepared(cb, set);
                    self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    self.ctx.device.cmd_dispatch(cb, heads as u32, (cnt as u32).div_ceil(32), 1);
                    barrier(&self.ctx, cb, self.attn_o_buf.buffer);
                }
                Ok(())
            })?;
            self.attn_o_buf.read(&mut out[off..off + len])?;
            t0 = t1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_gpu(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
        q_norm: &[f32],
        k_norm: &[f32],
        inv_freq: &[f32],
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        prev_len: usize,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool> {
        self.attention_prefill_gpu_inner(
            q_name, k_name, v_name, out_name,
            h, None, None, None, tokens, base_pos, q_norm, k_norm, inv_freq,
            KvCacheSlice::F32(k_cache, v_cache), prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, out, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_gpu_q8(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
        q_norm: &[f32],
        k_norm: &[f32],
        inv_freq: &[f32],
        k_cache: &mut [u32],
        v_cache: &mut [u32],
        prev_len: usize,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool> {
        self.attention_prefill_gpu_inner(
            q_name, k_name, v_name, out_name,
            h, None, None, None, tokens, base_pos, q_norm, k_norm, inv_freq,
            KvCacheSlice::Q8(k_cache, v_cache), prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, out, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_prefill_gpu_inner(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        h: &[f32],
        gpu_res: Option<GpuResidualCfg<'_>>,
        d_dst_slot: Option<usize>,
        mut gpu_state: Option<(usize, &mut bool)>,
        tokens: usize,
        base_pos: usize,
        q_norm: &[f32],
        k_norm: &[f32],
        inv_freq: &[f32],
        mut kv_cache: KvCacheSlice<'_>,
        prev_len: usize,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        eps: f32,
        out: &mut [f32],
        allow_retry: bool,
    ) -> Result<bool> {
        let is_q8 = matches!(kv_cache, KvCacheSlice::Q8(_, _));
        if self.flags.no_gpu_attn
            || self.flags.no_dot4
            || self.flags.mmq_conv
            || self.flags.gemm_4x4
            || tokens == 0
            || dim == 0
            || dim > 256
            || dim % 2 != 0
            || (is_q8 && dim % 32 != 0)
        {
            return Ok(false);
        }
        let use_q8_out = dim % 32 == 0;
        let (Some(p_prep), Some(p_flash), Some(_), Some(vp)) = (
            if is_q8 { self.attn_prep_q8_pipeline.get() } else { self.attn_prep_pipeline.get() },
            if is_q8 { self.flash_attn_q8_pipeline.get() } else { self.flash_attn_f16_pipeline.get() },
            self.quantize_x_q8_1.get(),
            if use_q8_out { self.verify_gemm_q8_pipeline.get() } else { self.verify_gemm_pipeline.get() },
        ) else {
            return Ok(false);
        };

        let t_out = self.tensor(out_name)?;
        let q_rows = heads * dim * 2;
        let kv_rows = kv_heads * dim;
        let prep_elems = heads * dim;
        if t_out.n_in != prep_elems
            || t_out.n_in % 64 != 0
            || !matches!(t_out.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
            || (d_dst_slot.is_none() && out.len() != tokens * t_out.n_rows)
        {
            return Ok(false);
        }

        let Some((gp_out, tr_out, tt_out)) = self.pick_gemm_dot4_pipeline(t_out.ty, t_out.n_rows, tokens) else {
            return Ok(false);
        };

        let kv_len = prev_len + tokens;
        let prep_bytes = (tokens * prep_elems * 4) as u64;
        let row_u32 = if is_q8 { crate::forward::kv_row_u32(dim) } else { 0 };
        let (kv_total_bytes, kv_new_bytes) = if is_q8 {
            (
                (kv_heads * kv_len * row_u32 * 4) as u64,
                (kv_heads * tokens * row_u32 * 4) as u64,
            )
        } else {
            (
                (kv_heads * kv_len * dim * 2) as u64,
                (kv_heads * tokens * dim * 4) as u64,
            )
        };
        let kv_new_aligned = (kv_new_bytes + 255) & !255u64;
        let xq_blocks = (tokens * (prep_elems / 32)) as u32;
        let xq_bytes = (xq_blocks as u64) * 40;
        let out_bytes = (tokens * t_out.n_rows * 4) as u64;
        let out_buf = if d_dst_slot.is_some() { &self.dev_delta_buf } else { &self.py_buf };
        let out_off = d_dst_slot.map(|slot| (slot as u64) * GPU_RES_SLOT_BYTES).unwrap_or(0);

        let kv_resident = if is_q8 {
            if let Some((kv_slot, ref gpu_valid)) = gpu_state {
                let kv_buf = self.ensure_dev_kv_buf()?;
                let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
                let slot_bytes = head_kv_bytes * 2;
                let slot_off = (kv_slot as u64) * slot_bytes;
                let prev_bytes = (kv_heads * prev_len * row_u32 * 4) as u64;
                if slot_off + slot_bytes <= kv_buf.size
                    && (prev_len == 0 || **gpu_valid || (prev_bytes <= self.attn_k_buf.size && prev_bytes <= self.attn_v_buf.size))
                {
                    Some((kv_buf, slot_off, slot_off + head_kv_bytes, head_kv_bytes, slot_bytes, !**gpu_valid && prev_len > 0))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if prep_bytes > self.attn_q_buf.size
            || prep_bytes > self.attn_g_buf.size
            || prep_bytes > self.px_buf.size
            || (kv_resident.is_none()
                && (kv_total_bytes > self.attn_k_buf.size
                    || kv_total_bytes > self.attn_v_buf.size
                    || kv_new_aligned + kv_new_bytes > self.f32_y_buf.size))
            || xq_bytes > self.xq_buf.size
            || out_off + out_bytes > out_buf.size
            || ((tokens * 8) as u64) > self.verify_out_buf.size
        {
            return Ok(false);
        }

        let n_embd = self.tensor(q_name)?.n_in;
        let timing = self.flags.timing;
        let t0 = std::time::Instant::now();

        let mut params: Vec<u8> = Vec::with_capacity(4096 + n_embd * 4);
        let push_aligned = |buf: &mut Vec<u8>, data: &[f32]| -> (u64, u64) {
            while buf.len() % 256 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(bytemuck::cast_slice(data));
            if data.is_empty() {
                buf.extend_from_slice(&[0u8; 16]);
            }
            (off, (buf.len() as u64) - off)
        };
        let (off_qn, sz_qn) = push_aligned(&mut params, q_norm);
        let (off_kn, sz_kn) = push_aligned(&mut params, k_norm);
        let (off_if, sz_if) = push_aligned(&mut params, inv_freq);
        let off_nw = gpu_res.map(|res| push_aligned(&mut params, res.norm_w).0);
        if (params.len() as u64) > self.f32_w_buf.size {
            return Ok(false);
        }

        let Some(multi) = self.prepare_gemm_multi_to_buf(
            h,
            tokens,
            &self.dev_y_buf,
            &[
                (q_name, 0, q_rows),
                (k_name, 0, kv_rows),
                (v_name, 0, kv_rows),
            ],
            gpu_res.is_some(),
        )? else {
            return Ok(false);
        };
        let multi_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t_p = std::time::Instant::now();

        self.f32_w_buf.write(&params)?;
        let add_norm = match (gpu_res, off_nw) {
            (Some(res), Some(nw)) => {
                let write_f32 = multi.needs_f32;
                Some(self.prepare_add_norm(res, tokens, n_embd, nw, None, &self.xq_buf, 0, write_f32)?)
            }
            _ => None,
        };

        let mut copy_regions_k = Vec::new();
        let mut copy_regions_v = Vec::new();
        if let Some((_, k_off, v_off, _, _, need_upload)) = kv_resident {
            if need_upload {
                if let KvCacheSlice::Q8(ref k_q8, ref v_q8) = kv_cache {
                    let mut tmp_off = 0usize;
                    for kvh in 0..kv_heads {
                        let src = kvh * kv_stride * row_u32;
                        let len = prev_len * row_u32;
                        let bytes = (len * 4) as u64;
                        self.attn_k_buf.write_at((tmp_off * 4) as u64, &k_q8[src..src + len])?;
                        self.attn_v_buf.write_at((tmp_off * 4) as u64, &v_q8[src..src + len])?;
                        copy_regions_k.push(vk::BufferCopy { src_offset: (tmp_off * 4) as u64, dst_offset: k_off + (src as u64) * 4, size: bytes });
                        copy_regions_v.push(vk::BufferCopy { src_offset: (tmp_off * 4) as u64, dst_offset: v_off + (src as u64) * 4, size: bytes });
                        tmp_off += len;
                    }
                }
            }
        } else if prev_len > 0 {
            match &kv_cache {
                KvCacheSlice::F32(k_cache, v_cache) => {
                    let mut tmp = vec![0u16; prev_len * dim];
                    for kvh in 0..kv_heads {
                        let src = kvh * kv_stride * dim;
                        let len = prev_len * dim;
                        let dst_off = (kvh * kv_len * dim * 2) as u64;
                        for (d, &v) in tmp.iter_mut().zip(&k_cache[src..src + len]) {
                            *d = half::f16::from_f32(v).to_bits();
                        }
                        self.attn_k_buf.write_at(dst_off, &tmp)?;
                        for (d, &v) in tmp.iter_mut().zip(&v_cache[src..src + len]) {
                            *d = half::f16::from_f32(v).to_bits();
                        }
                        self.attn_v_buf.write_at(dst_off, &tmp)?;
                    }
                }
                KvCacheSlice::Q8(k_q8, v_q8) => {
                    for kvh in 0..kv_heads {
                        let src = kvh * kv_stride * row_u32;
                        let len = prev_len * row_u32;
                        let dst_off = (kvh * kv_len * row_u32 * 4) as u64;
                        self.attn_k_buf.write_at(dst_off, &k_q8[src..src + len])?;
                        self.attn_v_buf.write_at(dst_off, &v_q8[src..src + len])?;
                    }
                }
            }
        }

        let qg_off = (multi.y_offsets[0] * 4) as u64;
        let qg_bytes = (tokens * q_rows * 4) as u64;
        let k_raw_off = (multi.y_offsets[1] * 4) as u64;
        let kv_raw_bytes = (tokens * kv_rows * 4) as u64;
        let v_raw_off = (multi.y_offsets[2] * 4) as u64;

        let (k_cache_slice, v_cache_slice, prep_kv_stride, write_new_flag) =
            if let Some((kv_buf, k_off, v_off, head_kv_bytes, _, _)) = kv_resident {
                (
                    BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
                    BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
                    kv_stride,
                    0u32,
                )
            } else {
                (
                    BufferSlice { buffer: self.attn_k_buf.buffer, offset: 0, size: kv_total_bytes },
                    BufferSlice { buffer: self.attn_v_buf.buffer, offset: 0, size: kv_total_bytes },
                    kv_len,
                    1u32,
                )
            };

        let prep_set = p_prep.prepare_ranges(&[
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_bytes },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: k_raw_off, size: kv_raw_bytes },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: v_raw_off, size: kv_raw_bytes },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_qn, size: sz_qn },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_kn, size: sz_kn },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_if, size: sz_if },
            BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
            k_cache_slice,
            v_cache_slice,
            BufferSlice { buffer: self.f32_y_buf.buffer, offset: 0, size: kv_new_bytes.min(self.f32_y_buf.size) },
            BufferSlice { buffer: self.f32_y_buf.buffer, offset: if kv_resident.is_some() { 0 } else { kv_new_aligned }, size: kv_new_bytes.min(self.f32_y_buf.size) },
        ]);
        let xq_out_off = if use_q8_out
            && !multi.needs_f32
            && multi.v_multi.is_some()
            && ((multi.xq_bytes + 255) & !255u64) + xq_bytes <= self.xq_buf.size
        {
            (multi.xq_bytes + 255) & !255u64
        } else {
            0
        };
        let flash_set = p_flash.prepare_ranges(&[
            BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
            k_cache_slice,
            v_cache_slice,
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
        ]);
        let gset = gp_out.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
            BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
            BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
        ]);
        let multi_v_count = multi.v_multi.as_ref().map(|v| v.3.len()).unwrap_or(0);
        let mut verify_names: Vec<&str> = multi.v_multi.as_ref().map(|v| v.3.clone()).unwrap_or_default();
        let vset = if tokens >= 16
            && !self.flags.no_verify
            && ((16 + tokens * 8) as u64) <= self.verify_out_buf.size
        {
            t_out.freivalds_offset.map(|off| {
                verify_names.push(out_name);
                vp.prepare_ranges(&[
                    BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
                    if use_q8_out {
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes }
                    } else {
                        BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes }
                    },
                    BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t_out.n_in * 4) as u64 },
                    BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                ])
            })
        } else {
            None
        };
        let has_verify = multi.v_multi.is_some() || vset.is_some();
        if has_verify {
            self.verify_out_buf.write(&[0u32, u32::MAX])?;
        }
        if verify_names.is_empty() {
            verify_names.push(out_name);
        }
        let verify_stride = if multi_v_count > 0 { multi_v_count } else { 1 };
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyGemmPush { rows: u32, cols: u32, tokens: u32, norm: f32, target_mask: u32 }
        let vpush = VerifyGemmPush {
            rows: t_out.n_rows as u32,
            cols: prep_elems as u32,
            tokens: tokens as u32,
            norm: t_out.freivalds_norm,
            target_mask: 1u32 << multi_v_count,
        };

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrepPush {
            tokens: u32, heads: u32, kv_heads: u32, dim: u32,
            kv_len: u32, prev_len: u32, half_rot: u32, base_pos: u32,
            q_scale: f32, eps: f32, write_new: u32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct FlashPush {
            tokens: u32, kv_len: u32, heads: u32, kv_heads: u32,
            dim: u32, kv_stride: u32, group: u32, base_pos: u32, use_gate: u32, write_xq: u32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemmPush { rows: u32, cols: u32, tokens: u32 }

        let prep_push = PrepPush {
            tokens: tokens as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: dim as u32,
            kv_len: prep_kv_stride as u32,
            prev_len: prev_len as u32,
            half_rot: half_rot as u32,
            base_pos: base_pos as u32,
            q_scale: 1.0f32 / (dim as f32).sqrt(),
            eps,
            write_new: write_new_flag | 2u32,
        };
        let flash_push = FlashPush {
            tokens: tokens as u32,
            kv_len: kv_len as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: dim as u32,
            kv_stride: prep_kv_stride as u32,
            group: (heads / kv_heads) as u32,
            base_pos: base_pos as u32,
            use_gate: 2,
            write_xq: if dim % 32 == 0 { 1 } else { 0 },
        };
        let gemm_push = GemmPush { rows: t_out.n_rows as u32, cols: prep_elems as u32, tokens: tokens as u32 };
        let prep_ms = t_p.elapsed().as_secs_f64() * 1e3;
        let t_sub = std::time::Instant::now();

        self.ctx.submit_one(|cb| {
            unsafe {
                if let Some((kv_buf, slot_off, _, _, slot_bytes, true)) = kv_resident {
                    self.ctx.device.cmd_copy_buffer(cb, self.attn_k_buf.buffer, kv_buf.buffer, &copy_regions_k);
                    self.ctx.device.cmd_copy_buffer(cb, self.attn_v_buf.buffer, kv_buf.buffer, &copy_regions_v);
                    let bt = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(kv_buf.buffer)
                        .offset(slot_off)
                        .size(slot_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[bt], &[],
                    );
                }
                if let Some(ref an) = add_norm {
                    self.record_add_norm(cb, an, tokens);
                }
                self.record_gemm_multi(cb, &self.dev_y_buf, &multi);
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep.pipeline);
                p_prep.bind_prepared(cb, prep_set);
                self.ctx.device.cmd_push_constants(cb, p_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&prep_push));
                self.ctx.device.cmd_dispatch(cb, tokens as u32, (heads + kv_heads) as u32, 1);

                let mut b_prep = vec![
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.attn_q_buf.buffer)
                        .offset(0)
                        .size(prep_bytes),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(k_cache_slice.buffer)
                        .offset(k_cache_slice.offset)
                        .size(k_cache_slice.size),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(v_cache_slice.buffer)
                        .offset(v_cache_slice.offset)
                        .size(v_cache_slice.size),
                ];
                if !use_q8_out && multi.needs_f32 && multi.v_multi.is_some() {
                    b_prep.push(
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.px_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE),
                    );
                }
                if xq_out_off == 0 && multi.v_multi.is_some() {
                    b_prep.push(
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.xq_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE),
                    );
                }
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &b_prep, &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_flash.pipeline);
                p_flash.bind_prepared(cb, flash_set);
                self.ctx.device.cmd_push_constants(cb, p_flash.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&flash_push));
                self.ctx.device.cmd_dispatch(cb, heads as u32, (tokens as u32).div_ceil(32), 1);

                crate::vk::cmd_barrier_compute(
                    &self.ctx.device,
                    cb,
                    &[
                        BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                    ],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp_out.pipeline);
                gp_out.bind_prepared(cb, gset);
                self.ctx.device.cmd_push_constants(cb, gp_out.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gemm_push));
                self.ctx.device.cmd_dispatch(cb, (t_out.n_rows as u32).div_ceil(tr_out), (tokens as u32).div_ceil(tt_out), 1);

                if let Some(vs) = vset {
                    crate::vk::cmd_barrier_compute(
                        &self.ctx.device,
                        cb,
                        &[BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes }],
                    );
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp.pipeline);
                    vp.bind_prepared(cb, vs);
                    self.ctx.device.cmd_push_constants(cb, vp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&vpush));
                    self.ctx.device.cmd_dispatch(cb, if use_q8_out { (tokens as u32).div_ceil(4) } else { tokens as u32 }, 1, 1);
                }

                if d_dst_slot.is_none() {
                    barrier(&self.ctx, cb, self.py_buf.buffer);
                }
                if kv_resident.is_none() {
                    barrier(&self.ctx, cb, self.f32_y_buf.buffer);
                }
                if has_verify {
                    barrier(&self.ctx, cb, self.verify_out_buf.buffer);
                }
            }
            Ok(())
        })?;
        let gpu_ms = t_sub.elapsed().as_secs_f64() * 1e3;
        let t_rd = std::time::Instant::now();

        if has_verify {
            if let Some(fail_bit) = self.check_freivalds_header(&verify_names, verify_stride, false)? {
                if allow_retry {
                    self.verify_weights(true)?;
                    return self.attention_prefill_gpu_inner(
                        q_name, k_name, v_name, out_name,
                        h, gpu_res, d_dst_slot, gpu_state, tokens, base_pos, q_norm, k_norm, inv_freq,
                        kv_cache, prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, out, false,
                    );
                }
                let bad_name = verify_names.get(fail_bit).copied().unwrap_or(out_name);
                bail!("Freivalds verification failed for '{bad_name}' after repair");
            }
        }

        if d_dst_slot.is_none() {
            self.py_buf.read(out)?;
        }
        if kv_resident.is_some() {
            if let Some((_, gpu_valid)) = gpu_state.as_mut() {
                **gpu_valid = true;
            }
        } else {
            match &mut kv_cache {
                KvCacheSlice::F32(k_cache, v_cache) => {
                    for kh in 0..kv_heads {
                        let len = tokens * dim;
                        let dst = kh * kv_stride * dim + prev_len * dim;
                        let src_k = (kh * len * 4) as u64;
                        let src_v = kv_new_aligned + src_k;
                        self.f32_y_buf.read_at(src_k, &mut k_cache[dst..dst + len])?;
                        self.f32_y_buf.read_at(src_v, &mut v_cache[dst..dst + len])?;
                    }
                }
                KvCacheSlice::Q8(k_q8, v_q8) => {
                    for kh in 0..kv_heads {
                        let len = tokens * row_u32;
                        let dst = kh * kv_stride * row_u32 + prev_len * row_u32;
                        let src_k = (kh * len * 4) as u64;
                        let src_v = kv_new_aligned + src_k;
                        self.f32_y_buf.read_at(src_k, &mut k_q8[dst..dst + len])?;
                        self.f32_y_buf.read_at(src_v, &mut v_q8[dst..dst + len])?;
                    }
                }
            }
        }
        if timing {
            let rd_ms = t_rd.elapsed().as_secs_f64() * 1e3;
            eprintln!("timing_attn '{out_name}' (tok={tokens}, kv={kv_len}): multi={multi_ms:.2}ms prep={prep_ms:.2}ms gpu={gpu_ms:.2}ms read={rd_ms:.2}ms");
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_flash_batch_legacy(
        &self,
        q_scaled: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        gate: Option<&[f32]>,
        tokens: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        stride: usize,
        base_pos: usize,
    ) -> Result<Vec<f32>> {
        let group = heads / kv_heads;
        let gf = self.gemm_f32.get().unwrap();
        let sm = self.softmax.get().unwrap();

        let mut kv_packed = Vec::with_capacity(kv_heads * 2 * kv_len * dim);
        let mut k_offsets = Vec::with_capacity(kv_heads);
        let mut vt_offsets = Vec::with_capacity(kv_heads);
        for kvh in 0..kv_heads {
            k_offsets.push((kv_packed.len() * 4) as u64);
            for t in 0..kv_len {
                let src = (kvh * stride + t) * dim;
                kv_packed.extend_from_slice(&k_cache[src..src + dim]);
            }
            vt_offsets.push((kv_packed.len() * 4) as u64);
            for j in 0..dim {
                for t in 0..kv_len {
                    let src = (kvh * stride + t) * dim + j;
                    kv_packed.push(v_cache[src]);
                }
            }
        }
        if (kv_packed.len() * 4) as u64 > self.f32_w_buf.size {
            bail!("f32_w_buf too small for attention_flash_batch");
        }
        self.f32_w_buf.write(&kv_packed)?;

        let max_scores_floats = (self.sm_s_buf.size / 4) as usize;
        let max_q_floats = (self.f32_x_buf.size / 4) as usize;
        let max_y_floats = (self.f32_y_buf.size / 4) as usize;
        let per_head_scores = (tokens * kv_len).max(1);
        let per_head_q = (tokens * dim).max(1);
        let chunk_heads = (max_scores_floats / per_head_scores)
            .min(max_q_floats / per_head_q)
            .min(max_y_floats / per_head_q)
            .clamp(1, heads);

        let mut out = vec![0.0f32; tokens * heads * dim];
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GPush { rows: u32, cols: u32, tokens: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct SPush { tokens: u32, kv_len: u32, heads: u32, base_pos: u32 }

        let mut h0 = 0usize;
        while h0 < heads {
            let h1 = (h0 + chunk_heads).min(heads);
            let cnt = h1 - h0;
            let mut q_chunk = vec![0.0f32; cnt * tokens * dim];
            for local in 0..cnt {
                let head = h0 + local;
                for t in 0..tokens {
                    let src = (t * heads + head) * dim;
                    let dst = (local * tokens + t) * dim;
                    q_chunk[dst..dst + dim].copy_from_slice(&q_scaled[src..src + dim]);
                }
            }
            self.f32_x_buf.write(&q_chunk)?;

            let mut qk_sets = Vec::with_capacity(cnt);
            let mut sm_sets = Vec::with_capacity(cnt);
            let mut pv_sets = Vec::with_capacity(cnt);
            for local in 0..cnt {
                let head = h0 + local;
                let kvh = head / group;
                let q_off = (local * tokens * dim * 4) as u64;
                let s_off = (local * tokens * kv_len * 4) as u64;
                let q_sz = (tokens * dim * 4) as u64;
                let s_sz = (tokens * kv_len * 4) as u64;
                let kv_sz = (kv_len * dim * 4) as u64;
                qk_sets.push(gf.prepare_ranges(&[
                    BufferSlice { buffer: self.f32_w_buf.buffer, offset: k_offsets[kvh], size: kv_sz },
                    BufferSlice { buffer: self.f32_x_buf.buffer, offset: q_off, size: q_sz },
                    BufferSlice { buffer: self.sm_s_buf.buffer, offset: s_off, size: s_sz },
                ]));
                sm_sets.push(sm.prepare_ranges(&[
                    BufferSlice { buffer: self.sm_s_buf.buffer, offset: s_off, size: s_sz },
                    BufferSlice { buffer: self.sm_p_buf.buffer, offset: s_off, size: s_sz },
                ]));
                pv_sets.push(gf.prepare_ranges(&[
                    BufferSlice { buffer: self.f32_w_buf.buffer, offset: vt_offsets[kvh], size: kv_sz },
                    BufferSlice { buffer: self.sm_p_buf.buffer, offset: s_off, size: s_sz },
                    BufferSlice { buffer: self.f32_y_buf.buffer, offset: q_off, size: q_sz },
                ]));
            }

            let qk_push = GPush { rows: kv_len as u32, cols: dim as u32, tokens: tokens as u32 };
            let sm_push = SPush { tokens: tokens as u32, kv_len: kv_len as u32, heads: 1, base_pos: base_pos as u32 };
            let pv_push = GPush { rows: dim as u32, cols: kv_len as u32, tokens: tokens as u32 };
            let s_total = (cnt * tokens * kv_len * 4) as u64;
            let y_total = (cnt * tokens * dim * 4) as u64;

            self.ctx.submit_one(|cb| {
                unsafe {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gf.pipeline);
                    for set in &qk_sets {
                        gf.bind_prepared(cb, *set);
                        self.ctx.device.cmd_push_constants(cb, gf.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&qk_push));
                        self.ctx.device.cmd_dispatch(cb, (kv_len as u32).div_ceil(64), (tokens as u32).div_ceil(64), 1);
                    }
                    let b1 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.sm_s_buf.buffer)
                        .offset(0)
                        .size(s_total);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b1], &[],
                    );

                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, sm.pipeline);
                    for set in &sm_sets {
                        sm.bind_prepared(cb, *set);
                        self.ctx.device.cmd_push_constants(cb, sm.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&sm_push));
                        self.ctx.device.cmd_dispatch(cb, tokens as u32, 1, 1);
                    }
                    let b2 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.sm_p_buf.buffer)
                        .offset(0)
                        .size(s_total);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b2], &[],
                    );

                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gf.pipeline);
                    for set in &pv_sets {
                        gf.bind_prepared(cb, *set);
                        self.ctx.device.cmd_push_constants(cb, gf.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pv_push));
                        self.ctx.device.cmd_dispatch(cb, (dim as u32).div_ceil(64), (tokens as u32).div_ceil(64), 1);
                    }
                    let b3 = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.f32_y_buf.buffer)
                        .offset(0)
                        .size(y_total);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(), &[], &[b3], &[],
                    );
                }
                Ok(())
            })?;

            let mut pv_chunk = vec![0.0f32; cnt * tokens * dim];
            self.f32_y_buf.read(&mut pv_chunk)?;
            for local in 0..cnt {
                let head = h0 + local;
                for t in 0..tokens {
                    let src = (local * tokens + t) * dim;
                    let dst = (t * heads + head) * dim;
                    out[dst..dst + dim].copy_from_slice(&pv_chunk[src..src + dim]);
                }
            }
            h0 = h1;
        }
        if let Some(g) = gate {
            for (o, &gv) in out.iter_mut().zip(g.iter()) {
                *o *= 1.0f32 / (1.0 + (-gv).exp());
            }
        }
        Ok(out)
    }


}
