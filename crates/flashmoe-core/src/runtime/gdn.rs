use super::*;
use anyhow::{bail, Result};
use ash::vk;

impl Runtime {
    pub fn gdn_prefill_gpu(
        &self,
        qkv_name: &str,
        z_name: &str,
        beta_name: &str,
        alpha_name: &str,
        out_name: &str,
        h: &[f32],
        tokens: usize,
        state: &mut [f32],
        conv_hist: &mut [f32],
        state_is_zero: bool,
        conv_w: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        ssm_norm: &[f32],
        heads: usize,
        kv_heads: usize,
        s: usize,
        kernel: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool> {
        self.gdn_prefill_gpu_inner(
            qkv_name, z_name, beta_name, alpha_name, out_name,
            h, None, None, None, tokens, state, conv_hist, state_is_zero,
            conv_w, dt_bias, ssm_a, ssm_norm, heads, kv_heads, s, kernel, eps, out, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_prefill_gpu_inner(
        &self,
        qkv_name: &str,
        z_name: &str,
        beta_name: &str,
        alpha_name: &str,
        out_name: &str,
        h: &[f32],
        gpu_res: Option<GpuResidualCfg<'_>>,
        d_dst_slot: Option<usize>,
        mut gpu_state: Option<(usize, &mut bool, &mut usize)>,
        tokens: usize,
        state: &mut [f32],
        conv_hist: &mut [f32],
        state_is_zero: bool,
        conv_w: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        ssm_norm: &[f32],
        heads: usize,
        kv_heads: usize,
        s: usize,
        kernel: usize,
        eps: f32,
        out: &mut [f32],
        allow_retry: bool,
    ) -> Result<bool> {
        if self.flags.no_gpu_gdn
            || self.flags.no_dot4
            || self.flags.mmq_conv
            || self.flags.gemm_4x4
            || s != 128
            || tokens == 0
            || kernel == 0
        {
            return Ok(false);
        }
        let (Some(p_conv), Some(p_wy), Some(p_scan), Some(p_gate)) = (
            self.gdn_conv_silu.get(),
            self.gdn_chunk_wy.get(),
            self.gdn_chunk_scan.get(),
            self.gdn_gate_norm.get(),
        ) else {
            return Ok(false);
        };
        let t_out = self.tensor(out_name)?;
        let z_rows = heads * s;
        if t_out.n_in != z_rows || t_out.n_in % 64 != 0 || !matches!(t_out.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23) {
            return Ok(false);
        }
        let Some((gp_out, tr_out, tt_out)) = self.pick_gemm_dot4_pipeline(t_out.ty, t_out.n_rows, tokens) else {
            return Ok(false);
        };

        let channels = (2 * kv_heads + heads) * s;
        let hist_len = kernel - 1;
        let state_bytes = (state.len() * 2) as u64;
        let tail_tokens = tokens.min(hist_len);
        let tail_bytes = (tail_tokens * channels * 4) as u64;
        let gated_bytes = (tokens * z_rows * 4) as u64;
        let out_bytes = (tokens * t_out.n_rows * 4) as u64;
        let xq_blocks = (tokens * (z_rows / 32)) as u32;
        let xq_bytes = (xq_blocks as u64) * 40;
        let verify_bytes = (16 + tokens * 8) as u64;

        let align256 = |x: u64| -> u64 { (x + 255) & !255u64 };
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

        let out_buf = if d_dst_slot.is_some() { &self.dev_delta_buf } else { &self.py_buf };
        let out_off = d_dst_slot.map(|slot| (slot as u64) * GPU_RES_SLOT_BYTES).unwrap_or(0);

        const GDN_SLOT_BYTES: u64 = Runtime::GDN_SLOT_BYTES;
        let conv_bytes = (hist_len * channels * 4) as u64;
        let gdn_resident = if let Some((gpu_slot, ref gpu_valid, ref conv_parity)) = gpu_state {
            let gdn_buf = self.ensure_dev_gdn_buf()?;
            let slot_off = (gpu_slot as u64) * GDN_SLOT_BYTES;
            if state_bytes + 2 * conv_bytes <= GDN_SLOT_BYTES
                && slot_off + GDN_SLOT_BYTES <= gdn_buf.size
                && state_bytes <= self.attn_k_buf.size
            {
                let conv0_off = slot_off + state_bytes;
                let conv1_off = conv0_off + conv_bytes;
                let (conv_in_off, conv_out_off) = if **conv_parity == 0 {
                    (conv0_off, conv1_off)
                } else {
                    (conv1_off, conv0_off)
                };
                Some((gdn_buf, slot_off, conv_in_off, conv_out_off, !state_is_zero && !**gpu_valid))
            } else {
                None
            }
        } else {
            None
        };

        if total_mmq > self.mmq_buf.size
            || (gdn_resident.is_none() && (state_bytes > self.attn_k_buf.size || state_bytes + tail_bytes > self.f32_y_buf.size))
            || gated_bytes > self.px_buf.size
            || out_off + out_bytes > out_buf.size
            || xq_bytes > self.xq_buf.size
            || verify_bytes > self.verify_out_buf.size
            || (d_dst_slot.is_none() && out.len() != tokens * t_out.n_rows)
        {
            return Ok(false);
        }

        let n_embd = self.tensor(qkv_name)?.n_in;
        let timing = self.flags.timing;
        let t_start = std::time::Instant::now();

        let mut params: Vec<u8> = Vec::with_capacity(256 << 10);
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
        let need_cpu_hist = gdn_resident.is_none() || gdn_resident.is_some_and(|r| r.4);
        let (off_hist, sz_hist) = if need_cpu_hist {
            push_aligned(&mut params, conv_hist)
        } else {
            (0u64, conv_bytes.max(16))
        };
        let (off_cw, sz_cw) = push_aligned(&mut params, conv_w);
        let (off_dt, sz_dt) = push_aligned(&mut params, dt_bias);
        let (off_sa, sz_sa) = push_aligned(&mut params, ssm_a);
        let (off_sn, sz_sn) = push_aligned(&mut params, ssm_norm);
        let off_nw = gpu_res.map(|res| push_aligned(&mut params, res.norm_w).0);
        if (params.len() as u64) > self.f32_w_buf.size {
            return Ok(false);
        }

        let Some(multi) = self.prepare_gemm_multi_to_buf(
            h,
            tokens,
            &self.dev_y_buf,
            &[
                (qkv_name, 0, channels),
                (z_name, 0, z_rows),
                (beta_name, 0, heads),
                (alpha_name, 0, heads),
            ],
            gpu_res.is_some(),
        )? else {
            return Ok(false);
        };
        let multi_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let t_prep = std::time::Instant::now();

        self.f32_w_buf.write(&params)?;
        let add_norm = match (gpu_res, off_nw) {
            (Some(res), Some(nw)) => {
                let write_f32 = multi.needs_f32;
                Some(self.prepare_add_norm(res, tokens, n_embd, nw, None, &self.xq_buf, 0, write_f32)?)
            }
            _ => None,
        };
        if let Some((_, _, _, _, need_upload)) = gdn_resident {
            if need_upload {
                let packed = Self::pack_gdn_state_f16(state, heads, s);
                self.attn_k_buf.write(&packed)?;
            }
        } else if !state_is_zero {
            let packed = Self::pack_gdn_state_f16(state, heads, s);
            self.attn_k_buf.write(&packed)?;
        }
        self.verify_out_buf.write(&[0u32, u32::MAX])?;

        let qkv_off = (multi.y_offsets[0] * 4) as u64;
        let qkv_size = (tokens * channels * 4) as u64;
        let z_off = (multi.y_offsets[1] * 4) as u64;
        let z_size = (tokens * z_rows * 4) as u64;
        let beta_off = (multi.y_offsets[2] * 4) as u64;
        let beta_size = (tokens * heads * 4) as u64;
        let alpha_off = (multi.y_offsets[3] * 4) as u64;
        let alpha_size = (tokens * heads * 4) as u64;

        let (conv_hist_slice, scan_state_slice) = if let Some((gdn_buf, slot_off, conv_in_off, _, _)) = gdn_resident {
            (
                BufferSlice { buffer: gdn_buf.buffer, offset: conv_in_off, size: conv_bytes.max(16) },
                BufferSlice { buffer: gdn_buf.buffer, offset: slot_off, size: state_bytes },
            )
        } else {
            (
                BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_hist, size: sz_hist },
                BufferSlice { buffer: self.attn_k_buf.buffer, offset: 0, size: state_bytes },
            )
        };

        let conv_set = p_conv.prepare_ranges(&[
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: qkv_off, size: qkv_size },
            conv_hist_slice,
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_cw, size: sz_cw },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_conv, size: sz_conv },
        ]);
        let wy_set = p_wy.prepare_ranges(&[
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_conv, size: sz_conv },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: beta_off, size: beta_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: alpha_off, size: alpha_size },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_dt, size: sz_dt },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_sa },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_qn, size: sz_qn },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_kn, size: sz_kn },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_w, size: sz_w },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_u, size: sz_u },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_ai, size: sz_ai },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gcs, size: sz_gcs },
        ]);
        let scan_set = p_scan.prepare_ranges(&[
            scan_state_slice,
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_qn, size: sz_qn },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_kn, size: sz_kn },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_w, size: sz_w },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_u, size: sz_u },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_ai, size: sz_ai },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gcs, size: sz_gcs },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_rec, size: sz_rec },
        ]);
        let xq_out_off = if !multi.needs_f32
            && multi.v_multi.is_some()
            && ((multi.xq_bytes + 255) & !255u64) + xq_bytes <= self.xq_buf.size
        {
            (multi.xq_bytes + 255) & !255u64
        } else {
            0
        };
        let gate_set = p_gate.prepare_ranges(&[
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_rec, size: sz_rec },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: z_off, size: z_size },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sn, size: sz_sn },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: gated_bytes },
            BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: 4 },
            BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
        ]);

        let gset = gp_out.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
            BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
            BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
        ]);

        let vp = self.verify_gemm_q8_pipeline.get().unwrap();
        let multi_v_count = multi.v_multi.as_ref().map(|v| v.3.len()).unwrap_or(0);
        let mut verify_names: Vec<&str> = multi.v_multi.as_ref().map(|v| v.3.clone()).unwrap_or_default();
        let vset = if tokens >= 16 && !self.flags.no_verify {
            t_out.freivalds_offset.map(|off| {
                verify_names.push(out_name);
                vp.prepare_ranges(&[
                    BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
                    BufferSlice { buffer: self.xq_buf.buffer, offset: xq_out_off, size: xq_bytes },
                    BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t_out.n_in * 4) as u64 },
                    BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: verify_bytes },
                ])
            })
        } else {
            None
        };
        if verify_names.is_empty() {
            verify_names.push(out_name);
        }
        let verify_stride = if multi_v_count > 0 { multi_v_count } else { 1 };
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyGemmPush { rows: u32, cols: u32, tokens: u32, norm: f32, target_mask: u32 }
        let vpush = VerifyGemmPush {
            rows: t_out.n_rows as u32,
            cols: z_rows as u32,
            tokens: tokens as u32,
            norm: t_out.freivalds_norm,
            target_mask: 1u32 << multi_v_count,
        };

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct ConvPush { tokens: u32, channels: u32, qkv_stride: u32, kernel: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct WyPush { tokens: u32, heads: u32, kv_heads: u32, channels: u32, eps: f32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct ScanPush { tokens: u32, heads: u32, kv_heads: u32, scale: f32, zero_init: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GatePush { tokens: u32, heads: u32, eps: f32, write_f32: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemmPush { rows: u32, cols: u32, tokens: u32 }

        let conv_push = ConvPush { tokens: tokens as u32, channels: channels as u32, qkv_stride: channels as u32, kernel: kernel as u32 };
        let wy_push = WyPush { tokens: tokens as u32, heads: heads as u32, kv_heads: kv_heads as u32, channels: channels as u32, eps };
        let scan_push = ScanPush {
            tokens: tokens as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            scale: 1.0f32 / (s as f32).sqrt(),
            zero_init: if state_is_zero { 1 } else { 0 },
        };
        let gate_push = GatePush { tokens: tokens as u32, heads: heads as u32, eps, write_f32: 0 };
        let gemm_push = GemmPush { rows: t_out.n_rows as u32, cols: z_rows as u32, tokens: tokens as u32 };
        let tail_src_off = qkv_off + ((tokens - tail_tokens) * channels * 4) as u64;

        let t_sub = std::time::Instant::now();
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        self.ctx.submit_one(|cb| {
            unsafe {
                if let Some((gdn_buf, slot_off, conv_in_off, _, need_upload)) = gdn_resident {
                    let mut pre_bars = Vec::new();
                    if state_is_zero && conv_bytes > 0 {
                        self.ctx.device.cmd_fill_buffer(cb, gdn_buf.buffer, conv_in_off, conv_bytes, 0);
                        pre_bars.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(gdn_buf.buffer)
                                .offset(conv_in_off)
                                .size(conv_bytes),
                        );
                    } else if need_upload {
                        self.ctx.device.cmd_copy_buffer(
                            cb,
                            self.attn_k_buf.buffer,
                            gdn_buf.buffer,
                            &[vk::BufferCopy { src_offset: 0, dst_offset: slot_off, size: state_bytes }],
                        );
                        pre_bars.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(gdn_buf.buffer)
                                .offset(slot_off)
                                .size(state_bytes),
                        );
                        if conv_bytes > 0 {
                            self.ctx.device.cmd_copy_buffer(
                                cb,
                                self.f32_w_buf.buffer,
                                gdn_buf.buffer,
                                &[vk::BufferCopy { src_offset: off_hist, dst_offset: conv_in_off, size: conv_bytes }],
                            );
                            pre_bars.push(
                                vk::BufferMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(gdn_buf.buffer)
                                    .offset(conv_in_off)
                                    .size(conv_bytes),
                            );
                        }
                    } else if !state_is_zero {
                        if allow_retry && !self.flags.no_verify {
                            self.ctx.device.cmd_copy_buffer(
                                cb,
                                gdn_buf.buffer,
                                self.attn_k_buf.buffer,
                                &[vk::BufferCopy { src_offset: slot_off, dst_offset: 0, size: state_bytes }],
                            );
                            pre_bars.push(
                                vk::BufferMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(gdn_buf.buffer)
                                    .offset(slot_off)
                                    .size(state_bytes),
                            );
                        } else {
                            self.ctx.device.cmd_copy_buffer(
                                cb,
                                self.attn_k_buf.buffer,
                                gdn_buf.buffer,
                                &[vk::BufferCopy { src_offset: 0, dst_offset: slot_off, size: state_bytes }],
                            );
                            pre_bars.push(
                                vk::BufferMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(gdn_buf.buffer)
                                    .offset(slot_off)
                                    .size(state_bytes),
                            );
                        }
                    }
                    if !pre_bars.is_empty() {
                        self.ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &pre_bars,
                            &[],
                        );
                    }
                }
                if let Some(ref an) = add_norm {
                    self.record_add_norm(cb, an, tokens);
                }
                self.record_gemm_multi(cb, &self.dev_y_buf, &multi);
                if let Some((gdn_buf, _, conv_in_off, conv_out_off, _)) = gdn_resident {
                    if conv_bytes > 0 {
                        if tokens >= hist_len {
                            self.ctx.device.cmd_copy_buffer(
                                cb,
                                self.dev_y_buf.buffer,
                                gdn_buf.buffer,
                                &[vk::BufferCopy { src_offset: tail_src_off, dst_offset: conv_out_off, size: conv_bytes }],
                            );
                        } else {
                            let keep_bytes = ((hist_len - tokens) * channels * 4) as u64;
                            let mut regions = Vec::with_capacity(2);
                            if keep_bytes > 0 {
                                regions.push(vk::BufferCopy {
                                    src_offset: conv_in_off + (tokens * channels * 4) as u64,
                                    dst_offset: conv_out_off,
                                    size: keep_bytes,
                                });
                            }
                            if tail_bytes > 0 {
                                regions.push(vk::BufferCopy {
                                    src_offset: qkv_off,
                                    dst_offset: conv_out_off + keep_bytes,
                                    size: tail_bytes,
                                });
                            }
                            if regions.len() == 1 && keep_bytes > 0 {
                                self.ctx.device.cmd_copy_buffer(cb, gdn_buf.buffer, gdn_buf.buffer, &regions);
                            } else {
                                if keep_bytes > 0 {
                                    self.ctx.device.cmd_copy_buffer(cb, gdn_buf.buffer, gdn_buf.buffer, &regions[..1]);
                                }
                                if tail_bytes > 0 {
                                    self.ctx.device.cmd_copy_buffer(cb, self.dev_y_buf.buffer, gdn_buf.buffer, &[regions[regions.len() - 1]]);
                                }
                            }
                        }
                    }
                } else if tail_bytes > 0 {
                    let region = vk::BufferCopy { src_offset: tail_src_off, dst_offset: state_bytes, size: tail_bytes };
                    self.ctx.device.cmd_copy_buffer(cb, self.dev_y_buf.buffer, self.f32_y_buf.buffer, &[region]);
                }

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_conv.pipeline);
                p_conv.bind_prepared(cb, conv_set);
                self.ctx.device.cmd_push_constants(cb, p_conv.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&conv_push));
                self.ctx.device.cmd_dispatch(cb, (channels as u32).div_ceil(64), (tokens as u32).div_ceil(16), 1);

                let b_conv = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.mmq_buf.buffer)
                    .offset(off_conv)
                    .size(sz_conv);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b_conv], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_wy.pipeline);
                p_wy.bind_prepared(cb, wy_set);
                self.ctx.device.cmd_push_constants(cb, p_wy.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&wy_push));
                self.ctx.device.cmd_dispatch(cb, heads as u32, num_chunks as u32, 1);

                let b_wy = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.mmq_buf.buffer)
                    .offset(off_qn)
                    .size(off_rec - off_qn);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b_wy], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_scan.pipeline);
                p_scan.bind_prepared(cb, scan_set);
                self.ctx.device.cmd_push_constants(cb, p_scan.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&scan_push));
                self.ctx.device.cmd_dispatch(cb, 2, heads as u32, 1);

                let mut post_scan_bars = vec![vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.mmq_buf.buffer)
                    .offset(off_rec)
                    .size(sz_rec)];
                if gdn_resident.is_none() {
                    post_scan_bars.push(
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.attn_k_buf.buffer)
                            .offset(0)
                            .size(state_bytes),
                    );
                }
                if multi.needs_f32 && multi.v_multi.is_some() {
                    post_scan_bars.push(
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
                    post_scan_bars.push(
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
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &post_scan_bars,
                    &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_gate.pipeline);
                p_gate.bind_prepared(cb, gate_set);
                self.ctx.device.cmd_push_constants(cb, p_gate.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gate_push));
                self.ctx.device.cmd_dispatch(cb, (tokens as u32).div_ceil(4), heads as u32, 1);

                if gdn_resident.is_none() {
                    let st_copy = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: state_bytes };
                    self.ctx.device.cmd_copy_buffer(cb, self.attn_k_buf.buffer, self.f32_y_buf.buffer, &[st_copy]);
                }

                let b_xq = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(xq_out_off)
                    .size(xq_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[b_xq],
                    &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp_out.pipeline);
                gp_out.bind_prepared(cb, gset);
                self.ctx.device.cmd_push_constants(cb, gp_out.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gemm_push));
                self.ctx.device.cmd_dispatch(cb, (t_out.n_rows as u32).div_ceil(tr_out), (tokens as u32).div_ceil(tt_out), 1);

                if let Some(vs) = vset {
                    let bv = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(out_buf.buffer)
                        .offset(out_off)
                        .size(out_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[bv], &[],
                    );
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp.pipeline);
                    vp.bind_prepared(cb, vs);
                    self.ctx.device.cmd_push_constants(cb, vp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&vpush));
                    self.ctx.device.cmd_dispatch(cb, (tokens as u32).div_ceil(4), 1, 1);
                }

                if gdn_resident.is_none() {
                    let b_y_host = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.f32_y_buf.buffer)
                        .offset(0)
                        .size(state_bytes + tail_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(), &[], &[b_y_host], &[],
                    );
                }
                if d_dst_slot.is_none() {
                    barrier(&self.ctx, cb, self.py_buf.buffer);
                }
                barrier(&self.ctx, cb, self.verify_out_buf.buffer);
            }
            Ok(())
        })?;

        let gpu_ms = t_sub.elapsed().as_secs_f64() * 1e3;
        let t_rd = std::time::Instant::now();
        if let Some(fail_bit) = self.check_freivalds_header(&verify_names, verify_stride, false)? {
            if fail_bit == usize::MAX {
                eprintln!("bitflip: non-finite GDN GPU output on '{out_name}'");
            }
            if allow_retry {
                self.verify_weights(true)?;
                return self.gdn_prefill_gpu_inner(
                    qkv_name, z_name, beta_name, alpha_name, out_name,
                    h, gpu_res, d_dst_slot, gpu_state, tokens, state, conv_hist, state_is_zero,
                    conv_w, dt_bias, ssm_a, ssm_norm, heads, kv_heads, s, kernel, eps, out, false,
                );
            }
            let bad_name = if fail_bit == usize::MAX {
                out_name
            } else {
                verify_names.get(fail_bit).copied().unwrap_or(out_name)
            };
            bail!("GDN verification failed for '{bad_name}' after repair");
        }

        if d_dst_slot.is_none() {
            self.py_buf.read(out)?;
        }
        if gdn_resident.is_some() {
            if let Some((_, gpu_valid, conv_parity)) = gpu_state.as_mut() {
                **gpu_valid = true;
                **conv_parity = 1 - **conv_parity;
            }
        } else {
            let mut packed = vec![0u32; state.len() / 2];
            self.f32_y_buf.read_at(0, &mut packed)?;
            Self::unpack_gdn_state_f16(&packed, state, heads, s);
            if tail_tokens > 0 {
                if tokens >= hist_len {
                    self.f32_y_buf.read_at(state_bytes, conv_hist)?;
                } else {
                    let keep = hist_len - tokens;
                    conv_hist.copy_within(tokens * channels..hist_len * channels, 0);
                    self.f32_y_buf.read_at(state_bytes, &mut conv_hist[keep * channels..])?;
                }
            }
        }
        if timing {
            let rd_ms = t_rd.elapsed().as_secs_f64() * 1e3;
            eprintln!("timing_gdn '{out_name}' (tok={tokens}): multi={multi_ms:.2}ms prep={prep_ms:.2}ms gpu={gpu_ms:.2}ms read={rd_ms:.2}ms");
        }
        Ok(true)
    }


}
