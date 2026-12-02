use super::*;
use anyhow::{bail, Result};
use ash::vk;

impl Runtime {
    pub fn moe_stage1_gpu(
        &self,
        h: &[f32],
        tokens: usize,
        router_name: &str,
        gate_s_name: &str,
        up_s_name: &str,
        down_s_name: &str,
        n_expert: usize,
        n_ff: usize,
        n_embd: usize,
        router_out: &mut [f32],
    ) -> Result<bool> {
        self.moe_stage1_gpu_inner(
            h, None, tokens, router_name, gate_s_name, up_s_name, down_s_name,
            n_expert, n_ff, n_embd, router_out, None, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_stage1_gpu_inner(
        &self,
        h: &[f32],
        gpu_res: Option<GpuResidualCfg<'_>>,
        tokens: usize,
        router_name: &str,
        gate_s_name: &str,
        up_s_name: &str,
        down_s_name: &str,
        n_expert: usize,
        n_ff: usize,
        n_embd: usize,
        router_out: &mut [f32],
        shared_gates_out: Option<&mut [f32]>,
        allow_retry: bool,
    ) -> Result<bool> {
        let allow_dot4 = self.flags.allow_dot4();
        if !allow_dot4
            || self.flags.no_grouped_moe
            || self.flags.no_moe_stage1
            || tokens == 0
            || n_embd % 64 != 0
            || n_ff % 64 != 0
            || n_ff % 4 != 0
            || (gpu_res.is_none() && h.len() != tokens * n_embd)
            || router_out.len() != tokens * n_expert
        {
            return Ok(false);
        }
        let (Some(qp), Some(spq)) = (self.quantize_x_q8_1.get(), self.silu_mul_q8_1.get()) else {
            return Ok(false);
        };
        let t_r = self.tensor(router_name)?;
        let t_g = self.tensor(gate_s_name)?;
        let t_u = self.tensor(up_s_name)?;
        let t_d = self.tensor(down_s_name)?;
        if t_r.n_in != n_embd
            || t_r.n_rows != n_expert
            || t_g.n_in != n_embd
            || t_g.n_rows != n_ff
            || t_u.n_in != n_embd
            || t_u.n_rows != n_ff
            || t_d.n_in != n_ff
            || t_d.n_rows != n_embd
            || !matches!(t_r.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
            || !matches!(t_g.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
            || !matches!(t_u.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
            || !matches!(t_d.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23)
        {
            return Ok(false);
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
        let (Some((p_r, tr_r, tt_r, dot_r)), Some((p_g, tr_g, tt_g, dot_g)), Some((p_u, tr_u, tt_u, dot_u)), Some((p_d, tr_d, tt_d, dot_d))) = (
            pick_pipe(t_r), pick_pipe(t_g), pick_pipe(t_u), pick_pipe(t_d),
        ) else {
            return Ok(false);
        };

        let h_bytes = (tokens * n_embd * 4) as u64;
        let act_off = (h_bytes + 255) & !255u64;
        let act_bytes = (tokens * n_ff * 4) as u64;
        let gs_bytes = act_bytes;
        let us_off = (gs_bytes + 255) & !255u64;
        let sm_total = us_off + gs_bytes;
        let router_bytes = (tokens * n_expert * 4) as u64;
        let sg_off = (router_bytes + 255) & !255u64;
        let sg_bytes = if gpu_res.and_then(|r| r.shared_gate_w).is_some() { (tokens * 4) as u64 } else { 0 };
        let down_bytes = h_bytes;
        let h_xq_blocks = (tokens * (n_embd / 32)) as u32;
        let h_xq_bytes = (h_xq_blocks as u64) * 40;
        let act_xq_blocks = (tokens * (n_ff / 32)) as u32;
        let act_xq_bytes = (act_xq_blocks as u64) * 40;

        if act_off + act_bytes > self.px_buf.size
            || h_xq_bytes > self.attn_g_buf.size
            || act_xq_bytes > self.xq_buf.size
            || sm_total > self.sm_s_buf.size
            || sg_off + sg_bytes > self.py_buf.size
            || down_bytes > self.f32_x_buf.size
            || ((4 * tokens * 8) as u64) > self.verify_out_buf.size
        {
            return Ok(false);
        }

        let do_verify = tokens >= 16 && !self.flags.no_verify;
        let all_dot_h = dot_r && dot_g && dot_u;
        let vp_d = if dot_d {
            self.verify_gemm_q8_pipeline.get().unwrap()
        } else {
            self.verify_gemm_pipeline.get().unwrap()
        };
        let (add_norm, qh_set) = if let Some(res) = gpu_res {
            let mut params: Vec<u8> = Vec::with_capacity(n_embd * 8 + 512);
            let push_aligned = |buf: &mut Vec<u8>, data: &[f32]| -> u64 {
                while buf.len() % 256 != 0 { buf.push(0); }
                let off = buf.len() as u64;
                buf.extend_from_slice(bytemuck::cast_slice(data));
                off
            };
            let off_nw = push_aligned(&mut params, res.norm_w);
            let off_shw = res.shared_gate_w.map(|w| push_aligned(&mut params, w));
            if (params.len() as u64) > self.f32_w_buf.size {
                return Ok(false);
            }
            self.f32_w_buf.write(&params)?;
            let need_f32 = !all_dot_h;
            let an = self.prepare_add_norm(res, tokens, n_embd, off_nw, off_shw, &self.attn_g_buf, sg_off, need_f32)?;
            (Some(an), None)
        } else {
            self.px_buf.write(h)?;
            let qs = qp.prepare_ranges(&[
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes },
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
            ]);
            (None, Some(qs))
        };
        let r_set = p_r.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_r.buffer_index].buffer, offset: 0, size: t_r.n_bytes },
            if dot_r {
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes }
            } else {
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes }
            },
            BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: router_bytes },
        ]);
        let g_set = p_g.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_g.buffer_index].buffer, offset: 0, size: t_g.n_bytes },
            if dot_g {
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes }
            } else {
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes }
            },
            BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: gs_bytes },
        ]);
        let u_set = p_u.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_u.buffer_index].buffer, offset: 0, size: t_u.n_bytes },
            if dot_u {
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes }
            } else {
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes }
            },
            BufferSlice { buffer: self.sm_s_buf.buffer, offset: us_off, size: gs_bytes },
        ]);
        let smq_set = spq.prepare_ranges(&[
            BufferSlice { buffer: self.sm_s_buf.buffer, offset: 0, size: gs_bytes },
            BufferSlice { buffer: self.sm_s_buf.buffer, offset: us_off, size: gs_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes },
            BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
        ]);
        let d_set = p_d.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_d.buffer_index].buffer, offset: 0, size: t_d.n_bytes },
            if dot_d {
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes }
            } else {
                BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes }
            },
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
                    (router_name, &self.py_buf, 0, router_bytes, n_expert, t_r),
                    (gate_s_name, &self.sm_s_buf, 0, gs_bytes, n_ff, t_g),
                    (up_s_name, &self.sm_s_buf, us_off, gs_bytes, n_ff, t_u),
                ],
            )
        } else {
            None
        };
        let vs_d = if do_verify && (16 + tokens * 8) as u64 <= self.verify_out_buf.size {
            t_d.freivalds_offset.map(|fo| {
                vp_d.prepare_ranges(&[
                    BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: down_bytes },
                    if dot_d {
                        BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes }
                    } else {
                        BufferSlice { buffer: self.px_buf.buffer, offset: act_off, size: act_bytes }
                    },
                    BufferSlice { buffer: self.freivalds_buf.buffer, offset: fo * 4, size: (t_d.n_in * 4) as u64 },
                    BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                ])
            })
        } else {
            None
        };

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemmPush { rows: u32, cols: u32, tokens: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyGemmPush { rows: u32, cols: u32, tokens: u32, norm: f32, target_mask: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct SiluQ8Push { tokens: u32, x_blocks: u32, write_f32: u32 }
        let pr = GemmPush { rows: n_expert as u32, cols: n_embd as u32, tokens: tokens as u32 };
        let pg = GemmPush { rows: n_ff as u32, cols: n_embd as u32, tokens: tokens as u32 };
        let pd = GemmPush { rows: n_embd as u32, cols: n_ff as u32, tokens: tokens as u32 };
        let vd_push = VerifyGemmPush {
            rows: n_embd as u32,
            cols: n_ff as u32,
            tokens: tokens as u32,
            norm: t_d.freivalds_norm,
            target_mask: 8,
        };
        let write_act_f32 = !dot_d;
        let act_x_blocks = (n_ff / 32) as u32;
        let smq_push = SiluQ8Push {
            tokens: tokens as u32,
            x_blocks: act_x_blocks,
            write_f32: if write_act_f32 { 1 } else { 0 },
        };
        let has_verify = v_multi.is_some() || vs_d.is_some();
        if has_verify {
            self.verify_out_buf.write(&[0u32, u32::MAX])?;
        }

        self.ctx.submit_one(|cb| {
            unsafe {
                if let Some(ref an) = add_norm {
                    self.record_add_norm(cb, an, tokens);
                } else if let Some(qs) = qh_set {
                    let q_push = [tokens as u32, (n_embd / 32) as u32];
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                    qp.bind_prepared(cb, qs);
                    self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&q_push));
                    self.ctx.device.cmd_dispatch(cb, q_push[1], q_push[0].div_ceil(8), 1);

                    let b_hxq = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.attn_g_buf.buffer)
                        .offset(0)
                        .size(h_xq_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_hxq], &[],
                    );
                }

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_r.pipeline);
                p_r.bind_prepared(cb, r_set);
                self.ctx.device.cmd_push_constants(cb, p_r.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pr));
                self.ctx.device.cmd_dispatch(cb, (n_expert as u32).div_ceil(tr_r), (tokens as u32).div_ceil(tt_r), 1);

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_g.pipeline);
                p_g.bind_prepared(cb, g_set);
                self.ctx.device.cmd_push_constants(cb, p_g.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pg));
                self.ctx.device.cmd_dispatch(cb, (n_ff as u32).div_ceil(tr_g), (tokens as u32).div_ceil(tt_g), 1);

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_u.pipeline);
                p_u.bind_prepared(cb, u_set);
                self.ctx.device.cmd_push_constants(cb, p_u.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pg));
                self.ctx.device.cmd_dispatch(cb, (n_ff as u32).div_ceil(tr_u), (tokens as u32).div_ceil(tt_u), 1);

                let b_sm = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.sm_s_buf.buffer)
                    .offset(0)
                    .size(sm_total);
                let b_py = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.py_buf.buffer)
                    .offset(0)
                    .size(router_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b_sm, b_py], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, spq.pipeline);
                spq.bind_prepared(cb, smq_set);
                self.ctx.device.cmd_push_constants(cb, spq.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&smq_push));
                self.ctx.device.cmd_dispatch(cb, act_x_blocks, (tokens as u32).div_ceil(8), 1);

                if let Some((vm, vm_set, ref vm_push, _, vm_gx)) = v_multi {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vm.pipeline);
                    vm.bind_prepared(cb, vm_set);
                    self.ctx.device.cmd_push_constants(cb, vm.layout, vk::ShaderStageFlags::COMPUTE, 0, vm_push);
                    self.ctx.device.cmd_dispatch(cb, vm_gx, 1, 1);
                }

                let mut act_bars = [vk::BufferMemoryBarrier::default(); 2];
                let mut act_cnt = 1usize;
                act_bars[0] = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(0)
                    .size(act_xq_bytes);
                if write_act_f32 {
                    act_bars[1] = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.px_buf.buffer)
                        .offset(act_off)
                        .size(act_bytes);
                    act_cnt = 2;
                }
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &act_bars[..act_cnt], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_d.pipeline);
                p_d.bind_prepared(cb, d_set);
                self.ctx.device.cmd_push_constants(cb, p_d.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&pd));
                self.ctx.device.cmd_dispatch(cb, (n_embd as u32).div_ceil(tr_d), (tokens as u32).div_ceil(tt_d), 1);

                if let Some(vs) = vs_d {
                    let b_dn = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.f32_x_buf.buffer)
                        .offset(0)
                        .size(down_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_dn], &[],
                    );
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_d.pipeline);
                    vp_d.bind_prepared(cb, vs);
                    self.ctx.device.cmd_push_constants(cb, vp_d.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&vd_push));
                    self.ctx.device.cmd_dispatch(cb, if dot_d { (tokens as u32).div_ceil(4) } else { tokens as u32 }, 1, 1);
                }

                if has_verify {
                    barrier(&self.ctx, cb, self.verify_out_buf.buffer);
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;

        if has_verify {
            let mut hdr = [0u32; 2];
            self.verify_out_buf.read(&mut hdr)?;
            if hdr[0] != 0 {
                let fail_name = if (hdr[0] & 7) != 0 {
                    let names = v_multi.as_ref().map(|v| v.3.as_slice()).unwrap_or(&[]);
                    let fail_idx = self.check_freivalds_header(names, names.len().max(1), false)?;
                    fail_idx.and_then(|i| names.get(i).copied()).unwrap_or(router_name)
                } else {
                    let _ = self.check_freivalds_header(&[down_s_name], 1, false)?;
                    down_s_name
                };
                if allow_retry {
                    self.verify_weights(true)?;
                    return self.moe_stage1_gpu_inner(
                        h, gpu_res, tokens, router_name, gate_s_name, up_s_name, down_s_name,
                        n_expert, n_ff, n_embd, router_out, shared_gates_out, false,
                    );
                }
                bail!("Freivalds verification failed for '{fail_name}' after repair");
            }
        }
        self.py_buf.read_at(0, router_out)?;
        if let Some(sg_out) = shared_gates_out {
            if sg_bytes > 0 && sg_out.len() == tokens {
                self.py_buf.read_at(sg_off, sg_out)?;
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        h: &[f32],
        tokens: usize,
        n_used: usize,
        tiles_up_n16: &[[u32; 4]],
        tiles_up_n64: &[[u32; 4]],
        tiles_down_n16: &[[u32; 4]],
        tiles_down_n64: &[[u32; 4]],
        assign_tok: &[u32],
        slot_assign: &[u32],
        slot_weight: &[f32],
        base_down_s: Option<(&[f32], &[f32])>,
    ) -> Result<Option<(Vec<f32>, bool)>> {
        let n_embd = self.tensor(gate_name)?.n_in;
        let mut out = vec![0.0f32; tokens * n_embd];
        let Some(bad) = self.moe_grouped_into(
            gate_name, up_name, down_name, h, tokens, n_used,
            tiles_up_n16, tiles_up_n64, tiles_down_n16, tiles_down_n64,
            assign_tok, &[], slot_assign, slot_weight, base_down_s, None, false, None, &mut out,
        )? else {
            return Ok(None);
        };
        Ok(Some((out, bad)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_into(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        h: &[f32],
        tokens: usize,
        n_used: usize,
        tiles_up_n16: &[[u32; 4]],
        tiles_up_n64: &[[u32; 4]],
        tiles_down_n16: &[[u32; 4]],
        tiles_down_n64: &[[u32; 4]],
        assign_tok: &[u32],
        assign_exp: &[u32],
        slot_assign: &[u32],
        slot_weight: &[f32],
        base_down_s: Option<(&[f32], &[f32])>,
        shared_gates_gpu: Option<&[f32]>,
        reuse_stage1: bool,
        d_dst_slot: Option<usize>,
        out: &mut [f32],
    ) -> Result<Option<bool>> {
        if self.flags.no_grouped_moe || !self.flags.allow_dot4() {
            return Ok(None);
        }
        if tokens == 0 || assign_tok.is_empty() {
            return Ok(None);
        }
        let t_gate = self.tensor(gate_name)?;
        let t_up = self.tensor(up_name)?;
        let t_down = self.tensor(down_name)?;
        if t_gate.ty != t_up.ty
            || t_gate.n_in != t_up.n_in
            || t_gate.n_rows != t_up.n_rows
            || t_gate.n_in % 128 != 0
            || t_down.n_in % 128 != 0
        {
            return Ok(None);
        }
        let (
            Some(gu4),
            Some(gu8),
            Some(gu16),
            Some(gu32),
            Some(gu64),
            Some(dn4),
            Some(dn8),
            Some(dn16),
            Some(dn32),
            Some(dn64),
            Some(scat),
        ) = (
            self.moe_gu_n4.get(&t_gate.ty),
            self.moe_gu_n8.get(&t_gate.ty),
            self.moe_gu_n16.get(&t_gate.ty),
            self.moe_gu_n32.get(&t_gate.ty),
            self.moe_gu_n64.get(&t_gate.ty),
            self.moe_dn_n4.get(&t_down.ty),
            self.moe_dn_n8.get(&t_down.ty),
            self.moe_dn_n16.get(&t_down.ty),
            self.moe_dn_n32.get(&t_down.ty),
            self.moe_dn_n64.get(&t_down.ty),
            self.moe_scatter_add.get(),
        ) else {
            return Ok(None);
        };

        let n_in = t_gate.n_in;
        let n_ff = t_down.n_in;
        let n_embd = n_in;
        let total_assigns = assign_tok.len();
        if (!reuse_stage1 && h.len() != tokens * n_in)
            || (d_dst_slot.is_none() && out.len() != tokens * n_embd)
            || slot_assign.len() != tokens * n_used
            || slot_weight.len() != tokens * n_used
        {
            bail!("moe_grouped shape mismatch");
        }

        let h_bytes = (tokens * n_in * 4) as u64;
        let h_xq_blocks = (tokens * (n_in / 32)) as u32;
        let h_xq_bytes = (h_xq_blocks as u64) * 40;
        let act_xq_blocks = (total_assigns * (n_ff / 32)) as u32;
        let act_xq_bytes = (act_xq_blocks as u64) * 40;
        let downs_bytes = (total_assigns * n_embd * 2) as u64;
        let r_tiles = n_ff.div_ceil(64);
        let off_gu_rad = (downs_bytes + 255) & !255u64;
        let gu_rad_bytes = ((total_assigns * r_tiles * 2 * 4) as u64).max(4);
        let out_bytes = (tokens * n_embd * 4) as u64;
        let out_buf = if d_dst_slot.is_some() { &self.dev_delta_buf } else { &self.py_buf };
        let out_off = d_dst_slot.map(|slot| (slot as u64) * GPU_RES_SLOT_BYTES).unwrap_or(0);

        if h_bytes > self.px_buf.size
            || h_xq_bytes > self.attn_g_buf.size
            || act_xq_bytes > self.xq_buf.size
            || off_gu_rad + gu_rad_bytes > self.mmq_buf.size
            || out_off + out_bytes > out_buf.size
        {
            return Ok(None);
        }
        if let Some((ds, sg)) = base_down_s {
            if ds.len() != tokens * n_embd || sg.len() != tokens || (ds.len() * 4) as u64 > self.f32_x_buf.size {
                return Ok(None);
            }
        }
        if reuse_stage1 {
            if shared_gates_gpu.map(|sg| sg.len() != tokens).unwrap_or(true) || out_bytes > self.f32_x_buf.size {
                return Ok(None);
            }
        }

        let mut meta: Vec<u8> = Vec::with_capacity(256 << 10);
        let push_aligned = |meta: &mut Vec<u8>, bytes: &[u8]| -> (u64, u64) {
            while meta.len() % 256 != 0 {
                meta.push(0);
            }
            let off = meta.len() as u64;
            meta.extend_from_slice(bytes);
            if bytes.is_empty() {
                meta.extend_from_slice(&[0u8; 16]);
            }
            (off, (meta.len() as u64) - off)
        };

        let bucket_tiles = |n16: &[[u32; 4]], n64: &[[u32; 4]]| -> (Vec<[u32; 4]>, [(u32, u32); 5]) {
            let mut out: Vec<[u32; 4]> = Vec::with_capacity(n16.len() + n64.len());
            let ranges = [
                (0u32, 4u32),
                (5u32, 8u32),
                (9u32, 16u32),
                (17u32, 32u32),
                (33u32, u32::MAX),
            ];
            let mut spans = [(0u32, 0u32); 5];
            for (bi, &(lo, hi)) in ranges.iter().enumerate() {
                let off = out.len() as u32;
                let src = if bi < 3 { n16 } else { n64 };
                out.extend(src.iter().copied().filter(|t| t[3] >= lo && t[3] <= hi));
                spans[bi] = (off, (out.len() as u32) - off);
            }
            (out, spans)
        };
        let (tiles_up, up_spans) = bucket_tiles(tiles_up_n16, tiles_up_n64);
        let (off_tu, sz_tu) = push_aligned(&mut meta, bytemuck::cast_slice(&tiles_up));

        let (tiles_dn, dn_spans) = bucket_tiles(tiles_down_n16, tiles_down_n64);
        let (off_td, sz_td) = push_aligned(&mut meta, bytemuck::cast_slice(&tiles_dn));

        let (off_at, sz_at) = push_aligned(&mut meta, bytemuck::cast_slice(assign_tok));
        let (off_ae, sz_ae) = push_aligned(&mut meta, bytemuck::cast_slice(assign_exp));
        let (off_sa, sz_sa) = push_aligned(&mut meta, bytemuck::cast_slice(slot_assign));
        let (off_sw, sz_sw) = push_aligned(&mut meta, bytemuck::cast_slice(slot_weight));
        let sg_slice = base_down_s.map(|(_, sg)| sg).or(shared_gates_gpu);
        let (off_sg, sz_sg) = match sg_slice {
            Some(sg) => push_aligned(&mut meta, bytemuck::cast_slice(sg)),
            None => push_aligned(&mut meta, bytemuck::cast_slice(&[0.0f32; 4])),
        };
        if (meta.len() as u64) > self.f32_w_buf.size {
            return Ok(None);
        }

        if !reuse_stage1 {
            self.px_buf.write(h)?;
            if let Some((ds, _)) = base_down_s {
                self.f32_x_buf.write(ds)?;
            }
        }
        self.f32_w_buf.write(&meta)?;
        self.verify_out_buf.write(&[0u32, u32::MAX])?;

        let qp = self.quantize_x_q8_1.get().unwrap();
        let qset = if !reuse_stage1 {
            Some(qp.prepare_ranges(&[
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes },
                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
            ]))
        } else {
            None
        };

        let gu_ranges = [
            BufferSlice { buffer: self.buffers[t_gate.buffer_index].buffer, offset: 0, size: t_gate.n_bytes },
            BufferSlice { buffer: self.buffers[t_up.buffer_index].buffer, offset: 0, size: t_up.n_bytes },
            BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_tu, size: sz_tu },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_at, size: sz_at },
            BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gu_rad, size: gu_rad_bytes },
        ];
        let gu_pipes = [gu4, gu8, gu16, gu32, gu64];
        let gu_sets: [Option<vk::DescriptorSet>; 5] =
            std::array::from_fn(|i| (up_spans[i].1 > 0).then(|| gu_pipes[i].prepare_ranges(&gu_ranges)));

        let dn_ranges = [
            BufferSlice { buffer: self.buffers[t_down.buffer_index].buffer, offset: 0, size: t_down.n_bytes },
            BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_td, size: sz_td },
            BufferSlice { buffer: self.mmq_buf.buffer, offset: 0, size: downs_bytes },
        ];
        let dn_pipes = [dn4, dn8, dn16, dn32, dn64];
        let dn_sets: [Option<vk::DescriptorSet>; 5] =
            std::array::from_fn(|i| (dn_spans[i].1 > 0).then(|| dn_pipes[i].prepare_ranges(&dn_ranges)));

        let add_base = sg_slice.is_some();
        let ds_size = if reuse_stage1 {
            out_bytes
        } else {
            base_down_s.map(|(ds, _)| (ds.len() * 4) as u64).unwrap_or(4)
        };
        let scat_set = scat.prepare_ranges(&[
            BufferSlice { buffer: self.mmq_buf.buffer, offset: 0, size: downs_bytes },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_sa },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sw, size: sz_sw },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: ds_size },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sg, size: sz_sg },
            BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
            BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: 4 },
        ]);

        let check_gu = gate_name != up_name
            && t_gate.freivalds_offset.is_some()
            && t_up.freivalds_offset.is_some();
        let v_moe_set = if tokens >= 16
            && !self.flags.no_verify
            && assign_exp.len() == total_assigns
            && ((16 + tokens * 8) as u64) <= self.verify_out_buf.size
        {
            match (self.verify_moe_pipeline.get(), t_down.freivalds_offset) {
                (Some(vp_moe), Some(fo)) => {
                    let n_exp_down = t_down.n_rows / n_embd;
                    let s_down_bytes = (n_exp_down * n_ff * 4) as u64;
                    let (sg_slice, su_slice) = if check_gu {
                        let s_gu_bytes = (n_exp_down * n_in * 4) as u64;
                        (
                            BufferSlice { buffer: self.freivalds_buf.buffer, offset: t_gate.freivalds_offset.unwrap() * 4, size: s_gu_bytes },
                            BufferSlice { buffer: self.freivalds_buf.buffer, offset: t_up.freivalds_offset.unwrap() * 4, size: s_gu_bytes },
                        )
                    } else {
                        let dummy = BufferSlice { buffer: self.freivalds_buf.buffer, offset: 0, size: 4 };
                        (dummy, dummy)
                    };
                    let set = vp_moe.prepare_ranges(&[
                        BufferSlice { buffer: out_buf.buffer, offset: out_off, size: out_bytes },
                        BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: ds_size },
                        BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sg, size: sz_sg },
                        BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sa, size: sz_sa },
                        BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_sw, size: sz_sw },
                        BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_ae, size: sz_ae },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: act_xq_bytes },
                        BufferSlice { buffer: self.freivalds_buf.buffer, offset: fo * 4, size: s_down_bytes },
                        BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                        BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: h_xq_bytes },
                        BufferSlice { buffer: self.mmq_buf.buffer, offset: off_gu_rad, size: gu_rad_bytes },
                        sg_slice,
                        su_slice,
                    ]);
                    Some((vp_moe, set))
                }
                _ => None,
            }
        } else {
            None
        };

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct MoeGuPush { a: u32, b: u32, c: u32, d: u32, e: u32 }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct MoePush { a: u32, b: u32, c: u32, d: u32 }
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyMoePush {
            tokens: u32, rows_out: u32, cols_ff: u32, n_used: u32,
            add_base: u32, cols_in: u32, r_tiles: u32, check_gu: u32,
        }

        self.ctx.submit_one(|cb| {
            unsafe {
                if let Some(qs) = qset {
                    let q_push = [tokens as u32, (n_in / 32) as u32];
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                    qp.bind_prepared(cb, qs);
                    self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&q_push));
                    self.ctx.device.cmd_dispatch(cb, q_push[1], q_push[0].div_ceil(8), 1);

                    let b_hxq = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.attn_g_buf.buffer)
                        .offset(0)
                        .size(h_xq_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_hxq], &[],
                    );
                }

                for (i, sets_opt) in gu_sets.iter().enumerate() {
                    if let Some(&set) = sets_opt.as_ref() {
                        let (off, len) = up_spans[i];
                        let push = MoeGuPush { a: n_ff as u32, b: n_in as u32, c: off, d: tokens as u32, e: total_assigns as u32 };
                        self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gu_pipes[i].pipeline);
                        gu_pipes[i].bind_prepared(cb, set);
                        self.ctx.device.cmd_push_constants(cb, gu_pipes[i].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        self.ctx.device.cmd_dispatch(cb, len, 1, 1);
                    }
                }

                let b_act = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(0)
                    .size(act_xq_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b_act], &[],
                );

                for (i, sets_opt) in dn_sets.iter().enumerate() {
                    if let Some(&set) = sets_opt.as_ref() {
                        let (off, len) = dn_spans[i];
                        let push = MoePush { a: n_embd as u32, b: n_ff as u32, c: off, d: total_assigns as u32 };
                        self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, dn_pipes[i].pipeline);
                        dn_pipes[i].bind_prepared(cb, set);
                        self.ctx.device.cmd_push_constants(cb, dn_pipes[i].layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        self.ctx.device.cmd_dispatch(cb, len, 1, 1);
                    }
                }

                let b_dn = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.mmq_buf.buffer)
                    .offset(0)
                    .size(off_gu_rad + gu_rad_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b_dn], &[],
                );

                let push_scat = MoePush {
                    a: tokens as u32,
                    b: n_embd as u32,
                    c: n_used as u32,
                    d: if add_base { 1 } else { 0 },
                };
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, scat.pipeline);
                scat.bind_prepared(cb, scat_set);
                self.ctx.device.cmd_push_constants(cb, scat.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push_scat));
                self.ctx.device.cmd_dispatch(cb, tokens as u32, (n_embd as u32).div_ceil(4).div_ceil(256), 1);

                if let Some((vp_moe, vs_moe)) = v_moe_set {
                    let b_out = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(out_buf.buffer)
                        .offset(out_off)
                        .size(out_bytes);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[b_out], &[],
                    );
                    let push_vm = VerifyMoePush {
                        tokens: tokens as u32,
                        rows_out: n_embd as u32,
                        cols_ff: n_ff as u32,
                        n_used: n_used as u32,
                        add_base: if add_base { 1 } else { 0 },
                        cols_in: n_in as u32,
                        r_tiles: r_tiles as u32,
                        check_gu: if check_gu { 1 } else { 0 },
                    };
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_moe.pipeline);
                    vp_moe.bind_prepared(cb, vs_moe);
                    self.ctx.device.cmd_push_constants(cb, vp_moe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push_vm));
                    self.ctx.device.cmd_dispatch(cb, tokens as u32, 1, 1);
                }

                if d_dst_slot.is_none() {
                    barrier(&self.ctx, cb, self.py_buf.buffer);
                }
                barrier(&self.ctx, cb, self.verify_out_buf.buffer);
            }
            Ok(())
        })?;

        let bad = self.check_freivalds_header(&[down_name, gate_name, up_name], 1, true)?.is_some();
        if d_dst_slot.is_none() {
            self.py_buf.read(out)?;
        }
        Ok(Some(bad))
    }


}
