use super::*;
use anyhow::{bail, Result};
use ash::vk;

impl Runtime {
    pub fn linear(
        &self,
        name: &str,
        x: &[f32],
        row_start: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let tensor = self.tensor(name)?;
        if x.len() != tensor.n_in || row_start + rows > tensor.n_rows {
            bail!("linear '{name}': invalid shape");
        }
        let pipeline = self.pipelines.get(&tensor.ty).unwrap();
        self.x_buf.write(x)?;
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push {
            rows: u32,
            cols: u32,
        }
        let push = Push {
            rows: rows as u32,
            cols: tensor.n_in as u32,
        };
        let weight = &self.buffers[tensor.buffer_index];
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
                pipeline.bind_ranges(cb, &[
                    BufferSlice { buffer: weight.buffer, offset: (row_start * tensor.row_bytes) as u64, size: (rows * tensor.row_bytes) as u64 },
                    BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: (tensor.n_in * 4) as u64 },
                    BufferSlice { buffer: self.y_buf.buffer, offset: 0, size: (rows * 4) as u64 },
                ]);
                self.ctx.device.cmd_push_constants(cb, pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                self.ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(4), 1, 1);
                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;
        let mut out = vec![0.0f32; rows];
        self.y_buf.read(&mut out)?;
        Ok(out)
    }

    pub fn linear_batch(&self, ops: &[BatchOp<'_>]) -> Result<Vec<Vec<f32>>> {
        if ops.is_empty() { return Ok(Vec::new()); }
        let mut x_offsets = Vec::new();
        let mut y_offsets = Vec::new();
        let mut x_bytes = 0u64;
        let mut y_rows = 0usize;
        for op in ops {
            let t = self.tensor(&op.name)?;
            if op.x.len() != t.n_in || op.row_start + op.rows > t.n_rows { bail!("batch range"); }
            x_offsets.push(x_bytes);
            y_offsets.push(y_rows);
            x_bytes += (t.n_in * 4) as u64;
            y_rows += op.rows;
        }
        for (op, &off) in ops.iter().zip(x_offsets.iter()) { self.x_buf.write_at(off, op.x)?; }
        let mut prepared: Vec<(&Pipeline, vk::DescriptorSet)> = Vec::new();
        for (op, &xo) in ops.iter().zip(x_offsets.iter()) {
            let t = self.tensor(&op.name)?;
            let pipeline = self.pipelines.get(&t.ty).ok_or_else(|| anyhow!("no pipeline for {}", t.ty))?;
            let w = &self.buffers[t.buffer_index];
            let set = pipeline.prepare_ranges(&[
                BufferSlice { buffer: w.buffer, offset: (op.row_start * t.row_bytes) as u64, size: (op.rows * t.row_bytes) as u64 },
                BufferSlice { buffer: self.x_buf.buffer, offset: xo, size: (t.n_in * 4) as u64 },
                BufferSlice { buffer: self.y_buf.buffer, offset: (y_offsets[prepared.len()] * 4) as u64, size: (op.rows * 4) as u64 },
            ]);
            prepared.push((pipeline, set));
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { rows: u32, cols: u32 }
        self.ctx.submit_one(|cb| {
            unsafe {
                for (i, op) in ops.iter().enumerate() {
                    let (pipeline, set) = prepared[i];
                    let push = Push { rows: op.rows as u32, cols: self.tensor(&op.name).unwrap().n_in as u32 };
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
                    pipeline.bind_prepared(cb, set);
                    self.ctx.device.cmd_push_constants(cb, pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    self.ctx.device.cmd_dispatch(cb, (op.rows as u32).div_ceil(4), 1, 1);
                }
                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;
        let mut out = Vec::new();
        for (op, &off) in ops.iter().zip(y_offsets.iter()) {
            let mut v = vec![0.0f32; op.rows];
            self.y_buf.read_at((off * 4) as u64, &mut v)?;
            out.push(v);
        }
        Ok(out)
    }


    pub fn gemm_prefill(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; tokens * rows];
        self.gemm_prefill_into(name, x, tokens, row_start, rows, &mut out)?;
        Ok(out)
    }

    pub fn gemm_prefill_into(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize, out: &mut [f32]) -> Result<()> {
        self.gemm_prefill_inner(name, x, tokens, row_start, rows, true, out)
    }


    fn gemm_prefill_inner(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize, allow_retry: bool, out: &mut [f32]) -> Result<()> {
        let t = self.tensor(name)?;
        if x.len() != tokens * t.n_in || row_start + rows > t.n_rows || out.len() != tokens * rows { bail!("gemm shape"); }
        if !matches!(t.ty, 0 | 23 | 2 | 8 | 11 | 12 | 13 | 14) {
            for i in 0..tokens {
                let row = self.linear(name, &x[i * t.n_in..(i + 1) * t.n_in], row_start, rows)?;
                out[i * rows..(i + 1) * rows].copy_from_slice(&row);
            }
            return Ok(());
        }
        if (x.len() * 4) as u64 > self.px_buf.size || (tokens * rows * 4) as u64 > self.py_buf.size { bail!("gemm buffers"); }
        let timing = self.flags.timing;
        let t_w = std::time::Instant::now();
        self.px_buf.write(x)?;
        let write_ms = t_w.elapsed().as_secs_f64() * 1e3;
        let verify_off = if tokens >= 16
            && row_start == 0
            && rows == t.n_rows
            && !self.flags.no_verify
            && (16 + tokens * 8) as u64 <= self.verify_out_buf.size
        {
            t.freivalds_offset
        } else {
            None
        };
        let vp = self.verify_gemm_pipeline.get().unwrap();
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct VerifyGemmPush { rows: u32, cols: u32, tokens: u32, norm: f32, target_mask: u32 }
        let vpush = VerifyGemmPush {
            rows: rows as u32,
            cols: t.n_in as u32,
            tokens: tokens as u32,
            norm: t.freivalds_norm,
            target_mask: 1,
        };
        let use_dot4 = self.flags.allow_dot4_tensor(t.ty, name)
            && (t.n_in % 64 == 0);
        if use_dot4 {
            if let Some((gp, tile_rows, tile_tokens)) = self.pick_gemm_dot4_pipeline(t.ty, rows, tokens) {
                let total_blocks = (tokens * (t.n_in / 32)) as u32;
                let xq_bytes = (total_blocks as u64) * 40;
                if xq_bytes > self.xq_buf.size { bail!("xq buffer too small"); }
                let (vp_d, vset_d, v_gx) = if let Some(off) = verify_off {
                    let vp_q8 = self.verify_gemm_q8_pipeline.get().unwrap();
                    let set = vp_q8.prepare_ranges(&[
                        BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: (tokens * rows * 4) as u64 },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_bytes },
                        BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t.n_in * 4) as u64 },
                        BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
                    ]);
                    self.verify_out_buf.write(&[0u32, u32::MAX])?;
                    (vp_q8, Some(set), (tokens as u32).div_ceil(4))
                } else {
                    (vp, None, tokens as u32)
                };
                let qp = self.quantize_x_q8_1.get().unwrap();
                let qset = qp.prepare_ranges(&[
                    BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: (x.len() * 4) as u64 },
                    BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_bytes },
                ]);
                let gset = gp.prepare_ranges(&[
                    BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: (row_start * t.row_bytes) as u64, size: (rows * t.row_bytes) as u64 },
                    BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_bytes },
                    BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: (tokens * rows * 4) as u64 },
                ]);
                #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                struct Push { rows: u32, cols: u32, tokens: u32 }
                let push = Push { rows: rows as u32, cols: t.n_in as u32, tokens: tokens as u32 };
                let t_g = std::time::Instant::now();
                self.ctx.submit_one(|cb| {
                    unsafe {
                        let q_push = [tokens as u32, (t.n_in / 32) as u32];
                        self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                        qp.bind_prepared(cb, qset);
                        self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&q_push));
                        self.ctx.device.cmd_dispatch(cb, q_push[1], q_push[0].div_ceil(8), 1);

                        let b = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.xq_buf.buffer)
                            .offset(0)
                            .size(xq_bytes);
                        self.ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[b],
                            &[],
                        );

                        self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp.pipeline);
                        gp.bind_prepared(cb, gset);
                        self.ctx.device.cmd_push_constants(cb, gp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                        self.ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(tile_rows), (tokens as u32).div_ceil(tile_tokens), 1);
                        if let Some(vs) = vset_d {
                            let bv = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.py_buf.buffer)
                                .offset(0)
                                .size((tokens * rows * 4) as u64);
                            self.ctx.device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[bv],
                                &[],
                            );
                            self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp_d.pipeline);
                            vp_d.bind_prepared(cb, vs);
                            self.ctx.device.cmd_push_constants(cb, vp_d.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&vpush));
                            self.ctx.device.cmd_dispatch(cb, v_gx, 1, 1);
                            barrier(&self.ctx, cb, self.verify_out_buf.buffer);
                        }
                        barrier(&self.ctx, cb, self.py_buf.buffer);
                    }
                    Ok(())
                })?;
                let gpu_ms = t_g.elapsed().as_secs_f64() * 1e3;
                let t_v = std::time::Instant::now();
                if vset_d.is_some() && self.check_freivalds_header(&[name], 1, false)?.is_some() {
                    if allow_retry {
                        self.verify_weights(true)?;
                        return self.gemm_prefill_inner(name, x, tokens, row_start, rows, false, out);
                    }
                    bail!("Freivalds verification failed for '{name}' after repair");
                }
                let ver_ms = t_v.elapsed().as_secs_f64() * 1e3;
                let t_r = std::time::Instant::now();
                self.py_buf.read(out)?;
                if timing {
                    let read_ms = t_r.elapsed().as_secs_f64() * 1e3;
                    eprintln!("timing {name} ({rows}x{}, tok={tokens}): write={write_ms:.2}ms gpu={gpu_ms:.2}ms ver_read={ver_ms:.2}ms alloc+read={read_ms:.2}ms", t.n_in);
                }
                return Ok(());
            }
        }
        let vset = verify_off.map(|off| {
            vp.prepare_ranges(&[
                BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: (tokens * rows * 4) as u64 },
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: (x.len() * 4) as u64 },
                BufferSlice { buffer: self.freivalds_buf.buffer, offset: off * 4, size: (t.n_in * 4) as u64 },
                BufferSlice { buffer: self.verify_out_buf.buffer, offset: 0, size: (16 + tokens * 8) as u64 },
            ])
        });
        if vset.is_some() {
            self.verify_out_buf.write(&[0u32, u32::MAX])?;
        }
        let use_mmq = t.ty == 23 && self.flags.mmq_conv;
        if use_mmq {
            let blocks = t.n_in / 256;
            let total = rows * blocks;
            let mmq_bytes = (total * 288) as u64;
            if mmq_bytes > self.mmq_buf.size { bail!("mmq scratch buffer too small"); }
            let conv = self.iq4xs_to_mmq.get().ok_or_else(|| anyhow!("mmq conversion pipeline missing"))?;
            #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct CPush { rows: u32, blocks: u32 }
            let cset = conv.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: (row_start * t.row_bytes) as u64, size: (rows * t.row_bytes) as u64 },
                BufferSlice { buffer: self.mmq_buf.buffer, offset: 0, size: mmq_bytes },
            ]);
            self.ctx.submit_one(|cb| {
                unsafe {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, conv.pipeline);
                    conv.bind_prepared(cb, cset);
                    self.ctx.device.cmd_push_constants(cb, conv.layout, vk::ShaderStageFlags::COMPUTE, 0,
                        bytemuck::bytes_of(&CPush { rows: rows as u32, blocks: blocks as u32 }));
                    self.ctx.device.cmd_dispatch(cb, ((total as u32) + 255u32) / 256u32, 1, 1);
                    barrier(&self.ctx, cb, self.mmq_buf.buffer);
                }
                Ok(())
            })?;
        }
        let p = if use_mmq {
            self.gemm_mmq.get().ok_or_else(|| anyhow!("mmq gemm pipeline missing"))?
        } else {
            self.gemm_pipeline(t.ty)?
        };
        let w = if use_mmq { &self.mmq_buf } else { &self.buffers[t.buffer_index] };
        let w_offset = if use_mmq { 0 } else { (row_start * t.row_bytes) as u64 };
        let xbuf = &self.px_buf;
        let set = p.prepare_ranges(&[
            BufferSlice { buffer: w.buffer, offset: w_offset, size: if use_mmq { (rows * (t.n_in/256) * 288) as u64 } else { (rows * t.row_bytes) as u64 } },
            BufferSlice { buffer: xbuf.buffer, offset: 0, size: (x.len() * 4) as u64 },
            BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: (tokens * rows * 4) as u64 },
        ]);
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { rows: u32, cols: u32, tokens: u32 }
        let push = Push { rows: rows as u32, cols: t.n_in as u32, tokens: tokens as u32 };
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                p.bind_prepared(cb, set);
                self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                self.ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(64), (tokens as u32).div_ceil(64), 1);
                if let Some(vs) = vset {
                    let bv = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.py_buf.buffer)
                        .offset(0)
                        .size((tokens * rows * 4) as u64);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[bv], &[],
                    );
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp.pipeline);
                    vp.bind_prepared(cb, vs);
                    self.ctx.device.cmd_push_constants(cb, vp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&vpush));
                    self.ctx.device.cmd_dispatch(cb, tokens as u32, 1, 1);
                    barrier(&self.ctx, cb, self.verify_out_buf.buffer);
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;
        if vset.is_some() && self.check_freivalds_header(&[name], 1, false)?.is_some() {
            if allow_retry {
                self.verify_weights(true)?;
                return self.gemm_prefill_inner(name, x, tokens, row_start, rows, false, out);
            }
            bail!("Freivalds verification failed for '{name}' after repair");
        }
        self.py_buf.read(out)?;
        Ok(())
    }

    /// Run multiple projections sharing the same `x` (`tokens * cols`) in one
    /// upload, one Q8_1 quantize, and one GPU submit.
    pub fn gemm_prefill_multi(
        &self,
        x: &[f32],
        tokens: usize,
        targets: &[(&str, usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let mut outs = vec![Vec::new(); targets.len()];
        self.gemm_prefill_multi_into(x, tokens, targets, &mut outs)?;
        Ok(outs)
    }

    pub fn gemm_prefill_multi_into(
        &self,
        x: &[f32],
        tokens: usize,
        targets: &[(&str, usize, usize)],
        outs: &mut [Vec<f32>],
    ) -> Result<()> {
        if outs.len() != targets.len() {
            bail!("gemm_prefill_multi_into output count mismatch");
        }
        if let Some(y_offsets) = self.gemm_prefill_multi_to_pybuf(x, tokens, targets, true)? {
            for (i, &(_, _, r)) in targets.iter().enumerate() {
                let need = tokens * r;
                if outs[i].len() != need {
                    outs[i].resize(need, 0.0);
                }
                self.py_buf.read_at((y_offsets[i] * 4) as u64, &mut outs[i])?;
            }
            return Ok(());
        }
        for (i, &(name, rs, r)) in targets.iter().enumerate() {
            let need = tokens * r;
            if outs[i].len() != need {
                outs[i].resize(need, 0.0);
            }
            self.gemm_prefill_into(name, x, tokens, rs, r, &mut outs[i])?;
        }
        Ok(())
    }

    pub(super) fn gemm_prefill_multi_to_pybuf(
        &self,
        x: &[f32],
        tokens: usize,
        targets: &[(&str, usize, usize)],
        allow_retry: bool,
    ) -> Result<Option<Vec<usize>>> {
        let Some(m) = self.prepare_gemm_multi_to_buf(x, tokens, &self.py_buf, targets, false)? else {
            return Ok(None);
        };
        if m.v_multi.is_some() {
            self.verify_out_buf.write(&[0u32, u32::MAX])?;
        }
        self.ctx.submit_one(|cb| {
            self.record_gemm_multi(cb, &self.py_buf, &m);
            if m.v_multi.is_some() {
                barrier(&self.ctx, cb, self.verify_out_buf.buffer);
            }
            barrier(&self.ctx, cb, self.py_buf.buffer);
            Ok(())
        })?;

        if let Some((_, _, _, ref v_names, _)) = m.v_multi {
            if let Some(fail_idx) = self.check_freivalds_header(v_names, v_names.len(), false)? {
                if allow_retry {
                    self.verify_weights(true)?;
                    return self.gemm_prefill_multi_to_pybuf(x, tokens, targets, false);
                }
                let bad_name = v_names.get(fail_idx).copied().unwrap_or(v_names[0]);
                bail!("Freivalds verification failed for '{bad_name}' after repair");
            }
        }
        Ok(Some(m.y_offsets))
    }

    pub(super) fn prepare_gemm_multi_to_buf<'a>(
        &'a self,
        x: &[f32],
        tokens: usize,
        dst_buf: &Buffer,
        targets: &[(&'a str, usize, usize)],
        x_on_gpu: bool,
    ) -> Result<Option<PreparedMulti<'a>>> {
        if targets.is_empty() {
            return Ok(Some(PreparedMulti {
                y_offsets: Vec::new(),
                y_cursor: 0,
                n_in: 0,
                tokens,
                needs_f32: false,
                qset: None,
                x_blocks: 0,
                xq_bytes: 0,
                gsets: Vec::new(),
                v_multi: None,
            }));
        }
        let n_in = self.tensor(targets[0].0)?.n_in;
        let x_bytes = (tokens * n_in * 4) as u64;
        if (!x_on_gpu && x.len() != tokens * n_in) || x_bytes > self.px_buf.size {
            return Ok(None);
        }
        let mut y_offsets = Vec::with_capacity(targets.len());
        let mut y_cursor = 0usize;
        let mut any_dot4 = false;
        let mut needs_f32 = false;
        let allow_dot4 = self.flags.allow_dot4();
        let mut pipelines: Vec<(&Pipeline, u32, u32, bool)> = Vec::with_capacity(targets.len());
        for &(name, rs, r) in targets {
            let t = self.tensor(name)?;
            if t.n_in != n_in || rs + r > t.n_rows || !matches!(t.ty, 0 | 2 | 8 | 11 | 12 | 13 | 14 | 23) {
                return Ok(None);
            }
            y_offsets.push(y_cursor);
            y_cursor += tokens * r;
            let use_dot4 = (allow_dot4 || t.ty == 12) && (n_in % 64 == 0);
            if use_dot4 {
                if let Some((p, tr, tt)) = self.pick_gemm_dot4_pipeline(t.ty, r, tokens) {
                    any_dot4 = true;
                    pipelines.push((p, tr, tt, true));
                    continue;
                }
            }
            if t.ty == 0 && n_in % 32 == 0 {
                if let Some(p_q8) = self.gemm_f32_q8x.get() {
                    any_dot4 = true;
                    pipelines.push((p_q8, 32, 64, true));
                    continue;
                }
            }
            let p = self.gemm_pipeline(t.ty)?;
            needs_f32 = true;
            pipelines.push((p, 64, 64, false));
        }
        if (y_cursor * 4) as u64 > dst_buf.size {
            return Ok(None);
        }
        let total_blocks = (tokens * (n_in / 32)) as u32;
        let xq_bytes = (total_blocks as u64) * 40;
        if any_dot4 && xq_bytes > self.xq_buf.size {
            return Ok(None);
        }

        if !x_on_gpu {
            self.px_buf.write(x)?;
        }
        let qp = self.quantize_x_q8_1.get().unwrap();
        let qset = if any_dot4 && !x_on_gpu {
            Some(qp.prepare_ranges(&[
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: x_bytes },
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_bytes },
            ]))
        } else {
            None
        };
        let mut gsets = Vec::with_capacity(targets.len());
        for (i, &(name, rs, r)) in targets.iter().enumerate() {
            let t = self.tensor(name)?;
            let (p, tr, tt, is_dot4) = pipelines[i];
            let x_slice = if is_dot4 {
                BufferSlice { buffer: self.xq_buf.buffer, offset: 0, size: xq_bytes }
            } else {
                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: x_bytes }
            };
            let set = p.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: (rs * t.row_bytes) as u64, size: (r * t.row_bytes) as u64 },
                x_slice,
                BufferSlice { buffer: dst_buf.buffer, offset: (y_offsets[i] * 4) as u64, size: (tokens * r * 4) as u64 },
            ]);
            gsets.push((set, tr, tt, r, p));
        }

        let do_verify = tokens >= 16
            && !self.flags.no_verify
            && targets.len() <= 4;
        let v_multi = if do_verify {
            let mut v_items = Vec::with_capacity(targets.len());
            for (i, &(name, rs, r)) in targets.iter().enumerate() {
                let t = self.tensor(name)?;
                if rs == 0 && r == t.n_rows && t.freivalds_offset.is_some() {
                    v_items.push((name, dst_buf, (y_offsets[i] * 4) as u64, (tokens * r * 4) as u64, r, t));
                }
            }
            let use_q8 = any_dot4 && !needs_f32 && self.verify_gemm_multi_q8_pipeline.get().is_some();
            if use_q8 {
                self.prepare_verify_multi(true, &self.xq_buf, 0, xq_bytes, n_in, tokens, &v_items)
            } else {
                self.prepare_verify_multi(false, &self.px_buf, 0, x_bytes, n_in, tokens, &v_items)
            }
        } else {
            None
        };

        Ok(Some(PreparedMulti {
            y_offsets,
            y_cursor,
            n_in,
            tokens,
            needs_f32,
            qset,
            x_blocks: (n_in / 32) as u32,
            xq_bytes,
            gsets,
            v_multi,
        }))
    }

    pub fn supports_gpu_residual(&self, tokens: usize, n_embd: usize) -> bool {
        let h_bytes = (tokens * n_embd * 4) as u64;
        let xq_bytes = ((tokens * (n_embd / 32)) as u64) * 40;
        tokens > 0
            && n_embd > 0
            && n_embd <= 4096
            && n_embd % 32 == 0
            && h_bytes <= GPU_RES_SLOT_BYTES
            && h_bytes <= self.f32_x_buf.size
            && h_bytes <= self.px_buf.size
            && xq_bytes <= self.xq_buf.size
            && xq_bytes <= self.attn_g_buf.size
            && self.add_rmsnorm_q8_1.get().is_some()
            && self.silu_mul_q8_1.get().is_some()
            && !self.flags.no_gpu_residual
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_add_norm(
        &self,
        res: GpuResidualCfg<'_>,
        tokens: usize,
        n_embd: usize,
        nw_off: u64,
        shw_off: Option<u64>,
        xq_dst_buf: &Buffer,
        sg_off: u64,
        write_f32: bool,
    ) -> Result<PreparedAddNorm> {
        let h_bytes = (tokens * n_embd * 4) as u64;
        let nw_bytes = (n_embd * 4) as u64;
        let xq_bytes = ((tokens * (n_embd / 32)) as u64) * 40;
        let p = self.add_rmsnorm_q8_1.get().unwrap();
        let h_in_slice = if let Some(h_init) = res.init_h {
            self.f32_x_buf.write(h_init)?;
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: 0, size: h_bytes }
        } else {
            BufferSlice {
                buffer: self.dev_hidden_buf.buffer,
                offset: (res.h_src_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            }
        };
        let d_in_slice = if res.add_prev {
            BufferSlice {
                buffer: self.dev_delta_buf.buffer,
                offset: (res.d_src_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            }
        } else {
            BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: 16 }
        };
        let has_shexp = shw_off.is_some();
        let shw_slice = match shw_off {
            Some(off) => BufferSlice { buffer: self.f32_w_buf.buffer, offset: off, size: nw_bytes },
            None => BufferSlice { buffer: self.f32_w_buf.buffer, offset: nw_off, size: 16 },
        };
        let sg_slice = if has_shexp {
            BufferSlice { buffer: self.py_buf.buffer, offset: sg_off, size: (tokens * 4) as u64 }
        } else {
            BufferSlice { buffer: self.py_buf.buffer, offset: 0, size: 16 }
        };
        let set = p.prepare_ranges(&[
            h_in_slice,
            d_in_slice,
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: nw_off, size: nw_bytes },
            shw_slice,
            BufferSlice {
                buffer: self.dev_hidden_buf.buffer,
                offset: (res.h_dst_slot as u64) * GPU_RES_SLOT_BYTES,
                size: h_bytes,
            },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: h_bytes },
            BufferSlice { buffer: xq_dst_buf.buffer, offset: 0, size: xq_bytes },
            sg_slice,
        ]);
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct AddNormPush { tokens: u32, cols: u32, eps: f32, flags: u32 }
        let flags = (if res.add_prev { 1 } else { 0 })
            | (if has_shexp { 2 } else { 0 })
            | (if write_f32 { 4 } else { 0 });
        let push_val = AddNormPush {
            tokens: tokens as u32,
            cols: n_embd as u32,
            eps: res.eps,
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

    pub(super) fn record_add_norm(&self, cb: vk::CommandBuffer, an: &PreparedAddNorm, tokens: usize) {
        let p = self.add_rmsnorm_q8_1.get().unwrap();
        unsafe {
            self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            p.bind_prepared(cb, an.set);
            self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &an.push);
            self.ctx.device.cmd_dispatch(cb, tokens as u32, 1, 1);

            let mut barriers = [vk::BufferMemoryBarrier::default(); 2];
            let mut cnt = 1usize;
            barriers[0] = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(an.xq_buf)
                .offset(0)
                .size(an.xq_bytes);
            if an.write_f32 {
                barriers[1] = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.px_buf.buffer)
                    .offset(0)
                    .size(an.h_bytes);
                cnt = 2;
            }
            self.ctx.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barriers[..cnt],
                &[],
            );
        }
    }

    pub fn read_gpu_residual_token(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        token_idx: usize,
        n_embd: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if out.len() != n_embd {
            bail!("read_gpu_residual_token len mismatch");
        }
        let bytes = (n_embd * 4) as u64;
        let tok_off = (token_idx as u64) * bytes;
        let h_src = (h_slot as u64) * GPU_RES_SLOT_BYTES + tok_off;
        let d_src = (d_slot as u64) * GPU_RES_SLOT_BYTES + tok_off;
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cb,
                    self.dev_hidden_buf.buffer,
                    self.py_buf.buffer,
                    &[vk::BufferCopy { src_offset: h_src, dst_offset: 0, size: bytes }],
                );
                if add_delta {
                    self.ctx.device.cmd_copy_buffer(
                        cb,
                        self.dev_delta_buf.buffer,
                        self.py_buf.buffer,
                        &[vk::BufferCopy { src_offset: d_src, dst_offset: bytes, size: bytes }],
                    );
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;
        self.py_buf.read_at(0, out)?;
        if add_delta {
            let mut delta = vec![0.0f32; n_embd];
            self.py_buf.read_at(bytes, &mut delta)?;
            for (o, &d) in out.iter_mut().zip(delta.iter()) {
                *o += d;
            }
        }
        Ok(())
    }

    pub fn read_gpu_residual_all(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        tokens: usize,
        n_embd: usize,
        hidden_out: &mut [f32],
    ) -> Result<()> {
        self.read_gpu_residual_range(h_slot, d_slot, add_delta, 0, tokens, n_embd, hidden_out)
    }

    pub fn read_gpu_residual_range(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        start_tok: usize,
        count: usize,
        n_embd: usize,
        hidden_out: &mut [f32],
    ) -> Result<()> {
        let len = count * n_embd;
        if hidden_out.len() != len {
            bail!("read_gpu_residual_range len mismatch");
        }
        let bytes = (len * 4) as u64;
        let tok_off = (start_tok * n_embd * 4) as u64;
        let h_src = (h_slot as u64) * GPU_RES_SLOT_BYTES + tok_off;
        let d_src = (d_slot as u64) * GPU_RES_SLOT_BYTES + tok_off;
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cb,
                    self.dev_hidden_buf.buffer,
                    self.py_buf.buffer,
                    &[vk::BufferCopy { src_offset: h_src, dst_offset: 0, size: bytes }],
                );
                if add_delta {
                    self.ctx.device.cmd_copy_buffer(
                        cb,
                        self.dev_delta_buf.buffer,
                        self.py_buf.buffer,
                        &[vk::BufferCopy { src_offset: d_src, dst_offset: bytes, size: bytes }],
                    );
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;
        self.py_buf.read_at(0, hidden_out)?;
        if add_delta {
            let mut delta = vec![0.0f32; len];
            self.py_buf.read_at(bytes, &mut delta)?;
            for (o, &d) in hidden_out.iter_mut().zip(delta.iter()) {
                *o += d;
            }
        }
        Ok(())
    }

    pub(super) fn record_gemm_multi(&self, cb: vk::CommandBuffer, dst_buf: &Buffer, m: &PreparedMulti<'_>) {
        if m.gsets.is_empty() {
            return;
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { rows: u32, cols: u32, tokens: u32 }
        let qp = self.quantize_x_q8_1.get().unwrap();
        unsafe {
            if let Some(qs) = m.qset {
                let q_push = [m.tokens as u32, m.x_blocks];
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                qp.bind_prepared(cb, qs);
                self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&q_push));
                self.ctx.device.cmd_dispatch(cb, m.x_blocks, (m.tokens as u32).div_ceil(8), 1);
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(0)
                    .size(m.xq_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b], &[],
                );
            }
            for &(set, tr, tt, r, p) in &m.gsets {
                let push = Push { rows: r as u32, cols: m.n_in as u32, tokens: m.tokens as u32 };
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                p.bind_prepared(cb, set);
                self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                self.ctx.device.cmd_dispatch(cb, (r as u32).div_ceil(tr), (m.tokens as u32).div_ceil(tt), 1);
            }
            let bv = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(dst_buf.buffer)
                .offset(0)
                .size((m.y_cursor * 4) as u64);
            self.ctx.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[bv],
                &[],
            );
            if let Some((vm, vm_set, ref vm_push, _, vm_gx)) = m.v_multi {
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vm.pipeline);
                vm.bind_prepared(cb, vm_set);
                self.ctx.device.cmd_push_constants(cb, vm.layout, vk::ShaderStageFlags::COMPUTE, 0, vm_push);
                self.ctx.device.cmd_dispatch(cb, vm_gx, 1, 1);
            }
        }
    }


    pub fn gemm_batch_prefill(&self, ops: &[GemmOp<'_>]) -> Result<Vec<Vec<f32>>> {
        if ops.is_empty() { return Ok(Vec::new()); }
        let ty = self.tensor(&ops[0].name)?.ty;
        if !matches!(ty, 0 | 23 | 2 | 8 | 11 | 12 | 13 | 14) {
            let mut out = Vec::with_capacity(ops.len());
            for op in ops {
                let mut values = Vec::with_capacity(op.tokens * op.rows);
                for i in 0..op.tokens {
                    values.extend_from_slice(&self.linear(&op.name,
                        &op.x[i * self.tensor(&op.name).unwrap().n_in..(i + 1) * self.tensor(&op.name).unwrap().n_in],
                        op.row_start, op.rows)?);
                }
                out.push(values);
            }
            return Ok(out);
        }
        let mut x_offsets = Vec::new();
        let mut y_offsets = Vec::new();
        let mut x_cursor = 0u64;
        let mut y_cursor = 0usize;
        let mut all_div64 = true;
        for op in ops {
            let t = self.tensor(&op.name)?;
            if t.ty != ty || op.x.len() != op.tokens * t.n_in || op.row_start + op.rows > t.n_rows { bail!("gemm batch shape: {} ty {} xlen {} want {} rows {}..{} of {}", op.name, t.ty, op.x.len(), op.tokens*t.n_in, op.row_start, op.row_start+op.rows, t.n_rows); }
            if t.n_in % 64 != 0 { all_div64 = false; }
            x_cursor = (x_cursor + 15) & !15;
            x_offsets.push(x_cursor);
            x_cursor += (op.x.len() * 4) as u64;
            y_offsets.push(y_cursor);
            y_cursor += op.tokens * op.rows;
        }
        if x_cursor > self.px_buf.size || (y_cursor * 4) as u64 > self.py_buf.size { bail!("gemm batch buffers"); }
        for (op, &off) in ops.iter().zip(x_offsets.iter()) { self.px_buf.write_at(off, op.x)?; }

        let use_dot4 = self.flags.allow_dot4_tensor(ty, &ops[0].name)
            && all_div64;
        if use_dot4 {
            if self.gemm_dot4_pipeline(ty).is_some() {
                let qp = self.quantize_x_q8_1.get().unwrap();
                let mut xq_offsets = Vec::with_capacity(ops.len());
                let mut xq_sizes = Vec::with_capacity(ops.len());
                let mut xq_dims = Vec::with_capacity(ops.len());
                let mut xq_cursor = 0u64;
                for op in ops {
                    let t = self.tensor(&op.name)?;
                    let x_blk = (t.n_in / 32) as u32;
                    let blocks = (op.tokens as u32) * x_blk;
                    let bytes = (blocks as u64) * 40;
                    xq_offsets.push(xq_cursor);
                    xq_sizes.push(bytes);
                    xq_dims.push([op.tokens as u32, x_blk]);
                    xq_cursor += bytes;
                }
                if xq_cursor > self.xq_buf.size { bail!("xq batch buffer too small"); }
                let mut qsets = Vec::with_capacity(ops.len());
                let mut gsets: Vec<(vk::DescriptorSet, &Pipeline, u32, u32)> = Vec::with_capacity(ops.len());
                for (i, op) in ops.iter().enumerate() {
                    let t = self.tensor(&op.name)?;
                    let w = &self.buffers[t.buffer_index];
                    let (gp, tr, tt) = self.pick_gemm_dot4_pipeline(ty, op.rows, op.tokens).unwrap();
                    qsets.push(qp.prepare_ranges(&[
                        BufferSlice { buffer: self.px_buf.buffer, offset: x_offsets[i], size: (op.x.len() * 4) as u64 },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_offsets[i], size: xq_sizes[i] },
                    ]));
                    let gset = gp.prepare_ranges(&[
                        BufferSlice { buffer: w.buffer, offset: (op.row_start * t.row_bytes) as u64, size: (op.rows * t.row_bytes) as u64 },
                        BufferSlice { buffer: self.xq_buf.buffer, offset: xq_offsets[i], size: xq_sizes[i] },
                        BufferSlice { buffer: self.py_buf.buffer, offset: (y_offsets[i] * 4) as u64, size: (op.tokens * op.rows * 4) as u64 },
                    ]);
                    gsets.push((gset, gp, tr, tt));
                }
                #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                struct Push { rows: u32, cols: u32, tokens: u32 }
                let pushes: Vec<_> = ops.iter().map(|op| Push { rows: op.rows as u32, cols: self.tensor(&op.name).unwrap().n_in as u32, tokens: op.tokens as u32 }).collect();
                self.ctx.submit_one(|cb| {
                    unsafe {
                        self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                        for (i, q_push) in xq_dims.iter().enumerate() {
                            qp.bind_prepared(cb, qsets[i]);
                            self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(q_push));
                            self.ctx.device.cmd_dispatch(cb, q_push[1], q_push[0].div_ceil(8), 1);
                        }
                        let b = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.xq_buf.buffer)
                            .offset(0)
                            .size(xq_cursor);
                        self.ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[b],
                            &[],
                        );
                        let mut last_pipe = vk::Pipeline::null();
                        for (i, q) in pushes.iter().enumerate() {
                            let (gset, gp, tr, tt) = gsets[i];
                            if gp.pipeline != last_pipe {
                                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp.pipeline);
                                last_pipe = gp.pipeline;
                            }
                            gp.bind_prepared(cb, gset);
                            self.ctx.device.cmd_push_constants(cb, gp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(q));
                            self.ctx.device.cmd_dispatch(cb, q.rows.div_ceil(tr), q.tokens.div_ceil(tt), 1);
                        }
                        barrier(&self.ctx, cb, self.py_buf.buffer);
                    }
                    Ok(())
                })?;
                let mut out = Vec::with_capacity(ops.len());
                for (op, &off) in ops.iter().zip(y_offsets.iter()) {
                    let mut v = vec![0.0f32; op.tokens * op.rows];
                    self.py_buf.read_at((off * 4) as u64, &mut v)?;
                    out.push(v);
                }
                return Ok(out);
            }
        }

        let narrow = ops.iter().all(|op| op.tokens <= 32);
        let p = if ty == 23 && narrow {
            self.gemm_iq4xs_n32.get().ok_or_else(|| anyhow!("GEMM pipeline missing"))?
        } else {
            self.gemm_pipeline(ty)?
        };
        let mut sets = Vec::new();
        for (op, &xo) in ops.iter().zip(x_offsets.iter()) {
            let t = self.tensor(&op.name)?;
            let w = &self.buffers[t.buffer_index];
            sets.push(p.prepare_ranges(&[
                BufferSlice { buffer: w.buffer, offset: (op.row_start * t.row_bytes) as u64, size: (op.rows * t.row_bytes) as u64 },
                BufferSlice { buffer: self.px_buf.buffer, offset: xo, size: (op.x.len() * 4) as u64 },
                BufferSlice { buffer: self.py_buf.buffer, offset: (y_offsets[sets.len()] * 4) as u64, size: (op.tokens * op.rows * 4) as u64 },
            ]));
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { rows: u32, cols: u32, tokens: u32 }
        let pushes: Vec<_> = ops.iter().map(|op| Push { rows: op.rows as u32, cols: self.tensor(&op.name).unwrap().n_in as u32, tokens: op.tokens as u32 }).collect();
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                for (i, q) in pushes.iter().enumerate() {
                    p.bind_prepared(cb, sets[i]);
                    self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(q));
                    self.ctx.device.cmd_dispatch(cb, (q.rows as u32).div_ceil(64),
                        if narrow { (q.tokens as u32).div_ceil(32) } else { (q.tokens as u32).div_ceil(64) }, 1);
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;
        let mut out = Vec::new();
        for (op, &off) in ops.iter().zip(y_offsets.iter()) {
            let mut v = vec![0.0f32; op.tokens * op.rows];
            self.py_buf.read_at((off * 4) as u64, &mut v)?;
            out.push(v);
        }
        Ok(out)
    }

    /// Run two GEMM batches sharing identical activation slices `ops_a[i].x`
    /// (e.g. split MoE gate + up) with a single upload and single Q8_1 quantize.
    /// Fused single-submit grouped MoE: quantize `h` once, run `gate+up+silu -> act_xq`,
    /// run `down`, weighted scatter-add (plus optional `shared_gate * down_s`), and GPU NaN guard.
    #[allow(clippy::too_many_arguments)]

    pub fn gemm_batch_prefill_pair(
        &self,
        ops_a: &[GemmOp<'_>],
        ops_b: &[GemmOp<'_>],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        if ops_a.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if ops_a.len() != ops_b.len() {
            bail!("pair length mismatch");
        }
        let ty_a = self.tensor(&ops_a[0].name)?.ty;
        let ty_b = self.tensor(&ops_b[0].name)?.ty;
        let use_dot4 = self.flags.allow_dot4();
        let (Some(gp64_a), Some(gp64_b)) = (self.gemm_dot4_pipeline(ty_a), self.gemm_dot4_pipeline(ty_b)) else {
            return Ok((self.gemm_batch_prefill(ops_a)?, self.gemm_batch_prefill(ops_b)?));
        };
        if !use_dot4 && ty_a != 12 && ty_b != 12 {
            return Ok((self.gemm_batch_prefill(ops_a)?, self.gemm_batch_prefill(ops_b)?));
        }

        let mut x_offsets = Vec::with_capacity(ops_a.len());
        let mut xq_offsets = Vec::with_capacity(ops_a.len());
        let mut xq_sizes = Vec::with_capacity(ops_a.len());
        let mut xq_dims = Vec::with_capacity(ops_a.len());
        let mut ya_offsets = Vec::with_capacity(ops_a.len());
        let mut yb_offsets = Vec::with_capacity(ops_b.len());
        let mut x_cursor = 0u64;
        let mut xq_cursor = 0u64;
        let mut y_cursor = 0usize;

        for (a, b) in ops_a.iter().zip(ops_b.iter()) {
            let ta = self.tensor(&a.name)?;
            let tb = self.tensor(&b.name)?;
            if ta.ty != ty_a || tb.ty != ty_b || ta.n_in != tb.n_in || ta.n_in % 64 != 0 || a.tokens != b.tokens {
                return Ok((self.gemm_batch_prefill(ops_a)?, self.gemm_batch_prefill(ops_b)?));
            }
            if a.x.len() != a.tokens * ta.n_in || a.row_start + a.rows > ta.n_rows || b.row_start + b.rows > tb.n_rows {
                bail!("gemm pair shape mismatch");
            }
            x_cursor = (x_cursor + 15) & !15;
            x_offsets.push(x_cursor);
            x_cursor += (a.x.len() * 4) as u64;
            let x_blk = (ta.n_in / 32) as u32;
            let blocks = (a.tokens as u32) * x_blk;
            let bytes = (blocks as u64) * 40;
            xq_offsets.push(xq_cursor);
            xq_sizes.push(bytes);
            xq_dims.push([a.tokens as u32, x_blk]);
            xq_cursor += bytes;
            ya_offsets.push(y_cursor);
            y_cursor += a.tokens * a.rows;
        }
        for b in ops_b {
            yb_offsets.push(y_cursor);
            y_cursor += b.tokens * b.rows;
        }
        if x_cursor > self.px_buf.size || xq_cursor > self.xq_buf.size || (y_cursor * 4) as u64 > self.py_buf.size {
            return Ok((self.gemm_batch_prefill(ops_a)?, self.gemm_batch_prefill(ops_b)?));
        }

        for (op, &off) in ops_a.iter().zip(x_offsets.iter()) {
            self.px_buf.write_at(off, op.x)?;
        }
        let qp = self.quantize_x_q8_1.get().unwrap();
        let mut qsets = Vec::with_capacity(ops_a.len());
        let mut asets: Vec<(vk::DescriptorSet, &Pipeline, u32, u32)> = Vec::with_capacity(ops_a.len());
        let mut bsets: Vec<(vk::DescriptorSet, &Pipeline, u32, u32)> = Vec::with_capacity(ops_b.len());

        for i in 0..ops_a.len() {
            let a = &ops_a[i];
            let b = &ops_b[i];
            let ta = self.tensor(&a.name)?;
            let tb = self.tensor(&b.name)?;
            qsets.push(qp.prepare_ranges(&[
                BufferSlice { buffer: self.px_buf.buffer, offset: x_offsets[i], size: (a.x.len() * 4) as u64 },
                BufferSlice { buffer: self.xq_buf.buffer, offset: xq_offsets[i], size: xq_sizes[i] },
            ]));
            let (gpa, tra, tta) = self.pick_gemm_dot4_pipeline(ty_a, a.rows, a.tokens).unwrap_or((gp64_a, 64, 64));
            let (gpb, trb, ttb) = self.pick_gemm_dot4_pipeline(ty_b, b.rows, b.tokens).unwrap_or((gp64_b, 64, 64));
            let aset = gpa.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[ta.buffer_index].buffer, offset: (a.row_start * ta.row_bytes) as u64, size: (a.rows * ta.row_bytes) as u64 },
                BufferSlice { buffer: self.xq_buf.buffer, offset: xq_offsets[i], size: xq_sizes[i] },
                BufferSlice { buffer: self.py_buf.buffer, offset: (ya_offsets[i] * 4) as u64, size: (a.tokens * a.rows * 4) as u64 },
            ]);
            let bset = gpb.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[tb.buffer_index].buffer, offset: (b.row_start * tb.row_bytes) as u64, size: (b.rows * tb.row_bytes) as u64 },
                BufferSlice { buffer: self.xq_buf.buffer, offset: xq_offsets[i], size: xq_sizes[i] },
                BufferSlice { buffer: self.py_buf.buffer, offset: (yb_offsets[i] * 4) as u64, size: (b.tokens * b.rows * 4) as u64 },
            ]);
            asets.push((aset, gpa, tra, tta));
            bsets.push((bset, gpb, trb, ttb));
        }

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Push { rows: u32, cols: u32, tokens: u32 }
        let pushes_a: Vec<_> = ops_a.iter().map(|op| Push { rows: op.rows as u32, cols: self.tensor(&op.name).unwrap().n_in as u32, tokens: op.tokens as u32 }).collect();
        let pushes_b: Vec<_> = ops_b.iter().map(|op| Push { rows: op.rows as u32, cols: self.tensor(&op.name).unwrap().n_in as u32, tokens: op.tokens as u32 }).collect();

        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                for (i, q_push) in xq_dims.iter().enumerate() {
                    qp.bind_prepared(cb, qsets[i]);
                    self.ctx.device.cmd_push_constants(cb, qp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(q_push));
                    self.ctx.device.cmd_dispatch(cb, q_push[1], q_push[0].div_ceil(8), 1);
                }
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.xq_buf.buffer)
                    .offset(0)
                    .size(xq_cursor);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[b], &[],
                );

                let mut last_pipe = vk::Pipeline::null();
                for (pushes, sets) in [(&pushes_a, &asets), (&pushes_b, &bsets)] {
                    for (i, q) in pushes.iter().enumerate() {
                        let (set, gp, tr, tt) = sets[i];
                        if gp.pipeline != last_pipe {
                            self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gp.pipeline);
                            last_pipe = gp.pipeline;
                        }
                        gp.bind_prepared(cb, set);
                        self.ctx.device.cmd_push_constants(cb, gp.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(q));
                        self.ctx.device.cmd_dispatch(cb, q.rows.div_ceil(tr), q.tokens.div_ceil(tt), 1);
                    }
                }
                barrier(&self.ctx, cb, self.py_buf.buffer);
            }
            Ok(())
        })?;

        let mut out_a = Vec::with_capacity(ops_a.len());
        let mut out_b = Vec::with_capacity(ops_b.len());
        for (op, &off) in ops_a.iter().zip(ya_offsets.iter()) {
            let mut v = vec![0.0f32; op.tokens * op.rows];
            self.py_buf.read_at((off * 4) as u64, &mut v)?;
            out_a.push(v);
        }
        for (op, &off) in ops_b.iter().zip(yb_offsets.iter()) {
            let mut v = vec![0.0f32; op.tokens * op.rows];
            self.py_buf.read_at((off * 4) as u64, &mut v)?;
            out_b.push(v);
        }
        Ok((out_a, out_b))
    }
}
