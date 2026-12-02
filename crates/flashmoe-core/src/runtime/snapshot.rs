use super::*;
use crate::backend::{DecodeAttnStatic, DecodeLayerSpec, EagleAuxRef};
use crate::prompt_state::{AttnKvLayerSlice, Eagle3KvSlice, GdnLayerSnapshot, KvEdgeData};
use anyhow::{anyhow, bail, Result};
use ash::vk;

const AUX_CAPTURE_OFFSET: u64 = 65536;

impl Runtime {
    pub fn read_eagle3_aux_ref(&self, aux_ref: EagleAuxRef, out: &mut [f32]) -> Result<()> {
        let Some(e3) = self.eagle3.get() else {
            bail!("eagle3 not loaded");
        };
        let n_embd = e3.cfg.n_embd;
        if out.len() != 3 * n_embd {
            bail!("read_eagle3_aux_ref len mismatch: {} vs {}", out.len(), 3 * n_embd);
        }
        let px_h = e3.px_h_bytes;
        match aux_ref {
            EagleAuxRef::Verify { k, node } => {
                for s in 0..3 {
                    let off = AUX_CAPTURE_OFFSET + ((s * k + node) as u64) * px_h;
                    self.sm_p_buf.read_at(off, &mut out[s * n_embd..(s + 1) * n_embd])?;
                }
            }
            EagleAuxRef::Store(slot) => {
                let src_off = (slot as u64) * e3.px_fc_bytes;
                let bytes = e3.px_fc_bytes;
                self.ctx.submit_one(|cb| {
                    unsafe {
                        let cp = vk::BufferCopy {
                            src_offset: src_off,
                            dst_offset: 0,
                            size: bytes,
                        };
                        self.ctx.device.cmd_copy_buffer(cb, e3.aux_store_buf.buffer, self.py_buf.buffer, &[cp]);
                        let b = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::HOST_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.py_buf.buffer)
                            .offset(0)
                            .size(bytes);
                        self.ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::HOST,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[b],
                            &[],
                        );
                    }
                    Ok(())
                })?;
                self.py_buf.read_at(0, out)?;
            }
        }
        Ok(())
    }

    pub fn export_gdn_snapshot(
        &self,
        specs: &[DecodeLayerSpec],
        gdn_dirty: &[bool],
        gdn_parity: &[usize],
    ) -> Result<Vec<GdnLayerSnapshot>> {
        let Some(gdn_buf) = self.dev_gdn_state_buf.get() else {
            return Ok(Vec::new());
        };
        struct Job {
            il: usize,
            gpu_slot: usize,
            conv_parity: usize,
            state_off: u64,
            state_bytes: usize,
            conv_off: u64,
            conv_bytes: usize,
            stage_off: u64,
        }
        let mut jobs = Vec::new();
        let mut total_stage = 0u64;
        for spec in specs {
            if let DecodeAttnStatic::Gdn {
                gdn_slot,
                heads,
                s,
                kernel,
                channels,
                ..
            } = spec.kind
            {
                let il = spec.il;
                if !*gdn_dirty.get(il).unwrap_or(&false) {
                    continue;
                }
                let parity = *gdn_parity.get(il).unwrap_or(&0) & 1;
                let state_bytes = heads * s * s * 2;
                let hist_len = kernel.saturating_sub(1);
                let conv_bytes = hist_len * channels * 4;
                let slot_off = (gdn_slot as u64) * Self::GDN_SLOT_BYTES;
                let state_off = slot_off;
                let conv_off = slot_off + state_bytes as u64 + (parity as u64) * (conv_bytes as u64);
                let layer_total = (state_bytes + conv_bytes) as u64;
                if total_stage + layer_total > self.py_buf.size {
                    bail!("GDN snapshot ({} bytes) exceeds staging buffer", total_stage + layer_total);
                }
                jobs.push(Job {
                    il,
                    gpu_slot: gdn_slot,
                    conv_parity: parity,
                    state_off,
                    state_bytes,
                    conv_off,
                    conv_bytes,
                    stage_off: total_stage,
                });
                total_stage += layer_total;
            }
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        self.ctx.submit_one(|cb| {
            let mut regions = Vec::with_capacity(jobs.len() * 2);
            for j in &jobs {
                regions.push(vk::BufferCopy {
                    src_offset: j.state_off,
                    dst_offset: j.stage_off,
                    size: j.state_bytes as u64,
                });
                if j.conv_bytes > 0 {
                    regions.push(vk::BufferCopy {
                        src_offset: j.conv_off,
                        dst_offset: j.stage_off + j.state_bytes as u64,
                        size: j.conv_bytes as u64,
                    });
                }
            }
            unsafe {
                self.ctx.device.cmd_copy_buffer(cb, gdn_buf.buffer, self.py_buf.buffer, &regions);
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.py_buf.buffer)
                    .offset(0)
                    .size(total_stage);
                self.ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[b],
                    &[],
                );
            }
            Ok(())
        })?;
        let mut raw = vec![0u8; total_stage as usize];
        self.py_buf.read_at(0, &mut raw)?;
        let mut out = Vec::with_capacity(jobs.len());
        for j in jobs {
            let len = j.state_bytes + j.conv_bytes;
            let start = j.stage_off as usize;
            out.push(GdnLayerSnapshot {
                il: j.il,
                gpu_slot: j.gpu_slot,
                conv_parity: j.conv_parity,
                data: raw[start..start + len].to_vec(),
            });
        }
        Ok(out)
    }

    pub fn import_gdn_snapshot(&self, specs: &[DecodeLayerSpec], snap: &[GdnLayerSnapshot]) -> Result<()> {
        if snap.is_empty() {
            return Ok(());
        }
        let gdn_buf = self.ensure_dev_gdn_buf()?;
        let mut regions = Vec::with_capacity(snap.len() * 2);
        let mut stage_off = 0u64;
        for s_item in snap {
            let spec = specs
                .iter()
                .find(|sp| sp.il == s_item.il)
                .ok_or_else(|| anyhow!("missing GDN spec for layer {}", s_item.il))?;
            let DecodeAttnStatic::Gdn {
                gdn_slot,
                heads,
                s,
                kernel,
                channels,
                ..
            } = spec.kind
            else {
                bail!("layer {} is not GDN", s_item.il);
            };
            let state_bytes = heads * s * s * 2;
            let hist_len = kernel.saturating_sub(1);
            let conv_bytes = hist_len * channels * 4;
            if s_item.data.len() != state_bytes + conv_bytes {
                bail!("GDN snapshot size mismatch on layer {}", s_item.il);
            }
            let len = s_item.data.len() as u64;
            if stage_off + len > self.py_buf.size {
                bail!("GDN restore exceeds staging buffer");
            }
            self.py_buf.write_at(stage_off, &s_item.data)?;
            let slot_off = (gdn_slot as u64) * Self::GDN_SLOT_BYTES;
            let parity = s_item.conv_parity & 1;
            regions.push(vk::BufferCopy {
                src_offset: stage_off,
                dst_offset: slot_off,
                size: state_bytes as u64,
            });
            if conv_bytes > 0 {
                regions.push(vk::BufferCopy {
                    src_offset: stage_off + state_bytes as u64,
                    dst_offset: slot_off + state_bytes as u64 + (parity as u64) * (conv_bytes as u64),
                    size: conv_bytes as u64,
                });
            }
            stage_off += len;
        }
        self.ctx.submit_one(|cb| {
            unsafe {
                self.ctx.device.cmd_copy_buffer(cb, self.py_buf.buffer, gdn_buf.buffer, &regions);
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
        })
    }

    pub fn export_kv_edge(
        &self,
        specs: &[DecodeLayerSpec],
        start_tok: usize,
        end_tok: usize,
        include_eagle3: bool,
    ) -> Result<KvEdgeData> {
        let len_tok = end_tok.saturating_sub(start_tok);
        if len_tok == 0 {
            return Ok(KvEdgeData {
                start_tok,
                len_tok: 0,
                layers: Vec::new(),
                eagle3: None,
            });
        }
        let kv_buf = self.ensure_dev_kv_buf()?;
        let mut layers = Vec::new();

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
                let slice_bytes = (len_tok as u64) * row_bytes;
                let total_bytes = slice_bytes * (kv_heads as u64) * 2;
                let mut words = vec![0u32; (total_bytes / 4) as usize];
                if total_bytes <= self.py_buf.size {
                    self.ctx.submit_one(|cb| {
                        let mut regions = Vec::with_capacity(kv_heads * 2);
                        let mut dst = 0u64;
                        for kv_plane in 0..2u64 {
                            let plane_off = slot_off + kv_plane * head_kv_bytes;
                            for kh in 0..kv_heads {
                                let src = plane_off
                                    + ((kh * kv_stride + start_tok) as u64) * row_bytes;
                                regions.push(vk::BufferCopy {
                                    src_offset: src,
                                    dst_offset: dst,
                                    size: slice_bytes,
                                });
                                dst += slice_bytes;
                            }
                        }
                        unsafe {
                            self.ctx.device.cmd_copy_buffer(cb, kv_buf.buffer, self.py_buf.buffer, &regions);
                            let b = vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::HOST_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(self.py_buf.buffer)
                                .offset(0)
                                .size(total_bytes);
                            self.ctx.device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::HOST,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[b],
                                &[],
                            );
                        }
                        Ok(())
                    })?;
                    self.py_buf.read_at(0, &mut words)?;
                } else {
                    let mut word_off = 0usize;
                    let words_per_head = (slice_bytes / 4) as usize;
                    for kv_plane in 0..2u64 {
                        let plane_off = slot_off + kv_plane * head_kv_bytes;
                        for kh in 0..kv_heads {
                            let src = plane_off + ((kh * kv_stride + start_tok) as u64) * row_bytes;
                            self.ctx.submit_one(|cb| {
                                unsafe {
                                    self.ctx.device.cmd_copy_buffer(
                                        cb,
                                        kv_buf.buffer,
                                        self.py_buf.buffer,
                                        &[vk::BufferCopy {
                                            src_offset: src,
                                            dst_offset: 0,
                                            size: slice_bytes,
                                        }],
                                    );
                                    let b = vk::BufferMemoryBarrier::default()
                                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                        .buffer(self.py_buf.buffer)
                                        .offset(0)
                                        .size(slice_bytes);
                                    self.ctx.device.cmd_pipeline_barrier(
                                        cb,
                                        vk::PipelineStageFlags::TRANSFER,
                                        vk::PipelineStageFlags::HOST,
                                        vk::DependencyFlags::empty(),
                                        &[],
                                        &[b],
                                        &[],
                                    );
                                }
                                Ok(())
                            })?;
                            self.py_buf.read_at(0, &mut words[word_off..word_off + words_per_head])?;
                            word_off += words_per_head;
                        }
                    }
                }
                layers.push(AttnKvLayerSlice {
                    kv_slot,
                    n_kv: kv_heads,
                    row_u32,
                    kv_data: words,
                });
            }
        }

        let eagle3 = if include_eagle3 {
            if let Some(e3) = self.eagle3.get() {
                if end_tok <= e3.kv_stride {
                    let n_kv = e3.cfg.n_head_kv;
                    let row_u32 = crate::forward::kv_row_u32(e3.cfg.head_dim);
                    let row_bytes = (row_u32 * 4) as u64;
                    let head_kv_bytes = (n_kv * e3.kv_stride * row_u32 * 4) as u64;
                    let slice_bytes = (len_tok as u64) * row_bytes;
                    let total_bytes = slice_bytes * (n_kv as u64) * 2;
                    let mut words = vec![0u32; (total_bytes / 4) as usize];
                    if total_bytes <= self.py_buf.size {
                        self.ctx.submit_one(|cb| {
                            let mut regions = Vec::with_capacity(n_kv * 2);
                            let mut dst = 0u64;
                            for kv_plane in 0..2u64 {
                                let plane_off = kv_plane * head_kv_bytes;
                                for kh in 0..n_kv {
                                    let src = plane_off + ((kh * e3.kv_stride + start_tok) as u64) * row_bytes;
                                    regions.push(vk::BufferCopy {
                                        src_offset: src,
                                        dst_offset: dst,
                                        size: slice_bytes,
                                    });
                                    dst += slice_bytes;
                                }
                            }
                            unsafe {
                                self.ctx.device.cmd_copy_buffer(cb, e3.kv_buf.buffer, self.py_buf.buffer, &regions);
                                let b = vk::BufferMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(self.py_buf.buffer)
                                    .offset(0)
                                    .size(total_bytes);
                                self.ctx.device.cmd_pipeline_barrier(
                                    cb,
                                    vk::PipelineStageFlags::TRANSFER,
                                    vk::PipelineStageFlags::HOST,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[b],
                                    &[],
                                );
                            }
                            Ok(())
                        })?;
                        self.py_buf.read_at(0, &mut words)?;
                    }
                    Some(Eagle3KvSlice {
                        n_kv,
                        row_u32,
                        kv_data: words,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(KvEdgeData {
            start_tok,
            len_tok,
            layers,
            eagle3,
        })
    }

    pub fn import_kv_edges(&self, specs: &[DecodeLayerSpec], edges: &[&KvEdgeData]) -> Result<()> {
        if edges.is_empty() {
            return Ok(());
        }
        let kv_buf = self.ensure_dev_kv_buf()?;
        let mut slot_strides = std::collections::HashMap::new();
        for spec in specs {
            if let DecodeAttnStatic::Attn { kv_slot, kv_stride, .. } = spec.kind {
                slot_strides.insert(kv_slot, kv_stride);
            }
        }
        let mut stage_off = 0u64;
        let mut main_regions: Vec<vk::BufferCopy> = Vec::new();
        let mut e3_regions: Vec<vk::BufferCopy> = Vec::new();

        let flush = |main_r: &mut Vec<vk::BufferCopy>, e3_r: &mut Vec<vk::BufferCopy>, s_off: &mut u64| -> Result<()> {
            if main_r.is_empty() && e3_r.is_empty() {
                return Ok(());
            }
            self.ctx.submit_one(|cb| {
                let mut bars = Vec::new();
                if !main_r.is_empty() {
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(cb, self.py_buf.buffer, kv_buf.buffer, main_r);
                    }
                    bars.push(
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(kv_buf.buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE),
                    );
                }
                if !e3_r.is_empty() {
                    if let Some(e3) = self.eagle3.get() {
                        unsafe {
                            self.ctx.device.cmd_copy_buffer(cb, self.py_buf.buffer, e3.kv_buf.buffer, e3_r);
                        }
                        bars.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(e3.kv_buf.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                if !bars.is_empty() {
                    unsafe {
                        self.ctx.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &bars,
                            &[],
                        );
                    }
                }
                Ok(())
            })?;
            main_r.clear();
            e3_r.clear();
            *s_off = 0;
            Ok(())
        };

        for edge in edges {
            if edge.len_tok == 0 {
                continue;
            }
            for l in &edge.layers {
                let kv_stride = *slot_strides
                    .get(&l.kv_slot)
                    .ok_or_else(|| anyhow!("missing kv_stride for slot {}", l.kv_slot))?;
                let bytes = (l.kv_data.len() * 4) as u64;
                if bytes > self.py_buf.size {
                    bail!("KV layer edge ({bytes} bytes) exceeds staging buffer");
                }
                if stage_off + bytes > self.py_buf.size {
                    flush(&mut main_regions, &mut e3_regions, &mut stage_off)?;
                }
                self.py_buf.write_at(stage_off, &l.kv_data)?;
                let row_bytes = (l.row_u32 * 4) as u64;
                let head_kv_bytes = (l.n_kv * kv_stride * l.row_u32 * 4) as u64;
                let slot_off = (l.kv_slot as u64) * head_kv_bytes * 2;
                let slice_bytes = (edge.len_tok as u64) * row_bytes;
                let mut src = stage_off;
                for kv_plane in 0..2u64 {
                    let plane_off = slot_off + kv_plane * head_kv_bytes;
                    for kh in 0..l.n_kv {
                        let dst = plane_off + ((kh * kv_stride + edge.start_tok) as u64) * row_bytes;
                        main_regions.push(vk::BufferCopy {
                            src_offset: src,
                            dst_offset: dst,
                            size: slice_bytes,
                        });
                        src += slice_bytes;
                    }
                }
                stage_off += bytes;
            }
            if let (Some(e_slice), Some(e3)) = (&edge.eagle3, self.eagle3.get()) {
                if edge.start_tok + edge.len_tok <= e3.kv_stride {
                    let bytes = (e_slice.kv_data.len() * 4) as u64;
                    if bytes <= self.py_buf.size {
                        if stage_off + bytes > self.py_buf.size {
                            flush(&mut main_regions, &mut e3_regions, &mut stage_off)?;
                        }
                        self.py_buf.write_at(stage_off, &e_slice.kv_data)?;
                        let row_bytes = (e_slice.row_u32 * 4) as u64;
                        let head_kv_bytes = (e_slice.n_kv * e3.kv_stride * e_slice.row_u32 * 4) as u64;
                        let slice_bytes = (edge.len_tok as u64) * row_bytes;
                        let mut src = stage_off;
                        for kv_plane in 0..2u64 {
                            let plane_off = kv_plane * head_kv_bytes;
                            for kh in 0..e_slice.n_kv {
                                let dst = plane_off + ((kh * e3.kv_stride + edge.start_tok) as u64) * row_bytes;
                                e3_regions.push(vk::BufferCopy {
                                    src_offset: src,
                                    dst_offset: dst,
                                    size: slice_bytes,
                                });
                                src += slice_bytes;
                            }
                        }
                        stage_off += bytes;
                    }
                }
            }
        }
        flush(&mut main_regions, &mut e3_regions, &mut stage_off)?;
        Ok(())
    }
}
