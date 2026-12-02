use super::*;
use super::decode::*;
use crate::backend::{Backend, GpuResidualCfg};
use anyhow::Result;
use ash::vk;

impl Backend for Runtime {
    fn name(&self) -> &'static str { "vulkan" }
    fn config(&self) -> &QwenConfig { &self.config }
    fn model_file(&self) -> &GgufFile { &self.file }

    fn tensor(&self, name: &str) -> Result<&TensorRef> { self.tensor(name) }
    fn read_f32(&self, name: &str) -> Result<Vec<f32>> { self.read_f32(name) }
    fn read_f32_all(&self, name: &str) -> Result<Vec<f32>> { self.read_f32_all(name) }

    fn embedding(&self, token: usize) -> Result<Vec<f32>> { self.embedding(token) }
    fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>> { self.logits(hidden) }

    fn linear(&self, name: &str, x: &[f32], row_start: usize, rows: usize) -> Result<Vec<f32>> {
        self.linear(name, x, row_start, rows)
    }
    fn linear_batch(&self, ops: &[BatchOp<'_>]) -> Result<Vec<Vec<f32>>> { self.linear_batch(ops) }

    fn gemm_prefill(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize)
        -> Result<Vec<f32>> { self.gemm_prefill(name, x, tokens, row_start, rows) }
    fn gemm_prefill_into(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize, out: &mut [f32])
        -> Result<()> { self.gemm_prefill_into(name, x, tokens, row_start, rows, out) }
    fn gemm_prefill_multi(&self, x: &[f32], tokens: usize, targets: &[(&str, usize, usize)])
        -> Result<Vec<Vec<f32>>> { self.gemm_prefill_multi(x, tokens, targets) }
    fn gemm_prefill_multi_into(&self, x: &[f32], tokens: usize, targets: &[(&str, usize, usize)], outs: &mut [Vec<f32>])
        -> Result<()> { self.gemm_prefill_multi_into(x, tokens, targets, outs) }
    fn gemm_batch_prefill(&self, ops: &[GemmOp<'_>]) -> Result<Vec<Vec<f32>>> { self.gemm_batch_prefill(ops) }
    fn gemm_batch_prefill_pair(&self, ops_a: &[GemmOp<'_>], ops_b: &[GemmOp<'_>])
        -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> { self.gemm_batch_prefill_pair(ops_a, ops_b) }

    fn attention_flash_batch_into(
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
        self.attention_flash_batch_into(q_scaled, k_cache, v_cache, gate, tokens, kv_len, heads, kv_heads, dim, stride, base_pos, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_stage1_gpu(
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
        self.moe_stage1_gpu(
            h, tokens, router_name, gate_s_name, up_s_name, down_s_name,
            n_expert, n_ff, n_embd, router_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_into(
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
        out: &mut [f32],
    ) -> Result<Option<bool>> {
        self.moe_grouped_into(
            gate_name, up_name, down_name, h, tokens, n_used,
            tiles_up_n16, tiles_up_n64, tiles_down_n16, tiles_down_n64,
            assign_tok, assign_exp, slot_assign, slot_weight, base_down_s, shared_gates_gpu, reuse_stage1, None, out,
        )
    }

    fn upload_static_f32(&self, data: &[f32]) -> Result<bool> {
        let bytes = (data.len() * 4) as u64;
        if data.is_empty() || bytes > (16 << 20) {
            return Ok(false);
        }
        let sbuf = self.ensure_dev_static_buf()?;
        if bytes > sbuf.size {
            return Ok(false);
        }
        let chunk_floats = (self.f32_w_buf.size as usize / 4).max(1);
        let mut off_floats = 0usize;
        while off_floats < data.len() {
            let end = (off_floats + chunk_floats).min(data.len());
            let slice = &data[off_floats..end];
            let chunk_bytes = (slice.len() * 4) as u64;
            let dst_off = (off_floats * 4) as u64;
            self.f32_w_buf.write(slice)?;
            self.ctx.submit_one(|cb| {
                unsafe {
                    let region = vk::BufferCopy { src_offset: 0, dst_offset: dst_off, size: chunk_bytes };
                    self.ctx.device.cmd_copy_buffer(cb, self.f32_w_buf.buffer, sbuf.buffer, &[region]);
                }
                Ok(())
            })?;
            off_floats = end;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_token_gpu(
        &self,
        x_embed: &[f32],
        specs: &[crate::backend::DecodeLayerSpec],
        kv_prev_len: usize,
        gdn_zero: &[bool],
        gdn_parity: &[usize],
        out_norm_off: u64,
        out_norm_sz: u64,
        n_embd: usize,
        eps: f32,
        pos: usize,
        no_shexp: bool,
        hidden_out: Option<&mut [f32]>,
        logits_out: &mut [f32],
    ) -> Result<bool> {
        use crate::backend::DecodeAttnStatic;
        if self.flags.no_gpu_decode
            || self.flags.no_gpu_gdn
            || self.flags.no_gpu_attn
            || self.flags.no_gpu_moe
            || n_embd % 4 != 0
            || x_embed.len() != n_embd
        {
            return Ok(false);
        }
        let (Some(p_rms), Some(static_buf), Some(p_gdn_step), Some(p_attn_prep), Some(p_attn_dec), Some(p_topk)) = (
            self.rmsnorm_res_f32.get(),
            self.dev_static_buf.get(),
            self.gdn_decode_step.get(),
            self.attn_prep_q8_pipeline.get(),
            self.attn_decode_q8_pipeline.get(),
            self.moe_decode_topk.get(),
        ) else {
            return Ok(false);
        };
        let t_head = self.tensor("output.weight")?;
        let Some(p_head) = self.pipelines.get(&t_head.ty) else {
            return Ok(false);
        };
        if logits_out.len() != t_head.n_rows || (t_head.n_rows * 4) as u64 > self.y_buf.size {
            return Ok(false);
        }

        let gdn_buf = self.ensure_dev_gdn_buf()?;
        let kv_buf = self.ensure_dev_kv_buf()?;

        let sz_embd = (n_embd * 4) as u64;
        if sz_embd > self.x_buf.size || sz_embd > GPU_RES_SLOT_BYTES {
            return Ok(false);
        }

        let first_kv_stride = specs
            .iter()
            .find_map(|s| match s.kind {
                DecodeAttnStatic::Attn { kv_stride, .. } => Some(kv_stride),
                _ => None,
            })
            .unwrap_or(0);

        let mut cache_guard = self.decode_cache.lock().unwrap();
        let cache_hit = cache_guard.as_ref().is_some_and(|c| {
            c.specs_len == specs.len()
                && c.first_kv_stride == first_kv_stride
                && c.out_norm_off == out_norm_off
                && c.out_norm_sz == out_norm_sz
                && c.n_embd == n_embd
        });

        if !cache_hit {
            *cache_guard = None;
            let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
            const GDN_SLOT_BYTES: u64 = Runtime::GDN_SLOT_BYTES;
            let pool = crate::vk::PersistentDescriptorPool::new(&self.ctx, 2048, 8192)?;
            let alloc_disp = |p: &Pipeline, ranges: &[BufferSlice]| -> Result<CachedDispatch> {
                Ok((p.pipeline, p.layout, pool.alloc(p, ranges)?))
            };
            let mk_x_gemv = |p: &Pipeline, t: &TensorRef, dst_buf: &Buffer, y_off: u64, y_sz: u64| {
                alloc_disp(
                    p,
                    &[
                        BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                        BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: (t.n_in * 4) as u64 },
                        BufferSlice { buffer: dst_buf.buffer, offset: y_off, size: y_sz },
                    ],
                )
            };

            let dummy_sgw = BufferSlice { buffer: static_buf.buffer, offset: 0, size: 16.min(static_buf.size) };
            let dummy_sgo = BufferSlice { buffer: self.dev_y_buf.buffer, offset: 0, size: 4 };

            let mut h_slot = 0u64;
            let mut plans = Vec::with_capacity(specs.len());
            for spec in specs {
                let il = spec.il;
                let h_in_off_a = h_slot * GPU_RES_SLOT_BYTES;
                let (h_out_off_a, add_delta_a) = if il > 0 {
                    h_slot = 1 - h_slot;
                    (h_slot * GPU_RES_SLOT_BYTES, true)
                } else {
                    (0u64, false)
                };
                let rms_attn = pool.alloc(
                    p_rms,
                    &[
                        BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_in_off_a, size: sz_embd },
                        BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                        BufferSlice { buffer: static_buf.buffer, offset: spec.attn_norm_off, size: spec.attn_norm_sz },
                        BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_out_off_a, size: sz_embd },
                        BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
                        dummy_sgw,
                        dummy_sgo,
                    ],
                )?;

                let attn = match spec.kind {
                    DecodeAttnStatic::Gdn { gdn_slot, cw_off, dt_off, sa_off, sn_off, heads, kv_heads, s, kernel, channels } => {
                        if s != 128 || kernel == 0 {
                            return Ok(false);
                        }
                        let t_qkv = self.tensor(&format!("blk.{il}.attn_qkv.weight"))?;
                        let t_z = self.tensor(&format!("blk.{il}.attn_gate.weight"))?;
                        let t_b = self.tensor(&format!("blk.{il}.ssm_beta.weight"))?;
                        let t_a = self.tensor(&format!("blk.{il}.ssm_alpha.weight"))?;
                        let t_out = self.tensor(&format!("blk.{il}.ssm_out.weight"))?;
                        let (Some(p_qkv), Some(p_z), Some(p_b), Some(p_a), Some(p_out)) = (
                            self.pipelines.get(&t_qkv.ty),
                            self.pipelines.get(&t_z.ty),
                            self.pipelines.get(&t_b.ty),
                            self.pipelines.get(&t_a.ty),
                            self.pipelines.get(&t_out.ty),
                        ) else {
                            return Ok(false);
                        };
                        let z_rows = heads * s;
                        let state_bytes = (heads * s * s * 2) as u64;
                        let conv_bytes = ((kernel - 1) * channels * 4) as u64;
                        let slot_off = (gdn_slot as u64) * GDN_SLOT_BYTES;
                        if state_bytes + 2 * conv_bytes > GDN_SLOT_BYTES || slot_off + GDN_SLOT_BYTES > gdn_buf.size {
                            return Ok(false);
                        }
                        let qkv_off = 0u64;
                        let qkv_size = (channels * 4) as u64;
                        let z_off = align256(qkv_off + qkv_size);
                        let z_size = (z_rows * 4) as u64;
                        let b_off = align256(z_off + z_size);
                        let b_size = (heads * 4) as u64;
                        let a_off = align256(b_off + b_size);
                        let a_size = (heads * 4) as u64;
                        let dev_y_total = a_off + a_size;
                        if dev_y_total > self.dev_y_buf.size || z_size > self.px_buf.size {
                            return Ok(false);
                        }
                        let gemvs = vec![
                            (mk_x_gemv(p_qkv, t_qkv, &self.dev_y_buf, qkv_off, qkv_size)?, t_qkv.n_rows as u32, t_qkv.n_in as u32),
                            (mk_x_gemv(p_z, t_z, &self.dev_y_buf, z_off, z_size)?, t_z.n_rows as u32, t_z.n_in as u32),
                            (mk_x_gemv(p_b, t_b, &self.dev_y_buf, b_off, b_size)?, t_b.n_rows as u32, t_b.n_in as u32),
                            (mk_x_gemv(p_a, t_a, &self.dev_y_buf, a_off, a_size)?, t_a.n_rows as u32, t_a.n_in as u32),
                        ];
                        let conv0_off = slot_off + state_bytes;
                        let step = alloc_disp(
                            p_gdn_step,
                            &[
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: qkv_off, size: qkv_size },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: z_off, size: z_size },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: b_off, size: b_size },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: a_off, size: a_size },
                                BufferSlice { buffer: static_buf.buffer, offset: 0, size: static_buf.size },
                                BufferSlice { buffer: gdn_buf.buffer, offset: conv0_off, size: (2 * conv_bytes).max(4) },
                                BufferSlice { buffer: gdn_buf.buffer, offset: slot_off, size: state_bytes },
                                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: z_size },
                            ],
                        )?;
                        let out_d = alloc_disp(
                            p_out,
                            &[
                                BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
                                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: z_size },
                                BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                            ],
                        )?;
                        DecodeAttnPlan::Gdn {
                            cw_off, dt_off, sa_off, sn_off,
                            heads, kv_heads, channels, kernel,
                            scale: 1.0f32 / (s as f32).sqrt(),
                            dev_y_total, z_size,
                            gemvs,
                            step,
                            out_gemv: (out_d, t_out.n_rows as u32, t_out.n_in as u32),
                        }
                    }
                    DecodeAttnStatic::Attn { kv_slot, q_norm_off, q_norm_sz, k_norm_off, k_norm_sz, inv_freq_off, inv_freq_sz, kv_stride, heads, kv_heads, dim, half_rot } => {
                        if dim == 0 || dim > 256 || dim % 32 != 0 {
                            return Ok(false);
                        }
                        let t_q = self.tensor(&format!("blk.{il}.attn_q.weight"))?;
                        let t_k = self.tensor(&format!("blk.{il}.attn_k.weight"))?;
                        let t_v = self.tensor(&format!("blk.{il}.attn_v.weight"))?;
                        let t_out = self.tensor(&format!("blk.{il}.attn_output.weight"))?;
                        let (Some(pq), Some(pk), Some(pv), Some(pout)) = (
                            self.pipelines.get(&t_q.ty),
                            self.pipelines.get(&t_k.ty),
                            self.pipelines.get(&t_v.ty),
                            self.pipelines.get(&t_out.ty),
                        ) else {
                            return Ok(false);
                        };
                        let row_u32 = crate::forward::kv_row_u32(dim);
                        let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
                        let slot_bytes = head_kv_bytes * 2;
                        let slot_off = (kv_slot as u64) * slot_bytes;
                        let k_off = slot_off;
                        let v_off = slot_off + head_kv_bytes;
                        let prep_bytes = (heads * dim * 4) as u64;
                        let kv_new_bytes = (kv_heads * row_u32 * 4) as u64;
                        let kv_new_aligned = align256(kv_new_bytes);
                        if slot_off + slot_bytes > kv_buf.size
                            || prep_bytes > self.attn_q_buf.size
                            || prep_bytes > self.attn_g_buf.size
                            || prep_bytes > self.px_buf.size
                            || kv_new_aligned + kv_new_bytes > self.f32_y_buf.size
                        {
                            return Ok(false);
                        }
                        let qg_off = 0u64;
                        let qg_size = (t_q.n_rows * 4) as u64;
                        let kr_off = align256(qg_off + qg_size);
                        let kv_size = (t_k.n_rows * 4) as u64;
                        let vr_off = align256(kr_off + kv_size);
                        let dev_y_total = vr_off + kv_size;
                        if dev_y_total > self.dev_y_buf.size {
                            return Ok(false);
                        }
                        let gemvs = vec![
                            (mk_x_gemv(pq, t_q, &self.dev_y_buf, qg_off, qg_size)?, t_q.n_rows as u32, t_q.n_in as u32),
                            (mk_x_gemv(pk, t_k, &self.dev_y_buf, kr_off, kv_size)?, t_k.n_rows as u32, t_k.n_in as u32),
                            (mk_x_gemv(pv, t_v, &self.dev_y_buf, vr_off, kv_size)?, t_v.n_rows as u32, t_v.n_in as u32),
                        ];
                        let prep = alloc_disp(
                            p_attn_prep,
                            &[
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_size },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: kr_off, size: kv_size },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: vr_off, size: kv_size },
                                BufferSlice { buffer: static_buf.buffer, offset: q_norm_off, size: q_norm_sz },
                                BufferSlice { buffer: static_buf.buffer, offset: k_norm_off, size: k_norm_sz },
                                BufferSlice { buffer: static_buf.buffer, offset: inv_freq_off, size: inv_freq_sz },
                                BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
                                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
                                BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
                                BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
                                BufferSlice { buffer: self.f32_y_buf.buffer, offset: 0, size: kv_new_bytes },
                                BufferSlice { buffer: self.f32_y_buf.buffer, offset: kv_new_aligned, size: kv_new_bytes },
                            ],
                        )?;
                        let dec = alloc_disp(
                            p_attn_dec,
                            &[
                                BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
                                BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
                                BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
                                BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
                                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
                            ],
                        )?;
                        let (dec_split, dec_reduce) = if let (Some(p_split), Some(p_red)) =
                            (self.attn_verify_q8_split.get(), self.attn_verify_q8_reduce.get())
                        {
                            let split_slice = BufferSlice {
                                buffer: self.attn_split_buf.buffer,
                                offset: 0,
                                size: self.attn_split_buf.size,
                            };
                            let xq_dummy = BufferSlice {
                                buffer: self.xq_buf.buffer,
                                offset: 0,
                                size: prep_bytes,
                            };
                            let ds = alloc_disp(
                                p_split,
                                &[
                                    BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
                                    BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
                                    BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
                                    split_slice,
                                ],
                            )?;
                            let dr = alloc_disp(
                                p_red,
                                &[
                                    split_slice,
                                    BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
                                    BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
                                    xq_dummy,
                                ],
                            )?;
                            (Some(ds), Some(dr))
                        } else {
                            (None, None)
                        };
                        let out_d = alloc_disp(
                            pout,
                            &[
                                BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
                                BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
                                BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                            ],
                        )?;
                        DecodeAttnPlan::Attn {
                            slot_off, slot_bytes, prep_bytes,
                            kv_stride, heads, kv_heads, dim, half_rot, dev_y_total,
                            gemvs, prep, dec, dec_split, dec_reduce,
                            out_gemv: (out_d, t_out.n_rows as u32, t_out.n_in as u32),
                        }
                    }
                };

                let (n_expert, n_ff, n_used) = (spec.n_expert, spec.n_ff, spec.n_used);
                if n_expert == 0 || n_expert > 512 || n_used == 0 || n_used > 32 || n_ff % 256 != 0 {
                    return Ok(false);
                }
                let t_r = self.tensor(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                let t_gs = self.tensor(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
                let t_us = self.tensor(&format!("blk.{il}.ffn_up_shexp.weight"))?;
                let t_ds = self.tensor(&format!("blk.{il}.ffn_down_shexp.weight"))?;
                let t_sg = self.tensor(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
                let t_g = self.tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
                let t_u = self.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
                let t_d = self.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
                let (Some(p_r), Some(p_gs), Some(p_us), Some(p_ds), Some(p_sg), Some(p_dec_gu), Some(p_dec_dn)) = (
                    self.pipelines.get(&t_r.ty),
                    self.pipelines.get(&t_gs.ty),
                    self.pipelines.get(&t_us.ty),
                    self.pipelines.get(&t_ds.ty),
                    self.pipelines.get(&t_sg.ty),
                    self.moe_dec_gu.get(&t_g.ty),
                    self.moe_dec_dn.get(&t_d.ty),
                ) else {
                    return Ok(false);
                };
                let off_logits = 0u64;
                let sz_logits = (n_expert * 4) as u64;
                let off_gs = align256(off_logits + sz_logits);
                let sz_ff = (n_ff * 4) as u64;
                let off_us = align256(off_gs + sz_ff);
                let off_sg = align256(off_us + sz_ff);
                let sz_sg = 4u64;
                let off_down_s = align256(off_sg + sz_sg);
                let dev_y_end1 = off_sg + sz_sg;
                let dev_y_end2 = off_down_s + sz_embd;
                let off_sel_exp = 0u64;
                let sz_sel_exp = (n_used * 4) as u64;
                let off_sel_w = 256u64;
                let sz_sel_w = ((n_used + 1) * 4) as u64;
                let off_acts = 0u64;
                let sz_acts = (n_used * n_ff * 4) as u64;
                let off_act_s = align256(off_acts + sz_acts);
                if dev_y_end2 > self.dev_y_buf.size
                    || off_sel_w + sz_sel_w > self.f32_x_buf.size
                    || off_act_s + sz_ff > self.px_buf.size
                {
                    return Ok(false);
                }

                let fused_sg = spec.sg_w_sz == sz_embd;
                let h_in_off_p = h_slot * GPU_RES_SLOT_BYTES;
                h_slot = 1 - h_slot;
                let h_out_off_p = h_slot * GPU_RES_SLOT_BYTES;
                let rms_post = pool.alloc(
                    p_rms,
                    &[
                        BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_in_off_p, size: sz_embd },
                        BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                        BufferSlice { buffer: static_buf.buffer, offset: spec.post_norm_off, size: spec.post_norm_sz },
                        BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_out_off_p, size: sz_embd },
                        BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
                        if fused_sg {
                            BufferSlice { buffer: static_buf.buffer, offset: spec.sg_w_off, size: spec.sg_w_sz }
                        } else {
                            dummy_sgw
                        },
                        if fused_sg {
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_sg, size: sz_sg }
                        } else {
                            dummy_sgo
                        },
                    ],
                )?;

                let mut gemvs1 = vec![
                    (mk_x_gemv(p_r, t_r, &self.dev_y_buf, off_logits, sz_logits)?, t_r.n_rows as u32, t_r.n_in as u32),
                    (mk_x_gemv(p_gs, t_gs, &self.dev_y_buf, off_gs, sz_ff)?, t_gs.n_rows as u32, t_gs.n_in as u32),
                    (mk_x_gemv(p_us, t_us, &self.dev_y_buf, off_us, sz_ff)?, t_us.n_rows as u32, t_us.n_in as u32),
                ];
                if !fused_sg {
                    gemvs1.push((
                        mk_x_gemv(p_sg, t_sg, &self.dev_y_buf, off_sg, sz_sg)?,
                        t_sg.n_rows as u32,
                        t_sg.n_in as u32,
                    ));
                }

                let moe = DecodeMoePlan {
                    n_expert, n_ff, n_used, dev_y_end1,
                    off_sel_w, sz_sel_w, off_acts, sz_acts, off_act_s, sz_ff, off_down_s,
                    fused_sg,
                    gemvs1,
                    topk: alloc_disp(
                        p_topk,
                        &[
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_logits, size: sz_logits },
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_gs, size: sz_ff },
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_us, size: sz_ff },
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_sg, size: sz_sg },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_w, size: sz_sel_w },
                            BufferSlice { buffer: self.px_buf.buffer, offset: off_act_s, size: sz_ff },
                        ],
                    )?,
                    dec_gu: alloc_disp(
                        p_dec_gu,
                        &[
                            BufferSlice { buffer: self.buffers[t_g.buffer_index].buffer, offset: 0, size: t_g.n_bytes },
                            BufferSlice { buffer: self.buffers[t_u.buffer_index].buffer, offset: 0, size: t_u.n_bytes },
                            BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
                            BufferSlice { buffer: self.px_buf.buffer, offset: off_acts, size: sz_acts },
                        ],
                    )?,
                    ds: (
                        alloc_disp(
                            p_ds,
                            &[
                                BufferSlice { buffer: self.buffers[t_ds.buffer_index].buffer, offset: 0, size: t_ds.n_bytes },
                                BufferSlice { buffer: self.px_buf.buffer, offset: off_act_s, size: sz_ff },
                                BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_down_s, size: sz_embd },
                            ],
                        )?,
                        t_ds.n_rows as u32,
                        t_ds.n_in as u32,
                    ),
                    dec_dn: alloc_disp(
                        p_dec_dn,
                        &[
                            BufferSlice { buffer: self.buffers[t_d.buffer_index].buffer, offset: 0, size: t_d.n_bytes },
                            BufferSlice { buffer: self.px_buf.buffer, offset: off_acts, size: sz_acts },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
                            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_w, size: sz_sel_w },
                            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_down_s, size: sz_embd },
                            BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                        ],
                    )?,
                };

                plans.push(DecodeLayerPlan {
                    rms_attn,
                    add_delta_a,
                    attn,
                    rms_post,
                    moe,
                });
            }

            let h_final_off = h_slot * GPU_RES_SLOT_BYTES;
            let rms_final = pool.alloc(
                p_rms,
                &[
                    BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_final_off, size: sz_embd },
                    BufferSlice { buffer: self.dev_delta_buf.buffer, offset: 0, size: sz_embd },
                    BufferSlice { buffer: static_buf.buffer, offset: out_norm_off, size: out_norm_sz },
                    BufferSlice { buffer: self.dev_hidden_buf.buffer, offset: h_final_off, size: sz_embd },
                    BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
                    dummy_sgw,
                    dummy_sgo,
                ],
            )?;
            let head_d = alloc_disp(
                p_head,
                &[
                    BufferSlice { buffer: self.buffers[t_head.buffer_index].buffer, offset: 0, size: t_head.n_bytes },
                    BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
                    BufferSlice { buffer: self.y_buf.buffer, offset: 0, size: (t_head.n_rows * 4) as u64 },
                ],
            )?;

            *cache_guard = Some(DecodeCache {
                _pool: pool,
                specs_len: specs.len(),
                first_kv_stride,
                out_norm_off,
                out_norm_sz,
                n_embd,
                h_final_off,
                plans,
                rms_final,
                head: (head_d, t_head.n_rows as u32, t_head.n_in as u32),
            });
        }

        let cache = cache_guard.as_ref().unwrap();
        self.x_buf.write(x_embed)?;

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct RmsPush { cols4: u32, eps: f32, add_delta: u32, write_h_out: u32, compute_sg: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemvPush { rows: u32, cols: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct StepPush {
            heads: u32, kv_heads: u32, channels: u32, kernel: u32,
            zero_init: u32, scale: f32, eps: f32,
            off_cw: u32, off_dt: u32, off_sa: u32, off_sn: u32,
            conv_parity: u32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrepPush {
            tokens: u32, heads: u32, kv_heads: u32, dim: u32,
            kv_len: u32, prev_len: u32, half_rot: u32, base_pos: u32,
            q_scale: f32, eps: f32, write_new: u32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct DecPush {
            kv_len: u32, heads: u32, kv_heads: u32, dim: u32,
            kv_stride: u32, group: u32, scale: f32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct TopkPush { n_expert: u32, n_used: u32, n_ff: u32, no_shexp: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct DownPush { rows: u32, cols: u32, n_used: u32 }

        let mk_bar = |buf: vk::Buffer, off: u64, sz: u64| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buf)
                .offset(off)
                .size(sz)
        };

        self.ctx.submit_one(|cb| {
            unsafe {
                let disp = |(pipe, layout, set): CachedDispatch, push: &[u8], gx: u32, gy: u32| {
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    self.ctx.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    self.ctx.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                    self.ctx.device.cmd_dispatch(cb, gx, gy, 1);
                };

                let copy_reg = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: sz_embd };
                self.ctx.device.cmd_copy_buffer(cb, self.x_buf.buffer, self.dev_hidden_buf.buffer, &[copy_reg]);
                let bt = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_hidden_buf.buffer)
                    .offset(0)
                    .size(sz_embd);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[bt], &[],
                );

                for (idx, lp) in cache.plans.iter().enumerate() {
                    let il = specs[idx].il;
                    let rp_a = RmsPush {
                        cols4: (n_embd / 4) as u32,
                        eps,
                        add_delta: if lp.add_delta_a { 1 } else { 0 },
                        write_h_out: if lp.add_delta_a { 1 } else { 0 },
                        compute_sg: 0,
                    };
                    disp((p_rms.pipeline, p_rms.layout, lp.rms_attn), bytemuck::bytes_of(&rp_a), 1, 1);

                    let b_x = [mk_bar(self.x_buf.buffer, 0, sz_embd)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &b_x, &[],
                    );

                    match &lp.attn {
                        DecodeAttnPlan::Gdn { cw_off, dt_off, sa_off, sn_off, heads, kv_heads, channels, kernel, scale, dev_y_total, z_size, gemvs, step, out_gemv } => {
                            for &(d, rows, cols) in gemvs {
                                let gp = GemvPush { rows, cols };
                                disp(d, bytemuck::bytes_of(&gp), rows.div_ceil(4), 1);
                            }
                            let by = [mk_bar(self.dev_y_buf.buffer, 0, *dev_y_total)];
                            self.ctx.device.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &by, &[],
                            );
                            let sp = StepPush {
                                heads: *heads as u32,
                                kv_heads: *kv_heads as u32,
                                channels: *channels as u32,
                                kernel: *kernel as u32,
                                zero_init: if *gdn_zero.get(il).unwrap_or(&false) { 1 } else { 0 },
                                scale: *scale,
                                eps,
                                off_cw: (*cw_off / 4) as u32,
                                off_dt: (*dt_off / 4) as u32,
                                off_sa: (*sa_off / 4) as u32,
                                off_sn: (*sn_off / 4) as u32,
                                conv_parity: *gdn_parity.get(il).unwrap_or(&0) as u32,
                            };
                            disp(*step, bytemuck::bytes_of(&sp), *heads as u32, 1);
                            let bpx = [mk_bar(self.px_buf.buffer, 0, *z_size)];
                            self.ctx.device.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &bpx, &[],
                            );
                            let (do_, ro, co) = *out_gemv;
                            let gp = GemvPush { rows: ro, cols: co };
                            disp(do_, bytemuck::bytes_of(&gp), ro.div_ceil(4), 1);
                        }
                        DecodeAttnPlan::Attn { slot_off, slot_bytes, prep_bytes, kv_stride, heads, kv_heads, dim, half_rot, dev_y_total, gemvs, prep, dec, dec_split, dec_reduce, out_gemv } => {
                            for &(d, rows, cols) in gemvs {
                                let gp = GemvPush { rows, cols };
                                disp(d, bytemuck::bytes_of(&gp), rows.div_ceil(4), 1);
                            }
                            let by = [mk_bar(self.dev_y_buf.buffer, 0, *dev_y_total)];
                            self.ctx.device.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &by, &[],
                            );
                            let pp = PrepPush {
                                tokens: 1,
                                heads: *heads as u32,
                                kv_heads: *kv_heads as u32,
                                dim: *dim as u32,
                                kv_len: *kv_stride as u32,
                                prev_len: kv_prev_len as u32,
                                half_rot: *half_rot as u32,
                                base_pos: pos as u32,
                                q_scale: 1.0,
                                eps,
                                write_new: 0,
                            };
                            disp(*prep, bytemuck::bytes_of(&pp), 1, (*heads + *kv_heads) as u32);
                            let bp = [
                                mk_bar(self.attn_q_buf.buffer, 0, *prep_bytes),
                                mk_bar(self.attn_g_buf.buffer, 0, *prep_bytes),
                                mk_bar(kv_buf.buffer, *slot_off, *slot_bytes),
                            ];
                            self.ctx.device.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &bp, &[],
                            );
                            let total_kv = kv_prev_len + 1;
                            if total_kv >= 512 {
                                if let (Some(ds), Some(dr)) = (dec_split, dec_reduce) {
                                    #[repr(C)]
                                    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                                    struct SplitPush {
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
                                    struct ReducePush {
                                        tokens: u32,
                                        num_splits: u32,
                                        heads: u32,
                                        dim: u32,
                                        anc_packed: u32,
                                    }
                                    let num_splits = ((total_kv / 256).clamp(3, 15).div_ceil(3) * 3) as u32;
                                    let sp = SplitPush {
                                        tokens: 1,
                                        prev_len: total_kv as u32,
                                        kv_start: 0,
                                        heads: *heads as u32,
                                        kv_heads: *kv_heads as u32,
                                        dim: *dim as u32,
                                        kv_stride: *kv_stride as u32,
                                        group: (*heads / *kv_heads) as u32,
                                        scale: 1.0f32 / (*dim as f32).sqrt(),
                                        anc_packed: 0x4000_0000u32,
                                    };
                                    let rp = ReducePush {
                                        tokens: 1,
                                        num_splits,
                                        heads: *heads as u32,
                                        dim: *dim as u32,
                                        anc_packed: 0x4000_0000u32,
                                    };
                                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ds.0);
                                    self.ctx.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, ds.1, 0, &[ds.2], &[]);
                                    self.ctx.device.cmd_push_constants(cb, ds.1, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&sp));
                                    self.ctx.device.cmd_dispatch(cb, *heads as u32, num_splits, 1);
                                    let bsp = [mk_bar(self.attn_split_buf.buffer, 0, self.attn_split_buf.size)];
                                    self.ctx.device.cmd_pipeline_barrier(
                                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                        vk::DependencyFlags::empty(), &[], &bsp, &[],
                                    );
                                    disp(*dr, bytemuck::bytes_of(&rp), *heads as u32, 1);
                                } else {
                                    let dp = DecPush {
                                        kv_len: total_kv as u32,
                                        heads: *heads as u32,
                                        kv_heads: *kv_heads as u32,
                                        dim: *dim as u32,
                                        kv_stride: *kv_stride as u32,
                                        group: (*heads / *kv_heads) as u32,
                                        scale: 1.0f32 / (*dim as f32).sqrt(),
                                    };
                                    disp(*dec, bytemuck::bytes_of(&dp), *heads as u32, 1);
                                }
                            } else {
                                let dp = DecPush {
                                    kv_len: total_kv as u32,
                                    heads: *heads as u32,
                                    kv_heads: *kv_heads as u32,
                                    dim: *dim as u32,
                                    kv_stride: *kv_stride as u32,
                                    group: (*heads / *kv_heads) as u32,
                                    scale: 1.0f32 / (*dim as f32).sqrt(),
                                };
                                disp(*dec, bytemuck::bytes_of(&dp), *heads as u32, 1);
                            }
                            let bpx = [mk_bar(self.px_buf.buffer, 0, *prep_bytes)];
                            self.ctx.device.cmd_pipeline_barrier(
                                cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(), &[], &bpx, &[],
                            );
                            let (do_, ro, co) = *out_gemv;
                            let gp = GemvPush { rows: ro, cols: co };
                            disp(do_, bytemuck::bytes_of(&gp), ro.div_ceil(4), 1);
                        }
                    }

                    let bd1 = [mk_bar(self.dev_delta_buf.buffer, 0, sz_embd)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bd1, &[],
                    );

                    let m = &lp.moe;
                    let rp_p = RmsPush {
                        cols4: (n_embd / 4) as u32,
                        eps,
                        add_delta: 1,
                        write_h_out: 1,
                        compute_sg: if m.fused_sg && !no_shexp { 1 } else { 0 },
                    };
                    disp((p_rms.pipeline, p_rms.layout, lp.rms_post), bytemuck::bytes_of(&rp_p), 1, 1);

                    let bx2 = [mk_bar(self.x_buf.buffer, 0, sz_embd)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bx2, &[],
                    );

                    for &(d, rows, cols) in &m.gemvs1 {
                        let gp = GemvPush { rows, cols };
                        disp(d, bytemuck::bytes_of(&gp), rows.div_ceil(4), 1);
                    }
                    let bm1 = [mk_bar(self.dev_y_buf.buffer, 0, m.dev_y_end1)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bm1, &[],
                    );
                    let tp = TopkPush {
                        n_expert: m.n_expert as u32,
                        n_used: m.n_used as u32,
                        n_ff: m.n_ff as u32,
                        no_shexp: if no_shexp { 1 } else { 0 },
                    };
                    disp(m.topk, bytemuck::bytes_of(&tp), 1, 1);
                    let bm2 = [
                        mk_bar(self.f32_x_buf.buffer, 0, m.off_sel_w + m.sz_sel_w),
                        mk_bar(self.px_buf.buffer, m.off_act_s, m.sz_ff),
                    ];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bm2, &[],
                    );
                    let gu_p = GemvPush { rows: m.n_ff as u32, cols: n_embd as u32 };
                    disp(m.dec_gu, bytemuck::bytes_of(&gu_p), (m.n_ff as u32).div_ceil(4), m.n_used as u32);
                    let (d_ds, ds_rows, ds_cols) = m.ds;
                    let gp_ds = GemvPush { rows: ds_rows, cols: ds_cols };
                    disp(d_ds, bytemuck::bytes_of(&gp_ds), ds_rows.div_ceil(4), 1);
                    let bm3 = [
                        mk_bar(self.px_buf.buffer, m.off_acts, m.sz_acts),
                        mk_bar(self.dev_y_buf.buffer, m.off_down_s, sz_embd),
                    ];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bm3, &[],
                    );
                    let dn_p = DownPush { rows: n_embd as u32, cols: m.n_ff as u32, n_used: m.n_used as u32 };
                    disp(m.dec_dn, bytemuck::bytes_of(&dn_p), (n_embd as u32).div_ceil(4), 1);

                    let bd2 = [mk_bar(self.dev_delta_buf.buffer, 0, sz_embd)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &bd2, &[],
                    );
                }

                let want_h = hidden_out.as_ref().is_some_and(|h| {
                    h.len() == n_embd && (t_head.n_rows * 4) as u64 + sz_embd <= self.y_buf.size
                });
                let rp_f = RmsPush {
                    cols4: (n_embd / 4) as u32,
                    eps,
                    add_delta: 1,
                    write_h_out: if want_h { 1 } else { 0 },
                    compute_sg: 0,
                };
                disp((p_rms.pipeline, p_rms.layout, cache.rms_final), bytemuck::bytes_of(&rp_f), 1, 1);

                let bxf = [
                    mk_bar(self.x_buf.buffer, 0, sz_embd),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.dev_hidden_buf.buffer)
                        .offset(cache.h_final_off)
                        .size(sz_embd),
                ];
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(), &[], &bxf, &[],
                );

                let (d_head, h_rows, h_cols) = cache.head;
                let hp = GemvPush { rows: h_rows, cols: h_cols };
                disp(d_head, bytemuck::bytes_of(&hp), h_rows.div_ceil(4), 1);

                if want_h {
                    let h_copy = vk::BufferCopy {
                        src_offset: cache.h_final_off,
                        dst_offset: (h_rows as u64) * 4,
                        size: sz_embd,
                    };
                    self.ctx.device.cmd_copy_buffer(cb, self.dev_hidden_buf.buffer, self.y_buf.buffer, &[h_copy]);
                    let bh = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.y_buf.buffer)
                        .offset((h_rows as u64) * 4)
                        .size(sz_embd);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(), &[], &[bh], &[],
                    );
                }

                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;

        self.y_buf.read(logits_out)?;
        if let Some(hout) = hidden_out {
            let logits_bytes = (logits_out.len() * 4) as u64;
            if hout.len() == n_embd && logits_bytes + sz_embd <= self.y_buf.size {
                self.y_buf.read_at(logits_bytes, hout)?;
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_decode_gpu(
        &self,
        router_name: &str,
        gate_s_name: &str,
        up_s_name: &str,
        down_s_name: &str,
        sg_w_name: &str,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        x: &[f32],
        n_expert: usize,
        n_ff: usize,
        n_used: usize,
        n_embd: usize,
        no_shexp: bool,
        out: &mut [f32],
    ) -> Result<bool> {
        if self.flags.no_gpu_moe
            || n_expert == 0
            || n_expert > 512
            || n_used == 0
            || n_used > 32
            || n_embd % 256 != 0
            || n_ff % 256 != 0
            || x.len() != n_embd
            || out.len() != n_embd
        {
            return Ok(false);
        }
        let Some(p_topk) = self.moe_decode_topk.get() else {
            return Ok(false);
        };
        let t_r = self.tensor(router_name)?;
        let t_gs = self.tensor(gate_s_name)?;
        let t_us = self.tensor(up_s_name)?;
        let t_ds = self.tensor(down_s_name)?;
        let t_sg = self.tensor(sg_w_name)?;
        let t_g = self.tensor(gate_name)?;
        let t_u = self.tensor(up_name)?;
        let t_d = self.tensor(down_name)?;
        if t_g.ty != t_u.ty
            || t_g.n_in != n_embd
            || t_g.n_rows != n_expert * n_ff
            || t_u.n_in != n_embd
            || t_u.n_rows != n_expert * n_ff
            || t_d.n_in != n_ff
            || t_d.n_rows != n_expert * n_embd
        {
            return Ok(false);
        }
        let (Some(p_r), Some(p_gs), Some(p_us), Some(p_ds), Some(p_sg), Some(p_dec_gu), Some(p_dec_dn)) = (
            self.pipelines.get(&t_r.ty),
            self.pipelines.get(&t_gs.ty),
            self.pipelines.get(&t_us.ty),
            self.pipelines.get(&t_ds.ty),
            self.pipelines.get(&t_sg.ty),
            self.moe_dec_gu.get(&t_g.ty),
            self.moe_dec_dn.get(&t_d.ty),
        ) else {
            return Ok(false);
        };

        let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
        let off_logits = 0u64;
        let sz_logits = (n_expert * 4) as u64;
        let off_gs = align256(off_logits + sz_logits);
        let sz_ff = (n_ff * 4) as u64;
        let off_us = align256(off_gs + sz_ff);
        let off_sg = align256(off_us + sz_ff);
        let sz_sg = 4u64;
        let off_down_s = align256(off_sg + sz_sg);
        let sz_embd = (n_embd * 4) as u64;
        let dev_y_end1 = off_sg + sz_sg;
        let dev_y_end2 = off_down_s + sz_embd;

        let off_sel_exp = 0u64;
        let sz_sel_exp = (n_used * 4) as u64;
        let off_sel_w = 256u64;
        let sz_sel_w = ((n_used + 1) * 4) as u64;
        let off_acts = 0u64;
        let sz_acts = (n_used * n_ff * 4) as u64;
        let off_act_s = align256(off_acts + sz_acts);

        if sz_embd > self.x_buf.size
            || dev_y_end2 > self.dev_y_buf.size
            || off_sel_w + sz_sel_w > self.f32_x_buf.size
            || off_act_s + sz_ff > self.px_buf.size
            || sz_embd > self.y_buf.size
        {
            return Ok(false);
        }

        self.x_buf.write(x)?;

        let mk_gemv = |p: &Pipeline, t: &TensorRef, x_buf: &Buffer, x_off: u64, x_sz: u64, y_off: u64, y_sz: u64| {
            p.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                BufferSlice { buffer: x_buf.buffer, offset: x_off, size: x_sz },
                BufferSlice { buffer: self.dev_y_buf.buffer, offset: y_off, size: y_sz },
            ])
        };
        let s_r = mk_gemv(p_r, t_r, &self.x_buf, 0, sz_embd, off_logits, sz_logits);
        let s_gs = mk_gemv(p_gs, t_gs, &self.x_buf, 0, sz_embd, off_gs, sz_ff);
        let s_us = mk_gemv(p_us, t_us, &self.x_buf, 0, sz_embd, off_us, sz_ff);
        let s_sg = mk_gemv(p_sg, t_sg, &self.x_buf, 0, sz_embd, off_sg, sz_sg);
        let s_ds = mk_gemv(p_ds, t_ds, &self.px_buf, off_act_s, sz_ff, off_down_s, sz_embd);

        let s_topk = p_topk.prepare_ranges(&[
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_logits, size: sz_logits },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_gs, size: sz_ff },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_us, size: sz_ff },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_sg, size: sz_sg },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_w, size: sz_sel_w },
            BufferSlice { buffer: self.px_buf.buffer, offset: off_act_s, size: sz_ff },
        ]);
        let s_gu = p_dec_gu.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_g.buffer_index].buffer, offset: 0, size: t_g.n_bytes },
            BufferSlice { buffer: self.buffers[t_u.buffer_index].buffer, offset: 0, size: t_u.n_bytes },
            BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: sz_embd },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
            BufferSlice { buffer: self.px_buf.buffer, offset: off_acts, size: sz_acts },
        ]);
        let s_dn = p_dec_dn.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_d.buffer_index].buffer, offset: 0, size: t_d.n_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: off_acts, size: sz_acts },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_exp, size: sz_sel_exp },
            BufferSlice { buffer: self.f32_x_buf.buffer, offset: off_sel_w, size: sz_sel_w },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: off_down_s, size: sz_embd },
            BufferSlice { buffer: self.y_buf.buffer, offset: 0, size: sz_embd },
        ]);

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemvPush { rows: u32, cols: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct TopkPush { n_expert: u32, n_used: u32, n_ff: u32, no_shexp: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct DownPush { rows: u32, cols: u32, n_used: u32 }

        let topk_push = TopkPush {
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff: n_ff as u32,
            no_shexp: if no_shexp { 1 } else { 0 },
        };
        let gu_push = GemvPush { rows: n_ff as u32, cols: n_embd as u32 };
        let dn_push = DownPush { rows: n_embd as u32, cols: n_ff as u32, n_used: n_used as u32 };

        let mk_bar = |buf: vk::Buffer, off: u64, sz: u64| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buf)
                .offset(off)
                .size(sz)
        };

        self.ctx.submit_one(|cb| {
            unsafe {
                for (p, set, t) in [(p_r, s_r, t_r), (p_gs, s_gs, t_gs), (p_us, s_us, t_us), (p_sg, s_sg, t_sg)] {
                    let gp = GemvPush { rows: t.n_rows as u32, cols: t.n_in as u32 };
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    p.bind_prepared(cb, set);
                    self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp));
                    self.ctx.device.cmd_dispatch(cb, (t.n_rows as u32).div_ceil(4), 1, 1);
                }

                let b1 = [mk_bar(self.dev_y_buf.buffer, 0, dev_y_end1)];
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &b1, &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_topk.pipeline);
                p_topk.bind_prepared(cb, s_topk);
                self.ctx.device.cmd_push_constants(cb, p_topk.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&topk_push));
                self.ctx.device.cmd_dispatch(cb, 1, 1, 1);

                let b2 = [
                    mk_bar(self.f32_x_buf.buffer, 0, off_sel_w + sz_sel_w),
                    mk_bar(self.px_buf.buffer, off_act_s, sz_ff),
                ];
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &b2, &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_dec_gu.pipeline);
                p_dec_gu.bind_prepared(cb, s_gu);
                self.ctx.device.cmd_push_constants(cb, p_dec_gu.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gu_push));
                self.ctx.device.cmd_dispatch(cb, (n_ff as u32).div_ceil(4), n_used as u32, 1);

                let gp_ds = GemvPush { rows: t_ds.n_rows as u32, cols: t_ds.n_in as u32 };
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_ds.pipeline);
                p_ds.bind_prepared(cb, s_ds);
                self.ctx.device.cmd_push_constants(cb, p_ds.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp_ds));
                self.ctx.device.cmd_dispatch(cb, (t_ds.n_rows as u32).div_ceil(4), 1, 1);

                let b3 = [
                    mk_bar(self.px_buf.buffer, off_acts, sz_acts),
                    mk_bar(self.dev_y_buf.buffer, off_down_s, sz_embd),
                ];
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &b3, &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_dec_dn.pipeline);
                p_dec_dn.bind_prepared(cb, s_dn);
                self.ctx.device.cmd_push_constants(cb, p_dec_dn.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&dn_push));
                self.ctx.device.cmd_dispatch(cb, (n_embd as u32).div_ceil(4), 1, 1);

                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;

        self.y_buf.read(out)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode_gpu(
        &self,
        gpu_slot: usize,
        qkv_name: &str,
        z_name: &str,
        beta_name: &str,
        alpha_name: &str,
        out_name: &str,
        x: &[f32],
        state: &[f32],
        conv_hist: &[f32],
        state_is_zero: bool,
        gpu_valid: &mut bool,
        conv_parity: &mut usize,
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
        if self.flags.no_gpu_gdn
            || s != 128
            || kernel == 0
        {
            return Ok(false);
        }
        let Some(p_step) = self.gdn_decode_step.get() else {
            return Ok(false);
        };
        let t_qkv = self.tensor(qkv_name)?;
        let t_z = self.tensor(z_name)?;
        let t_b = self.tensor(beta_name)?;
        let t_a = self.tensor(alpha_name)?;
        let t_out = self.tensor(out_name)?;
        let (Some(p_qkv), Some(p_z), Some(p_b), Some(p_a), Some(p_out)) = (
            self.pipelines.get(&t_qkv.ty),
            self.pipelines.get(&t_z.ty),
            self.pipelines.get(&t_b.ty),
            self.pipelines.get(&t_a.ty),
            self.pipelines.get(&t_out.ty),
        ) else {
            return Ok(false);
        };

        let channels = (2 * kv_heads + heads) * s;
        let z_rows = heads * s;
        let state_bytes = (state.len() * 2) as u64;
        let conv_bytes = (conv_hist.len() * 4) as u64;
        const GDN_SLOT_BYTES: u64 = Runtime::GDN_SLOT_BYTES;
        let slot_off = (gpu_slot as u64) * GDN_SLOT_BYTES;
        if state_bytes + 2 * conv_bytes > GDN_SLOT_BYTES {
            return Ok(false);
        }
        let gdn_buf = self.ensure_dev_gdn_buf()?;
        if slot_off + GDN_SLOT_BYTES > gdn_buf.size
            || (x.len() * 4) as u64 > self.x_buf.size
            || (z_rows * 4) as u64 > self.px_buf.size
            || (t_out.n_rows * 4) as u64 > self.y_buf.size
            || state_bytes + conv_bytes > self.attn_k_buf.size
            || out.len() != t_out.n_rows
        {
            return Ok(false);
        }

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
        let (off_cw, _) = push_aligned(&mut params, conv_w);
        let (off_dt, _) = push_aligned(&mut params, dt_bias);
        let (off_sa, _) = push_aligned(&mut params, ssm_a);
        let (off_sn, _) = push_aligned(&mut params, ssm_norm);
        let params_size = params.len() as u64;
        if params_size > self.f32_w_buf.size {
            return Ok(false);
        }

        self.x_buf.write(x)?;
        self.f32_w_buf.write(&params)?;
        let need_upload = !*gpu_valid && !state_is_zero;
        if need_upload {
            let packed = Self::pack_gdn_state_f16(state, heads, s);
            self.attn_k_buf.write_at(0, &packed)?;
            self.attn_k_buf.write_at(state_bytes, conv_hist)?;
        }

        let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
        let qkv_off = 0u64;
        let qkv_size = (channels * 4) as u64;
        let z_off = align256(qkv_off + qkv_size);
        let z_size = (z_rows * 4) as u64;
        let b_off = align256(z_off + z_size);
        let b_size = (heads * 4) as u64;
        let a_off = align256(b_off + b_size);
        let a_size = (heads * 4) as u64;
        let dev_y_total = a_off + a_size;
        if dev_y_total > self.dev_y_buf.size {
            return Ok(false);
        }

        let mk_gemv = |p: &Pipeline, t: &TensorRef, y_off: u64, y_sz: u64| {
            p.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: (t.n_in * 4) as u64 },
                BufferSlice { buffer: self.dev_y_buf.buffer, offset: y_off, size: y_sz },
            ])
        };
        let s_qkv = mk_gemv(p_qkv, t_qkv, qkv_off, qkv_size);
        let s_z = mk_gemv(p_z, t_z, z_off, z_size);
        let s_b = mk_gemv(p_b, t_b, b_off, b_size);
        let s_a = mk_gemv(p_a, t_a, a_off, a_size);

        let conv0_off = slot_off + state_bytes;
        let conv1_off = conv0_off + conv_bytes;
        let conv_in_off = if *conv_parity == 0 {
            conv0_off
        } else {
            conv1_off
        };
        let s_step = p_step.prepare_ranges(&[
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: qkv_off, size: qkv_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: z_off, size: z_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: b_off, size: b_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: a_off, size: a_size },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: 0, size: params_size },
            BufferSlice { buffer: gdn_buf.buffer, offset: conv0_off, size: (2 * conv_bytes).max(4) },
            BufferSlice { buffer: gdn_buf.buffer, offset: slot_off, size: state_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: z_size },
        ]);
        let s_out = p_out.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: z_size },
            BufferSlice { buffer: self.y_buf.buffer, offset: 0, size: (t_out.n_rows * 4) as u64 },
        ]);

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemvPush { rows: u32, cols: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct StepPush {
            heads: u32, kv_heads: u32, channels: u32, kernel: u32,
            zero_init: u32, scale: f32, eps: f32,
            off_cw: u32, off_dt: u32, off_sa: u32, off_sn: u32,
            conv_parity: u32,
        }
        let step_push = StepPush {
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            channels: channels as u32,
            kernel: kernel as u32,
            zero_init: if !*gpu_valid && state_is_zero { 1 } else { 0 },
            scale: 1.0f32 / (s as f32).sqrt(),
            eps,
            off_cw: (off_cw / 4) as u32,
            off_dt: (off_dt / 4) as u32,
            off_sa: (off_sa / 4) as u32,
            off_sn: (off_sn / 4) as u32,
            conv_parity: *conv_parity as u32,
        };

        self.ctx.submit_one(|cb| {
            unsafe {
                if need_upload {
                    let regions = [
                        vk::BufferCopy { src_offset: 0, dst_offset: slot_off, size: state_bytes },
                        vk::BufferCopy { src_offset: state_bytes, dst_offset: conv_in_off, size: conv_bytes },
                    ];
                    self.ctx.device.cmd_copy_buffer(cb, self.attn_k_buf.buffer, gdn_buf.buffer, &regions);
                    let bt = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(gdn_buf.buffer)
                        .offset(slot_off)
                        .size(GDN_SLOT_BYTES);
                    self.ctx.device.cmd_pipeline_barrier(
                        cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[], &[bt], &[],
                    );
                }

                for (p, set, t) in [(p_qkv, s_qkv, t_qkv), (p_z, s_z, t_z), (p_b, s_b, t_b), (p_a, s_a, t_a)] {
                    let gp = GemvPush { rows: t.n_rows as u32, cols: t.n_in as u32 };
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    p.bind_prepared(cb, set);
                    self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp));
                    self.ctx.device.cmd_dispatch(cb, (t.n_rows as u32).div_ceil(4), 1, 1);
                }

                let by = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_y_buf.buffer)
                    .offset(0)
                    .size(dev_y_total);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[by], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_step.pipeline);
                p_step.bind_prepared(cb, s_step);
                self.ctx.device.cmd_push_constants(cb, p_step.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&step_push));
                self.ctx.device.cmd_dispatch(cb, heads as u32, 1, 1);

                let bpx = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.px_buf.buffer)
                    .offset(0)
                    .size(z_size);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[bpx], &[],
                );

                let gp_out = GemvPush { rows: t_out.n_rows as u32, cols: t_out.n_in as u32 };
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_out.pipeline);
                p_out.bind_prepared(cb, s_out);
                self.ctx.device.cmd_push_constants(cb, p_out.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp_out));
                self.ctx.device.cmd_dispatch(cb, (t_out.n_rows as u32).div_ceil(4), 1, 1);

                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;

        self.y_buf.read(out)?;
        *gpu_valid = true;
        *conv_parity = 1 - *conv_parity;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_decode_gpu_q8(
        &self,
        gpu_slot: usize,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        x: &[f32],
        pos: usize,
        q_norm: &[f32],
        k_norm: &[f32],
        inv_freq: &[f32],
        k_cache: &[u32],
        v_cache: &[u32],
        prev_len: usize,
        kv_stride: usize,
        kv_gpu_valid: &mut bool,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool> {
        if self.flags.no_gpu_attn
            || dim == 0
            || dim > 256
            || dim % 32 != 0
        {
            return Ok(false);
        }
        let (Some(p_prep), Some(p_dec)) = (
            self.attn_prep_q8_pipeline.get(),
            self.attn_decode_q8_pipeline.get(),
        ) else {
            return Ok(false);
        };
        let t_q = self.tensor(q_name)?;
        let t_k = self.tensor(k_name)?;
        let t_v = self.tensor(v_name)?;
        let t_out = self.tensor(out_name)?;
        let (Some(pq), Some(pk), Some(pv), Some(pout)) = (
            self.pipelines.get(&t_q.ty),
            self.pipelines.get(&t_k.ty),
            self.pipelines.get(&t_v.ty),
            self.pipelines.get(&t_out.ty),
        ) else {
            return Ok(false);
        };

        let row_u32 = crate::forward::kv_row_u32(dim);
        let head_kv_bytes = (kv_heads * kv_stride * row_u32 * 4) as u64;
        let slot_bytes = head_kv_bytes * 2;
        let slot_off = (gpu_slot as u64) * slot_bytes;
        let k_off = slot_off;
        let v_off = slot_off + head_kv_bytes;

        let kv_buf = if let Some(b) = self.dev_kv_buf.get() {
            b
        } else {
            let full_usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let b = Buffer::new(&self.ctx, 64 << 20, full_usage, false)?;
            let _ = self.dev_kv_buf.set(b);
            self.dev_kv_buf.get().unwrap()
        };

        let prep_bytes = (heads * dim * 4) as u64;
        let kv_new_bytes = (kv_heads * row_u32 * 4) as u64;
        let kv_new_aligned = (kv_new_bytes + 255) & !255u64;
        if slot_off + slot_bytes > kv_buf.size
            || (x.len() * 4) as u64 > self.x_buf.size
            || prep_bytes > self.attn_q_buf.size
            || prep_bytes > self.attn_g_buf.size
            || prep_bytes > self.px_buf.size
            || (t_out.n_rows * 4) as u64 > self.y_buf.size
            || kv_new_aligned + kv_new_bytes > self.f32_y_buf.size
            || (prev_len > 0 && ((kv_heads * prev_len * row_u32 * 4) as u64 > self.attn_k_buf.size || (kv_heads * prev_len * row_u32 * 4) as u64 > self.attn_v_buf.size))
            || out.len() != t_out.n_rows
        {
            return Ok(false);
        }

        let mut params: Vec<u8> = Vec::with_capacity(4096);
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
        if (params.len() as u64) > self.f32_w_buf.size {
            return Ok(false);
        }

        self.x_buf.write(x)?;
        self.f32_w_buf.write(&params)?;

        let need_upload = !*kv_gpu_valid && prev_len > 0;
        let mut copy_regions_k = Vec::new();
        let mut copy_regions_v = Vec::new();
        if need_upload {
            let mut tmp_off = 0usize;
            for kvh in 0..kv_heads {
                let src = kvh * kv_stride * row_u32;
                let len = prev_len * row_u32;
                let bytes = (len * 4) as u64;
                self.attn_k_buf.write_at((tmp_off * 4) as u64, &k_cache[src..src + len])?;
                self.attn_v_buf.write_at((tmp_off * 4) as u64, &v_cache[src..src + len])?;
                let dst_k = k_off + (src as u64) * 4;
                let dst_v = v_off + (src as u64) * 4;
                copy_regions_k.push(vk::BufferCopy { src_offset: (tmp_off * 4) as u64, dst_offset: dst_k, size: bytes });
                copy_regions_v.push(vk::BufferCopy { src_offset: (tmp_off * 4) as u64, dst_offset: dst_v, size: bytes });
                tmp_off += len;
            }
        }

        let align256 = |v: u64| -> u64 { (v + 255) & !255u64 };
        let qg_off = 0u64;
        let qg_size = (t_q.n_rows * 4) as u64;
        let kr_off = align256(qg_off + qg_size);
        let kv_size = (t_k.n_rows * 4) as u64;
        let vr_off = align256(kr_off + kv_size);
        let dev_y_total = vr_off + kv_size;
        if dev_y_total > self.dev_y_buf.size {
            return Ok(false);
        }

        let mk_gemv = |p: &Pipeline, t: &TensorRef, y_off: u64, y_sz: u64| {
            p.prepare_ranges(&[
                BufferSlice { buffer: self.buffers[t.buffer_index].buffer, offset: 0, size: t.n_bytes },
                BufferSlice { buffer: self.x_buf.buffer, offset: 0, size: (t.n_in * 4) as u64 },
                BufferSlice { buffer: self.dev_y_buf.buffer, offset: y_off, size: y_sz },
            ])
        };
        let sq = mk_gemv(pq, t_q, qg_off, qg_size);
        let sk = mk_gemv(pk, t_k, kr_off, kv_size);
        let sv = mk_gemv(pv, t_v, vr_off, kv_size);

        let prep_set = p_prep.prepare_ranges(&[
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: qg_off, size: qg_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: kr_off, size: kv_size },
            BufferSlice { buffer: self.dev_y_buf.buffer, offset: vr_off, size: kv_size },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_qn, size: sz_qn },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_kn, size: sz_kn },
            BufferSlice { buffer: self.f32_w_buf.buffer, offset: off_if, size: sz_if },
            BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
            BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
            BufferSlice { buffer: self.f32_y_buf.buffer, offset: 0, size: kv_new_bytes },
            BufferSlice { buffer: self.f32_y_buf.buffer, offset: kv_new_aligned, size: kv_new_bytes },
        ]);
        let dec_set = p_dec.prepare_ranges(&[
            BufferSlice { buffer: self.attn_q_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: kv_buf.buffer, offset: k_off, size: head_kv_bytes },
            BufferSlice { buffer: kv_buf.buffer, offset: v_off, size: head_kv_bytes },
            BufferSlice { buffer: self.attn_g_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
        ]);
        let sout = pout.prepare_ranges(&[
            BufferSlice { buffer: self.buffers[t_out.buffer_index].buffer, offset: 0, size: t_out.n_bytes },
            BufferSlice { buffer: self.px_buf.buffer, offset: 0, size: prep_bytes },
            BufferSlice { buffer: self.y_buf.buffer, offset: 0, size: (t_out.n_rows * 4) as u64 },
        ]);

        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct GemvPush { rows: u32, cols: u32 }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrepPush {
            tokens: u32, heads: u32, kv_heads: u32, dim: u32,
            kv_len: u32, prev_len: u32, half_rot: u32, base_pos: u32,
            q_scale: f32, eps: f32, write_new: u32,
        }
        #[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct DecPush {
            kv_len: u32, heads: u32, kv_heads: u32, dim: u32,
            kv_stride: u32, group: u32, scale: f32,
        }
        let prep_push = PrepPush {
            tokens: 1,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: dim as u32,
            kv_len: kv_stride as u32,
            prev_len: prev_len as u32,
            half_rot: half_rot as u32,
            base_pos: pos as u32,
            q_scale: 1.0,
            eps,
            write_new: 0,
        };
        let dec_push = DecPush {
            kv_len: (prev_len + 1) as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: dim as u32,
            kv_stride: kv_stride as u32,
            group: (heads / kv_heads) as u32,
            scale: 1.0f32 / (dim as f32).sqrt(),
        };

        self.ctx.submit_one(|cb| {
            unsafe {
                if need_upload {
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

                for (p, set, t) in [(pq, sq, t_q), (pk, sk, t_k), (pv, sv, t_v)] {
                    let gp = GemvPush { rows: t.n_rows as u32, cols: t.n_in as u32 };
                    self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    p.bind_prepared(cb, set);
                    self.ctx.device.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp));
                    self.ctx.device.cmd_dispatch(cb, (t.n_rows as u32).div_ceil(4), 1, 1);
                }

                let by = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.dev_y_buf.buffer)
                    .offset(0)
                    .size(dev_y_total);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[by], &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_prep.pipeline);
                p_prep.bind_prepared(cb, prep_set);
                self.ctx.device.cmd_push_constants(cb, p_prep.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&prep_push));
                self.ctx.device.cmd_dispatch(cb, 1, (heads + kv_heads) as u32, 1);

                let mk_ro = |buf: vk::Buffer, off: u64, sz: u64| {
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(buf)
                        .offset(off)
                        .size(sz)
                };
                let b_prep = [
                    mk_ro(self.attn_q_buf.buffer, 0, prep_bytes),
                    mk_ro(self.attn_g_buf.buffer, 0, prep_bytes),
                    mk_ro(kv_buf.buffer, slot_off, slot_bytes),
                ];
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &b_prep, &[],
                );

                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p_dec.pipeline);
                p_dec.bind_prepared(cb, dec_set);
                self.ctx.device.cmd_push_constants(cb, p_dec.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&dec_push));
                self.ctx.device.cmd_dispatch(cb, heads as u32, 1, 1);

                let bpx = mk_ro(self.px_buf.buffer, 0, prep_bytes);
                self.ctx.device.cmd_pipeline_barrier(
                    cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(), &[], &[bpx], &[],
                );

                let gp_out = GemvPush { rows: t_out.n_rows as u32, cols: t_out.n_in as u32 };
                self.ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pout.pipeline);
                pout.bind_prepared(cb, sout);
                self.ctx.device.cmd_push_constants(cb, pout.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&gp_out));
                self.ctx.device.cmd_dispatch(cb, (t_out.n_rows as u32).div_ceil(4), 1, 1);

                barrier(&self.ctx, cb, self.y_buf.buffer);
            }
            Ok(())
        })?;

        self.y_buf.read(out)?;
        *kv_gpu_valid = true;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu(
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
        self.attention_prefill_gpu(
            q_name, k_name, v_name, out_name, h, tokens, base_pos, q_norm, k_norm, inv_freq,
            k_cache, v_cache, prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu_q8(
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
        self.attention_prefill_gpu_q8(
            q_name, k_name, v_name, out_name, h, tokens, base_pos, q_norm, k_norm, inv_freq,
            k_cache, v_cache, prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_gpu(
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
        self.gdn_prefill_gpu(
            qkv_name, z_name, beta_name, alpha_name, out_name,
            h, tokens, state, conv_hist, state_is_zero,
            conv_w, dt_bias, ssm_a, ssm_norm, heads, kv_heads, s, kernel, eps, out,
        )
    }

    fn integrity_check(&self) -> Result<()> {
        self.verify_weights(true)?;
        Ok(())
    }
    fn verify_exps(&self, max_layers: usize, repair: bool) -> Result<usize> {
        self.verify_exps_weights(max_layers, repair)
    }
    fn total_weight_bytes(&self) -> u64 { self.total_weight_bytes }

    fn supports_gpu_residual(&self, tokens: usize, n_embd: usize) -> bool {
        self.supports_gpu_residual(tokens, n_embd)
    }

    fn gdn_prefill_gpu_res(
        &self,
        qkv_name: &str,
        z_name: &str,
        beta_name: &str,
        alpha_name: &str,
        out_name: &str,
        res: GpuResidualCfg<'_>,
        d_dst_slot: usize,
        gpu_slot: usize,
        gpu_valid: &mut bool,
        conv_parity: &mut usize,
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
    ) -> Result<bool> {
        self.gdn_prefill_gpu_inner(
            qkv_name, z_name, beta_name, alpha_name, out_name,
            &[], Some(res), Some(d_dst_slot), Some((gpu_slot, gpu_valid, conv_parity)),
            tokens, state, conv_hist, state_is_zero,
            conv_w, dt_bias, ssm_a, ssm_norm, heads, kv_heads, s, kernel, eps, &mut [], true,
        )
    }

    fn attention_prefill_gpu_res(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        res: GpuResidualCfg<'_>,
        d_dst_slot: usize,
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
    ) -> Result<bool> {
        self.attention_prefill_gpu_inner(
            q_name, k_name, v_name, out_name,
            &[], Some(res), Some(d_dst_slot), None, tokens, base_pos, q_norm, k_norm, inv_freq,
            KvCacheSlice::F32(k_cache, v_cache), prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, &mut [], true,
        )
    }

    fn attention_prefill_gpu_res_q8(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        res: GpuResidualCfg<'_>,
        d_dst_slot: usize,
        gpu_slot: usize,
        kv_gpu_valid: &mut bool,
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
    ) -> Result<bool> {
        self.attention_prefill_gpu_inner(
            q_name, k_name, v_name, out_name,
            &[], Some(res), Some(d_dst_slot), Some((gpu_slot, kv_gpu_valid)),
            tokens, base_pos, q_norm, k_norm, inv_freq,
            KvCacheSlice::Q8(k_cache, v_cache), prev_len, kv_stride, heads, kv_heads, dim, half_rot, eps, &mut [], true,
        )
    }

    fn moe_stage1_gpu_res(
        &self,
        res: GpuResidualCfg<'_>,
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
    ) -> Result<bool> {
        self.moe_stage1_gpu_inner(
            &[], Some(res), tokens, router_name, gate_s_name, up_s_name, down_s_name,
            n_expert, n_ff, n_embd, router_out, shared_gates_out, true,
        )
    }

    fn moe_grouped_into_dev(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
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
        shared_gates_gpu: &[f32],
        d_dst_slot: usize,
    ) -> Result<Option<bool>> {
        self.moe_grouped_into(
            gate_name, up_name, down_name, &[], tokens, n_used,
            tiles_up_n16, tiles_up_n64, tiles_down_n16, tiles_down_n64,
            assign_tok, assign_exp, slot_assign, slot_weight, None, Some(shared_gates_gpu),
            true, Some(d_dst_slot), &mut [],
        )
    }

    fn read_gpu_residual_token(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        token_idx: usize,
        n_embd: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.read_gpu_residual_token(h_slot, d_slot, add_delta, token_idx, n_embd, out)
    }

    fn read_gpu_residual_all(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        tokens: usize,
        n_embd: usize,
        hidden_out: &mut [f32],
    ) -> Result<()> {
        self.read_gpu_residual_all(h_slot, d_slot, add_delta, tokens, n_embd, hidden_out)
    }

    fn read_gpu_residual_range(
        &self,
        h_slot: usize,
        d_slot: usize,
        add_delta: bool,
        start_tok: usize,
        count: usize,
        n_embd: usize,
        hidden_out: &mut [f32],
    ) -> Result<()> {
        self.read_gpu_residual_range(h_slot, d_slot, add_delta, start_tok, count, n_embd, hidden_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_batch_gpu(
        &self,
        x_embeds: &[f32],
        specs: &[crate::backend::DecodeLayerSpec],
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
        self.verify_batch_gpu(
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
    fn verify_batch_tokens_gpu(
        &self,
        tokens: &[usize],
        specs: &[crate::backend::DecodeLayerSpec],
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
        self.verify_batch_tokens_gpu(
            tokens,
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

    fn supports_verify_topk(&self) -> bool {
        self.topk_verify.get().is_some()
    }

    fn sync_gdn_bank_to_zero(
        &self,
        active_bank: usize,
        specs: &[crate::backend::DecodeLayerSpec],
        gdn_parity: &mut [usize],
    ) -> Result<()> {
        self.sync_gdn_bank_to_zero(active_bank, specs, gdn_parity)
    }

    fn commit_kv_branch(
        &self,
        specs: &[crate::backend::DecodeLayerSpec],
        kv_prev_len: usize,
        chosen_nodes: &[usize],
    ) -> Result<()> {
        self.commit_kv_branch(specs, kv_prev_len, chosen_nodes)
    }

    fn upload_mtp_shortlist(&self, ids: &[u32]) -> Result<()> {
        self.upload_mtp_shortlist(ids)
    }

    fn ensure_dev_kv_buf_bytes(&self, min_bytes: u64) -> Result<()> {
        self.ensure_dev_kv_buf_bytes(min_bytes)?;
        Ok(())
    }

    fn py_buf_head_sample(&self, idx: usize, out: &mut [f32; 4]) -> Result<()> {
        self.py_buf_head_sample(idx, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_draft_gpu(
        &self,
        spec: &crate::backend::MtpLayerSpec,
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
        self.mtp_draft_gpu(
            spec,
            catchup_eh,
            catchup_pos0,
            cur_e,
            cur_h,
            cur_pos,
            kv_start,
            n_short,
            eps,
            no_shexp,
            want_h40,
            h40_out,
            top4_out,
        )
    }

    fn load_eagle3(&self, path: &std::path::Path, max_ctx: usize) -> Result<()> {
        self.load_eagle3(path, max_ctx)
    }

    fn eagle3_aux_layers(&self) -> Option<[usize; 3]> {
        self.eagle3_aux_layers()
    }

    fn eagle3_draft_gpu(
        &self,
        catchup_e_aux: &[f32],
        catchup_pos0: usize,
        cur_e: &[f32],
        cur_h_or_aux: &[f32],
        cur_pos: usize,
        kv_start: usize,
        want_h_next: bool,
        h_next_out: Option<&mut [f32]>,
        top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        self.eagle3_draft_gpu(
            catchup_e_aux,
            catchup_pos0,
            cur_e,
            cur_h_or_aux,
            cur_pos,
            kv_start,
            want_h_next,
            h_next_out,
            top4_out,
        )
    }

    fn supports_eagle3_gpu_chain(&self) -> bool {
        self.has_eagle3_gpu_chain()
    }

    fn flush_eagle3_aux_gpu(&self, ops: &[(usize, usize, usize)]) -> Result<()> {
        self.flush_eagle3_aux_gpu(ops)
    }

    fn read_eagle3_step_h1(&self, step_idx: usize, out: &mut [f32]) -> Result<()> {
        self.read_eagle3_step_h1(step_idx, out)
    }

    fn read_eagle3_aux_ref(&self, aux_ref: crate::backend::EagleAuxRef, out: &mut [f32]) -> Result<()> {
        self.read_eagle3_aux_ref(aux_ref, out)
    }

    fn export_gdn_snapshot(
        &self,
        specs: &[crate::backend::DecodeLayerSpec],
        gdn_dirty: &[bool],
        gdn_parity: &[usize],
    ) -> Result<Vec<crate::prompt_state::GdnLayerSnapshot>> {
        self.export_gdn_snapshot(specs, gdn_dirty, gdn_parity)
    }

    fn import_gdn_snapshot(
        &self,
        specs: &[crate::backend::DecodeLayerSpec],
        snap: &[crate::prompt_state::GdnLayerSnapshot],
    ) -> Result<()> {
        self.import_gdn_snapshot(specs, snap)
    }

    fn export_kv_edge(
        &self,
        specs: &[crate::backend::DecodeLayerSpec],
        start_tok: usize,
        end_tok: usize,
        include_eagle3: bool,
    ) -> Result<crate::prompt_state::KvEdgeData> {
        self.export_kv_edge(specs, start_tok, end_tok, include_eagle3)
    }

    fn import_kv_edges(
        &self,
        specs: &[crate::backend::DecodeLayerSpec],
        edges: &[&crate::prompt_state::KvEdgeData],
    ) -> Result<()> {
        self.import_kv_edges(specs, edges)
    }

    fn eagle3_draft_chain_gpu(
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
        self.eagle3_draft_chain_gpu(
            catchup_f32,
            catchup_gpu,
            catchup_pos0,
            cur_tok,
            cur_aux_f32,
            cur_aux_gpu,
            cur_pos,
            kv_start,
            n_steps,
            top4s_out,
        )
    }

    fn prefill_chunk_gpu(
        &self,
        chunk_x: &[f32],
        specs: &[crate::backend::DecodeLayerSpec],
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
        self.prefill_chunk_gpu(
            chunk_x,
            specs,
            moe_ks,
            gdn_dirty,
            gdn_gpu_valid,
            gdn_parity,
            kv_gpu_valid,
            kv_prev_len,
            tokens,
            n_embd,
            eps,
            no_shexp,
            aux_capture,
        )
    }
}
