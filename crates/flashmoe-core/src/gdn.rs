use crate::vk::{Buffer, Context, Pipeline};
use anyhow::{bail, Result};
use ash::vk;
use rayon::prelude::*;

/// Verify the GDN decode step against a CPU reference.
///
/// `state_size` is the head dimension (128 in qwen35moe); the shader supports
/// up to 128, so the test can use small values.
pub fn selftest(heads: u32, kv_heads: u32, state_size: u32) -> Result<()> {
    if heads == 0 || kv_heads == 0 || state_size == 0 || state_size > 128 {
        bail!("invalid GDN dimensions");
    }
    if heads % kv_heads != 0 {
        bail!("heads must be a multiple of kv_heads");
    }

    let h = heads as usize;
    let hk = kv_heads as usize;
    let s = state_size as usize;
    let scale = 1.0f32 / (s as f32).sqrt();

    let state: Vec<f32> = (0..h * s * s)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.001)
        .collect();
    let q: Vec<f32> = (0..hk * s)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
        .collect();
    let k: Vec<f32> = (0..hk * s)
        .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.01)
        .collect();
    let v: Vec<f32> = (0..h * s)
        .map(|i| ((i * 7 % 41) as f32 - 20.0) * 0.02)
        .collect();
    let beta: Vec<f32> = (0..h).map(|i| 0.2 + (i % 5) as f32 * 0.12).collect();
    let g: Vec<f32> = (0..h).map(|i| -0.05 - (i % 7) as f32 * 0.03).collect();

    let mut cpu_state = state.clone();
    let expected = gdn_cpu(&mut cpu_state, &q, &k, &v, &beta, &g, h, hk, s, scale);

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let state_buffer = Buffer::new(&ctx, (state.len() * 4) as u64, usage, true)?;
    let q_buffer = Buffer::new(&ctx, (q.len() * 4) as u64, usage, true)?;
    let k_buffer = Buffer::new(&ctx, (k.len() * 4) as u64, usage, true)?;
    let v_buffer = Buffer::new(&ctx, (v.len() * 4) as u64, usage, true)?;
    let beta_buffer = Buffer::new(&ctx, (beta.len() * 4) as u64, usage, true)?;
    let g_buffer = Buffer::new(&ctx, (g.len() * 4) as u64, usage, true)?;
    let out_buffer = Buffer::new(&ctx, (h * s * 4) as u64, usage, true)?;

    state_buffer.write(&state)?;
    q_buffer.write(&q)?;
    k_buffer.write(&k)?;
    v_buffer.write(&v)?;
    beta_buffer.write(&beta)?;
    g_buffer.write(&g)?;
    out_buffer.write(&vec![0.0f32; h * s])?;

    let spv: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gdn_step.comp.spv"));
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new(&ctx, &code, 7, 16)?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        heads: u32,
        kv_heads: u32,
        state_size: u32,
        scale: f32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind(
                cb,
                &[
                    state_buffer.buffer,
                    q_buffer.buffer,
                    k_buffer.buffer,
                    v_buffer.buffer,
                    beta_buffer.buffer,
                    g_buffer.buffer,
                    out_buffer.buffer,
                ],
            );
            let push = PushConstants {
                heads,
                kv_heads,
                state_size,
                scale,
            };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, heads, 1, 1);

            for buffer in [state_buffer.buffer, out_buffer.buffer] {
                let barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            }
        }
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut gpu_out = vec![0.0f32; h * s];
    out_buffer.read(&mut gpu_out)?;
    let mut gpu_state = vec![0.0f32; h * s * s];
    state_buffer.read(&mut gpu_state)?;

    let mut out_err = 0.0f32;
    let mut out_scale = 1.0f32;
    for (got, want) in gpu_out.iter().zip(expected.iter()) {
        out_err = out_err.max((got - want).abs());
        out_scale = out_scale.max(want.abs());
    }
    let mut state_err = 0.0f32;
    let mut state_scale = 1.0f32;
    for (got, want) in gpu_state.iter().zip(cpu_state.iter()) {
        state_err = state_err.max((got - want).abs());
        state_scale = state_scale.max(want.abs());
    }

    println!(
        "gdn: heads={heads} kv_heads={kv_heads} state={state_size}, \
         out_err={out_err:.6} (scale {out_scale:.3}), state_err={state_err:.6}, \
         gpu={:.3} ms",
        elapsed.as_secs_f64() * 1e3
    );
    if out_err > 0.01 * out_scale || state_err > 0.01 * state_scale {
        bail!("GDN mismatch");
    }
    println!("gdn: OK");
    Ok(())
}

/// One decode step, used by the reference forward. State layout is [H][i][j].
#[allow(clippy::too_many_arguments)]
pub fn step_cpu(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    heads: usize,
    kv_heads: usize,
    s: usize,
    scale: f32,
) -> Vec<f32> {
    gdn_cpu(state, q, k, v, beta, g, heads, kv_heads, s, scale)
}

/// Batched prefill over `tokens` steps: parallelizes across heads once so each
/// head keeps its `s x s` state hot in cache with zero inner-loop allocations.
#[allow(clippy::too_many_arguments)]
pub fn prefill_cpu(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    heads: usize,
    kv_heads: usize,
    s: usize,
    tokens: usize,
    scale: f32,
) -> Vec<f32> {
    let mut per_head = vec![0.0f32; heads * tokens * s];
    per_head
        .par_chunks_mut(tokens * s)
        .zip(state.par_chunks_mut(s * s))
        .enumerate()
        .for_each(|(h, (out_h, state_h))| {
            let hk = h % kv_heads;
            if s == 128 {
                let mut decays = vec![0.0f32; tokens];
                let mut qh_buf = vec![0.0f32; tokens * 128];
                let mut kh_buf = vec![0.0f32; tokens * 128];
                for t in 0..tokens {
                    decays[t] = g[t * heads + h].exp();
                    qh_buf[t * 128..(t + 1) * 128]
                        .copy_from_slice(&q[(t * kv_heads + hk) * 128..(t * kv_heads + hk + 1) * 128]);
                    kh_buf[t * 128..(t + 1) * 128]
                        .copy_from_slice(&k[(t * kv_heads + hk) * 128..(t * kv_heads + hk + 1) * 128]);
                }
                let mut block_state = [0.0f32; 128 * 16];
                for chunk in 0..8 {
                    let j0 = chunk * 16;
                    for i in 0..128 {
                        block_state[i * 16..(i + 1) * 16]
                            .copy_from_slice(&state_h[i * 128 + j0..i * 128 + j0 + 16]);
                    }
                    for t in 0..tokens {
                        let decay = decays[t];
                        let beta_val = beta[t * heads + h];
                        let qh = &qh_buf[t * 128..(t + 1) * 128];
                        let kh = &kh_buf[t * 128..(t + 1) * 128];
                        let vh = &v[(t * heads + h) * 128 + j0..];
                        let mut acc0 = [0.0f32; 16];
                        let mut acc1 = [0.0f32; 16];
                        let mut acc2 = [0.0f32; 16];
                        let mut acc3 = [0.0f32; 16];
                        let mut i = 0usize;
                        while i < 128 {
                            let k0 = kh[i];
                            let k1 = kh[i + 1];
                            let k2 = kh[i + 2];
                            let k3 = kh[i + 3];
                            let rows = &mut block_state[i * 16..(i + 4) * 16];
                            for j in 0..16 {
                                let m0 = rows[j] * decay;
                                let m1 = rows[16 + j] * decay;
                                let m2 = rows[32 + j] * decay;
                                let m3 = rows[48 + j] * decay;
                                rows[j] = m0;
                                rows[16 + j] = m1;
                                rows[32 + j] = m2;
                                rows[48 + j] = m3;
                                acc0[j] += m0 * k0;
                                acc1[j] += m1 * k1;
                                acc2[j] += m2 * k2;
                                acc3[j] += m3 * k3;
                            }
                            i += 4;
                        }
                        let mut delta = [0.0f32; 16];
                        for j in 0..16 {
                            delta[j] = (vh[j] - (acc0[j] + acc1[j] + acc2[j] + acc3[j])) * beta_val;
                        }
                        let mut out0 = [0.0f32; 16];
                        let mut out1 = [0.0f32; 16];
                        let mut out2 = [0.0f32; 16];
                        let mut out3 = [0.0f32; 16];
                        let mut i = 0usize;
                        while i < 128 {
                            let k0 = kh[i];
                            let k1 = kh[i + 1];
                            let k2 = kh[i + 2];
                            let k3 = kh[i + 3];
                            let q0 = qh[i];
                            let q1 = qh[i + 1];
                            let q2 = qh[i + 2];
                            let q3 = qh[i + 3];
                            let rows = &mut block_state[i * 16..(i + 4) * 16];
                            for j in 0..16 {
                                let d = delta[j];
                                let m0 = rows[j] + k0 * d;
                                let m1 = rows[16 + j] + k1 * d;
                                let m2 = rows[32 + j] + k2 * d;
                                let m3 = rows[48 + j] + k3 * d;
                                rows[j] = m0;
                                rows[16 + j] = m1;
                                rows[32 + j] = m2;
                                rows[48 + j] = m3;
                                out0[j] += m0 * q0;
                                out1[j] += m1 * q1;
                                out2[j] += m2 * q2;
                                out3[j] += m3 * q3;
                            }
                            i += 4;
                        }
                        let out_dst = &mut out_h[t * 128 + j0..t * 128 + j0 + 16];
                        for j in 0..16 {
                            out_dst[j] = (out0[j] + out1[j] + out2[j] + out3[j]) * scale;
                        }
                    }
                    for i in 0..128 {
                        state_h[i * 128 + j0..i * 128 + j0 + 16]
                            .copy_from_slice(&block_state[i * 16..(i + 1) * 16]);
                    }
                }
                return;
            }
            let mut acc = vec![0.0f32; s];
            let mut delta = vec![0.0f32; s];
            for t in 0..tokens {
                let decay = g[t * heads + h].exp();
                let beta_val = beta[t * heads + h];
                let qh = &q[(t * kv_heads + hk) * s..(t * kv_heads + hk + 1) * s];
                let kh = &k[(t * kv_heads + hk) * s..(t * kv_heads + hk + 1) * s];
                let vh = &v[(t * heads + h) * s..(t * heads + h + 1) * s];
                acc.fill(0.0);
                for i in 0..s {
                    let ki = kh[i];
                    let row = &mut state_h[i * s..(i + 1) * s];
                    for j in 0..s {
                        let m = row[j] * decay;
                        row[j] = m;
                        acc[j] += m * ki;
                    }
                }
                for j in 0..s {
                    delta[j] = (vh[j] - acc[j]) * beta_val;
                }
                let out_ht = &mut out_h[t * s..(t + 1) * s];
                out_ht.fill(0.0);
                for i in 0..s {
                    let ki = kh[i];
                    let qi = qh[i];
                    let row = &mut state_h[i * s..(i + 1) * s];
                    for j in 0..s {
                        let m = row[j] + ki * delta[j];
                        row[j] = m;
                        out_ht[j] += m * qi;
                    }
                }
                for j in 0..s {
                    out_ht[j] *= scale;
                }
            }
        });
    let mut out = vec![0.0f32; tokens * heads * s];
    for t in 0..tokens {
        for h in 0..heads {
            let src = (h * tokens + t) * s;
            let dst = (t * heads + h) * s;
            out[dst..dst + s].copy_from_slice(&per_head[src..src + s]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn gdn_cpu(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    heads: usize,
    kv_heads: usize,
    s: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * s];

    out.par_chunks_mut(s)
        .zip(state.par_chunks_mut(s * s))
        .enumerate()
        .for_each(|(h, (out_h, state_h))| {
            let hk = h % kv_heads;
            let decay = g[h].exp();
            let beta_val = beta[h];
            let qh = &q[hk * s..(hk + 1) * s];
            let kh = &k[hk * s..(hk + 1) * s];
            let vh = &v[h * s..(h + 1) * s];
            let mut acc = vec![0.0f32; s];
            let mut delta = vec![0.0f32; s];

            // acc[j] = sum_i (state[i][j] * decay) * k[i]
            for i in 0..s {
                let ki = kh[i];
                let row = &mut state_h[i * s..(i + 1) * s];
                for j in 0..s {
                    let m = row[j] * decay;
                    row[j] = m;
                    acc[j] += m * ki;
                }
            }
            for j in 0..s {
                delta[j] = (vh[j] - acc[j]) * beta_val;
            }

            // state[i][j] += k[i] * delta[j]; out[j] = sum_i state[i][j] * q[i]
            out_h.fill(0.0);
            for i in 0..s {
                let ki = kh[i];
                let qi = qh[i];
                let row = &mut state_h[i * s..(i + 1) * s];
                for j in 0..s {
                    let m = row[j] + ki * delta[j];
                    row[j] = m;
                    out_h[j] += m * qi;
                }
            }
            for j in 0..s {
                out_h[j] *= scale;
            }
        });
    out
}
