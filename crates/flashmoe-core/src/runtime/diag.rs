use super::*;
use anyhow::{bail, Result};

pub fn embed_test(model: &str, token: usize, count: usize) -> Result<()> {
    let rt = Runtime::load(model, Some(1))?;
    let e = rt.embedding(token)?;
    println!("embedding[{token}]: {:?}", &e[..count.min(e.len())]);
    Ok(())
}

pub fn dequant_test(model: &str, tensor_name: &str, count: usize) -> Result<()> {
    let rt = Runtime::load(model, Some(1))?;
    let t = rt.tensor(tensor_name)?;
    let info = rt.file.find_tensor(tensor_name).ok_or_else(|| anyhow!("missing"))?;
    let bytes = rt.file.tensor_bytes(info);
    let row = dequant_row(t.ty, &bytes[..t.row_bytes], t.n_in)?;
    println!("dequant {tensor_name} type {}: {:?}", t.ty, &row[..count.min(row.len())]);
    Ok(())
}

pub fn selftest(model: &str, tensor_name: &str, rows: usize, layers: usize) -> Result<()> {
    let runtime = Runtime::load(model, Some(layers))?;
    let tensor = runtime.tensor(tensor_name)?.clone();
    let rows = rows.min(tensor.n_rows);
    let x: Vec<f32> = (0..tensor.n_in).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let started = std::time::Instant::now();
    let actual = runtime.linear(tensor_name, &x, 0, rows)?;
    println!("runtime: {} tensors, {} MiB resident, linear {tensor_name} rows={rows}, {:.2} ms",
        runtime.tensors.len(), runtime.total_weight_bytes / (1 << 20), started.elapsed().as_secs_f64() * 1e3);
    let info = runtime.file.find_tensor(tensor_name).unwrap();
    let (_, _, dot) = dispatch_type(tensor.ty)?;
    let expected = vec![dot(&runtime.file.tensor_bytes(info)[..tensor.row_bytes], &x, 0, tensor.n_in / block_elems(tensor.ty))];
    let max = actual.iter().zip(expected.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    let scale = expected.iter().fold(0.0f32, |a,b| a.max(b.abs()));
    println!("runtime debug actual={:?} expected={:?}", &actual[..2.min(actual.len())], &expected[..2.min(expected.len())]);
    if max > 0.01 * scale.max(1.0) { bail!("linear mismatch {max}"); }
    println!("runtime: OK");
    Ok(())
}

pub fn batch_selftest(model: &str) -> Result<()> {
    let runtime = Runtime::load(model, Some(1))?;
    let tensor = runtime.tensor("blk.0.ssm_beta.weight")?.clone();
    let x: Vec<f32> = (0..tensor.n_in).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let rows = 32.min(tensor.n_rows);
    let batched = runtime.linear_batch(&[BatchOp { name: "blk.0.ssm_beta.weight".into(), x: &x, row_start: 0, rows }])?;
    let single = runtime.linear("blk.0.ssm_beta.weight", &x, 0, rows)?;
    let err = batched[0].iter().zip(single.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("batch: rows={rows}, max_abs_err={err:.6}");
    Ok(())
}

pub fn prefill_selftest(model: &str, tensor_name: &str, tokens: usize, rows: usize, layers: usize) -> Result<()> {
    let runtime = Runtime::load(model, Some(layers))?;
    let t = runtime.tensor(tensor_name)?.clone();
    let rows = rows.min(t.n_rows);
    let mut x = vec![0.0f32; tokens * t.n_in];
    for i in 0..x.len() { x[i] = ((i % 61) as f32 - 30.0) * 0.003; }
    if let Ok(n) = std::env::var("FLASHMOE_WARMUP") {
        let iters: usize = n.parse().unwrap_or(5);
        for _ in 0..iters {
            let _ = runtime.gemm_prefill(tensor_name, &x, tokens, 0, rows)?;
        }
        let started = std::time::Instant::now();
        let g = runtime.gemm_prefill(tensor_name, &x, tokens, 0, rows)?;
        let gemm_s = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let mut reference = Vec::new();
        for t0 in 0..tokens { reference.extend_from_slice(&runtime.linear(tensor_name, &x[t0*t.n_in..(t0+1)*t.n_in], 0, rows)?); }
        let serial_s = started.elapsed().as_secs_f64();
        let err = g.iter().zip(reference.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        let n_in = t.n_in;
        println!("prefill(warm): {tensor_name} {rows}x{n_in}, {tokens} tokens, {:.2} ms vs {:.2} ms ({:.2}x), max_abs_err={err:.6}",
            gemm_s*1e3, serial_s*1e3, serial_s/gemm_s.max(1e-9));
        return Ok(());
    }
    let started = std::time::Instant::now();
    let gemm = runtime.gemm_prefill(tensor_name, &x, tokens, 0, rows)?;
    let gemm_s = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let mut reference = Vec::new();
    for t0 in 0..tokens { reference.extend_from_slice(&runtime.linear(tensor_name, &x[t0*t.n_in..(t0+1)*t.n_in], 0, rows)?); }
    let serial_s = started.elapsed().as_secs_f64();
    let err = gemm.iter().zip(reference.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    let n_in = t.n_in;
    println!("prefill: {tensor_name} {rows}x{n_in}, {tokens} tokens, {:.2} ms vs {:.2} ms ({:.2}x), max_abs_err={err:.6}",
        gemm_s*1e3, serial_s*1e3, serial_s/gemm_s.max(1e-9));
    Ok(())
}

pub fn integrity_check(model: &str, repair: bool) -> Result<()> {
    let runtime = Runtime::load(model, Some(40))?;
    let started = std::time::Instant::now();
    let damaged = runtime.verify_weights(repair)?;
    println!("integrity: {} tensors, {} damaged, repair={repair}, {:.3}s", runtime.tensors.len(), damaged, started.elapsed().as_secs_f64());
    Ok(())
}

pub fn integrity_selftest(model: &str, tensor_name: &str, byte_offset: u64) -> Result<()> {
    let runtime = Runtime::load(model, Some(1))?;
    runtime.flip_byte(tensor_name, byte_offset)?;
    let found = runtime.verify_weights(false)?;
    println!("integrity: flipped one byte, found {found} damaged tensors");
    runtime.verify_weights(true)?;
    println!("integrity: repaired, found {} damaged", runtime.verify_weights(false)?);

    // Also verify online Freivalds detection + auto-repair:
    let t = runtime.tensor(tensor_name)?.clone();
    let flip_off = match t.ty {
        11 => 109u64,
        14 => 209u64,
        _ => 1u64,
    };
    if tensor_name.contains("down_exps") || tensor_name.contains("gate_exps") || tensor_name.contains("up_exps") {
        let il = layer_index(tensor_name).unwrap_or(0);
        let gate_name = format!("blk.{il}.ffn_gate_exps.weight");
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_name = format!("blk.{il}.ffn_down_exps.weight");
        let t_gate = runtime.tensor(&gate_name)?;
        let t_down = runtime.tensor(&down_name)?;
        let n_embd = t_gate.n_in;
        let n_ff = t_down.n_in;
        let tokens = 16usize;
        let h: Vec<f32> = (0..tokens * n_embd).map(|i| ((i % 43) as f32 - 21.0) * 0.02).collect();
        let row_tiles_up = n_ff.div_ceil(64);
        let row_tiles_dn = n_embd.div_ceil(64);
        let tiles_up: Vec<[u32; 4]> = (0..row_tiles_up).map(|rt| [0, rt as u32, 0, tokens as u32]).collect();
        let tiles_dn: Vec<[u32; 4]> = (0..row_tiles_dn).map(|rt| [0, rt as u32, 0, tokens as u32]).collect();
        let assign_tok: Vec<u32> = (0..tokens as u32).collect();
        let assign_exp = vec![0u32; tokens];
        let slot_assign: Vec<u32> = (0..tokens as u32).collect();
        let slot_weight = vec![1.0f32; tokens];
        let mut clean = vec![0.0f32; tokens * n_embd];
        let clean_bad = runtime.moe_grouped_into(
            &gate_name, &up_name, &down_name, &h, tokens, 1,
            &tiles_up, &[], &tiles_dn, &[], &assign_tok, &assign_exp,
            &slot_assign, &slot_weight, None, None, false, None, &mut clean,
        )?.ok_or_else(|| anyhow!("moe_grouped_into unavailable"))?;
        if clean_bad { bail!("clean moe_grouped_into reported bitflip"); }

        runtime.flip_mask(tensor_name, flip_off, 0x40)?;
        let mut bad_out = vec![0.0f32; tokens * n_embd];
        let detected = runtime.moe_grouped_into(
            &gate_name, &up_name, &down_name, &h, tokens, 1,
            &tiles_up, &[], &tiles_dn, &[], &assign_tok, &assign_exp,
            &slot_assign, &slot_weight, None, None, false, None, &mut bad_out,
        )?.ok_or_else(|| anyhow!("moe_grouped_into unavailable"))?;
        if !detected { bail!("verify_moe_out failed to detect injected bitflip in {tensor_name}"); }
        runtime.verify_weights(true)?;
        let mut healed = vec![0.0f32; tokens * n_embd];
        let healed_bad = runtime.moe_grouped_into(
            &gate_name, &up_name, &down_name, &h, tokens, 1,
            &tiles_up, &[], &tiles_dn, &[], &assign_tok, &assign_exp,
            &slot_assign, &slot_weight, None, None, false, None, &mut healed,
        )?.ok_or_else(|| anyhow!("moe_grouped_into unavailable"))?;
        if healed_bad { bail!("healed moe_grouped_into still reported bitflip"); }
        let err = clean.iter().zip(healed.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("freivalds(moe): injected flip at byte {flip_off}, detected & auto-repaired, max_abs_err={err:.6}, remaining damaged={}", runtime.verify_weights(false)?);
        if err > 1e-4 { bail!("freivalds(moe) auto-repair mismatch {err}"); }
        return Ok(());
    }
    let x: Vec<f32> = (0..16 * t.n_in).map(|i| ((i % 43) as f32 - 21.0) * 0.02).collect();
    let clean = runtime.gemm_prefill(tensor_name, &x, 16, 0, t.n_rows)?;
    // Flip an exponent bit (0x40) in fp16 d to simulate a high-impact bitflip.
    runtime.flip_mask(tensor_name, flip_off, 0x40)?;
    let healed = runtime.gemm_prefill(tensor_name, &x, 16, 0, t.n_rows)?;
    let err = clean.iter().zip(healed.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("freivalds: injected flip at byte {flip_off}, auto-repaired, max_abs_err={err:.6}, remaining damaged={}", runtime.verify_weights(false)?);
    if err > 1e-4 { bail!("freivalds auto-repair mismatch {err}"); }
    Ok(())
}

pub fn gemv_k_bench(model: &str, tensor_name: &str, rows: usize) -> Result<()> {
    let layers = layer_index(tensor_name).map(|l| l + 1).or(Some(1));
    let rt = Runtime::load(model, layers)?;
    let t = rt.tensor(tensor_name)?.clone();
    let rows = if rows == 0 { t.n_rows } else { rows.min(t.n_rows) };
    let qp = rt.quantize_x_q8_1.get().ok_or_else(|| anyhow!("no quantize_x_q8_1"))?;
    let p_k = rt.gemv_k_q8.get(&t.ty).ok_or_else(|| anyhow!("no gemv_k pipeline for ty {}", t.ty))?;
    let w = &rt.buffers[t.buffer_index];
    let x_blocks = (t.n_in / 32) as u32;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Push { rows: u32, cols: u32, tokens: u32 }

    let w_bytes = (rows * t.row_bytes) as u64;
    let mut ref_k1 = Vec::new();
    let ref_rows = rows.min((rt.y_buf.size / 4) as usize);
    for &k in &[1usize, 2, 3, 4, 5] {
        let mut x = vec![0.0f32; k * t.n_in];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 43) as f32 - 21.0) * 0.03;
        }
        if k == 1 {
            ref_k1 = rt.linear(tensor_name, &x, 0, ref_rows)?;
        }
        rt.px_buf.write(&x)?;
        let xq_bytes = (k * (t.n_in / 32) * 40) as u64;
        let y_bytes = (k * rows * 4) as u64;
        let qset = qp.prepare_ranges(&[
            BufferSlice { buffer: rt.px_buf.buffer, offset: 0, size: (k * t.n_in * 4) as u64 },
            BufferSlice { buffer: rt.xq_buf.buffer, offset: 0, size: xq_bytes },
        ]);
        let gset = p_k.prepare_ranges(&[
            BufferSlice { buffer: w.buffer, offset: 0, size: w_bytes },
            BufferSlice { buffer: rt.xq_buf.buffer, offset: 0, size: xq_bytes },
            BufferSlice { buffer: rt.py_buf.buffer, offset: 0, size: y_bytes },
        ]);
        let run_once = || -> Result<()> {
            let push = Push { rows: rows as u32, cols: t.n_in as u32, tokens: k as u32 };
            let q_push = [k as u32, x_blocks];
            rt.ctx.submit_one(|cb| {
                unsafe {
                    rt.ctx.device.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, qp.pipeline);
                    qp.bind_prepared(cb, qset);
                    rt.ctx.device.cmd_push_constants(cb, qp.layout, ash::vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&q_push));
                    rt.ctx.device.cmd_dispatch(cb, x_blocks, (k as u32).div_ceil(8), 1);
                    let bar = ash::vk::BufferMemoryBarrier::default()
                        .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(ash::vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(ash::vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(ash::vk::QUEUE_FAMILY_IGNORED)
                        .buffer(rt.xq_buf.buffer)
                        .offset(0)
                        .size(xq_bytes);
                    rt.ctx.device.cmd_pipeline_barrier(
                        cb, ash::vk::PipelineStageFlags::COMPUTE_SHADER, ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                        ash::vk::DependencyFlags::empty(), &[], &[bar], &[],
                    );
                    rt.ctx.device.cmd_bind_pipeline(cb, ash::vk::PipelineBindPoint::COMPUTE, p_k.pipeline);
                    p_k.bind_prepared(cb, gset);
                    rt.ctx.device.cmd_push_constants(cb, p_k.layout, ash::vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    rt.ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(8), 1, 1);
                    barrier(&rt.ctx, cb, rt.py_buf.buffer);
                }
                Ok(())
            })
        };
        for _ in 0..2 { run_once()?; }
        let iters = 6usize;
        let st = std::time::Instant::now();
        for _ in 0..iters { run_once()?; }
        let ms = st.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let mut out = vec![0.0f32; k * rows];
        rt.py_buf.read(&mut out)?;
        let gb_s = (w_bytes as f64 / 1e9) / (ms * 1e-3);
        let mut err_str = String::new();
        if k == 1 {
            let max_err = out[..ref_rows].iter().zip(ref_k1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let scale = ref_k1.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            err_str = format!(", max_abs_err={max_err:.5} (rel={:.4}%)", 100.0 * max_err / scale.max(1e-6));
        }
        println!(
            "gemv_k {tensor_name} ty={} rows={rows} K={k}: {ms:.2} ms ({gb_s:.1} GB/s weight){err_str}",
            t.ty
        );
    }
    Ok(())
}

