use crate::gguf::{self, GgufFile};
use crate::vk::{Buffer, BufferSlice, Context, Pipeline};
use anyhow::{bail, Result};
use ash::vk;
use half::f16;

const QK: usize = 256;
const BLOCK_BYTES: usize = 144;

/// Run the Q4_K GEMV kernel against a CPU reference implementation.
pub fn selftest_q4k(rows: u32, cols: u32) -> Result<()> {
    if rows == 0 || cols == 0 {
        bail!("rows and cols must be non-zero");
    }
    if cols % QK as u32 != 0 {
        bail!("cols must be a multiple of {QK}");
    }

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let blocks_per_row = cols as usize / QK;
    let weights = make_weights(rows as usize, blocks_per_row);
    let x: Vec<f32> = (0..cols as usize)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.017)
        .collect();
    let expected: Vec<f32> = (0..rows as usize)
        .map(|row| dot_cpu(&weights, &x, row, blocks_per_row))
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let weight_buffer = Buffer::new(&ctx, weights.len() as u64, usage, true)?;
    let x_buffer = Buffer::new(&ctx, (x.len() * 4) as u64, usage, true)?;
    let y_buffer = Buffer::new(&ctx, (rows as usize * 4) as u64, usage, true)?;
    weight_buffer.write(&weights)?;
    x_buffer.write(&x)?;
    y_buffer.write(&vec![0.0f32; rows as usize])?;

    let spv: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q4k.comp.spv"));
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        rows: u32,
        cols: u32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind(
                cb,
                &[
                    weight_buffer.buffer,
                    x_buffer.buffer,
                    y_buffer.buffer,
                ],
            );
            let push = PushConstants { rows, cols };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, rows.div_ceil(4), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(y_buffer.buffer)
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
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut actual = vec![0.0f32; rows as usize];
    y_buffer.read(&mut actual)?;

    let mut max_abs = 0.0f32;
    let mut max_scale = 1.0f32;
    for (got, want) in actual.iter().zip(expected.iter()) {
        max_abs = max_abs.max((got - want).abs());
        max_scale = max_scale.max(want.abs());
    }
    println!(
        "gemv_q4k: {rows}x{cols}, max_abs_error={max_abs:.6}, scale={max_scale:.3}, gpu={:.3} ms",
        elapsed.as_secs_f64() * 1e3
    );
    if max_abs > 0.01 * max_scale {
        bail!("gemv_q4k mismatch: max_abs_error {max_abs} > 1% of {max_scale}");
    }
    println!("gemv_q4k: OK");
    Ok(())
}

fn make_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * BLOCK_BYTES];
    let mut state = 0x1234_5678u32;
    for block in out.chunks_exact_mut(BLOCK_BYTES) {
        block[0..2].copy_from_slice(&f16::from_f32(0.05).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
        for byte in &mut block[4..] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_q3k_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let len = blocks_per_row * 256;
    let start = row * blocks_per_row * 110;
    let values = dequant_q3k_row(&weights[start..start + blocks_per_row * 110], len)
        .expect("Q3_K row");
    values.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
}

fn dot_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let mut sum = 0.0f32;
    for block_index in 0..blocks_per_row {
        let offset = (row * blocks_per_row + block_index) * BLOCK_BYTES;
        let block = &weights[offset..offset + BLOCK_BYTES];
        sum += dot_block(block, &x[block_index * QK..(block_index + 1) * QK]);
    }
    sum
}

fn dot_block(block: &[u8], x: &[f32]) -> f32 {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut sum = 0.0f32;
    for j in 0..8 {
        let (sc, mn) = scale_min_k4(j, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * mn as f32;
        let pair = j / 2;
        let high = j % 2 == 1;
        for lane in 0..32 {
            let byte = qs[pair * 32 + lane];
            let q = if high { byte >> 4 } else { byte & 0x0F };
            let weight = d1 * q as f32 - m1;
            sum += weight * x[j * 32 + lane];
        }
    }
    sum
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

const IQ4_BLOCK_BYTES: usize = 136;
const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn selftest_iq4xs(rows: u32, cols: u32) -> Result<()> {
    if rows == 0 || cols == 0 {
        bail!("rows and cols must be non-zero");
    }
    if cols % QK as u32 != 0 {
        bail!("cols must be a multiple of {QK}");
    }

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let blocks_per_row = cols as usize / QK;
    let weights = make_iq4xs_weights(rows as usize, blocks_per_row);
    let x: Vec<f32> = (0..cols as usize)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.013)
        .collect();
    let expected: Vec<f32> = (0..rows as usize)
        .map(|row| dot_iq4xs_cpu(&weights, &x, row, blocks_per_row))
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let weight_buffer = Buffer::new(&ctx, weights.len() as u64, usage, true)?;
    let x_buffer = Buffer::new(&ctx, (x.len() * 4) as u64, usage, true)?;
    let y_buffer = Buffer::new(&ctx, (rows as usize * 4) as u64, usage, true)?;
    weight_buffer.write(&weights)?;
    x_buffer.write(&x)?;
    y_buffer.write(&vec![0.0f32; rows as usize])?;

    let spv: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_iq4xs.comp.spv"));
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        rows: u32,
        cols: u32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind(
                cb,
                &[
                    weight_buffer.buffer,
                    x_buffer.buffer,
                    y_buffer.buffer,
                ],
            );
            let push = PushConstants { rows, cols };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, rows.div_ceil(4), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(y_buffer.buffer)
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
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut actual = vec![0.0f32; rows as usize];
    y_buffer.read(&mut actual)?;

    let mut max_abs = 0.0f32;
    let mut max_scale = 1.0f32;
    for (got, want) in actual.iter().zip(expected.iter()) {
        max_abs = max_abs.max((got - want).abs());
        max_scale = max_scale.max(want.abs());
    }
    println!(
        "gemv_iq4xs: {rows}x{cols}, max_abs_error={max_abs:.6}, scale={max_scale:.3}, gpu={:.3} ms",
        elapsed.as_secs_f64() * 1e3
    );
    if max_abs > 0.01 * max_scale {
        bail!("gemv_iq4xs mismatch: max_abs_error {max_abs} > 1% of {max_scale}");
    }
    println!("gemv_iq4xs: OK");
    Ok(())
}

fn make_iq4xs_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * IQ4_BLOCK_BYTES];
    let mut state = 0x9E37_79B9u32;
    for block in out.chunks_exact_mut(IQ4_BLOCK_BYTES) {
        block[0..2].copy_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        block[2..4].copy_from_slice(&((state >> 8) as u16).to_le_bytes());
        for byte in &mut block[4..] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_iq4xs_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let mut sum = 0.0f32;
    for block_index in 0..blocks_per_row {
        let offset = (row * blocks_per_row + block_index) * IQ4_BLOCK_BYTES;
        let block = &weights[offset..offset + IQ4_BLOCK_BYTES];
        sum += dot_iq4xs_block(block, &x[block_index * QK..(block_index + 1) * QK]);
    }
    sum
}

fn dot_iq4xs_block(block: &[u8], x: &[f32]) -> f32 {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    let mut sum = 0.0f32;
    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
            | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let byte = qs[ib * 16 + j];
            let q0 = (byte & 0x0F) as usize;
            let q1 = (byte >> 4) as usize;
            sum += dl * IQ4NL[q0] as f32 * x[ib * 32 + j];
            sum += dl * IQ4NL[q1] as f32 * x[ib * 32 + 16 + j];
        }
    }
    sum
}

const Q6_BLOCK_BYTES: usize = 210;
const Q8_BLOCK_BYTES: usize = 34;

pub fn selftest_q6k(rows: u32, cols: u32) -> Result<()> {
    run_gemv_test(
        "gemv_q6k",
        rows,
        cols,
        make_q6k_weights,
        dot_q6k_cpu,
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q6k.comp.spv")),
    )
}

pub fn selftest_q8_0(rows: u32, cols: u32) -> Result<()> {
    run_gemv_test(
        "gemv_q8_0",
        rows,
        cols,
        make_q8_weights,
        dot_q8_cpu,
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q8_0.comp.spv")),
    )
}

fn run_gemv_test(
    name: &str,
    rows: u32,
    cols: u32,
    make_weights: fn(usize, usize) -> Vec<u8>,
    dot_cpu: fn(&[u8], &[f32], usize, usize) -> f32,
    spv: &[u8],
) -> Result<()> {
    if rows == 0 || cols == 0 {
        bail!("rows and cols must be non-zero");
    }
    if cols % QK as u32 != 0 {
        bail!("cols must be a multiple of {QK}");
    }

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let blocks_per_row = cols as usize / QK;
    let weights = make_weights(rows as usize, blocks_per_row);
    let x: Vec<f32> = (0..cols as usize)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.011)
        .collect();
    let expected: Vec<f32> = (0..rows as usize)
        .map(|row| dot_cpu(&weights, &x, row, blocks_per_row))
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let weight_buffer = Buffer::new(&ctx, weights.len() as u64, usage, true)?;
    let x_buffer = Buffer::new(&ctx, (x.len() * 4) as u64, usage, true)?;
    let y_buffer = Buffer::new(&ctx, (rows as usize * 4) as u64, usage, true)?;
    weight_buffer.write(&weights)?;
    x_buffer.write(&x)?;
    y_buffer.write(&vec![0.0f32; rows as usize])?;

    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        rows: u32,
        cols: u32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind(
                cb,
                &[
                    weight_buffer.buffer,
                    x_buffer.buffer,
                    y_buffer.buffer,
                ],
            );
            let push = PushConstants { rows, cols };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, rows.div_ceil(4), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(y_buffer.buffer)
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
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut actual = vec![0.0f32; rows as usize];
    y_buffer.read(&mut actual)?;

    let mut max_abs = 0.0f32;
    let mut max_scale = 1.0f32;
    for (got, want) in actual.iter().zip(expected.iter()) {
        max_abs = max_abs.max((got - want).abs());
        max_scale = max_scale.max(want.abs());
    }
    println!(
        "{name}: {rows}x{cols}, max_abs_error={max_abs:.6}, scale={max_scale:.3}, gpu={:.3} ms",
        elapsed.as_secs_f64() * 1e3
    );
    if max_abs > 0.01 * max_scale {
        bail!("{name} mismatch: max_abs_error {max_abs} > 1% of {max_scale}");
    }
    println!("{name}: OK");
    Ok(())
}

fn make_q6k_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * Q6_BLOCK_BYTES];
    let mut state = 0xDEAD_BEEFu32;
    for block in out.chunks_exact_mut(Q6_BLOCK_BYTES) {
        block[208..210].copy_from_slice(&f16::from_f32(0.03).to_bits().to_le_bytes());
        for byte in &mut block[0..208] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_q6k_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let mut sum = 0.0f32;
    for block_index in 0..blocks_per_row {
        let offset = (row * blocks_per_row + block_index) * Q6_BLOCK_BYTES;
        let block = &weights[offset..offset + Q6_BLOCK_BYTES];
        sum += dot_q6k_block(block, &x[block_index * QK..(block_index + 1) * QK]);
    }
    sum
}

fn dot_q6k_block(block: &[u8], x: &[f32]) -> f32 {
    let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];

    let mut sum = 0.0f32;
    for n in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[n * 64 + l] & 0x0F) as i32
                | (((qh[n * 32 + l] & 0x03) as i32) << 4))
                - 32;
            let q2 = ((ql[n * 64 + l + 32] & 0x0F) as i32
                | ((((qh[n * 32 + l] >> 2) & 0x03) as i32) << 4))
                - 32;
            let q3 = ((ql[n * 64 + l] >> 4) as i32
                | ((((qh[n * 32 + l] >> 4) & 0x03) as i32) << 4))
                - 32;
            let q4 = ((ql[n * 64 + l + 32] >> 4) as i32
                | ((((qh[n * 32 + l] >> 6) & 0x03) as i32) << 4))
                - 32;

            let sc = &scales[n * 8..n * 8 + 8];
            let base = n * 128;
            sum += d * sc[is] as i8 as f32 * q1 as f32 * x[base + l];
            sum += d * sc[is + 2] as i8 as f32 * q2 as f32 * x[base + 32 + l];
            sum += d * sc[is + 4] as i8 as f32 * q3 as f32 * x[base + 64 + l];
            sum += d * sc[is + 6] as i8 as f32 * q4 as f32 * x[base + 96 + l];
        }
    }
    sum
}

fn make_q8_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * 8 * Q8_BLOCK_BYTES];
    let mut state = 0xCAFE_BABEu32;
    for block in out.chunks_exact_mut(Q8_BLOCK_BYTES) {
        block[0..2].copy_from_slice(&f16::from_f32(0.04).to_bits().to_le_bytes());
        for byte in &mut block[2..34] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_q8_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    // blocks_per_row is in 256-weight units; Q8_0 uses 32-weight blocks.
    let blocks = blocks_per_row * 8;
    let mut sum = 0.0f32;
    for block_index in 0..blocks {
        let offset = (row * blocks + block_index) * Q8_BLOCK_BYTES;
        let block = &weights[offset..offset + Q8_BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        for lane in 0..32 {
            let q = block[2 + lane] as i8 as f32;
            sum += d * q * x[block_index * 32 + lane];
        }
    }
    sum
}

const Q5_BLOCK_BYTES: usize = 176;
const Q4_0_BLOCK_BYTES: usize = 18;

pub fn selftest_q5k(rows: u32, cols: u32) -> Result<()> {
    run_gemv_test(
        "gemv_q5k",
        rows,
        cols,
        make_q5k_weights,
        dot_q5k_cpu,
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q5k.comp.spv")),
    )
}

pub fn selftest_q4_0(rows: u32, cols: u32) -> Result<()> {
    run_gemv_test(
        "gemv_q4_0",
        rows,
        cols,
        make_q4_0_weights,
        dot_q4_0_cpu,
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q4_0.comp.spv")),
    )
}

fn make_q5k_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * Q5_BLOCK_BYTES];
    let mut state = 0x5EED_1234u32;
    for block in out.chunks_exact_mut(Q5_BLOCK_BYTES) {
        block[0..2].copy_from_slice(&f16::from_f32(0.03).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
        for byte in &mut block[4..] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_q5k_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let mut sum = 0.0f32;
    for block_index in 0..blocks_per_row {
        let offset = (row * blocks_per_row + block_index) * Q5_BLOCK_BYTES;
        let block = &weights[offset..offset + Q5_BLOCK_BYTES];
        sum += dot_q5k_block(block, &x[block_index * QK..(block_index + 1) * QK]);
    }
    sum
}

fn dot_q5k_block(block: &[u8], x: &[f32]) -> f32 {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut sum = 0.0f32;
    for j in 0..8 {
        let (sc, mn) = scale_min_k4(j, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * mn as f32;
        for lane in 0..32 {
            let t = j * 32 + lane;
            let chunk = t / 64;
            let l = t % 32;
            let high = (t % 64) >= 32;
            let ql = qs[chunk * 32 + l];
            let q = if high { ql >> 4 } else { ql & 0x0F };
            let q = q + (((qh[l] >> j) & 1) * 16);
            sum += (d1 * q as f32 - m1) * x[t];
        }
    }
    sum
}

fn make_q4_0_weights(rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * 8 * Q4_0_BLOCK_BYTES];
    let mut state = 0x0BAD_F00Du32;
    for block in out.chunks_exact_mut(Q4_0_BLOCK_BYTES) {
        block[0..2].copy_from_slice(&f16::from_f32(0.05).to_bits().to_le_bytes());
        for byte in &mut block[2..18] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
        }
    }
    out
}

fn dot_f32_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let n = blocks_per_row * 256;
    let base = row * n * 4;
    let mut sum = 0.0f32;
    for k in 0..n {
        let offset = base + k * 4;
        let bytes: [u8; 4] = weights[offset..offset + 4].try_into().unwrap();
        sum += f32::from_le_bytes(bytes) * x[k];
    }
    sum
}

fn dot_q4_0_cpu(weights: &[u8], x: &[f32], row: usize, blocks_per_row: usize) -> f32 {
    let blocks = blocks_per_row * 8;
    let mut sum = 0.0f32;
    for block_index in 0..blocks {
        let offset = (row * blocks + block_index) * Q4_0_BLOCK_BYTES;
        let block = &weights[offset..offset + Q4_0_BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        for lane in 0..32 {
            let byte = block[2 + (lane % 16)];
            let q = if lane >= 16 { byte >> 4 } else { byte & 0x0F };
            sum += d * (q as f32 - 8.0) * x[block_index * 32 + lane];
        }
    }
    sum
}

type CpuDot = fn(&[u8], &[f32], usize, usize) -> f32;

/// Dequantize one row. Used for token embeddings and small vectors.
pub fn dequant_row(ty: u32, bytes: &[u8], n_in: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_in];
    dequant_row_into(ty, bytes, &mut out)?;
    Ok(out)
}

/// Dequantize one row into `out` (`out.len() == n_in`).
pub fn dequant_row_into(ty: u32, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let n_in = out.len();
    match ty {
        0 => {
            if bytes.len() < n_in * 4 {
                bail!("F32 row is truncated");
            }
            for i in 0..n_in {
                let offset = i * 4;
                out[i] = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            }
            Ok(())
        }
        2 => {
            if n_in % 32 != 0 || bytes.len() < (n_in / 32) * Q4_0_BLOCK_BYTES {
                bail!("Q4_0 row is truncated");
            }
            for (b, block) in bytes[..(n_in / 32) * Q4_0_BLOCK_BYTES]
                .chunks_exact(Q4_0_BLOCK_BYTES)
                .enumerate()
            {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for lane in 0..16 {
                    let byte = block[2 + lane];
                    dst[lane] = d * ((byte & 0x0F) as f32 - 8.0);
                    dst[16 + lane] = d * ((byte >> 4) as f32 - 8.0);
                }
            }
            Ok(())
        }
        8 => {
            if n_in % 32 != 0 || bytes.len() < (n_in / 32) * Q8_BLOCK_BYTES {
                bail!("Q8_0 row is truncated");
            }
            for (b, block) in bytes[..(n_in / 32) * Q8_BLOCK_BYTES]
                .chunks_exact(Q8_BLOCK_BYTES)
                .enumerate()
            {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for lane in 0..32 {
                    dst[lane] = d * (block[2 + lane] as i8 as f32);
                }
            }
            Ok(())
        }
        11 | 21 => {
            let values = dequant_q3k_row(bytes, n_in)?;
            out.copy_from_slice(&values);
            Ok(())
        }
        12 => {
            if n_in % 256 != 0 || bytes.len() < (n_in / 256) * BLOCK_BYTES {
                bail!("Q4_K row is truncated");
            }
            for (b, block) in bytes[..(n_in / 256) * BLOCK_BYTES]
                .chunks_exact(BLOCK_BYTES)
                .enumerate()
            {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
                let scales = &block[4..16];
                let qs = &block[16..144];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let (sc, mn) = scale_min_k4(j, scales);
                    let d1 = d * sc as f32;
                    let m1 = dmin * mn as f32;
                    let pair = j / 2;
                    let high = j % 2 == 1;
                    for lane in 0..32 {
                        let byte = qs[pair * 32 + lane];
                        let q = if high { byte >> 4 } else { byte & 0x0F };
                        dst[j * 32 + lane] = d1 * q as f32 - m1;
                    }
                }
            }
            Ok(())
        }
        13 => {
            if n_in % 256 != 0 || bytes.len() < (n_in / 256) * Q5_BLOCK_BYTES {
                bail!("Q5_K row is truncated");
            }
            for (b, block) in bytes[..(n_in / 256) * Q5_BLOCK_BYTES]
                .chunks_exact(Q5_BLOCK_BYTES)
                .enumerate()
            {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
                let scales = &block[4..16];
                let qh = &block[16..48];
                let qs = &block[48..176];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for j in 0..8 {
                    let (sc, mn) = scale_min_k4(j, scales);
                    let d1 = d * sc as f32;
                    let m1 = dmin * mn as f32;
                    let chunk = j / 2;
                    let high = j % 2 == 1;
                    for lane in 0..32 {
                        let ql = qs[chunk * 32 + lane];
                        let q = if high { ql >> 4 } else { ql & 0x0F };
                        let q = q + (((qh[lane] >> j) & 1) * 16);
                        dst[j * 32 + lane] = d1 * q as f32 - m1;
                    }
                }
            }
            Ok(())
        }
        14 => {
            if n_in % 256 != 0 || bytes.len() < (n_in / 256) * Q6_BLOCK_BYTES {
                bail!("Q6_K row is truncated");
            }
            for (b, block) in bytes[..(n_in / 256) * Q6_BLOCK_BYTES]
                .chunks_exact(Q6_BLOCK_BYTES)
                .enumerate()
            {
                let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[n * 64 + l] & 0x0F) as i32
                            | (((qh[n * 32 + l] & 0x03) as i32) << 4)) - 32;
                        let q2 = ((ql[n * 64 + l + 32] & 0x0F) as i32
                            | ((((qh[n * 32 + l] >> 2) & 0x03) as i32) << 4)) - 32;
                        let q3 = ((ql[n * 64 + l] >> 4) as i32
                            | ((((qh[n * 32 + l] >> 4) & 0x03) as i32) << 4)) - 32;
                        let q4 = ((ql[n * 64 + l + 32] >> 4) as i32
                            | ((((qh[n * 32 + l] >> 6) & 0x03) as i32) << 4)) - 32;
                        let sc = &scales[n * 8..n * 8 + 8];
                        let base = n * 128;
                        dst[base + l] = d * sc[is] as i8 as f32 * q1 as f32;
                        dst[base + 32 + l] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                        dst[base + 64 + l] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                        dst[base + 96 + l] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                    }
                }
            }
            Ok(())
        }
        23 => {
            if n_in % 256 != 0 || bytes.len() < (n_in / 256) * IQ4_BLOCK_BYTES {
                bail!("IQ4_XS row is truncated");
            }
            for (b, block) in bytes[..(n_in / 256) * IQ4_BLOCK_BYTES]
                .chunks_exact(IQ4_BLOCK_BYTES)
                .enumerate()
            {
                dequant_iq4xs_block(block, &mut out[b * 256..(b + 1) * 256]);
            }
            Ok(())
        }
        other => bail!("dequant_row does not support type {other}"),
    }
}

/// Quantize a row of floats (length multiple of 32) into `Q4_0` blocks (18 bytes per 32 elements).
pub fn quantize_row_q4_0(row: &[f32], out: &mut [u8]) -> Result<()> {
    if row.len() % 32 != 0 {
        bail!("Q4_0 row length {} not divisible by 32", row.len());
    }
    let blocks = row.len() / 32;
    if out.len() != blocks * Q4_0_BLOCK_BYTES {
        bail!("Q4_0 output buffer len mismatch");
    }
    for (src, dst) in row.chunks_exact(32).zip(out.chunks_exact_mut(Q4_0_BLOCK_BYTES)) {
        let mut amax = 0.0f32;
        let mut abs_max = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > abs_max {
                abs_max = av;
                amax = v;
            }
        }
        let d = amax / -8.0;
        let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
        dst[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for j in 0..16 {
            let x0 = src[j] * inv_d;
            let x1 = src[16 + j] * inv_d;
            let q0 = (x0 + 8.5).floor().clamp(0.0, 15.0) as u8;
            let q1 = (x1 + 8.5).floor().clamp(0.0, 15.0) as u8;
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
    Ok(())
}

/// Quantize a row of floats (length multiple of 32) into `Q8_0` blocks (34 bytes per 32 elements).
pub fn quantize_row_q8_0(row: &[f32], out: &mut [u8]) -> Result<()> {
    if row.len() % 32 != 0 {
        bail!("Q8_0 row length {} not divisible by 32", row.len());
    }
    let blocks = row.len() / 32;
    if out.len() != blocks * 34 {
        bail!("Q8_0 output buffer len mismatch");
    }
    for (src, dst) in row.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
        let mut max_abs = 0.0f32;
        for &v in src {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let d = max_abs / 127.0;
        let inv_d = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        dst[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for (i, &v) in src.iter().enumerate() {
            dst[2 + i] = (v * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    Ok(())
}

/// Quantize a row of floats (length multiple of 256) into `IQ4_XS` blocks (136 bytes per 256 elements).
pub fn quantize_row_iq4xs(row: &[f32], out: &mut [u8]) -> Result<()> {
    if row.len() % 256 != 0 {
        bail!("IQ4_XS row length {} not divisible by 256", row.len());
    }
    let blocks = row.len() / 256;
    if out.len() != blocks * IQ4_BLOCK_BYTES {
        bail!("IQ4_XS output buffer len mismatch");
    }
    for (b, (src, dst)) in row
        .chunks_exact(256)
        .zip(out.chunks_exact_mut(IQ4_BLOCK_BYTES))
        .enumerate()
    {
        let _ = b;
        let mut dl_req = [0.0f32; 8];
        let mut max_dl = 0.0f32;
        for ib in 0..8 {
            let sub = &src[ib * 32..(ib + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let dl = (-min_v / 127.0).max(max_v / 113.0);
            dl_req[ib] = dl;
            if dl > max_dl {
                max_dl = dl;
            }
        }
        let d = if max_dl > 0.0 { max_dl / 31.0 } else { 0.0 };
        let d_f16 = f16::from_f32(d);
        let d_act = d_f16.to_f32();
        dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());

        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        for ib in 0..8 {
            let ls_signed = if d_act > 0.0 {
                (dl_req[ib] / d_act).round().clamp(1.0, 31.0) as i32
            } else {
                0
            };
            let ls = (ls_signed + 32) as u16;
            let dl_act = d_act * ls_signed as f32;
            let inv_dl = if dl_act > 0.0 { 1.0 / dl_act } else { 0.0 };

            scales_l[ib / 2] |= ((ls as u8) & 0x0F) << (4 * (ib % 2));
            scales_h |= ((ls >> 4) & 0x03) << (2 * ib);

            let sub = &src[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                let x0 = sub[j] * inv_dl;
                let x1 = sub[16 + j] * inv_dl;
                let mut best0 = 0usize;
                let mut err0 = f32::INFINITY;
                let mut best1 = 0usize;
                let mut err1 = f32::INFINITY;
                for (qi, &qv) in IQ4NL.iter().enumerate() {
                    let e0 = (x0 - qv as f32).abs();
                    if e0 < err0 {
                        err0 = e0;
                        best0 = qi;
                    }
                    let e1 = (x1 - qv as f32).abs();
                    if e1 < err1 {
                        err1 = e1;
                        best1 = qi;
                    }
                }
                dst[8 + ib * 16 + j] = (best0 as u8) | ((best1 as u8) << 4);
            }
        }
        dst[2..4].copy_from_slice(&scales_h.to_le_bytes());
        dst[4..8].copy_from_slice(&scales_l);
    }
    Ok(())
}

#[inline]
pub fn rademacher(r: u32) -> f32 {
    let mut v = r.wrapping_mul(0x9E37_79B9);
    v ^= v >> 16;
    if (v & 1) == 0 { 1.0 } else { -1.0 }
}

/// Compute `s = u^T W` and `||s||_2` for Freivalds GEMM verification.
pub fn compute_freivalds_s(
    ty: u32,
    bytes: &[u8],
    n_rows: usize,
    n_in: usize,
    row_bytes: usize,
) -> Result<(Vec<f32>, f32)> {
    use rayon::prelude::*;
    let chunk_rows = 256usize;
    let partial: Vec<Vec<f32>> = (0..n_rows)
        .step_by(chunk_rows)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|r0| {
            let r1 = (r0 + chunk_rows).min(n_rows);
            let mut acc = vec![0.0f32; n_in];
            let mut row_buf = vec![0.0f32; n_in];
            for r in r0..r1 {
                let sign = rademacher(r as u32);
                dequant_row_into(ty, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut row_buf)
                    .expect("dequant_row_into");
                for c in 0..n_in {
                    acc[c] += sign * row_buf[c];
                }
            }
            acc
        })
        .collect();
    let mut s = vec![0.0f32; n_in];
    for p in partial {
        for c in 0..n_in {
            s[c] += p[c];
        }
    }
    let norm = s.iter().map(|&v| v * v).sum::<f32>().sqrt();
    Ok((s, norm))
}

fn dequant_q3k_row(bytes: &[u8], n_in: usize) -> Result<Vec<f32>> {
    if n_in % 256 != 0 || bytes.len() < n_in / 256 * 110 { bail!("Q3_K row truncated"); }
    let blocks = n_in / 256;
    let mut out = vec![0.0f32; n_in];
    let get = |off: usize| -> u8 { bytes[off] };
    let u32_at = |off: usize| -> u32 {
        get(off) as u32 | (get(off+1) as u32)<<8 | (get(off+2) as u32)<<16 | (get(off+3) as u32)<<24
    };
    for b in 0..blocks {
        let base = b * 110;
        let d = f16::from_le_bytes([get(base+108), get(base+109)]).to_f32();
        let mut a0 = u32_at(base+96);
        let mut a1 = u32_at(base+100);
        let mut a2 = u32_at(base+104);
        let a3;
        let tmp = a2;
        a2 = ((a0 >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
        a3 = ((a1 >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
        a0 = (a0 & 0x0f0f0f0f) | ((tmp & 0x03030303) << 4);
        a1 = (a1 & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
        let words = [a0, a1, a2, a3];
        for group in 0..16usize {
            let scale = ((words[group/4] >> ((group%4)*8)) & 0x3f) as i32 - 32;
            let chunk = group / 8;
            let j = (group % 8) / 2;
            let half = group % 2;
            let m = 1u8 << (chunk * 4 + j);
            for lane in 0..16usize {
                let qpos = half * 16 + lane;
                let q = (get(base + 32 + chunk*32 + qpos) >> (j*2)) & 3;
                let hindex = half * 16 + lane;
                let v = q as i32 - if (get(base + hindex) & m) != 0 { 0 } else { 4 };
                out[b*256 + group*16 + lane] = d * scale as f32 * v as f32;
            }
        }
    }
    Ok(out)
}

fn dequant_iq4xs_block(block: &[u8], out: &mut [f32]) {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
            | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let byte = qs[ib * 16 + j];
            out[ib * 32 + j] = dl * IQ4NL[(byte & 0x0F) as usize] as f32;
            out[ib * 32 + 16 + j] = dl * IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
}

pub(crate) fn dispatch_type(ty: u32) -> Result<(&'static str, &'static [u8], CpuDot)> {
    Ok(match ty {
        0 => (
            "F32",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_f32.comp.spv")),
            dot_f32_cpu,
        ),
        23 => (
            "IQ4_XS",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_iq4xs.comp.spv")),
            dot_iq4xs_cpu,
        ),
        11 => (
            "Q3_K",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q3k.comp.spv")),
            dot_q3k_cpu,
        ),
        12 => (
            "Q4_K",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q4k.comp.spv")),
            dot_cpu,
        ),
        13 => (
            "Q5_K",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q5k.comp.spv")),
            dot_q5k_cpu,
        ),
        14 => (
            "Q6_K",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q6k.comp.spv")),
            dot_q6k_cpu,
        ),
        8 => (
            "Q8_0",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q8_0.comp.spv")),
            dot_q8_cpu,
        ),
        2 => (
            "Q4_0",
            include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gemv_q4_0.comp.spv")),
            dot_q4_0_cpu,
        ),
        other => bail!(
            "unsupported tensor type {} ({})",
            other,
            gguf::type_name(other)
        ),
    })
}

/// Run a GEMV on a real GGUF tensor and compare the first rows with the CPU
/// reference. Expert tensors are treated as a flat [n_expert * n_ff, n_embd]
/// matrix; `max_rows` limits the test to the first expert rows.
pub fn run_tensor(model: &str, tensor_name: &str, max_rows: usize, host_only: bool) -> Result<()> {
    run_tensor_impl(model, tensor_name, max_rows, host_only)
}

fn run_tensor_impl(
    model: &str,
    tensor_name: &str,
    max_rows: usize,
    host_only: bool,
) -> Result<()> {
    let file = GgufFile::open(model)?;
    let info = file
        .find_tensor(tensor_name)
        .ok_or_else(|| anyhow::anyhow!("tensor '{tensor_name}' not found"))?;
    let n_in = info.dims[0] as usize;
    let n_rows_total: usize = info.dims[1..info.n_dims as usize]
        .iter()
        .product::<u64>() as usize;
    if n_rows_total == 0 || n_in == 0 {
        bail!("tensor has an empty dimension");
    }
    let row_bytes = (info.n_bytes / n_rows_total as u64) as usize;
    let rows = max_rows.min(n_rows_total).max(1);
    let all_bytes = file.tensor_bytes(info);
    let weights = &all_bytes[..rows * row_bytes];

    let blocks_per_row = n_in / QK;
    let (type_label, spv, dot) = dispatch_type(info.ty)?;

    if n_in % QK != 0 {
        bail!("tensor input width {n_in} is not a multiple of {QK}");
    }

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let x: Vec<f32> = (0..n_in)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.01)
        .collect();
    let check_rows = rows.min(4);
    let expected: Vec<f32> = (0..check_rows)
        .map(|row| dot(weights, &x, row, blocks_per_row))
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let weight_buffer = if host_only {
        Buffer::new_host_only(&ctx, weights.len() as u64, usage, true)?
    } else {
        Buffer::new(&ctx, weights.len() as u64, usage, true)?
    };
    let x_buffer = Buffer::new(&ctx, (x.len() * 4) as u64, usage, true)?;
    let y_buffer = Buffer::new(&ctx, (rows * 4) as u64, usage, true)?;
    weight_buffer.write(weights)?;
    x_buffer.write(&x)?;
    y_buffer.write(&vec![0.0f32; rows])?;

    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        rows: u32,
        cols: u32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind(
                cb,
                &[
                    weight_buffer.buffer,
                    x_buffer.buffer,
                    y_buffer.buffer,
                ],
            );
            let push = PushConstants {
                rows: rows as u32,
                cols: n_in as u32,
            };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(4), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(y_buffer.buffer)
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
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut actual = vec![0.0f32; rows];
    y_buffer.read(&mut actual)?;

    let mut max_abs = 0.0f32;
    let mut max_scale = 1.0f32;
    for (got, want) in actual.iter().take(check_rows).zip(expected.iter()) {
        max_abs = max_abs.max((got - want).abs());
        max_scale = max_scale.max(want.abs());
    }
    let weight_gib = weights.len() as f64 / (1u64 << 30) as f64;
    let gbps = weights.len() as f64 / elapsed.as_secs_f64() / 1e9;
    println!(
        "tensor {tensor_name}: {type_label} {n_in}x{n_rows_total} ({weight_gib:.2} GiB), rows={rows}, \
         gpu={:.2} ms, {gbps:.1} GB/s, max_abs_err={max_abs:.6}",
        elapsed.as_secs_f64() * 1e3
    );
    if max_abs > 0.01 * max_scale {
        bail!("real-tensor GEMV mismatch: {max_abs} > 1% of {max_scale}");
    }
    println!("real-tensor GEMV: OK");
    Ok(())
}

/// Same as `run_tensor`, but weights are imported from the mmap through
/// `VK_EXT_external_memory_host` instead of being copied into a Vulkan buffer.
pub fn import_test(model: &str, tensor_name: &str, max_rows: usize) -> Result<()> {
    let file = GgufFile::open(model)?;
    let info = file
        .find_tensor(tensor_name)
        .ok_or_else(|| anyhow::anyhow!("tensor '{tensor_name}' not found"))?;
    let n_in = info.dims[0] as usize;
    let n_rows_total: usize = info.dims[1..info.n_dims as usize]
        .iter()
        .product::<u64>() as usize;
    let row_bytes = (info.n_bytes / n_rows_total as u64) as usize;
    let rows = max_rows.min(n_rows_total).max(1);
    let blocks_per_row = n_in / QK;
    if n_in % QK != 0 {
        bail!("tensor input width {n_in} is not a multiple of {QK}");
    }
    let (type_label, spv, dot) = dispatch_type(info.ty)?;

    let tensor_bytes = &file.tensor_bytes(info)[..rows * row_bytes];
    let import_size = (tensor_bytes.len() as u64).div_ceil(4096) * 4096;
    if import_size == 0 {
        bail!("nothing to import");
    }
    // RADV rejects file-backed host pointers, so stage the tensor range into
    // anonymous memory once. The GPU then reads it directly from there.
    let mut host_map = memmap2::MmapMut::map_anon(import_size as usize)?;
    host_map[..tensor_bytes.len()].copy_from_slice(tensor_bytes);
    let ptr = host_map.as_ptr();

    let ctx = Context::new()?;
    crate::vk::print_device(&ctx);

    let weights = Buffer::import_host(&ctx, ptr, import_size)?;
    let weight_offset = 0;

    let x: Vec<f32> = (0..n_in)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.01)
        .collect();
    let check_rows = rows.min(4);
    let all_bytes = file.tensor_bytes(info);
    let expected: Vec<f32> = (0..check_rows)
        .map(|row| dot(&all_bytes[..rows * row_bytes], &x, row, blocks_per_row))
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let x_buffer = Buffer::new(&ctx, (x.len() * 4) as u64, usage, true)?;
    let y_buffer = Buffer::new(&ctx, (rows * 4) as u64, usage, true)?;
    x_buffer.write(&x)?;
    y_buffer.write(&vec![0.0f32; rows])?;

    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new_with_subgroup_size(&ctx, &code, 3, 8, Some(32))?;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        rows: u32,
        cols: u32,
    }

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            pipeline.bind_ranges(
                cb,
                &[
                    BufferSlice {
                        buffer: weights.buffer,
                        offset: weight_offset,
                        size: (rows * row_bytes) as u64,
                    },
                    BufferSlice {
                        buffer: x_buffer.buffer,
                        offset: 0,
                        size: (x.len() * 4) as u64,
                    },
                    BufferSlice {
                        buffer: y_buffer.buffer,
                        offset: 0,
                        size: (rows * 4) as u64,
                    },
                ],
            );
            let push = PushConstants {
                rows: rows as u32,
                cols: n_in as u32,
            };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, (rows as u32).div_ceil(4), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(y_buffer.buffer)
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
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut actual = vec![0.0f32; rows];
    y_buffer.read(&mut actual)?;

    let mut max_abs = 0.0f32;
    let mut max_scale = 1.0f32;
    for (got, want) in actual.iter().take(check_rows).zip(expected.iter()) {
        max_abs = max_abs.max((got - want).abs());
        max_scale = max_scale.max(want.abs());
    }
    println!(
        "import {tensor_name}: {type_label}, mmap {} MiB, rows={rows}, gpu={:.2} ms, max_abs_err={max_abs:.6}",
        import_size / (1 << 20),
        elapsed.as_secs_f64() * 1e3
    );
    if max_abs > 0.01 * max_scale {
        bail!("imported-memory GEMV mismatch: {max_abs} > 1% of {max_scale}");
    }
    println!("imported-memory GEMV: OK");
    Ok(())
}

/// Configure the global Rayon thread pool for Xeon / multi-core hosts.
/// Reads `FLASHMOE_CPU_THREADS` if `threads` is `None`. Safe to call multiple times
/// (returns `Ok(())` if the global pool was already initialized).
pub fn configure_cpu_threads(threads: Option<usize>) {
    let n = threads.or_else(|| {
        std::env::var("FLASHMOE_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
    });
    if let Some(n) = n.filter(|&v| v > 0) {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
}

#[inline]
pub fn dot_f32_slices(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Vectorized `y += w * x` for `f32` slices (used in attention V accumulation & MoE).
#[inline]
pub fn axpy_f32_slices(y: &mut [f32], w: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(y, w, x) };
            return;
        }
    }
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += w * xi;
    }
}

#[inline]
fn dot_f32_bytes_scalar(bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (k, chunk) in bytes.chunks_exact(4).take(x.len()).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += v * x[k];
    }
    sum
}

#[inline]
fn dot_q8_0_row_scalar(bytes: &[u8], x: &[f32]) -> f32 {
    let blocks = x.len() / 32;
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let block = &bytes[b * Q8_BLOCK_BYTES..(b + 1) * Q8_BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sub = 0.0f32;
        for lane in 0..32 {
            sub += (block[2 + lane] as i8 as f32) * xb[lane];
        }
        sum += d * sub;
    }
    sum
}

#[inline]
fn dot_q4_0_row_scalar(bytes: &[u8], x: &[f32]) -> f32 {
    let blocks = x.len() / 32;
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let block = &bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xb = &x[b * 32..(b + 1) * 32];
        let mut sub = 0.0f32;
        for j in 0..16 {
            let byte = block[2 + j];
            sub += ((byte & 0x0F) as f32 - 8.0) * xb[j];
            sub += ((byte >> 4) as f32 - 8.0) * xb[16 + j];
        }
        sum += d * sub;
    }
    sum
}

#[inline]
fn dot_iq4xs_row_scalar(bytes: &[u8], x: &[f32]) -> f32 {
    let blocks = x.len() / 256;
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let block = &bytes[b * IQ4_BLOCK_BYTES..(b + 1) * IQ4_BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];
        let xb = &x[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let xsub = &xb[ib * 32..(ib + 1) * 32];
            let mut sub = 0.0f32;
            for j in 0..16 {
                let byte = qs[ib * 16 + j];
                sub += (IQ4NL[(byte & 0x0F) as usize] as f32) * xsub[j];
                sub += (IQ4NL[(byte >> 4) as usize] as f32) * xsub[16 + j];
            }
            sum += dl * sub;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let hi1 = _mm_movehl_ps(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, hi1);
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(pa.add(i));
            let b0 = _mm256_loadu_ps(pb.add(i));
            let a1 = _mm256_loadu_ps(pa.add(i + 8));
            let b1 = _mm256_loadu_ps(pb.add(i + 8));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(pa.add(i));
            let b0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            i += 8;
        }
        let mut sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(y: &mut [f32], w: f32, x: &[f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let n = y.len();
        let py = y.as_mut_ptr();
        let px = x.as_ptr();
        let vw = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 8 <= n {
            let yv = _mm256_loadu_ps(py.add(i));
            let xv = _mm256_loadu_ps(px.add(i));
            _mm256_storeu_ps(py.add(i), _mm256_fmadd_ps(vw, xv, yv));
            i += 8;
        }
        while i < n {
            *py.add(i) += w * *px.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n = x.len();
        let pw = bytes.as_ptr() as *const f32;
        let px = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let w0 = _mm256_loadu_ps(pw.add(i));
            let x0 = _mm256_loadu_ps(px.add(i));
            let w1 = _mm256_loadu_ps(pw.add(i + 8));
            let x1 = _mm256_loadu_ps(px.add(i + 8));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let w0 = _mm256_loadu_ps(pw.add(i));
            let x0 = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            i += 8;
        }
        let mut sum = hsum_avx2(_mm256_add_ps(acc0, acc1));
        while i < n {
            let off = i * 4;
            let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            sum += v * *px.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_row_avx2(bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let blocks = x.len() / 32;
        let mut total = _mm256_setzero_ps();
        let pb = bytes.as_ptr();
        let px = x.as_ptr();
        for b in 0..blocks {
            let blk = pb.add(b * Q8_BLOCK_BYTES);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = _mm256_set1_ps(f16::from_bits(d_bits).to_f32());
            let q0 = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let q1 = _mm_loadu_si128(blk.add(18) as *const __m128i);
            let q0_hi = _mm_srli_si128(q0, 8);
            let q1_hi = _mm_srli_si128(q1, 8);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi));

            let xb = px.add(b * 32);
            let mut sub = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            sub = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb.add(8)), sub);
            sub = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb.add(16)), sub);
            sub = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb.add(24)), sub);
            total = _mm256_fmadd_ps(sub, d, total);
        }
        hsum_avx2(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_row_avx2(bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let blocks = x.len() / 32;
        let mut total = _mm256_setzero_ps();
        let mask_0f = _mm_set1_epi8(0x0F);
        let bias_8 = _mm_set1_epi8(8);
        let pb = bytes.as_ptr();
        let px = x.as_ptr();
        for b in 0..blocks {
            let blk = pb.add(b * Q4_0_BLOCK_BYTES);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = _mm256_set1_ps(f16::from_bits(d_bits).to_f32());
            let qb = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(qb, mask_0f), bias_8);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), mask_0f), bias_8);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

            let xb = px.add(b * 32);
            let mut sub = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            sub = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb.add(8)), sub);
            sub = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb.add(16)), sub);
            sub = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb.add(24)), sub);
            total = _mm256_fmadd_ps(sub, d, total);
        }
        hsum_avx2(total)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4xs_row_avx2(bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let blocks = x.len() / 256;
        let mut total = _mm256_setzero_ps();
        let mask_0f = _mm_set1_epi8(0x0F);
        let iq4_lut = _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i);
        let pb = bytes.as_ptr();
        let px = x.as_ptr();

        for b in 0..blocks {
            let blk = pb.add(b * IQ4_BLOCK_BYTES);
            let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
            let d = f16::from_bits(d_bits).to_f32();
            let scales_h = u16::from_le_bytes([*blk.add(2), *blk.add(3)]);
            let scales_l = std::slice::from_raw_parts(blk.add(4), 4);
            let qs_ptr = blk.add(8);
            let xb = px.add(b * 256);

            for ib in 0..8 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                    | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                let dl = _mm256_set1_ps(d * (ls - 32) as f32);

                let qb = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
                let lo_n = _mm_and_si128(qb, mask_0f);
                let hi_n = _mm_and_si128(_mm_srli_epi16(qb, 4), mask_0f);

                let lo_i8 = _mm_shuffle_epi8(iq4_lut, lo_n);
                let hi_i8 = _mm_shuffle_epi8(iq4_lut, hi_n);

                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                let xsub = xb.add(ib * 32);
                let mut sub = _mm256_mul_ps(f0, _mm256_loadu_ps(xsub));
                sub = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xsub.add(8)), sub);
                sub = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xsub.add(16)), sub);
                sub = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xsub.add(24)), sub);
                total = _mm256_fmadd_ps(sub, dl, total);
            }
        }
        hsum_avx2(total)
    }
}

/// Fused dequant + dot product of one quantized weight row against `x` with zero allocations
/// for `F32`, `Q4_0`, `Q8_0`, and `IQ4_XS` (and `dequant_row_into` fallback for K-quants).
#[inline]
pub fn dot_quant_row(ty: u32, row_bytes: &[u8], x: &[f32]) -> Result<f32> {
    let n_in = x.len();
    match ty {
        0 => {
            if row_bytes.len() < n_in * 4 {
                bail!("F32 row is truncated");
            }
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    return Ok(unsafe { dot_f32_bytes_avx2(row_bytes, x) });
                }
            }
            Ok(dot_f32_bytes_scalar(row_bytes, x))
        }
        2 => {
            if n_in % 32 != 0 || row_bytes.len() < (n_in / 32) * Q4_0_BLOCK_BYTES {
                bail!("Q4_0 row is truncated");
            }
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    return Ok(unsafe { dot_q4_0_row_avx2(row_bytes, x) });
                }
            }
            Ok(dot_q4_0_row_scalar(row_bytes, x))
        }
        8 => {
            if n_in % 32 != 0 || row_bytes.len() < (n_in / 32) * Q8_BLOCK_BYTES {
                bail!("Q8_0 row is truncated");
            }
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    return Ok(unsafe { dot_q8_0_row_avx2(row_bytes, x) });
                }
            }
            Ok(dot_q8_0_row_scalar(row_bytes, x))
        }
        23 => {
            if n_in % 256 != 0 || row_bytes.len() < (n_in / 256) * IQ4_BLOCK_BYTES {
                bail!("IQ4_XS row is truncated");
            }
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    return Ok(unsafe { dot_iq4xs_row_avx2(row_bytes, x) });
                }
            }
            Ok(dot_iq4xs_row_scalar(row_bytes, x))
        }
        _ => {
            let mut tmp = vec![0.0f32; n_in];
            dequant_row_into(ty, row_bytes, &mut tmp)?;
            Ok(dot_f32_slices(&tmp, x))
        }
    }
}

/// Parallel row-sharded quantized GEMV (`out[o] = W[row_start + o] · x`) with zero per-token
/// heap allocations for `F32`/`Q4_0`/`Q8_0`/`IQ4_XS`. Shards into 16- or 32-row tiles for
/// balanced dynamic work-stealing across Xeon cores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_iq4xs_block_avx2(block: *const u8, out: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        let d = f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32();
        let scales_h = u16::from_le_bytes([*block.add(2), *block.add(3)]);
        let scales_l = block.add(4);
        let qs = block.add(8);
        let lut = _mm256_set_m128i(
            _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i),
            _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i),
        );
        let mask_0f = _mm256_set1_epi8(0x0F);

        for ib in 0..8 {
            let sl = *scales_l.add(ib >> 1);
            let ls = (((sl >> (4 * (ib & 1))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
            let dl = _mm256_set1_ps(d * (ls - 32) as f32);
            let q16 = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
            let nibs = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16(q16, 4), q16),
                mask_0f,
            );
            let vals = _mm256_shuffle_epi8(lut, nibs);
            let lo128 = _mm256_castsi256_si128(vals);
            let hi128 = _mm256_extracti128_si256(vals, 1);

            let dst = out.add(ib * 32);
            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)), dl);
            let f1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8))),
                dl,
            );
            let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)), dl);
            let f3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8))),
                dl,
            );
            _mm256_storeu_ps(dst, f0);
            _mm256_storeu_ps(dst.add(8), f1);
            _mm256_storeu_ps(dst.add(16), f2);
            _mm256_storeu_ps(dst.add(24), f3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4xs_2rows_avx2(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    unsafe {
        let blocks = x.len() / 256;
        let lut = _mm256_set_m128i(
            _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i),
            _mm_loadu_si128(IQ4NL.as_ptr() as *const __m128i),
        );
        let mask_0f = _mm256_set1_epi8(0x0F);
        let p0_base = r0.as_ptr();
        let p1_base = r1.as_ptr();
        let px = x.as_ptr();
        let mut tot0 = _mm256_setzero_ps();
        let mut tot1 = _mm256_setzero_ps();

        for b in 0..blocks {
            let b0 = p0_base.add(b * IQ4_BLOCK_BYTES);
            let b1 = p1_base.add(b * IQ4_BLOCK_BYTES);
            let d0 = f16::from_bits(u16::from_le_bytes([*b0, *b0.add(1)])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([*b1, *b1.add(1)])).to_f32();
            let sh0 = u16::from_le_bytes([*b0.add(2), *b0.add(3)]);
            let sh1 = u16::from_le_bytes([*b1.add(2), *b1.add(3)]);
            let sl0 = b0.add(4);
            let sl1 = b1.add(4);
            let qs0 = b0.add(8);
            let qs1 = b1.add(8);
            let xb = px.add(b * 256);

            for ib in 0..8 {
                let ls0 = (((*sl0.add(ib >> 1) >> (4 * (ib & 1))) & 0x0F) as i32)
                    | ((((sh0 >> (2 * ib)) & 0x03) as i32) << 4);
                let ls1 = (((*sl1.add(ib >> 1) >> (4 * (ib & 1))) & 0x0F) as i32)
                    | ((((sh1 >> (2 * ib)) & 0x03) as i32) << 4);
                let dl0 = _mm256_set1_ps(d0 * (ls0 - 32) as f32);
                let dl1 = _mm256_set1_ps(d1 * (ls1 - 32) as f32);

                let xsub = xb.add(ib * 32);
                let xv0 = _mm256_loadu_ps(xsub);
                let xv1 = _mm256_loadu_ps(xsub.add(8));
                let xv2 = _mm256_loadu_ps(xsub.add(16));
                let xv3 = _mm256_loadu_ps(xsub.add(24));

                let q0_16 = _mm_loadu_si128(qs0.add(ib * 16) as *const __m128i);
                let n0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0_16, 4), q0_16), mask_0f);
                let v0 = _mm256_shuffle_epi8(lut, n0);
                let lo0 = _mm256_castsi256_si128(v0);
                let hi0 = _mm256_extracti128_si256(v0, 1);
                let mut s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), xv0);
                s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), xv1, s0);
                s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), xv2, s0);
                s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), xv3, s0);
                tot0 = _mm256_fmadd_ps(s0, dl0, tot0);

                let q1_16 = _mm_loadu_si128(qs1.add(ib * 16) as *const __m128i);
                let n1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1_16, 4), q1_16), mask_0f);
                let v1 = _mm256_shuffle_epi8(lut, n1);
                let lo1 = _mm256_castsi256_si128(v1);
                let hi1 = _mm256_extracti128_si256(v1, 1);
                let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), xv0);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), xv1, s1);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), xv2, s1);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), xv3, s1);
                tot1 = _mm256_fmadd_ps(s1, dl1, tot1);
            }
        }
        (hsum_avx2(tot0), hsum_avx2(tot1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_4_f32_avx2(
    w: *const f32,
    n: usize,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    acc: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let wv = _mm256_loadu_ps(w.add(i));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0.add(i)), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1.add(i)), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2.add(i)), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3.add(i)), a3);
            i += 8;
        }
        acc[0] += hsum_avx2(a0);
        acc[1] += hsum_avx2(a1);
        acc[2] += hsum_avx2(a2);
        acc[3] += hsum_avx2(a3);
        while i < n {
            let wv = *w.add(i);
            acc[0] += wv * *x0.add(i);
            acc[1] += wv * *x1.add(i);
            acc[2] += wv * *x2.add(i);
            acc[3] += wv * *x3.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q8_0_block_avx2(block: *const u8, out: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        let d = _mm256_set1_ps(f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32());
        let q0 = _mm_loadu_si128(block.add(2) as *const __m128i);
        let q1 = _mm_loadu_si128(block.add(18) as *const __m128i);
        _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), d));
        _mm256_storeu_ps(
            out.add(8),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), d),
        );
        _mm256_storeu_ps(out.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), d));
        _mm256_storeu_ps(
            out.add(24),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), d),
        );
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

pub fn gemv_quant_into(
    ty: u32,
    weight_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    n_rows: usize,
    n_in: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    use rayon::prelude::*;
    if x.len() != n_in || out.len() != n_rows {
        bail!("gemv_quant_into shape mismatch: x={} (expected {n_in}), out={} (expected {n_rows})", x.len(), out.len());
    }
    if n_rows == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let use_iq4_2row = ty == 23
        && n_in % 256 == 0
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_iq4_2row = false;

    let work = n_rows * n_in;
    if work < 16_384 || n_rows < 32 {
        let mut o = 0usize;
        #[cfg(target_arch = "x86_64")]
        if use_iq4_2row {
            while o + 1 < n_rows {
                let s0 = &weight_bytes[(row_start + o) * row_bytes..(row_start + o + 1) * row_bytes];
                let s1 = &weight_bytes[(row_start + o + 1) * row_bytes..(row_start + o + 2) * row_bytes];
                let (v0, v1) = unsafe { dot_iq4xs_2rows_avx2(s0, s1, x) };
                out[o] = v0;
                out[o + 1] = v1;
                o += 2;
            }
        }
        while o < n_rows {
            let src = &weight_bytes[(row_start + o) * row_bytes..(row_start + o + 1) * row_bytes];
            out[o] = dot_quant_row(ty, src, x)?;
            o += 1;
        }
        return Ok(());
    }

    let tile_rows = if n_rows >= 8192 { 32 } else { 16 };
    out.par_chunks_mut(tile_rows)
        .enumerate()
        .try_for_each(|(tile_idx, dst)| -> Result<()> {
            let r0 = row_start + tile_idx * tile_rows;
            let mut o = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_iq4_2row {
                while o + 1 < dst.len() {
                    let s0 = &weight_bytes[(r0 + o) * row_bytes..(r0 + o + 1) * row_bytes];
                    let s1 = &weight_bytes[(r0 + o + 1) * row_bytes..(r0 + o + 2) * row_bytes];
                    let (v0, v1) = unsafe { dot_iq4xs_2rows_avx2(s0, s1, x) };
                    dst[o] = v0;
                    dst[o + 1] = v1;
                    o += 2;
                }
            }
            while o < dst.len() {
                let src = &weight_bytes[(r0 + o) * row_bytes..(r0 + o + 1) * row_bytes];
                dst[o] = dot_quant_row(ty, src, x)?;
                o += 1;
            }
            Ok(())
        })
}

/// Parallel row-sharded quantized GEMM (`out[t, n_rows] = X[t, n_in] @ W[row_start..]^T`).
/// Zero-allocation AVX2 K-blocked microkernel sharing each dequantized weight block across token chunks.
pub fn gemm_quant_into(
    ty: u32,
    weight_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    n_rows: usize,
    n_in: usize,
    x: &[f32],
    t: usize,
    out: &mut [f32],
) -> Result<()> {
    use rayon::prelude::*;
    if t == 1 {
        return gemv_quant_into(ty, weight_bytes, row_bytes, row_start, n_rows, n_in, x, out);
    }
    if x.len() < t * n_in || out.len() < t * n_rows {
        bail!("gemm_quant_into shape mismatch");
    }
    let x = &x[..t * n_in];
    let out = &mut out[..t * n_rows];
    if n_rows == 0 || t == 0 {
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    let process_range = |r0: usize, count: usize, out_ptr: SyncMutPtr, row_buf: &mut Vec<f32>| -> Result<()> {
        const TC: usize = 64;
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && ty == 23 && n_in % 256 == 0 {
            let blocks = n_in / 256;
            let mut w_blk = [0.0f32; 256];
            for o in 0..count {
                let r = r0 + o;
                let src = &weight_bytes[(row_start + r) * row_bytes..(row_start + r + 1) * row_bytes];
                let mut t0 = 0usize;
                while t0 < t {
                    let tc = (t - t0).min(TC);
                    let mut acc = [0.0f32; TC];
                    for b in 0..blocks {
                        unsafe {
                            dequant_iq4xs_block_avx2(src.as_ptr().add(b * IQ4_BLOCK_BYTES), w_blk.as_mut_ptr());
                        }
                        let boff = b * 256;
                        let mut k = 0usize;
                        while k + 4 <= tc {
                            let xb = x.as_ptr();
                            unsafe {
                                let mut a4 = [0.0f32; 4];
                                dot_4_f32_avx2(
                                    w_blk.as_ptr(),
                                    256,
                                    xb.add((t0 + k) * n_in + boff),
                                    xb.add((t0 + k + 1) * n_in + boff),
                                    xb.add((t0 + k + 2) * n_in + boff),
                                    xb.add((t0 + k + 3) * n_in + boff),
                                    &mut a4,
                                );
                                acc[k] += a4[0];
                                acc[k + 1] += a4[1];
                                acc[k + 2] += a4[2];
                                acc[k + 3] += a4[3];
                            }
                            k += 4;
                        }
                        while k < tc {
                            acc[k] += dot_f32_slices(&w_blk, &x[(t0 + k) * n_in + boff..(t0 + k) * n_in + boff + 256]);
                            k += 1;
                        }
                    }
                    for k in 0..tc {
                        unsafe { *out_ptr.0.add((t0 + k) * n_rows + r) = acc[k]; }
                    }
                    t0 += tc;
                }
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && ty == 8 && n_in % 32 == 0 {
            let blocks = n_in / 32;
            let mut w_chunk = [0.0f32; 256];
            for o in 0..count {
                let r = r0 + o;
                let src = &weight_bytes[(row_start + r) * row_bytes..(row_start + r + 1) * row_bytes];
                let mut t0 = 0usize;
                while t0 < t {
                    let tc = (t - t0).min(TC);
                    let mut acc = [0.0f32; TC];
                    let mut b0 = 0usize;
                    while b0 < blocks {
                        let nb = (blocks - b0).min(8);
                        for j in 0..nb {
                            unsafe {
                                dequant_q8_0_block_avx2(
                                    src.as_ptr().add((b0 + j) * Q8_BLOCK_BYTES),
                                    w_chunk.as_mut_ptr().add(j * 32),
                                );
                            }
                        }
                        let len = nb * 32;
                        let boff = b0 * 32;
                        let mut k = 0usize;
                        while k + 4 <= tc {
                            let xb = x.as_ptr();
                            unsafe {
                                let mut a4 = [0.0f32; 4];
                                dot_4_f32_avx2(
                                    w_chunk.as_ptr(),
                                    len,
                                    xb.add((t0 + k) * n_in + boff),
                                    xb.add((t0 + k + 1) * n_in + boff),
                                    xb.add((t0 + k + 2) * n_in + boff),
                                    xb.add((t0 + k + 3) * n_in + boff),
                                    &mut a4,
                                );
                                acc[k] += a4[0];
                                acc[k + 1] += a4[1];
                                acc[k + 2] += a4[2];
                                acc[k + 3] += a4[3];
                            }
                            k += 4;
                        }
                        while k < tc {
                            acc[k] += dot_f32_slices(&w_chunk[..len], &x[(t0 + k) * n_in + boff..(t0 + k) * n_in + boff + len]);
                            k += 1;
                        }
                        b0 += nb;
                    }
                    for k in 0..tc {
                        unsafe { *out_ptr.0.add((t0 + k) * n_rows + r) = acc[k]; }
                    }
                    t0 += tc;
                }
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2 && ty == 0 && n_in % 8 == 0 {
            for o in 0..count {
                let r = r0 + o;
                let src = &weight_bytes[(row_start + r) * row_bytes..(row_start + r + 1) * row_bytes];
                let wp = src.as_ptr() as *const f32;
                let mut k = 0usize;
                while k + 4 <= t {
                    let xb = x.as_ptr();
                    let mut a4 = [0.0f32; 4];
                    unsafe {
                        dot_4_f32_avx2(
                            wp,
                            n_in,
                            xb.add(k * n_in),
                            xb.add((k + 1) * n_in),
                            xb.add((k + 2) * n_in),
                            xb.add((k + 3) * n_in),
                            &mut a4,
                        );
                        *out_ptr.0.add(k * n_rows + r) = a4[0];
                        *out_ptr.0.add((k + 1) * n_rows + r) = a4[1];
                        *out_ptr.0.add((k + 2) * n_rows + r) = a4[2];
                        *out_ptr.0.add((k + 3) * n_rows + r) = a4[3];
                    }
                    k += 4;
                }
                while k < t {
                    let v = unsafe { dot_f32_bytes_avx2(src, &x[k * n_in..(k + 1) * n_in]) };
                    unsafe { *out_ptr.0.add(k * n_rows + r) = v; }
                    k += 1;
                }
            }
            return Ok(());
        }

        if row_buf.len() < n_in {
            row_buf.resize(n_in, 0.0);
        }
        for o in 0..count {
            let r = r0 + o;
            let src = &weight_bytes[(row_start + r) * row_bytes..(row_start + r + 1) * row_bytes];
            dequant_row_into(ty, src, &mut row_buf[..n_in])?;
            for ti in 0..t {
                let v = dot_f32_slices(&row_buf[..n_in], &x[ti * n_in..(ti + 1) * n_in]);
                unsafe { *out_ptr.0.add(ti * n_rows + r) = v; }
            }
        }
        Ok(())
    };

    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    if n_rows < 32 {
        let mut row_buf = Vec::new();
        return process_range(0, n_rows, out_ptr, &mut row_buf);
    }

    let tile_rows = if n_rows >= 8192 {
        32
    } else if n_rows >= 512 && t >= 16 {
        8
    } else {
        16
    };
    let n_tiles = n_rows.div_ceil(tile_rows);
    (0..n_tiles)
        .into_par_iter()
        .try_for_each_init(Vec::new, |row_buf, tile_idx| {
            let r0 = tile_idx * tile_rows;
            let count = (n_rows - r0).min(tile_rows);
            process_range(r0, count, out_ptr, row_buf)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_dot_and_gemv_iq4xs_q8_q4_f32_match_scalar() {
        for &cols in &[256usize, 1024, 1536, 2560] {
            let rows = 48usize;
            let blocks_per_row = cols / 256;
            let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) * 0.019).collect();

            // IQ4_XS
            let iq4 = make_iq4xs_weights(rows, blocks_per_row);
            let mut out_iq4 = vec![0.0f32; rows];
            gemv_quant_into(23, &iq4, blocks_per_row * IQ4_BLOCK_BYTES, 0, rows, cols, &x, &mut out_iq4).unwrap();
            for r in 0..rows {
                let want = dot_iq4xs_cpu(&iq4, &x, r, blocks_per_row);
                assert!((out_iq4[r] - want).abs() < 1e-3, "IQ4_XS row {r} cols {cols}: got {} want {want}", out_iq4[r]);
            }

            // Q8_0
            let q8 = make_q8_weights(rows, blocks_per_row);
            let mut out_q8 = vec![0.0f32; rows];
            gemv_quant_into(8, &q8, blocks_per_row * 8 * Q8_BLOCK_BYTES, 0, rows, cols, &x, &mut out_q8).unwrap();
            for r in 0..rows {
                let want = dot_q8_cpu(&q8, &x, r, blocks_per_row);
                assert!((out_q8[r] - want).abs() < 1e-3, "Q8_0 row {r} cols {cols}: got {} want {want}", out_q8[r]);
            }

            // Q4_0
            let q4 = make_q4_0_weights(rows, blocks_per_row);
            let mut out_q4 = vec![0.0f32; rows];
            gemv_quant_into(2, &q4, blocks_per_row * 8 * Q4_0_BLOCK_BYTES, 0, rows, cols, &x, &mut out_q4).unwrap();
            for r in 0..rows {
                let want = dot_q4_0_cpu(&q4, &x, r, blocks_per_row);
                assert!((out_q4[r] - want).abs() < 1e-3, "Q4_0 row {r} cols {cols}: got {} want {want}", out_q4[r]);
            }

            // F32 + GEMM (t=4)
            let f32_vals: Vec<f32> = (0..rows * cols).map(|i| ((i % 37) as f32 - 18.0) * 0.011).collect();
            let f32_bytes: &[u8] = bytemuck::cast_slice(&f32_vals);
            let x4: Vec<f32> = (0..4 * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.017).collect();
            let mut out_f32 = vec![0.0f32; 4 * rows];
            gemm_quant_into(0, f32_bytes, cols * 4, 0, rows, cols, &x4, 4, &mut out_f32).unwrap();
            for ti in 0..4 {
                for r in 0..rows {
                    let want = dot_f32_slices(&f32_vals[r * cols..(r + 1) * cols], &x4[ti * cols..(ti + 1) * cols]);
                    assert!((out_f32[ti * rows + r] - want).abs() < 1e-3);
                }
            }
        }
    }
}
