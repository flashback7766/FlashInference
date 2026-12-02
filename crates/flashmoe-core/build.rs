use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::UNIX_EPOCH;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let shader_dir = out_dir.join("shaders");
    fs::create_dir_all(&shader_dir)?;

    let shaders = [
        "selftest.comp",
        "gemv_q4k.comp",
        "gemv_q3k.comp",
        "gemv_iq4xs.comp",
        "gemm_iq4xs.comp",
        "gemm_iq4xs_8x8.comp",
        "iq4xs_to_mmq.comp",
        "gemm_mmq.comp",
        "quantize_x_q8_1.comp",
        "gemm_iq4xs_dot4.comp",
        "gemm_q3k_dot4.comp",
        "gemm_q4k_dot4.comp",
        "gemm_q5k_dot4.comp",
        "gemm_q6k_dot4.comp",
        "gemm_q8_0_dot4.comp",
        "gemm_q4_0_dot4.comp",
        "gemm_iq4xs_dot4_n16.comp",
        "gemm_q3k_dot4_n16.comp",
        "gemm_q4k_dot4_n16.comp",
        "gemm_q5k_dot4_n16.comp",
        "gemm_q6k_dot4_n16.comp",
        "gemm_q8_0_dot4_n16.comp",
        "gemm_q8_0_dot4_n128.comp",
        "gemm_q3k_dot4_n128.comp",
        "gemm_q4k_dot4_n128.comp",
        "gemm_q5k_dot4_n128.comp",
        "gemm_q6k_dot4_n128.comp",
        "gemm_iq4xs_dot4_n128.comp",
        "gemm_iq4xs_dot4_128x64.comp",
        "gemm_iq4xs_f16.comp",
        "gemm_iq4xs_n32.comp",
        "gemm_q4_0.comp",
        "gemm_q8_0.comp",
        "gemm_q3k.comp",
        "gemm_q5k.comp",
        "gemm_q6k.comp",
        "integrity_check.comp",
        "verify_gemm.comp",
        "verify_gemm_q8.comp",
        "verify_gemm_multi.comp",
        "verify_gemm_multi_q8.comp",
        "gemm_f32.comp",
        "gemm_f32_q8x.comp",
        "softmax_causal.comp",
        "flash_attn_prefill.comp",
        "moe_scatter_add.comp",
        "gemv_q6k.comp",
        "gemv_q8_0.comp",
        "gemv_q5k.comp",
        "gemv_q4_0.comp",
        "gemv_f32.comp",
        "gdn_step.comp",
        "gdn_conv_silu.comp",
        "gdn_chunk_wy.comp",
        "gdn_chunk_scan.comp",
        "gdn_gate_norm.comp",
        "gdn_decode_step.comp",
        "silu_mul_q8_1.comp",
        "add_rmsnorm_q8_1.comp",
        "verify_moe_out.comp",
        "attn_prep.comp",
        "attn_decode_q8.comp",
        "moe_decode_topk.comp",
        "rmsnorm_res_f32.comp",
        "batch_gemv_f32.comp",
        "gdn_verify_step.comp",
        "attn_prep_k_q8.comp",
        "attn_verify_q8.comp",
        "attn_verify_q8_split.comp",
        "attn_verify_q8_reduce.comp",
        "moe_verify_route.comp",
        "moe_prefill_route.comp",
        "moe_verify_reduce.comp",
        "argmax_k.comp",
        "topk_verify.comp",
        "mtp_prep.comp",
        "shortlist_topk.comp",
        "shortlist_topk_p1.comp",
        "shortlist_topk_p2.comp",
        "silu_mul_f32.comp",
        "aced_kda_step.comp",
        "aced_kv_append.comp",
        "aced_attn_step.comp",
        "aced_moe_router_topk.comp",
        "aced_moe_gu_packed.comp",
        "aced_moe_down_accum.comp",
        "aced_attn_split.comp",
        "aced_attn_reduce.comp",
        "aced_gemm_batch.comp",
        "aced_rmsnorm_batch.comp",
        "aced_silu_mul_batch.comp",
        "aced_kda_batch.comp",
        "aced_kv_append_batch.comp",
        "aced_attn_batch.comp",
        "aced_moe_router_batch.comp",
        "aced_moe_prefill_route.comp",
        "aced_moe_gu_batch.comp",
        "aced_moe_down_batch.comp",
        "aced_kda_conv4.comp",
        "aced_gate_mul.comp",
        "aced_kv_append_q84.comp",
        "aced_prep_cross_k_q84.comp",
        "aced_attn_batch_q84.comp",
        "aced_attn_gqa_q84.comp",
        "aced_kda_prep.comp",
        "aced_kda_scan.comp",
    ];
    let mut newest = 0u128;

    for shader in shaders {
        let src = PathBuf::from("shaders").join(shader);
        println!("cargo:rerun-if-changed={}", src.display());

        let spv = shader_dir.join(format!("{shader}.spv"));
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(&src)
            .arg("-o")
            .arg(&spv)
            .status()?;
        if !status.success() {
            return Err(format!("glslc failed for {}", src.display()).into());
        }

        let mtime = fs::metadata(&src)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos();
        newest = newest.max(mtime);
    }

    let quant_hdr = PathBuf::from("shaders").join("moe_quant_tile.glsl");
    println!("cargo:rerun-if-changed={}", quant_hdr.display());
    newest = newest.max(
        fs::metadata(&quant_hdr)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos(),
    );

    let gemv_dot_hdr = PathBuf::from("shaders").join("gemv_quant_dot.glsl");
    println!("cargo:rerun-if-changed={}", gemv_dot_hdr.display());
    newest = newest.max(
        fs::metadata(&gemv_dot_hdr)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos(),
    );

    let gemv_k_hdr = PathBuf::from("shaders").join("gemv_k_dot4.glsl");
    println!("cargo:rerun-if-changed={}", gemv_k_hdr.display());
    newest = newest.max(
        fs::metadata(&gemv_k_hdr)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos(),
    );

    for &(prefix, src_name, has_tt, max_k) in &[
        ("moe_gu", "moe_grouped_gate_up.comp", true, 5u32),
        ("aced_moe_gu", "moe_grouped_gate_up.comp", true, 5u32),
        ("moe_dn", "moe_grouped_down.comp", true, 5u32),
        ("moe_dec_gu", "moe_decode_gate_up.comp", false, 5u32),
        ("moe_dec_dn", "moe_decode_down.comp", false, 5u32),
        ("gemv_k", "batch_gemv_q8.comp", false, 5u32),
        ("moe_v_gu", "moe_verify_gu.comp", false, 5u32),
        ("moe_v_dn", "moe_verify_dn.comp", false, 5u32),
        ("gemv_k_k1", "batch_gemv_q8.comp", false, 1u32),
        ("gemv_k_k2", "batch_gemv_q8.comp", false, 2u32),
        ("gemv_k_k3", "batch_gemv_q8.comp", false, 3u32),
        ("gemv_k_k4", "batch_gemv_q8.comp", false, 4u32),
        ("moe_v_gu_k1", "moe_verify_gu.comp", false, 1u32),
        ("moe_v_gu_k2", "moe_verify_gu.comp", false, 2u32),
        ("moe_v_dn_k1", "moe_verify_dn.comp", false, 1u32),
        ("moe_v_dn_k2", "moe_verify_dn.comp", false, 2u32),
        ("shortlist_gemv", "shortlist_gemv_q6k.comp", false, 1u32),
    ] {
        let src = PathBuf::from("shaders").join(src_name);
        println!("cargo:rerun-if-changed={}", src.display());
        let mtime = fs::metadata(&src)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos();
        newest = newest.max(mtime);
        let tts: &[u32] = if has_tt { &[4, 8, 16, 32, 64] } else { &[1] };
        let qtypes: &[u32] = if src_name == "batch_gemv_q8.comp" {
            &[2u32, 8, 11, 12, 13, 14, 23]
        } else {
            &[8u32, 11, 12, 13, 14, 23]
        };
        for &q in qtypes {
            for &tt in tts {
                let spv = if has_tt {
                    shader_dir.join(format!("{prefix}_{q}_n{tt}.spv"))
                } else {
                    shader_dir.join(format!("{prefix}_{q}.spv"))
                };
                let mut cmd = Command::new("glslc");
                cmd.args([
                    "--target-env=vulkan1.3",
                    "-O",
                    &format!("-DQTYPE={q}"),
                    &format!("-DTILE_TOK={tt}"),
                    &format!("-DMAX_K={max_k}u"),
                ]);
                if prefix == "aced_moe_gu" {
                    cmd.arg("-DACED_PACKED=1");
                }
                if prefix.ends_with("_k1") && (src_name == "moe_verify_gu.comp" || src_name == "moe_verify_dn.comp") {
                    cmd.arg("-DBUCKET_K1=1");
                }
                let status = cmd.arg(&src).arg("-o").arg(&spv).status()?;
                if !status.success() {
                    return Err(format!("glslc failed for {} q={q} tt={tt}", src.display()).into());
                }
            }
        }
    }

    for k in 1u32..=5u32 {
        let src = PathBuf::from("shaders").join("batch_gemv_f32_q8.comp");
        println!("cargo:rerun-if-changed={}", src.display());
        let spv = shader_dir.join(format!("gemv_k_f32_q8_k{k}.spv"));
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", &format!("-DMAX_K={k}u")])
            .arg(&src)
            .arg("-o")
            .arg(&spv)
            .status()?;
        if !status.success() {
            return Err(format!("glslc failed for {} k={k}", src.display()).into());
        }
        let mtime = fs::metadata(&src)?.modified()?.duration_since(UNIX_EPOCH)?.as_nanos();
        newest = newest.max(mtime);
    }

    {
        let src = PathBuf::from("shaders").join("embed_dequant.comp");
        println!("cargo:rerun-if-changed={}", src.display());
        let mtime = fs::metadata(&src)?.modified()?.duration_since(UNIX_EPOCH)?.as_nanos();
        newest = newest.max(mtime);
        for &q in &[2u32, 8, 11, 12, 13, 14, 23] {
            let spv = shader_dir.join(format!("embed_dequant_{q}.spv"));
            let status = Command::new("glslc")
                .args(["--target-env=vulkan1.3", "-O", &format!("-DQTYPE={q}")])
                .arg(&src)
                .arg("-o")
                .arg(&spv)
                .status()?;
            if !status.success() {
                return Err(format!("glslc failed for {} q={q}", src.display()).into());
            }
        }
    }

    for &(prefix, src_name) in &[
        ("moe_v_gu_km", "moe_verify_gu.comp"),
        ("moe_v_dn_km", "moe_verify_dn.comp"),
    ] {
        let src = PathBuf::from("shaders").join(src_name);
        for &q in &[8u32, 11, 12, 13, 14, 23] {
            for k in 2u32..=5u32 {
                let spv = shader_dir.join(format!("{prefix}_k{k}_{q}.spv"));
                let status = Command::new("glslc")
                    .args([
                        "--target-env=vulkan1.3",
                        "-O",
                        &format!("-DQTYPE={q}"),
                        &format!("-DMAX_K={k}u"),
                        "-DBUCKET_KM=1",
                    ])
                    .arg(&src)
                    .arg("-o")
                    .arg(&spv)
                    .status()?;
                if !status.success() {
                    return Err(format!("glslc failed for {} km k={k} q={q}", src.display()).into());
                }
            }
        }
    }

    {
        let fa_src = PathBuf::from("shaders").join("flash_attn_prefill.comp");
        let fa_f16_spv = shader_dir.join("flash_attn_prefill_f16.comp.spv");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-DKV_F16=1"])
            .arg(&fa_src)
            .arg("-o")
            .arg(&fa_f16_spv)
            .status()?;
        if !status.success() {
            return Err("glslc failed for flash_attn_prefill.comp KV_F16=1".into());
        }
        let fa_q8_spv = shader_dir.join("flash_attn_prefill_q8.comp.spv");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-DKV_Q8=1"])
            .arg(&fa_src)
            .arg("-o")
            .arg(&fa_q8_spv)
            .status()?;
        if !status.success() {
            return Err("glslc failed for flash_attn_prefill.comp KV_Q8=1".into());
        }
    }
    {
        let ap_src = PathBuf::from("shaders").join("attn_prep.comp");
        let ap_q8_spv = shader_dir.join("attn_prep_q8.comp.spv");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-DKV_Q8=1"])
            .arg(&ap_src)
            .arg("-o")
            .arg(&ap_q8_spv)
            .status()?;
        if !status.success() {
            return Err("glslc failed for attn_prep.comp KV_Q8=1".into());
        }
    }
    for (src_name, dst_name) in [
        ("attn_prep_k_q8.comp", "attn_prep_k_llama.spv"),
        ("attn_verify_q8.comp", "attn_verify_llama.spv"),
        ("attn_verify_q8_reduce.comp", "attn_verify_reduce_llama.spv"),
    ] {
        let src = PathBuf::from("shaders").join(src_name);
        let spv = shader_dir.join(dst_name);
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-DLLAMA_ATTN=1"])
            .arg(&src)
            .arg("-o")
            .arg(&spv)
            .status()?;
        if !status.success() {
            return Err(format!("glslc failed for {src_name} LLAMA_ATTN=1").into());
        }
    }

    // Changing this value forces rustc to recompile the crate, so an edited
    // shader is never shadowed by a stale include_bytes!.
    let pre_src = PathBuf::from("shaders").join("precompute_moe_s.comp");
    println!("cargo:rerun-if-changed={}", pre_src.display());
    newest = newest.max(
        fs::metadata(&pre_src)?
            .modified()?
            .duration_since(UNIX_EPOCH)?
            .as_nanos(),
    );
    for &q in &[8u32, 11, 12, 13, 14, 23] {
        let spv = shader_dir.join(format!("pre_s_{q}.spv"));
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", &format!("-DQTYPE={q}")])
            .arg(&pre_src)
            .arg("-o")
            .arg(&spv)
            .status()?;
        if !status.success() {
            return Err(format!("glslc failed for {} q={q}", pre_src.display()).into());
        }
    }

    println!("cargo:rustc-env=FLASHMOE_SHADER_MTIME={newest}");

    Ok(())
}
