#!/usr/bin/env python3
"""Performance audit & torch.profiler benchmark for FlashLM-1.5B-A0.3B on NVIDIA B200.
Does NOT touch any active training run or checkpoints.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import modal

app = modal.App("flashmoe-v2-perf-audit")
data_vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.7.0",
        "triton>=3.2.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "flash-linear-attention",
        "liger-kernel",
        "torchao",
        "tokenizers>=0.20.0",
        "datasets",
        "numpy",
    )
    .run_commands('python -m pip install --pre "flash-attn-4[cu13]"')
    .env({
        "TRITON_DEFAULT_FP_FUSION": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_CACHE_DIR": "/data/.torchinductor_cache",
        "TRITON_CACHE_DIR": "/data/.triton_cache",
    })
    .add_local_dir(Path(__file__).parent, remote_path="/root/poc_v3")
)


def _attach_record_hooks(raw_model):
    """Attach torch.profiler.record_function hooks for per-block breakdown without changing model code."""
    import torch

    handles = []

    def wrap_module(mod, name):
        orig_fwd = mod.forward

        def wrapped(*args, **kwargs):
            with torch.profiler.record_function(name):
                return orig_fwd(*args, **kwargs)

        mod.forward = wrapped
        handles.append((mod, orig_fwd))

    for i, blk in enumerate(raw_model.enc_layers):
        if hasattr(blk, "kda") and blk.kda is not None:
            wrap_module(blk.kda, "BLK/Enc_KDA")
        if hasattr(blk, "swa") and blk.swa is not None:
            wrap_module(blk.swa, "BLK/Enc_SWA")
        wrap_module(blk.ffn, "BLK/Enc_FFN")

    for i, blk in enumerate(raw_model.dec_layers):
        if hasattr(blk, "attn") and blk.attn is not None:
            tag = "BLK/Dec_SelfSWA" if getattr(blk, "is_self_swa", False) else "BLK/Dec_CrossAttn"
            wrap_module(blk.attn, tag)
        if hasattr(blk, "moe") and blk.moe is not None:
            wrap_module(blk.moe, "BLK/Dec_MoE")

    return handles


@app.function(
    image=image,
    gpu="B200",
    volumes={"/data": data_vol},
    timeout=1800,
)
def run_profile(
    mb: int = 32,
    ga: int = 2,
    seq_len: int = 4096,
    warmup_steps: int = 10,
    bench_steps: int = 8,
    compile_mode: str = "default",
    use_grouped_mm: bool = False,
):
    import sys
    sys.path.insert(0, "/root/poc_v3")
    import numpy as np
    import torch
    from config import v2_1b5
    from model_v2 import ACEDv2Model, build_varlen_cu_seqlens, compute_segment_positions
    from modal_train_v2 import _compute_active_flops_per_token

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[AUDIT] GPU={gpu_name} torch={torch.__version__} mb={mb} ga={ga} seq_len={seq_len} compile_mode={compile_mode} grouped_mm={use_grouped_mm}", flush=True)

    cfg = v2_1b5()
    cfg.use_grouped_mm = use_grouped_mm
    raw_model = ACEDv2Model(cfg).to(device=device, dtype=torch.bfloat16)

    from torchao.float8 import convert_to_float8_training, Float8LinearConfig
    def fp8_filter(mod, fqn):
        if not isinstance(mod, torch.nn.Linear):
            return False
        skip = ("embed", "lm_head", "router", "shared_gate", "kv_global_proj", "beta_proj", "bridge_proj")
        if any(s in fqn for s in skip):
            return False
        return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)
    convert_to_float8_training(raw_model, config=Float8LinearConfig(), module_filter_fn=fp8_filter)

    if compile_mode != "none":
        model = torch.compile(raw_model, mode=compile_mode)
    else:
        model = raw_model

    opt = torch.optim.AdamW(raw_model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    shard_paths = sorted(Path("/data/shards_v2_64k").glob("shard_*.bin"))
    train_mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths[:16]]

    def sample_batch_orig():
        if not train_mmaps:
            return static_x
        batch = []
        for _ in range(mb):
            mm = train_mmaps[int(torch.randint(0, len(train_mmaps), (1,)).item())]
            start = int(torch.randint(0, max(1, len(mm) - seq_len - 1), (1,)).item())
            batch.append(torch.from_numpy(mm[start : start + seq_len].astype("int64")))
        return torch.stack(batch, dim=0).to(device, non_blocking=True)

    # Pre-allocated GPU batch for isolating pure compute vs data loading
    static_x = torch.randint(2, cfg.vocab_size, (mb, seq_len), device=device, dtype=torch.long)

    seg_cache = {}
    for s_len in (512, 2048, seq_len):
        seg = (torch.arange(seq_len, device=device) // s_len).unsqueeze(0).expand(mb, -1)
        pos = compute_segment_positions(seg, mb, seq_len, device)
        cs = build_varlen_cu_seqlens(seg, mb, seq_len, device)
        swa_bm, cross_bm = raw_model._build_block_masks(mb, seq_len, device, seg)
        seg_cache[s_len] = (seg, pos, cs, swa_bm, cross_bm)

    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    lce_fn = LigerFusedLinearCrossEntropyLoss()

    flops_per_tok = _compute_active_flops_per_token(cfg)
    peak_tflops = 4500.0
    tokens_per_step = mb * ga * seq_len

    def run_one_step(step_idx: int, use_static_data: bool = False):
        opt.zero_grad(set_to_none=True)
        for micro in range(ga):
            x = static_x if use_static_data else sample_batch_orig()
            mod = (step_idx + micro) % 4
            s_key = seq_len if mod == 0 else (2048 if mod == 1 else 512)
            seg_ids, pos_ids, cs, swa_bm, cross_bm = seg_cache[s_key]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dec_normed, z_loss, _ = model(
                    x, labels=None, seg_ids=seg_ids, pos_ids=pos_ids,
                    swa_bm=swa_bm, cross_bm=cross_bm, cu_seqlens=cs,
                    return_hidden=True,
                )
                ce_loss = lce_fn(
                    raw_model.lm_head.weight,
                    dec_normed[:, :-1].reshape(-1, cfg.d_model),
                    x[:, 1:].reshape(-1),
                )
                loss = ce_loss + z_loss.to(ce_loss.dtype)
                (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        raw_model.update_moe_biases()

    # 1. Warmup (covers all 3 s_key shapes + torch.compile)
    t0 = time.perf_counter()
    for s in range(warmup_steps):
        run_one_step(s, use_static_data=False)
    torch.cuda.synchronize()
    print(f"[WARMUP] {warmup_steps} steps done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Steady-state WITH original sample_batch (no per-step CUDA sync!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(warmup_steps, warmup_steps + bench_steps):
        run_one_step(s, use_static_data=False)
    torch.cuda.synchronize()
    dt_orig = time.perf_counter() - t0
    tps_orig = (bench_steps * tokens_per_step) / dt_orig
    mfu_orig = 100.0 * (tps_orig * flops_per_tok / 1e12) / peak_tflops
    print(f"[STEADY-STATE ORIG DATA] {bench_steps} steps in {dt_orig:.3f}s ({dt_orig/bench_steps*1000:.1f} ms/step) -> {tps_orig:,.0f} tok/s | MFU={mfu_orig:.2f}% | VRAM={torch.cuda.max_memory_allocated()/1024**3:.1f}GB", flush=True)

    # 3. Steady-state WITH static GPU data (isolates CPU data-loading overhead!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(warmup_steps, warmup_steps + bench_steps):
        run_one_step(s, use_static_data=True)
    torch.cuda.synchronize()
    dt_static = time.perf_counter() - t0
    tps_static = (bench_steps * tokens_per_step) / dt_static
    mfu_static = 100.0 * (tps_static * flops_per_tok / 1e12) / peak_tflops
    print(f"[STEADY-STATE GPU DATA ] {bench_steps} steps in {dt_static:.3f}s ({dt_static/bench_steps*1000:.1f} ms/step) -> {tps_static:,.0f} tok/s | MFU={mfu_static:.2f}% | data_overhead={(dt_orig-dt_static)/bench_steps*1000:.1f} ms/step", flush=True)

    # 4. torch.profiler on 2 steps (static data vs orig data)
    # Note: hooks only work cleanly on uncompiled or eager, so we wrap top-level phases directly
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for s in range(2):
            with torch.profiler.record_function("STEP_TOTAL"):
                opt.zero_grad(set_to_none=True)
                for micro in range(ga):
                    with torch.profiler.record_function("PHASE/DataLoading"):
                        x = sample_batch_orig()
                    mod = (s + micro) % 4
                    s_key = seq_len if mod == 0 else (2048 if mod == 1 else 512)
                    seg_ids, pos_ids, cs, swa_bm, cross_bm = seg_cache[s_key]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        with torch.profiler.record_function("PHASE/ModelForward"):
                            dec_normed, z_loss, _ = model(
                                x, labels=None, seg_ids=seg_ids, pos_ids=pos_ids,
                                swa_bm=swa_bm, cross_bm=cross_bm, cu_seqlens=cs,
                                return_hidden=True,
                            )
                        with torch.profiler.record_function("PHASE/LCE"):
                            ce_loss = lce_fn(
                                raw_model.lm_head.weight,
                                dec_normed[:, :-1].reshape(-1, cfg.d_model),
                                x[:, 1:].reshape(-1),
                            )
                            loss = ce_loss + z_loss.to(ce_loss.dtype)
                        with torch.profiler.record_function("PHASE/Backward"):
                            (loss / ga).backward()
                with torch.profiler.record_function("PHASE/ClipGrad"):
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                with torch.profiler.record_function("PHASE/Optimizer"):
                    opt.step()
                    raw_model.update_moe_biases()
        torch.cuda.synchronize()

    print("\n=== TOP 30 CUDA KERNELS / OPS (by CUDA time) ===", flush=True)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30), flush=True)
    print("\n=== TOP 20 CPU TIME / LAUNCH OVERHEAD ===", flush=True)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20), flush=True)

    # 5. MoE expert load distribution check (layer 0, 8, 15)
    for li in (0, 8, 15):
        c = raw_model.dec_layers[li].moe._accum_counts.float().cpu()
        # Note: update_moe_biases zeroes _accum_counts, so run 1 forward without update to inspect
    raw_model.eval()
    with torch.no_grad():
        raw_model.train()
        for li in (0, 8, 15):
            raw_model.dec_layers[li].moe._accum_counts.zero_()
        seg_ids, pos_ids, cs, swa_bm, cross_bm = seg_cache[seq_len]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = raw_model(static_x, labels=None, seg_ids=seg_ids, pos_ids=pos_ids, swa_bm=swa_bm, cross_bm=cross_bm, cu_seqlens=cs, return_hidden=True)
        for li in (0, 8, 15):
            c = raw_model.dec_layers[li].moe._accum_counts.float().cpu()
            mean_c = c.mean().item()
            min_c, max_c = c.min().item(), c.max().item()
            print(f"[MOE DIST L{li}] min/mean/max = {min_c:.0f} / {mean_c:.0f} / {max_c:.0f} (imbalance max/mean={max_c/max(1,mean_c):.2f}x)", flush=True)


@app.local_entrypoint()
def main(mb: int = 32, ga: int = 2, compile_mode: str = "default", grouped_mm: bool = False):
    run_profile.remote(mb=mb, ga=ga, compile_mode=compile_mode, use_grouped_mm=grouped_mm)
