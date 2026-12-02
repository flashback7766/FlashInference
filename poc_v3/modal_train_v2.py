"""Modal B200/H100 training, parity & PoC ablation runner for ACED v2 (FlashLM).

Usage:
  modal run poc_v3/modal_train_v2.py --exp bench --cfg v2_poc --gpu B200 --steps 100
  modal run --detach poc_v3/modal_train_v2.py --exp poc_abl1_kda --cfg v2_poc --gpu B200 --steps 1400
  modal run --detach poc_v3/modal_train_v2.py --exp poc_v2 --cfg v2_poc --gpu B200 --steps 1400
  modal run --detach poc_v3/modal_train_v2.py --exp train_1b5 --cfg v2_1b5 --gpu B200 --fp8 --steps 20000
"""

import math
import time
from pathlib import Path

import modal

app = modal.App("flashlm-aced-v2")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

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
        "PYTHONWARNINGS": "ignore::DeprecationWarning",
        "TORCHINDUCTOR_CACHE_DIR": "/data/.torchinductor_cache",
        "TRITON_CACHE_DIR": "/data/.triton_cache",
    })
    .add_local_dir(Path(__file__).parent, remote_path="/root/poc_v3")
)


def _compute_active_flops_per_token(cfg) -> float:
    """Approximate 6 * active_matmul_params (with lm_head) for MFU reporting."""
    d = cfg.d_model
    kda_d = cfg.kda_heads * cfg.kda_head_dim
    kda_L = sum(1 for i in range(cfg.enc_layers) if cfg.use_kda and (i % 4) != 3 and i != cfg.enc_layers - 1)
    enc_swa_L = cfg.enc_layers - kda_L
    kda_p = kda_L * (4 * d * kda_d + d * cfg.kda_heads + (d * kda_d if cfg.use_kda_out_gate else 0) + 3 * d * cfg.enc_ffn)
    eswa_p = enc_swa_L * (3 * d * cfg.n_heads * cfg.head_dim + 2 * d * cfg.n_kv_heads * cfg.head_dim + 3 * d * cfg.enc_ffn)
    enc_p = kda_p + eswa_p + d * 2 * cfg.kv_global_dim + (d * d if cfg.use_residual_bridge else 0)

    dec_swa_L = len(cfg.dec_swa_layers)
    dec_cross_L = cfg.dec_layers - dec_swa_L
    dec_attn = dec_swa_L * (3 * d * cfg.n_heads * cfg.head_dim + 2 * d * cfg.n_kv_heads * cfg.head_dim) + dec_cross_L * (3 * d * cfg.n_heads * cfg.head_dim)
    dec_moe = cfg.dec_layers * (d * cfg.n_experts + 3 * d * cfg.shared_ffn + cfg.top_k * 3 * d * cfg.exp_ffn)
    head_p = cfg.vocab_size * d
    return 6.0 * float(enc_p + dec_attn + dec_moe + head_p)


def _run_kda_cuda_cpu_parity(device) -> None:
    """Verify CUDA chunk_kda matches CPU FP32 recurrence closely (catches scale/clamp drift)."""
    import sys
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*KernelPreference.*|.*ScaleCalculationMode.*|.*aux_data.*|.*is deprecated.*")
    sys.path.insert(0, "/root/poc_v3")
    import torch
    from config import v2_tiny
    from model_v2 import KimiDeltaAttentionV2, build_varlen_cu_seqlens

    torch.manual_seed(7)
    cfg = v2_tiny()
    kda_cpu = KimiDeltaAttentionV2(cfg).float()
    kda_gpu = KimiDeltaAttentionV2(cfg).to(device=device, dtype=torch.bfloat16)
    kda_gpu.load_state_dict(kda_cpu.state_dict())
    x = torch.randn(2, 64, cfg.d_model)
    seg = torch.cat([torch.zeros(2, 32, dtype=torch.long), torch.ones(2, 32, dtype=torch.long)], dim=1)
    with torch.no_grad():
        y_cpu = kda_cpu(x, seg_ids=seg)
        cs = build_varlen_cu_seqlens(seg.to(device), 2, 64, device)
        y_gpu = kda_gpu(x.to(device=device, dtype=torch.bfloat16), seg_ids=seg.to(device), cu_seqlens=cs).float().cpu()
        diff = (y_cpu - y_gpu).abs().max().item()
        mean_diff = (y_cpu - y_gpu).abs().mean().item()
        # Check cross-segment isolation on GPU
        x2 = x.clone()
        x2[:, :16] += 5.0
        y_gpu2 = kda_gpu(x2.to(device=device, dtype=torch.bfloat16), seg_ids=seg.to(device), cu_seqlens=cs).float().cpu()
        seg_leak = (y_gpu[:, 32:] - y_gpu2[:, 32:]).abs().max().item()
    print(f"[PARITY KDA CPU vs CUDA] max_diff={diff:.4e} mean_diff={mean_diff:.4e} gpu_seg_leak={seg_leak:.4e}")
    assert seg_leak < 1e-4, f"KDA GPU segment leak: {seg_leak}"
    assert diff < 0.08, f"KDA CPU/CUDA scale or clamp mismatch detected: max_diff={diff}"


@app.function(image=image, gpu="B200", timeout=43200, volumes={"/data": vol})
def run_b200(
    exp: str = "bench",
    cfg_name: str = "v2_poc",
    max_steps: int = 100,
    seq_len: int = 4096,
    mb: int = 16,
    ga: int = 4,
    lr: float = 6e-4,
    start_step: int = 0,
    resume: str | None = None,
    shards_dir: str = "/data/shards",
    tokenizer_path: str = "/data/tokenizer_49k.json",
    use_fp8: bool = False,
    use_compile: bool = True,
    seed: int = 42,
    kv_ste_bits: int = 0,
):
    return _run_impl(
        exp=exp, cfg_name=cfg_name, max_steps=max_steps, seq_len=seq_len, mb=mb, ga=ga, lr=lr,
        start_step=start_step, resume=resume, shards_dir=shards_dir, tokenizer_path=tokenizer_path,
        use_fp8=use_fp8, use_compile=use_compile, seed=seed, kv_ste_bits=kv_ste_bits,
    )


@app.function(image=image, gpu="H100", timeout=43200, volumes={"/data": vol})
def run_h100(
    exp: str = "bench",
    cfg_name: str = "v2_poc",
    max_steps: int = 100,
    seq_len: int = 4096,
    mb: int = 8,
    ga: int = 8,
    lr: float = 6e-4,
    start_step: int = 0,
    resume: str | None = None,
    shards_dir: str = "/data/shards",
    tokenizer_path: str = "/data/tokenizer_49k.json",
    use_fp8: bool = False,
    use_compile: bool = True,
    seed: int = 42,
    kv_ste_bits: int = 0,
):
    return _run_impl(
        exp=exp, cfg_name=cfg_name, max_steps=max_steps, seq_len=seq_len, mb=mb, ga=ga, lr=lr,
        start_step=start_step, resume=resume, shards_dir=shards_dir, tokenizer_path=tokenizer_path,
        use_fp8=use_fp8, use_compile=use_compile, seed=seed, kv_ste_bits=kv_ste_bits,
    )


def _run_impl(
    exp: str,
    cfg_name: str,
    max_steps: int,
    seq_len: int,
    mb: int,
    ga: int,
    lr: float,
    start_step: int,
    resume: str | None,
    shards_dir: str,
    tokenizer_path: str,
    use_fp8: bool,
    use_compile: bool,
    seed: int,
    kv_ste_bits: int = 0,
):
    import sys
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*KernelPreference.*|.*ScaleCalculationMode.*|.*aux_data.*|.*is deprecated.*")
    sys.path.insert(0, "/root/poc_v3")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from config import v2_1b5, v2_poc, v2_tiny
    from model_v2 import ACEDv2Model

    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[ENV] GPU={gpu_name} torch={torch.__version__} fp8={use_fp8} compile={use_compile} kv_ste_bits={kv_ste_bits}")
    if kv_ste_bits in (4, 8):
        k_fmt = "Q8 (qmax=127)"
        v_fmt = "Q8 (qmax=127)" if kv_ste_bits == 8 else "Q4 (qmax=7)"
        print(f"[CQAT] STE enabled: K={k_fmt}, V={v_fmt}")

    _run_kda_cuda_cpu_parity(device)

    if cfg_name == "v2_1b5":
        cfg = v2_1b5()
    elif cfg_name == "v2_poc":
        cfg = v2_poc()
    else:
        cfg = v2_tiny()
    cfg.train_seq_len = seq_len
    cfg.use_grouped_mm = hasattr(torch, "_grouped_mm")

    # Apply ablation flags if requested
    if exp == "poc_abl_no_bridge":
        cfg.use_residual_bridge = False
        cfg.use_causal_le_cross = False
        cfg.use_cross_k_norm = False
    elif exp == "poc_abl_no_kda_up":
        cfg.use_kda_conv4 = False
        cfg.use_kda_out_gate = False
        cfg.kda_heads = cfg.n_heads
        cfg.kda_head_dim = cfg.head_dim
        cfg.kda_decay_max = -1e-4

    raw_model = ACEDv2Model(cfg).to(device=device, dtype=torch.bfloat16)

    if use_fp8:
        try:
            from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore

            def fp8_filter(mod, fqn: str) -> bool:
                if not isinstance(mod, torch.nn.Linear):
                    return False
                # Keep embed/head/routers/KV projections/norms in high precision
                skip = ("embed", "lm_head", "router", "shared_gate", "kv_global_proj", "beta_proj", "bridge_proj")
                if any(s in fqn for s in skip):
                    return False
                return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

            convert_to_float8_training(raw_model, config=Float8LinearConfig(), module_filter_fn=fp8_filter)
            print("[FP8] torchao Float8Linear enabled on linear layers (KDA S-state & RMSNorm remain FP32/BF16)")
        except Exception as e:
            print(f"[FP8] unavailable ({e}), continuing in BF16")

    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and ckpt["optimizer"] is not None and exp != "eval_passkey" and not exp.startswith("sft"):
            opt.load_state_dict(ckpt["optimizer"])
            print(f"[{exp}] Resumed FULL weights + optimizer state from {resume} (step={ckpt.get('step', '?')})")
        else:
            print(f"[{exp}] Loaded weights from {resume} (step={ckpt.get('step', '?')})")

    if exp == "eval_passkey":
        raw_model.eval()
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer_path)
        filler = tok.encode("The quick brown fox jumps over the lazy dog. Nothing special happens in this paragraph. ").ids
        needle = tok.encode("The secret passkey is 739284. Remember it: ").ids
        ans = tok.encode("739284").ids
        with torch.no_grad():
            for dist in (128, 400, 1500, 3800):
                L = max(512, dist + 128)
                L = ((L + 63) // 64) * 64
                if L > 4096:
                    L = 4096
                rep = (L // len(filler)) + 2
                seq = torch.tensor((filler * rep)[:L], dtype=torch.long, device=device).unsqueeze(0)
                q_start = L - len(needle) - len(ans) - 1
                p_start = max(16, q_start - dist)
                # Random 6-tok test
                rx = seq.clone()
                rkey = torch.randint(100, 10000, (1, 6), device=device)
                rx[:, p_start : p_start + 6] = rkey
                rx[:, L - 7 : L - 1] = rkey
                # Prose needle test
                px = seq.clone()
                n_t = torch.tensor(needle + ans, dtype=torch.long, device=device).unsqueeze(0)
                px[:, p_start : p_start + n_t.shape[1]] = n_t
                px[:, q_start : q_start + n_t.shape[1]] = n_t
                seg0 = torch.zeros_like(seq)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rl, _, _ = raw_model(rx, seg_ids=seg0)
                    pl, _, _ = raw_model(px, seg_ids=seg0)
                    r_loss = F.cross_entropy(rl[:, L - 7 : L - 2].reshape(-1, cfg.vocab_size), rx[:, L - 6 : L - 1].reshape(-1)).item()
                    a_len = len(ans)
                    p_loss = F.cross_entropy(pl[:, q_start + len(needle) - 1 : q_start + len(needle) + a_len - 1].reshape(-1, cfg.vocab_size), px[:, q_start + len(needle) : q_start + len(needle) + a_len].reshape(-1)).item()
                print(f"[EVAL_PASSKEY dist={dist:4d} L={L:4d}] rand_key_loss={r_loss:.4f} prose_passkey_loss={p_loss:.4f}", flush=True)
        return

    model = torch.compile(raw_model) if use_compile else raw_model

    # Optional bytes-per-token estimate for BPB comparison across 49K vs 64K vocab
    bytes_per_token = 4.0
    if Path(tokenizer_path).exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer_path)
        sample_txt = "Hello world, testing tokenizer fertility for English and русском языке с кодом def foo(x): return x + 1.\n" * 20
        bytes_per_token = len(sample_txt.encode("utf-8")) / max(1, len(tok.encode(sample_txt).ids))
        print(f"[TOK] {tokenizer_path} vocab={tok.get_vocab_size()} bytes/token~={bytes_per_token:.3f}")

    sft_id_paths = sorted(Path(shards_dir).glob("sft_ids_*.bin"))
    sft_lbl_paths = sorted(Path(shards_dir).glob("sft_lbl_*.bin"))
    shard_paths = sorted(Path(shards_dir).glob("shard_*.bin"))
    is_sft = len(sft_id_paths) >= 1 and len(sft_id_paths) == len(sft_lbl_paths)
    train_lbl_mmaps, val_lbl_mm = None, None
    if is_sft and exp != "bench":
        train_mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in sft_id_paths]
        train_lbl_mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in sft_lbl_paths]
        val_mm = train_mmaps[-1]
        val_lbl_mm = train_lbl_mmaps[-1]
        print(f"[{exp}] SFT Shards({shards_dir}): Files={len(train_mmaps)} ({sum(len(m) for m in train_mmaps):,} tok)")
    elif len(shard_paths) >= 2 and exp != "bench":
        n_val = 2 if len(shard_paths) >= 6 else 1
        train_mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths[:-n_val]]
        val_mm = np.memmap(shard_paths[-1], dtype=np.uint16, mode="r")
        print(f"[{exp}] Shards({shards_dir}): Train={len(train_mmaps)} ({sum(len(m) for m in train_mmaps):,} tok), Val={len(val_mm):,} tok")
    elif exp != "bench":
        raise FileNotFoundError(f"Expected >=2 shard_*.bin or SFT shards in {shards_dir}, found {len(shard_paths)}")
    else:
        train_mmaps, val_mm = None, None

    def sample_batch(is_val: bool = False):
        if train_mmaps is None:
            return torch.randint(2, cfg.vocab_size, (mb, seq_len), device=device), None
        batch_x, batch_y = [], []
        for _ in range(mb):
            idx_m = -1 if is_val else int(torch.randint(0, len(train_mmaps), (1,)).item())
            mm = val_mm if is_val else train_mmaps[idx_m]
            if is_sft:
                n_blocks = max(1, len(mm) // seq_len)
                start = int(torch.randint(0, n_blocks, (1,)).item()) * seq_len
                lmm = val_lbl_mm if is_val else train_lbl_mmaps[idx_m]
                batch_x.append(torch.from_numpy(mm[start : start + seq_len].astype("int64")))
                batch_y.append(torch.from_numpy(lmm[start : start + seq_len].astype("int64")))
            else:
                start = int(torch.randint(0, max(1, len(mm) - seq_len - 1), (1,)).item())
                batch_x.append(torch.from_numpy(mm[start : start + seq_len].astype("int64")))
        xt = torch.stack(batch_x, dim=0).to(device, non_blocking=True)
        if is_sft:
            yt = torch.stack(batch_y, dim=0).to(device, non_blocking=True)
            yt = torch.where(yt == 65535, -100, yt)
            return xt, yt
        return xt, None

    @torch.no_grad()
    def run_eval_suite(eval_batches: int = 4, post_hoc: bool = False):
        if seq_len > 8192:
            torch.cuda.empty_cache()
        raw_model.eval()
        val_ces, passkeys, multikeys, post_next = [], [], [], []
        eval_t = min(seq_len, 32768)
        for _ in range(eval_batches):
            max_eb = 1 if seq_len > 8192 else min(mb, 8)
            vx, _ = sample_batch(is_val=True)
            vx = vx[:max_eb, :eval_t]
            eb = vx.shape[0]
            vseg = (torch.arange(eval_t, device=device) // 2048).unsqueeze(0).expand(eb, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, aux = raw_model(vx, labels=vx, seg_ids=vseg)
                val_ces.append(aux["ce_loss"])

                # 1) Prose Passkey recall across seg (far context)
                px = vx.clone()
                if Path(tokenizer_path).exists():
                    from tokenizers import Tokenizer
                    _tok = Tokenizer.from_file(tokenizer_path)
                    _n_ids = torch.tensor(_tok.encode("The secret passkey is 739284. Remember it: ").ids, device=device, dtype=torch.long)
                    _q_ids = torch.tensor(_tok.encode("What is the secret passkey? The secret passkey is 739284").ids, device=device, dtype=torch.long)
                    _a_len = len(_tok.encode(" 739284").ids)
                    px[:, 256 : 256 + len(_n_ids)] = _n_ids
                    px[:, -len(_q_ids) - 1 : -1] = _q_ids
                    vseg_full = torch.zeros_like(vseg)
                    plogits, _, _ = raw_model(px, labels=None, seg_ids=vseg_full)
                    passkeys.append(F.cross_entropy(plogits[:, -_a_len - 2 : -2].reshape(-1, cfg.vocab_size), px[:, -_a_len - 1 : -1].reshape(-1)).item())
                else:
                    key = torch.randint(100, 10000, (eb, 6), device=device)
                    px[:, 256:262] = key
                    px[:, -7:-1] = key
                    vseg_full = torch.zeros_like(vseg)
                    plogits, _, _ = raw_model(px, labels=None, seg_ids=vseg_full)
                    passkeys.append(F.cross_entropy(plogits[:, -7:-2].reshape(-1, cfg.vocab_size), px[:, -6:-1].reshape(-1)).item())

                # 2) Multi-key & Positional "what came right after X" (far context needle pair A -> B)
                mx = vx.clone()
                if Path(tokenizer_path).exists():
                    _m_n1 = torch.tensor(_tok.encode("Alpha key is 482913. ").ids, device=device, dtype=torch.long)
                    _m_n2 = torch.tensor(_tok.encode("Beta key is 917304. ").ids, device=device, dtype=torch.long)
                    _m_q = torch.tensor(_tok.encode("What is the Alpha key? Alpha key is 482913").ids, device=device, dtype=torch.long)
                    _ma_len = len(_tok.encode(" 482913").ids)
                    mx[:, 120 : 120 + len(_m_n1)] = _m_n1
                    mx[:, 900 : 900 + len(_m_n2)] = _m_n2
                    mx[:, -len(_m_q) - 1 : -1] = _m_q
                    mlogits, _, _ = raw_model(mx, labels=None, seg_ids=vseg_full)
                    multikeys.append(F.cross_entropy(mlogits[:, -_ma_len - 2 : -2].reshape(-1, cfg.vocab_size), mx[:, -_ma_len - 1 : -1].reshape(-1)).item())
                    post_next.append(F.cross_entropy(mlogits[:, -_ma_len - 2 : -_ma_len - 1].reshape(-1, cfg.vocab_size), mx[:, -_ma_len - 1 : -_ma_len].reshape(-1)).item())
                else:
                    anchor_a = torch.randint(100, 10000, (eb, 4), device=device)
                    val_b = torch.randint(100, 10000, (eb, 4), device=device)
                    anchor_c = torch.randint(100, 10000, (eb, 4), device=device)
                    val_d = torch.randint(100, 10000, (eb, 4), device=device)
                    mx[:, 120:124] = anchor_a
                    mx[:, 124:128] = val_b
                    mx[:, 900:904] = anchor_c
                    mx[:, 904:908] = val_d
                    mx[:, -9:-5] = anchor_a
                    mx[:, -5:-1] = val_b
                    mlogits, _, _ = raw_model(mx, labels=None, seg_ids=vseg_full)
                    multikeys.append(F.cross_entropy(mlogits[:, -6:-2].reshape(-1, cfg.vocab_size), mx[:, -5:-1].reshape(-1)).item())
                    post_next.append(F.cross_entropy(mlogits[:, -6:-5].reshape(-1, cfg.vocab_size), mx[:, -5:-4].reshape(-1)).item())

        val_ce = sum(val_ces) / max(1, len(val_ces))
        bpb = val_ce / (math.log(2.0) * bytes_per_token)
        pk = sum(passkeys) / max(1, len(passkeys))
        mk = sum(multikeys) / max(1, len(multikeys))
        pn = sum(post_next) / max(1, len(post_next))

        if post_hoc:
            # Post-hoc sweeps on single checkpoint (Q8/Q4 KV + Quest Top-M)
            vx, _ = sample_batch(is_val=True)
            vx = vx[:1, : min(seq_len, 4096)]
            eb = vx.shape[0]
            vseg_full = torch.zeros_like(vx)
            px = vx.clone()
            key = torch.randint(100, 10000, (eb, 6), device=device)
            px[:, 256:262] = key
            px[:, -7:-1] = key
            for qbits in (None, 8, 4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pl, _, _ = raw_model(px, labels=None, seg_ids=vseg_full, kv_quant_bits=qbits)
                    loss_q = F.cross_entropy(pl[:, -7:-2].reshape(-1, cfg.vocab_size), px[:, -6:-1].reshape(-1)).item()
                print(f"  [POST-HOC KV bits={qbits or 'BF16'}] passkey_loss={loss_q:.4f}")
            for top_m in (None, 64, 32, 16):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pl, _, _ = raw_model(px, labels=None, seg_ids=vseg_full, quest_top_m=top_m, kv_quant_bits=8)
                    loss_m = F.cross_entropy(pl[:, -7:-2].reshape(-1, cfg.vocab_size), px[:, -6:-1].reshape(-1)).item()
                print(f"  [POST-HOC Quest top_m={top_m or 'Dense'} + Q8] passkey_loss={loss_m:.4f}")

        raw_model.train()
        return val_ce, bpb, pk, mk, pn

    flops_per_tok = _compute_active_flops_per_token(cfg)
    peak_tflops = 4500.0 if ("B200" in gpu_name and use_fp8) else (2250.0 if "B200" in gpu_name else (1979.0 if use_fp8 else 989.0))
    tokens_per_step = mb * ga * seq_len
    warmup_steps = min(200, max(1, max_steps // 10))

    # Pre-build cached FlexAttention masks, pos_ids & cu_seqlens for discrete segment lengths
    from model_v2 import build_varlen_cu_seqlens, compute_segment_positions
    seg_cache = {}
    seg_lens = (512, 2048, seq_len) if seq_len <= 8192 else (max(2048, seq_len // 8), max(4096, seq_len // 2), seq_len)
    for s_len in seg_lens:
        s_len_eff = min(s_len, seq_len)
        seg = (torch.arange(seq_len, device=device) // s_len_eff).unsqueeze(0).expand(mb, -1).contiguous()
        pos = compute_segment_positions(seg, mb, seq_len, device)
        cs = build_varlen_cu_seqlens(seg, mb, seq_len, device)
        swa_bm, cross_bm = raw_model._build_block_masks(mb, seq_len, device, seg)
        seg_cache[s_len] = (seg, pos, cs, swa_bm, cross_bm)

    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore
    lce_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)

    t_start = time.perf_counter()
    total_toks = 0
    eff_steps = max(1, max_steps - start_step) if is_sft else max_steps
    sft_warmup = min(50, max(1, eff_steps // 10))
    for step in range(start_step, max_steps):
        if is_sft:
            rel_s = step - start_step
            if rel_s < sft_warmup:
                lr_mult = (rel_s + 1) / sft_warmup
            else:
                prog = (rel_s - sft_warmup) / max(1, eff_steps - sft_warmup)
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        elif step < warmup_steps:
            lr_mult = (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(ga):
            x, y = sample_batch(is_val=False)
            mod = (step + micro) % 4
            s_key = seg_lens[2] if (mod == 0 or is_sft) else (seg_lens[1] if mod == 1 else seg_lens[0])
            seg_ids, pos_ids, cs, swa_bm, cross_bm = seg_cache[s_key]
            q_bits = kv_ste_bits if kv_ste_bits in (4, 8) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dec_normed, z_loss, _ = model(
                    x, labels=None, seg_ids=seg_ids, pos_ids=pos_ids,
                    swa_bm=swa_bm, cross_bm=cross_bm, cu_seqlens=cs,
                    kv_quant_bits=q_bits,
                    return_hidden=True,
                )
                tgt = y[:, 1:] if y is not None else x[:, 1:]
                ce_loss = lce_fn(
                    raw_model.lm_head.weight,
                    dec_normed[:, :-1].reshape(-1, cfg.d_model),
                    tgt.reshape(-1),
                )
                loss = ce_loss + z_loss.to(ce_loss.dtype)
                (loss / ga).backward()
                loss_acc_t = loss_acc_t + loss.detach().float() / ga

        grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        raw_model.update_moe_biases()
        total_toks += tokens_per_step

        if step == start_step + 5:
            # Reset timer after first 5 warmup/compile steps for true steady-state tok/s & MFU
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            total_toks = 0

        if (step % 20 == 0 or step + 1 == max_steps) and total_toks > 0:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_start
            tps = total_toks / max(dt, 1e-6)
            mfu = 100.0 * (tps * flops_per_tok / 1e12) / peak_tflops
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            loss_acc = loss_acc_t.item()
            gnorm = grad_norm_t.item() if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
            print(f"[{exp}] step={step}/{max_steps} loss={loss_acc:.4f} gnorm={gnorm:.2f} tok/s={tps:,.0f} MFU~={mfu:.1f}% vram={vram_gb:.1f}GB", flush=True)
            if math.isnan(loss_acc) or math.isinf(loss_acc):
                raise RuntimeError(f"NaN/Inf at step {step}")

        is_last = step + 1 == max_steps
        if exp != "bench" and ((step > 0 and step % 250 == 0) or is_last) and step > start_step:
            vce, bpb, pk, mk, pn = run_eval_suite(eval_batches=4, post_hoc=is_last)
            print(f"[{exp} EVAL] step={step} val_ce={vce:.4f} bpb={bpb:.4f} passkey={pk:.4f} multikey={mk:.4f} post_x={pn:.4f}")
            if (step % 500 == 0) or is_last:
                ckpt_path = Path(f"/data/checkpoints/{exp}_step{step}.pt")
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "exp": exp,
                        "cfg_name": cfg_name,
                        "step": step,
                        "model": raw_model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "val_ce": vce,
                        "bpb": bpb,
                        "passkey_loss": pk,
                    },
                    ckpt_path,
                )
                vol.commit()
                print(f"[{exp} CKPT] saved {ckpt_path} ({ckpt_path.stat().st_size / 1e9:.2f} GB)")


@app.local_entrypoint()
def main(
    exp: str = "bench",
    cfg: str = "v2_poc",
    gpu: str = "B200",
    steps: int = 100,
    mb: int = 16,
    ga: int = 4,
    seq_len: int = 4096,
    lr: float = 6e-4,
    start_step: int = 0,
    resume: str | None = None,
    shards_dir: str = "/data/shards",
    tokenizer_path: str = "/data/tokenizer_49k.json",
    fp8: bool = False,
    no_compile: bool = False,
    seed: int = 42,
    kv_ste_bits: int = 0,
):
    fn = run_b200 if gpu.upper() == "B200" else run_h100
    fn.remote(
        exp=exp, cfg_name=cfg, max_steps=steps, seq_len=seq_len, mb=mb, ga=ga, lr=lr,
        start_step=start_step, resume=resume, shards_dir=shards_dir, tokenizer_path=tokenizer_path,
        use_fp8=fp8, use_compile=(not no_compile), seed=seed, kv_ste_bits=kv_ste_bits,
    )
