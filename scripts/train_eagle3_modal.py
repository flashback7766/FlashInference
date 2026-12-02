"""
Train a 122,880-vocab EAGLE-3 drafter FROM SCRATCH for ornith-ai/Ornith-1.5-35B-A3B on Modal H200.

Stages:
  1. modal run scripts/train_eagle3_modal.py --action smoke
     - Downloads ornith-ai/Ornith-1.5-35B-A3B into Modal volume cache.
     - Verifies hidden_states[2, 20, 37] cosine parity against Rust dump_v1/seq0_parity.npz.
     - Benchmarks teacher prefill tok/s (grouped_mm + fla-core) and checks flashqwen-weights mount.
  2. modal run scripts/train_eagle3_modal.py --action prep-data
     - Streams RU/EN/Code corpora + flashqwen-weights prompts, builds prompts & 122,880 BPE d2t vocab.
  3. modal run scripts/train_eagle3_modal.py --action gen-onpolicy
     - Runs vLLM on H200 to generate genuine Ornith-1.5-35B-A3B completions (T=0.6 & T=0.0).
  4. modal run scripts/train_eagle3_modal.py --action train
     - Full from-scratch 3-step EAGLE-3 distillation (fc + midlayer random init, lm_head from Ornith)
       using the 16 KB/tok RAM cache trick (exact 122,880-way KL divergence) -> saves /vol/ckpt_120k.
"""

import json
import math
import os
import random
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

APP_NAME = "ornith-eagle3-120k"
MODEL_ID = "ornith-ai/Ornith-1.5-35B-A3B"
DRAFT_VOCAB = 122880  # 480 * 256 -> clean alignment for IQ4_XS & gemv_k
AUX_LAYERS = (2, 20, 37)

app = modal.App(APP_NAME)

vol_out = modal.Volume.from_name("eagle3-ornith", create_if_missing=True)
vol_fq = modal.Volume.from_name("flashqwen-weights")

_HF_TOKEN = os.environ.get("HF_TOKEN") or (
    (Path.home() / ".hf_token").read_text().strip() if (Path.home() / ".hf_token").exists() else ""
)
_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN, "HF_HUB_ENABLE_HF_TRANSFER": "1"})] if _HF_TOKEN else [
    modal.Secret.from_dict({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
]

SEQ0_LOCAL = Path("/home/flashback/ai-models/eagle3_train/seq0_parity.npz")

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands(["apt-get update -qq && apt-get install -y -qq git wget"])
    .pip_install(
        [
            "torch==2.10.0",
            "datasets==3.0.1",
            "accelerate>=1.0.1",
            "sentencepiece",
            "huggingface_hub>=0.30.0",
            "hf_transfer",
            "safetensors",
            "numpy",
            "tqdm",
        ],
        extra_options="--no-build-isolation",
    )
    .run_commands(
        [
            "pip install git+https://github.com/huggingface/transformers.git --no-build-isolation -q",
        ]
    )
    .pip_install("fla-core==0.5.2")
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        "causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
        extra_options="--no-deps",
    )
    .pip_install("triton==3.7.1", extra_options="--no-deps")
    .env({"HF_HOME": "/vol/hf-cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

if SEQ0_LOCAL.exists():
    train_image = train_image.add_local_file(SEQ0_LOCAL, "/root/seq0_parity.npz")

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(["vllm", "hf_transfer"])
    .env({"HF_HOME": "/vol/hf-cache"})
)


def _load_teacher(torch, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="sdpa",
    )
    model = None
    for loader in (AutoModelForImageTextToText, AutoModelForCausalLM):
        for extra in ({"experts_implementation": "grouped_mm"}, {}):
            try:
                model = loader.from_pretrained(MODEL_ID, **extra, **load_kwargs)
                print(f"Loaded Ornith-1.5 via {loader.__name__} {extra}", flush=True)
                break
            except Exception as e:
                last_err = e
        if model is not None:
            break
    if model is None:
        raise RuntimeError(f"Failed to load {MODEL_ID}: {last_err}")

    # Free vision encoder VRAM if multimodal wrapper is used.
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        del model.model.visual
        torch.cuda.empty_cache()

    model.requires_grad_(False)
    model.eval()
    lm_backbone = model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else getattr(model, "model", model)
    return tok, model, lm_backbone


@app.function(
    image=train_image,
    gpu="H200",
    timeout=1800,
    volumes={"/vol": vol_out, "/fq": vol_fq},
    secrets=_SECRETS,
    memory=64 * 1024,
)
def smoke_test():
    import numpy as np
    import torch
    import torch.nn.functional as F

    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    t0 = time.perf_counter()
    tok, model, backbone = _load_teacher(torch)
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s | VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    vol_out.commit()

    # 1. Exact layer parity check against local Rust GGUF dump_v1/seq0_parity.npz
    if Path("/root/seq0_parity.npz").exists():
        z = np.load("/root/seq0_parity.npz")
        ids = torch.tensor(z["tokens"][:256].astype(np.int64), device="cuda").unsqueeze(0)
        rust_aux = torch.from_numpy(z["aux_f16"][:256].astype(np.float32)).to("cuda")  # [256, 3, 2048]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        print(f"len(hidden_states)={len(hs)}, last_hidden={out.last_hidden_state.shape}")
        for slot_i, layer_idx in enumerate(AUX_LAYERS):
            hf_h = hs[layer_idx][0].float()
            ru_h = rust_aux[:, slot_i, :].float()
            cos = F.cosine_similarity(hf_h, ru_h, dim=-1).mean().item()
            print(f"  parity aux[{layer_idx}]: cos_sim(HF BF16, Rust Q3_K_M) = {cos:.4f}")

        # Verify lm_head without double-norm + compare grouped_mm vs eager
        with torch.no_grad():
            logits_nodouble = model.lm_head(out.last_hidden_state)[0].float()
            pred_top1 = logits_nodouble.argmax(-1).cpu().numpy()
            rust_top1 = z["topk_ids"][:256, 0]
            agree = float((pred_top1 == rust_top1).mean())
            print(f"  parity lm_head top1 exact match (no double norm) = {agree*100:.2f}%")
            print(f"  next_token from pos255: hf={pred_top1[-1]} vs rust={rust_top1[-1]}")
            for pos in [10, 50, 100, 200, 255]:
                hf_s = tok.decode([int(pred_top1[pos])])
                ru_s = tok.decode([int(rust_top1[pos])])
                print(f"    pos={pos:3d}: hf={pred_top1[pos]}({hf_s!r}) vs rust={rust_top1[pos]}({ru_s!r})")

    # 2. Benchmark batched prefill speed on H200
    for bs, seq_len in [(4, 512), (8, 512), (16, 512)]:
        try:
            x = torch.randint(100, 100000, (bs, seq_len), device="cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _ = backbone(input_ids=x[:, :64], output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(3):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(input_ids=x, output_hidden_states=True, use_cache=False)
                    _ = [out.hidden_states[l] for l in AUX_LAYERS]
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) / 3.0
            tps = (bs * seq_len) / dt
            print(f"  prefill B={bs} L={seq_len}: {dt*1000:.1f} ms -> {tps:,.0f} tok/s (VRAM peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB)")
        except Exception as e:
            print(f"  prefill B={bs} L={seq_len} failed: {e}")

    # 3. Inspect /fq datasets
    for fname in ["dataset_master_20k_unique.jsonl", "dataset_focused_master_16k.jsonl"]:
        p = Path("/fq") / fname
        if p.exists():
            lines = []
            with p.open() as f:
                for _ in range(3):
                    lines.append(json.loads(f.readline()))
            print(f"  /fq/{fname}: keys={list(lines[0].keys())}, msg_roles={[m['role'] for m in lines[0]['messages']]}")


@app.function(
    image=train_image,
    cpu=8,
    memory=32 * 1024,
    timeout=3600,
    volumes={"/vol": vol_out, "/fq": vol_fq},
    secrets=_SECRETS,
)
def prep_data(max_seqs: int = 24000, max_seq_len: int = 768):
    """
    Build balanced RU + EN + Code sequences + prompt pool + 122,880-token d2t vocabulary.
    Saves:
      /vol/data_120k/prompts.jsonl        (prompts for optional vLLM on-policy generation)
      /vol/data_120k/train_seqs.bin       (packed sequences + assistant_mask for fast loading)
      /vol/data_120k/d2t_122880.npy       (target_ids [122880], sorted int64)
    """
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = Path("/vol/data_120k")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab_size = len(tok)

    def render_msgs(msgs: List[dict]) -> Tuple[List[int], List[int]]:
        # Drop FlashModel custom system prompt if present; keep clean user/assistant turns.
        clean = [m for m in msgs if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
        if not clean or clean[0]["role"] != "user":
            return [], []
        ids: List[int] = []
        loss_mask: List[int] = []
        for idx, m in enumerate(clean):
            role = m["role"]
            content = m["content"].strip()
            if role == "user":
                text = f"<|im_start|>user\n{content}<|im_end|>\n"
                t = tok.encode(text, add_special_tokens=False)
                ids.extend(t)
                loss_mask.extend([0] * len(t))
            else:
                # Ornith / Qwen3.5 non-thinking wrapper matches inference chat template
                if "</think>" in content:
                    text = f"<|im_start|>assistant\n{content}<|im_end|>\n"
                else:
                    text = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
                t = tok.encode(text, add_special_tokens=False)
                ids.extend(t)
                loss_mask.extend([1] * len(t))
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            loss_mask = loss_mask[:max_seq_len]
        return ids, loss_mask

    raw_items = []
    prompts_for_vllm = []

    # 1. Local FlashModel master dataset (multilingual RU/EN/Code)
    fq_path = Path("/fq/dataset_master_20k_unique.jsonl")
    if fq_path.exists():
        cnt = 0
        with fq_path.open() as f:
            for line in f:
                if cnt >= max_seqs // 3:
                    break
                row = json.loads(line)
                msgs = [m for m in row.get("messages", []) if m.get("role") in ("user", "assistant")]
                if len(msgs) >= 2:
                    raw_items.append(("fq_mix", msgs))
                    prompts_for_vllm.append(msgs[0]["content"].strip())
                    cnt += 1
        print(f"collected fq_mix: {cnt}", flush=True)

    # 2. Russian instruction/chat/prose (no trust_remote_code prompts)
    for ds_name, subset, split, qk, ak, cap in [
        ("d0rj/alpaca-cleaned-ru", None, "train", "instruction", "output", max_seqs // 4),
    ]:
        try:
            ds = load_dataset(ds_name, subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
            cnt = 0
            for item in ds:
                if cnt >= cap:
                    break
                u = (item.get(qk) or "").strip()
                inp = (item.get("input") or "").strip()
                if inp:
                    u = f"{u}\n{inp}"
                a = (item.get(ak) or "").strip()
                if len(u) >= 8 and len(a) >= 24:
                    raw_items.append(("ru", [{"role": "user", "content": u}, {"role": "assistant", "content": a}]))
                    prompts_for_vllm.append(u)
                    cnt += 1
            print(f"collected {ds_name}: {cnt}", flush=True)
        except Exception as e:
            print(f"warn {ds_name}: {e}", flush=True)

    # Extra clean Russian prose from Wikipedia (split into prompt+continuation pairs)
    try:
        ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= max_seqs // 8:
                break
            txt = (item.get("text") or "").strip()
            if len(txt) < 400:
                continue
            mid = min(200, len(txt) // 3)
            raw_items.append(("ru_wiki", [{"role": "user", "content": txt[:mid]}, {"role": "assistant", "content": txt[mid:1800]}]))
            cnt += 1
        print(f"collected wikipedia.ru: {cnt}", flush=True)
    except Exception as e:
        print(f"warn wikipedia.ru: {e}", flush=True)

    # 3. Code (Python/Rust/C++/TS/etc.)
    for ds_name, subset, qk, ak, cap in [
        ("m-a-p/CodeFeedback-Filtered-Instruction", None, "query", "answer", max_seqs // 4),
        ("OpenCoder-LLM/opc-sft-stage2", "educational_instruct", "instruction", "output", max_seqs // 6),
    ]:
        try:
            ds = load_dataset(ds_name, subset, split="train", streaming=True) if subset else load_dataset(ds_name, split="train", streaming=True)
            cnt = 0
            for item in ds:
                if cnt >= cap:
                    break
                u = (item.get(qk) or "").strip()
                a = (item.get(ak) or item.get("response") or "").strip()
                if len(u) >= 10 and len(a) >= 40:
                    raw_items.append(("code", [{"role": "user", "content": u}, {"role": "assistant", "content": a}]))
                    prompts_for_vllm.append(u)
                    cnt += 1
            print(f"collected {ds_name}: {cnt}", flush=True)
        except Exception as e:
            print(f"warn {ds_name}: {e}", flush=True)

    # 4. English chat/reasoning
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        cnt = 0
        for item in ds:
            if cnt >= max_seqs // 4:
                break
            msgs = item.get("messages", [])
            if len(msgs) >= 2 and msgs[0].get("role") == "user":
                raw_items.append(("en", msgs[:4]))
                prompts_for_vllm.append(msgs[0]["content"].strip())
                cnt += 1
        print(f"collected ultrachat_200k: {cnt}", flush=True)
    except Exception as e:
        print(f"warn ultrachat_200k: {e}", flush=True)

    random.Random(42).shuffle(raw_items)
    random.Random(42).shuffle(prompts_for_vllm)

    with (out_dir / "prompts.jsonl").open("w") as pf:
        for p in prompts_for_vllm[:16000]:
            pf.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")

    hist = np.zeros(vocab_size, dtype=np.int64)
    # Seed base Qwen BPE vocabulary + Cyrillic + ASCII + specials so 122,880 has universal generalization
    seed_bonus = np.zeros(vocab_size, dtype=np.float64)
    seed_bonus[:32000] += 5.0  # core byte/ASCII/EN BPE merges
    for tid in range(vocab_size):
        piece = tok.convert_ids_to_tokens(tid) or ""
        if any("\u0400" <= c <= "\u04ff" for c in piece) or tid >= 248000:
            seed_bonus[tid] += 50.0  # ensure all Cyrillic subwords + special tokens included

    packed_seqs = []
    tot_tok = 0
    for src, msgs in raw_items:
        ids, lmask = render_msgs(msgs)
        if len(ids) < 32 or sum(lmask) < 16:
            continue
        arr = np.asarray(ids, dtype=np.int32)
        np.add.at(hist, arr, 1)
        packed_seqs.append((src, np.asarray(ids, dtype=np.uint32), np.asarray(lmask, dtype=np.uint8)))
        tot_tok += len(ids)

    scores = hist.astype(np.float64) + seed_bonus
    top_ids = np.sort(np.argsort(-scores, kind="stable")[:DRAFT_VOCAB]).astype(np.int64)
    assert len(top_ids) == DRAFT_VOCAB
    cov = hist[top_ids].sum() / max(1, hist.sum())
    print(f"tokenized {len(packed_seqs)} seqs ({tot_tok:,} tokens) | 122,880 vocab coverage = {cov*100:.3f}%", flush=True)

    np.save(out_dir / "target_ids_122880.npy", top_ids)
    # Binary packed format: [u32 n_seqs], then per seq: [u32 L][u32 tokens[L]][u8 mask[L]]
    with (out_dir / "train_seqs.bin").open("wb") as f:
        f.write(struct.pack("<I", len(packed_seqs)))
        for _, ids_u32, mask_u8 in packed_seqs:
            f.write(struct.pack("<I", len(ids_u32)))
            f.write(ids_u32.tobytes())
            f.write(mask_u8.tobytes())
    vol_out.commit()
    print(f"Saved /vol/data_120k (vocab coverage {cov*100:.3f}%)", flush=True)


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=3600,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=64 * 1024,
)
def gen_onpolicy(num_prompts: int = 12000, max_tokens: int = 512):
    """Generate genuine Ornith-1.5-35B-A3B responses (T=0.6 & T=0.0) for on-policy self-distillation."""
    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path("/vol/data_120k")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    prompts_all = [json.loads(l)["prompt"] for l in (out_dir / "prompts.jsonl").open()]
    rendered = []
    rendered_ids = []
    for p in prompts_all:
        txt = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok.encode(txt, add_special_tokens=False)
        if 8 <= len(ids) <= 768:
            rendered.append(txt)
            rendered_ids.append(ids)
            if len(rendered) >= num_prompts:
                break
    print(f"filtered {len(rendered)} prompts (<=768 tok) from {len(prompts_all)}", flush=True)

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=1536,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    sp_t06 = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens)
    sp_t00 = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    split_idx = (len(rendered) * 2) // 3
    t0 = time.perf_counter()
    outs_a = llm.generate(rendered[:split_idx], sp_t06)
    outs_b = llm.generate(rendered[split_idx:], sp_t00)
    outs = outs_a + outs_b
    dt = time.perf_counter() - t0

    tot_gen = 0
    with (out_dir / "onpolicy_seqs.bin").open("wb") as f:
        seqs_buf = []
        for p_ids, out in zip(rendered_ids, outs):
            g_ids = list(out.outputs[0].token_ids)
            if len(g_ids) < 16:
                continue
            full_ids = (p_ids + g_ids)[:1024]
            mask = ([0] * len(p_ids) + [1] * len(g_ids))[:1024]
            tot_gen += sum(mask)
            seqs_buf.append((np.asarray(full_ids, dtype=np.uint32), np.asarray(mask, dtype=np.uint8)))
        f.write(struct.pack("<I", len(seqs_buf)))
        for ids_u32, mask_u8 in seqs_buf:
            f.write(struct.pack("<I", len(ids_u32)))
            f.write(ids_u32.tobytes())
            f.write(mask_u8.tobytes())
    vol_out.commit()
    print(f"on-policy generated {len(seqs_buf)} seqs ({tot_gen:,} gen tokens) in {dt:.1f}s ({tot_gen/dt:.1f} tok/s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Full From-Scratch 122,880-Vocab EAGLE-3 Training on H200
# ---------------------------------------------------------------------------


def _build_eagle3_classes(torch, nn, F):
    def rms_norm(x, weight, eps: float):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (y * weight.float()).to(x.dtype)

    def apply_half_split_rope(x, cos, sin):
        half = x.shape[-1] // 2
        return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., half:] * cos + x[..., :half] * sin], dim=-1)

    class Eagle3Scratch(nn.Module):
        def __init__(self, hidden_size: int, ffn_size: int, n_head: int, head_dim: int, draft_vocab: int,
                     init_head: torch.Tensor, eps: float = 1e-6, rope_theta: float = 10_000_000.0):
            super().__init__()
            self.hidden_size = hidden_size
            self.n_head = n_head
            self.head_dim = head_dim
            self.eps = eps
            self.draft_vocab = draft_vocab

            self.fc = nn.Linear(3 * hidden_size, hidden_size, bias=False)
            self.input_layernorm = nn.Parameter(torch.ones(hidden_size))
            self.hidden_norm = nn.Parameter(torch.ones(hidden_size))
            self.q_proj = nn.Linear(2 * hidden_size, n_head * head_dim, bias=False)
            self.k_proj = nn.Linear(2 * hidden_size, n_head * head_dim, bias=False)
            self.v_proj = nn.Linear(2 * hidden_size, n_head * head_dim, bias=False)
            self.o_proj = nn.Linear(n_head * head_dim, hidden_size, bias=False)
            self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size))
            self.gate_proj = nn.Linear(hidden_size, ffn_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, ffn_size, bias=False)
            self.down_proj = nn.Linear(ffn_size, hidden_size, bias=False)
            self.norm = nn.Parameter(torch.ones(hidden_size))
            self.lm_head = nn.Linear(hidden_size, draft_vocab, bias=False)

            with torch.no_grad():
                nn.init.normal_(self.fc.weight, 0.0, 0.02 / math.sqrt(3.0))
                for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.up_proj):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                for m in (self.o_proj, self.down_proj):
                    nn.init.normal_(m.weight, 0.0, 0.02 / math.sqrt(2.0))
                self.lm_head.weight.copy_(init_head.float())

            inv_freq = rope_theta ** (-torch.arange(0, head_dim // 2, dtype=torch.float32) * 2.0 / head_dim)
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def step_layer(self, e, h, positions, kv_hist, step_idx: int):
            B, W, _ = h.shape
            x = torch.cat([rms_norm(e, self.input_layernorm, self.eps), rms_norm(h, self.hidden_norm, self.eps)], dim=-1)
            q = self.q_proj(x).view(B, W, self.n_head, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, W, self.n_head, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, W, self.n_head, self.head_dim).transpose(1, 2)

            angles = positions.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
            cos, sin = angles.cos().unsqueeze(1).to(q.dtype), angles.sin().unsqueeze(1).to(q.dtype)
            q = apply_half_split_rope(q, cos, sin)
            k = apply_half_split_rope(k, cos, sin)

            kv_hist.append((k, v))
            if step_idx == 0:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                k_cat = torch.cat([kv[0] for kv in kv_hist], dim=2)
                v_cat = torch.cat([kv[1] for kv in kv_hist], dim=2)
                mask = torch.full((W, (step_idx + 1) * W), float("-inf"), device=q.device, dtype=q.dtype)
                tril = torch.tril(torch.ones(W, W, device=q.device, dtype=torch.bool))
                mask[:, :W] = mask[:, :W].masked_fill(tril, 0.0)
                diag = torch.eye(W, device=q.device, dtype=torch.bool)
                for m in range(1, step_idx + 1):
                    mask[:, m * W : (m + 1) * W] = mask[:, m * W : (m + 1) * W].masked_fill(diag, 0.0)
                attn = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=mask)

            attn_out = attn.transpose(1, 2).contiguous().view(B, W, self.n_head * self.head_dim)
            h_mid = h + self.o_proj(attn_out)
            post = rms_norm(h_mid, self.post_attention_layernorm, self.eps)
            h_out = h_mid + self.down_proj(F.silu(self.gate_proj(post)) * self.up_proj(post))
            logits = self.lm_head(rms_norm(h_out, self.norm, self.eps))
            return h_out, logits

    return Eagle3Scratch


@app.function(
    image=train_image,
    gpu="H200",
    timeout=60 * 60 * 5,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=128 * 1024,
)
def train_from_scratch(
    chunk_tokens: int = 1_000_000,
    total_chunks: int = 26,
    epochs_per_chunk: int = 3,
    batch_size: int = 8,
    window: int = 256,
    rollout_k: int = 3,
    lr: float = 4e-4,
    head_lr: float = 5e-5,
):
    import gc
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    data_dir = Path("/vol/data_120k")
    ckpt_dir = Path("/vol/ckpt_120k")
    ckpt_last_dir = Path("/vol/ckpt_120k_last")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last_dir.mkdir(parents=True, exist_ok=True)

    target_ids_np = np.load(data_dir / "target_ids_122880.npy")
    assert len(target_ids_np) == DRAFT_VOCAB
    d2t_np = target_ids_np - np.arange(DRAFT_VOCAB, dtype=np.int64)

    # Load all packed sequences (on-policy first if available, mixed with train_seqs)
    def read_packed(path: Path):
        seqs = []
        if not path.exists():
            return seqs
        with path.open("rb") as f:
            (n,) = struct.unpack("<I", f.read(4))
            for _ in range(n):
                (L,) = struct.unpack("<I", f.read(4))
                ids = np.frombuffer(f.read(L * 4), dtype=np.uint32).copy()
                mask = np.frombuffer(f.read(L), dtype=np.uint8).copy()
                seqs.append((ids, mask))
        return seqs

    onp = read_packed(data_dir / "onpolicy_seqs.bin")
    base_s = read_packed(data_dir / "train_seqs.bin")
    all_seqs = onp * 2 + base_s  # upweight on-policy Ornith answers 2x
    random.Random(42).shuffle(all_seqs)
    val_seqs = all_seqs[:96]
    train_seqs = [s for s in all_seqs[96:] if len(s[0]) >= 64]
    print(f"sequences: onpolicy={len(onp)}, corpus={len(base_s)}, val={len(val_seqs)}, train={len(train_seqs)}", flush=True)

    tok, teacher, backbone = _load_teacher(torch)
    target_ids_t = torch.from_numpy(target_ids_np).cuda()

    # Frozen target weights sliced to 122,880 draft vocab (~480 MB VRAM)
    target_embed = backbone.embed_tokens.weight.detach()
    full_vocab = int(target_embed.shape[0])
    target_head_122k = teacher.lm_head.weight.detach()[target_ids_t].contiguous()  # [122880, 2048] bf16

    Eagle3Scratch = _build_eagle3_classes(torch, nn, F)
    draft = Eagle3Scratch(
        hidden_size=2048,
        ffn_size=16384,
        n_head=16,
        head_dim=256,
        draft_vocab=DRAFT_VOCAB,
        init_head=target_head_122k,
    ).cuda().float()

    new_t2d_np = np.zeros(full_vocab, dtype=bool)
    new_t2d_np[target_ids_np] = True

    def save_ckpt(tag: str = "latest", dst_dir: Path = ckpt_dir):
        d = {
            "d2t": torch.from_numpy(d2t_np.astype(np.int64)),
            "t2d": torch.from_numpy(new_t2d_np),
            "fc.weight": draft.fc.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.input_layernorm.weight": draft.input_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.hidden_norm.weight": draft.hidden_norm.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.q_proj.weight": draft.q_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.k_proj.weight": draft.k_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.v_proj.weight": draft.v_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.o_proj.weight": draft.o_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.post_attention_layernorm.weight": draft.post_attention_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.gate_proj.weight": draft.gate_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.up_proj.weight": draft.up_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.down_proj.weight": draft.down_proj.weight.data.to(torch.bfloat16).cpu(),
            "norm.weight": draft.norm.data.to(torch.bfloat16).cpu(),
            "lm_head.weight": draft.lm_head.weight.data.to(torch.bfloat16).cpu(),
        }
        from safetensors.torch import save_file
        save_file(d, str(dst_dir / "model.safetensors"))
        cfg = {
            "architectures": ["LlamaForCausalLMEagle3"],
            "draft_vocab_size": DRAFT_VOCAB,
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 256,
            "num_hidden_layers": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "vocab_size": full_vocab,
        }
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        vol_out.commit()
        print(f"Saved checkpoint ({tag}) -> {dst_dir}", flush=True)

    # Optimizer & Cosine LR over estimated total optimizer steps
    steps_per_chunk = max(1, (chunk_tokens // (batch_size * window)) * epochs_per_chunk)
    total_steps = total_chunks * steps_per_chunk
    body_params = [p for n, p in draft.named_parameters() if not n.startswith("lm_head.")]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": lr}, {"params": [draft.lm_head.weight], "lr": head_lr}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    warmup = max(20, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) if s < warmup else max(
            0.1, 0.5 * (1.0 + math.cos(math.pi * min(s - warmup, total_steps - warmup) / max(1, total_steps - warmup)))
        ),
    )

    verified_last_hidden = [False]

    def extract_chunk_to_ram(seq_slice):
        # Extract [aux_2, aux_20, aux_37] (12 KB/tok) and backbone.last_hidden_state (already normed, 4 KB/tok)
        buf = []
        ts = time.perf_counter()
        n_toks = 0
        teacher_bs = 8
        for i in range(0, len(seq_slice), teacher_bs):
            grp = seq_slice[i : i + teacher_bs]
            max_l = max(len(x[0]) for x in grp)
            ids_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            attn_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            for bi, (ids, _) in enumerate(grp):
                ids_b[bi, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
                attn_b[bi, : len(ids)] = 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(input_ids=ids_b, attention_mask=attn_b, output_hidden_states=True, use_cache=False)
                # HF Qwen3_5TextModel already applies self.norm before returning last_hidden_state
                last_h = out.last_hidden_state
                if not verified_last_hidden[0]:
                    verified_last_hidden[0] = True
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        l_chk = F.linear(last_h[:1, :4], target_head_122k).float()
                        l_top = teacher(input_ids=ids_b[:1, :4], attention_mask=attn_b[:1, :4], use_cache=False).logits[:, :, target_ids_t].float()
                        l_dbl = F.linear(backbone.norm(last_h[:1, :4]), target_head_122k).float() if hasattr(backbone, "norm") else l_chk
                    cos_ok = float(F.cosine_similarity(l_chk.flatten(), l_top.flatten(), dim=0).item())
                    cos_dbl = float(F.cosine_similarity(l_dbl.flatten(), l_top.flatten(), dim=0).item())
                    max_d = (l_chk - l_top).abs().max().item()
                    print(f"Teacher parity check: max_d={max_d:.4f}, cos(last_h)={cos_ok:.5f}, cos(double_norm)={cos_dbl:.5f}", flush=True)
                    assert cos_ok > 0.99, f"last_hidden_state mismatch: max_d={max_d}, cos={cos_ok}"
                aux_cat = torch.cat([out.hidden_states[l] for l in AUX_LAYERS], dim=-1)  # [B, L, 6144]
            for bi, (ids, lmask) in enumerate(grp):
                L = len(ids)
                buf.append({
                    "ids": torch.from_numpy(ids.astype(np.int32)),
                    "mask": torch.from_numpy(lmask),
                    "aux": aux_cat[bi, :L].to(torch.float16).cpu(),
                    "tgt_h": last_h[bi, :L].to(torch.float16).cpu(),
                })
                n_toks += L
        dt = time.perf_counter() - ts
        print(f"extracted {n_toks:,} tokens in {dt:.1f}s ({n_toks/dt:,.0f} tok/s)", flush=True)
        return buf

    @torch.no_grad()
    def eval_buf(buf):
        draft.eval()
        hits = [0.0] * rollout_k
        cnts = [0] * rollout_k
        kl0_sum = 0.0
        for item in buf[:64]:
            L = item["ids"].numel()
            W = min(256, L - rollout_k - 1)
            if W < 16:
                continue
            ids = item["ids"][: W + rollout_k + 1].long().cuda().unsqueeze(0)
            aux = item["aux"][:W].cuda().unsqueeze(0).bfloat16()
            tgt_h = item["tgt_h"][: W + rollout_k + 1].cuda().unsqueeze(0).bfloat16()
            lmask = item["mask"][: W + rollout_k + 1].cuda().unsqueeze(0)
            pos0 = torch.arange(W, device="cuda").unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = draft.fc(aux)
                kv_hist = []
                for k in range(rollout_k):
                    e_k = target_embed[ids[:, 1 + k : 1 + k + W]]
                    h, logits = draft.step_layer(e_k, h, pos0 + k, kv_hist, k)
                    tgt_logits = F.linear(tgt_h[:, 1 + k : 1 + k + W], target_head_122k)
                    tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                    pred_lp = F.log_softmax(logits.float(), dim=-1)
                    # Weight primarily on assistant/generated positions (or full seq if mask empty)
                    m = lmask[:, 1 + k : 1 + k + W] > 0
                    if m.sum() == 0:
                        m = torch.ones_like(m, dtype=torch.bool)
                    kl = -(tgt_lp.exp() * (pred_lp - tgt_lp)).sum(dim=-1)
                    if k == 0:
                        kl0_sum += float(kl[m].mean().item())
                    agree = (logits.argmax(-1) == tgt_logits.argmax(-1)) & m
                    hits[k] += float(agree.sum().item())
                    cnts[k] += int(m.sum().item())
        draft.train()
        accs = [100.0 * hits[k] / max(1, cnts[k]) for k in range(rollout_k)]
        return kl0_sum / max(1, len(buf[:64])), accs

    print("Extracting fixed validation buffer...", flush=True)
    val_buf = extract_chunk_to_ram(val_seqs)
    step_weights = [1.0, 0.8, 0.6][:rollout_k]
    global_step = 0
    best_score = 0.0
    rng = random.Random(123)
    seq_cursor = 0

    for c_idx in range(total_chunks):
        chunk_list = []
        tok_acc = 0
        while tok_acc < chunk_tokens:
            if seq_cursor >= len(train_seqs):
                rng.shuffle(train_seqs)
                seq_cursor = 0
            s = train_seqs[seq_cursor]
            seq_cursor += 1
            if len(s[0]) >= 64:
                chunk_list.append(s)
                tok_acc += len(s[0])
        buf = extract_chunk_to_ram(chunk_list)

        draft.train()
        for ep in range(epochs_per_chunk):
            order = sorted(range(len(buf)), key=lambda si: buf[si]["ids"].numel() + rng.randint(0, 48))
            batches = [order[bi : bi + batch_size] for bi in range(0, len(order), batch_size) if len(order[bi : bi + batch_size]) >= 2]
            rng.shuffle(batches)
            for grp_idx in batches:
                B = len(grp_idx)
                min_l = min(buf[si]["ids"].numel() for si in grp_idx)
                W = min(window, min_l - rollout_k - 1)
                if W < 24:
                    continue
                ids_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.long)
                aux_w = torch.zeros((B, W, 6144), dtype=torch.float16)
                tgt_w = torch.zeros((B, W + rollout_k + 1, 2048), dtype=torch.float16)
                wt_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.float32)
                pos_w = torch.zeros((B, W), dtype=torch.long)
                for b, si in enumerate(grp_idx):
                    item = buf[si]
                    L = item["ids"].numel()
                    max_t0 = L - W - rollout_k - 1
                    t0 = rng.randint(0, max(0, max_t0))
                    ids_w[b] = item["ids"][t0 : t0 + W + rollout_k + 1].long()
                    aux_w[b] = item["aux"][t0 : t0 + W]
                    tgt_w[b] = item["tgt_h"][t0 : t0 + W + rollout_k + 1]
                    m = item["mask"][t0 : t0 + W + rollout_k + 1].float()
                    wt_w[b] = torch.where(m > 0, 1.0, 0.25)
                    pos_w[b] = torch.arange(t0, t0 + W, dtype=torch.long)

                ids_w = ids_w.cuda(non_blocking=True)
                aux_w = aux_w.cuda(non_blocking=True).bfloat16()
                tgt_w = tgt_w.cuda(non_blocking=True).bfloat16()
                wt_w = wt_w.cuda(non_blocking=True)
                pos_w = pos_w.cuda(non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = draft.fc(aux_w)
                    kv_hist = []
                    loss_total = 0.0
                    step_acc0 = 0.0
                    for k in range(rollout_k):
                        e_k = target_embed[ids_w[:, 1 + k : 1 + k + W]]
                        h, logits = draft.step_layer(e_k, h, pos_w + k, kv_hist, k)
                        with torch.no_grad():
                            tgt_logits = F.linear(tgt_w[:, 1 + k : 1 + k + W], target_head_122k)
                            tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                        pred_lp = F.log_softmax(logits.float(), dim=-1)
                        kl = F.kl_div(pred_lp, tgt_lp, log_target=True, reduction="none").sum(dim=-1)
                        w_k = wt_w[:, 1 + k : 1 + k + W]
                        kl_mean = (kl * w_k).sum() / w_k.sum().clamp_min(1.0)
                        loss_total = loss_total + step_weights[k] * kl_mean
                        if k == 0:
                            step_acc0 = float((logits.argmax(-1) == tgt_logits.argmax(-1)).float().mean().item() * 100.0)

                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                opt.step()
                sched.step()
                global_step += 1

                if global_step % 50 == 0 or global_step == 1:
                    print(
                        f"chunk {c_idx+1}/{total_chunks} ep {ep+1} step {global_step} "
                        f"kl={loss_total.item():.4f} acc1={step_acc0:.1f}% lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        kl_v, accs_v = eval_buf(val_buf)
        print(f"VAL@chunk{c_idx+1}: kl0={kl_v:.4f}, acc={['%.1f%%' % a for a in accs_v]}", flush=True)
        score = sum(accs_v)
        if score >= best_score:
            best_score = score
            save_ckpt(f"best_chunk{c_idx+1}", ckpt_dir)
        elif c_idx + 1 == total_chunks:
            save_ckpt(f"last_chunk{c_idx+1}", ckpt_last_dir)
        del buf
        gc.collect()


@app.function(
    image=train_image,
    gpu="H200",
    timeout=900,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=64 * 1024,
)
def diag_parity():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    z = np.load("/root/seq0_parity.npz")
    ids = torch.tensor(z["tokens"][:256].astype(np.int64), device="cuda").unsqueeze(0)
    rust_aux = torch.from_numpy(z["aux_f16"][:256].astype(np.float32)).to("cuda")
    rust_top1 = torch.from_numpy(z["topk_ids"][:256, 0].astype(np.int64)).cuda()

    m = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", experts_implementation="grouped_mm"
    ).eval()
    bb = m.model.language_model
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_top = m(input_ids=ids, output_hidden_states=True, use_cache=False)
        out_bb = bb(input_ids=ids, output_hidden_states=True, use_cache=False)
        logits_top = out_top.logits[0].float()
        logits_bb = m.lm_head(out_bb.last_hidden_state)[0].float()

    print("top vs bb logits max_diff:", (logits_top - logits_bb).abs().max().item())
    for i, l in enumerate(AUX_LAYERS):
        c_all = F.cosine_similarity(out_bb.hidden_states[l][0].float(), rust_aux[:, i], dim=-1)
        print(
            f"  aux[{l:2d}] cos: mean={c_all.mean():.4f} | t=0:{c_all[0]:.4f}, t=1..8:{c_all[1:8].mean():.4f}, "
            f"t=64..128:{c_all[64:128].mean():.4f}, t=200..256:{c_all[200:].mean():.4f} | "
            f"hf_std={out_bb.hidden_states[l].float().std():.4f} vs ru_std={rust_aux[:, i].std():.4f}"
        )

    # Check top-1 / top-5 / top-16 agreement between HF BF16 and Rust Q3_K_M
    top16_hf = logits_top.topk(16, dim=-1).indices
    in_top5 = (top16_hf[:, :5] == rust_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
    in_top16 = (top16_hf == rust_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
    print(f"rust_top1 in HF top1={(logits_top.argmax(-1) == rust_top1).float().mean()*100:.2f}%, top5={in_top5*100:.2f}%, top16={in_top16*100:.2f}%")
    hf_p = logits_top.argmax(-1).cpu().numpy()
    ru_p = rust_top1.cpu().numpy()
    for t in range(16):
        c2 = F.cosine_similarity(out_bb.hidden_states[2][0, t].float(), rust_aux[t, 0], dim=-1).item()
        c20 = F.cosine_similarity(out_bb.hidden_states[20][0, t].float(), rust_aux[t, 1], dim=-1).item()
        c37 = F.cosine_similarity(out_bb.hidden_states[37][0, t].float(), rust_aux[t, 2], dim=-1).item()
        print(f"  t={t:2d} tok={int(ids[0,t]):6d}: aux_cos=[{c2:.4f}, {c20:.4f}, {c37:.4f}] | hf={int(hf_p[t])} vs ru={int(ru_p[t])}")

    # Sanity check generation from HF Ornith-1.5 on a short prompt
    p = "<|im_start|>user\nОбъясни в двух предложениях, что такое speculative decoding.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    p_ids = tok(p, return_tensors="pt").input_ids.cuda()
    gen = m.generate(p_ids, max_new_tokens=48, do_sample=False)
    print("HF gen check:", repr(tok.decode(gen[0, p_ids.shape[1]:], skip_special_tokens=False)))


# ---------------------------------------------------------------------------
# V2: 100% Pure On-Policy, Zero Duplicate Prompts, 65,536 Vocab, Slim FFN=6144
# ---------------------------------------------------------------------------

DRAFT_VOCAB_V2 = 65536
FFN_V2 = 6144


@app.function(
    image=train_image,
    timeout=1800,
    volumes={"/vol": vol_out, "/fq": vol_fq},
    secrets=_SECRETS,
    memory=16 * 1024,
)
def prep_v2(num_t06: int = 12000, num_t00: int = 8000):
    """Collect 20,000 strictly unique user prompts across RU/Code/EN (NO assistant answers!)."""
    import re
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = Path("/vol/data_64k")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    seen = set()
    buckets: Dict[str, List[Tuple[str, str]]] = {"ru": [], "code": [], "en": []}

    def norm_key(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    def try_add(bucket: str, p: str, cap: int) -> bool:
        if len(buckets[bucket]) >= cap:
            return False
        p = (p or "").strip()
        if len(p) < 12 or len(p) > 2800:
            return False
        k = norm_key(p)
        if k in seen:
            return False
        # Verify tokenized prompt fits within <= 700 tokens cleanly
        n_tok = len(tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False))
        if not (12 <= n_tok <= 700):
            return False
        seen.add(k)
        buckets[bucket].append((bucket, p))
        return True

    def extract_prompt(row: dict) -> str:
        if "messages" in row and isinstance(row["messages"], list):
            for m in row["messages"]:
                if m.get("role") == "user" and m.get("content"):
                    return str(m["content"])
        if "conversations" in row and isinstance(row["conversations"], list):
            for m in row["conversations"]:
                if m.get("from") in ("human", "user") and m.get("value"):
                    return str(m["value"])
        for k in ("prompt", "instruction", "query", "question", "input"):
            if row.get(k):
                txt = str(row[k])
                if k == "instruction" and row.get("input"):
                    txt = f"{txt}\n{row['input']}"
                return txt
        return ""

    # 1. Russian prompts
    try:
        for item in load_dataset("d0rj/alpaca-cleaned-ru", split="train", streaming=True):
            try_add("ru", extract_prompt(item), 6500)
            if len(buckets["ru"]) >= 6500:
                break
    except Exception as e:
        print(f"warn alpaca-ru: {e}", flush=True)

    # 2. Code prompts
    for ds_name, subset in [
        ("m-a-p/CodeFeedback-Filtered-Instruction", None),
        ("OpenCoder-LLM/opc-sft-stage2", "educational_instruct"),
    ]:
        try:
            ds = load_dataset(ds_name, subset, split="train", streaming=True) if subset else load_dataset(ds_name, split="train", streaming=True)
            for item in ds:
                try_add("code", extract_prompt(item), 7000)
                if len(buckets["code"]) >= 7000:
                    break
        except Exception as e:
            print(f"warn {ds_name}: {e}", flush=True)

    # 3. English prompts
    try:
        for item in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
            try_add("en", extract_prompt(item), 5500)
            if len(buckets["en"]) >= 5500:
                break
    except Exception as e:
        print(f"warn ultrachat: {e}", flush=True)

    # 4. Top up all buckets (especially RU/Code/EN) with unique user prompts from /fq volumes
    for fq_name in ("dataset_master_20k_unique.jsonl", "dataset_250k_ultimate_master.jsonl"):
        fq_path = Path("/fq") / fq_name
        if not fq_path.exists():
            continue
        with fq_path.open() as f:
            for line in f:
                if len(buckets["ru"]) >= 8000 and len(buckets["code"]) >= 7500 and len(buckets["en"]) >= 6500:
                    break
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                p = extract_prompt(row)
                has_cyr = any("\u0400" <= c <= "\u04ff" for c in p)
                has_code = any(tok_s in p for tok_s in ("```", "def ", "fn ", "class ", "import ", "SELECT ", "{", "function "))
                if has_cyr:
                    try_add("ru", p, 8000)
                elif has_code:
                    try_add("code", p, 7500)
                else:
                    try_add("en", p, 6500)

    all_p = buckets["ru"] + buckets["code"] + buckets["en"]
    random.Random(777).shuffle(all_p)
    need = num_t06 + num_t00
    assert len(all_p) >= need, f"Only collected {len(all_p)} unique prompts (< {need})"
    all_p = all_p[:need]

    # Disjoint split: first num_t06 for T=0.6 (3x), remaining num_t00 for T=0.0 (1x)
    t06_list = all_p[:num_t06]
    t00_list = all_p[num_t06:]
    assert len({norm_key(p) for _, p in all_p}) == len(all_p)

    with (out_dir / "prompts_t06.jsonl").open("w") as f:
        for pid, (bkt, p) in enumerate(t06_list):
            f.write(json.dumps({"pid": pid, "bucket": bkt, "prompt": p}, ensure_ascii=False) + "\n")
    with (out_dir / "prompts_t00.jsonl").open("w") as f:
        for pid, (bkt, p) in enumerate(t00_list, start=len(t06_list)):
            f.write(json.dumps({"pid": pid, "bucket": bkt, "prompt": p}, ensure_ascii=False) + "\n")
    vol_out.commit()
    print(f"prep_v2 done: ru={len(buckets['ru'])}, code={len(buckets['code'])}, en={len(buckets['en'])} | saved t06={len(t06_list)} (3x), t00={len(t00_list)} (1x)", flush=True)


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=5400,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=64 * 1024,
)
def gen_onpolicy_v2(max_tokens: int = 512, n_t06: int = 3):
    """Generate 100% pure on-policy completions: distinct T=0.6 prompts x3 + disjoint T=0.0 prompts x1."""
    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path("/vol/data_64k")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    t06_rows = [json.loads(l) for l in (out_dir / "prompts_t06.jsonl").open()]
    t00_rows = [json.loads(l) for l in (out_dir / "prompts_t00.jsonl").open()]

    def fmt(p: str) -> str:
        return f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=1536,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    sp_t06 = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens, n=n_t06)
    sp_t00 = SamplingParams(temperature=0.0, max_tokens=max_tokens, n=1)

    t0 = time.perf_counter()
    print(f"Generating {len(t06_rows)} distinct prompts x{n_t06} at T=0.6...", flush=True)
    outs_06 = llm.generate([fmt(r["prompt"]) for r in t06_rows], sp_t06)
    print(f"Generating {len(t00_rows)} distinct prompts x1 at T=0.0...", flush=True)
    outs_00 = llm.generate([fmt(r["prompt"]) for r in t00_rows], sp_t00)
    dt = time.perf_counter() - t0

    hist = np.zeros(250000, dtype=np.int64)
    seqs_buf = []
    tot_gen = 0
    dedup_drops = 0

    for row, out in list(zip(t06_rows, outs_06)) + list(zip(t00_rows, outs_00)):
        p_ids = tok.encode(fmt(row["prompt"]), add_special_tokens=False)
        seen_gen = set()
        for comp in out.outputs:
            g_ids = list(comp.token_ids)
            if len(g_ids) < 16:
                continue
            gk = tuple(g_ids[:32]) + (len(g_ids),)
            if gk in seen_gen:
                dedup_drops += 1
                continue
            seen_gen.add(gk)
            full_ids = (p_ids + g_ids)[:1024]
            mask = ([0] * len(p_ids) + [1] * len(g_ids))[:1024]
            tot_gen += sum(mask)
            arr = np.asarray(full_ids, dtype=np.int32)
            # Weight generated tokens 2x in shortlist vocabulary histogram
            np.add.at(hist, arr[np.asarray(mask, dtype=bool)], 2)
            np.add.at(hist, arr[~np.asarray(mask, dtype=bool)], 1)
            seqs_buf.append((row["pid"], arr.astype(np.uint32), np.asarray(mask, dtype=np.uint8)))

    # Build optimal 65,536 draft vocabulary directly from Ornith-1.5 outputs (+ safety seeds)
    vocab_size = 248320
    hist = hist[:vocab_size]
    seed_bonus = np.zeros(vocab_size, dtype=np.float64)
    seed_bonus[:16384] += 5.0
    for tid in range(vocab_size):
        piece = tok.convert_ids_to_tokens(tid) or ""
        if any("\u0400" <= c <= "\u04ff" for c in piece) or tid >= 248000:
            seed_bonus[tid] += 50.0
    scores = hist.astype(np.float64) + seed_bonus
    top_ids = np.sort(np.argsort(-scores, kind="stable")[:DRAFT_VOCAB_V2]).astype(np.int64)
    in_vocab = np.zeros(vocab_size, dtype=bool)
    in_vocab[top_ids] = True
    gen_cov = hist[top_ids].sum() / max(1, hist.sum())
    np.save(out_dir / "target_ids_65536.npy", top_ids)

    # Format v2 binary: [u32 n_seqs], per seq: [u32 pid][u32 L][u32 tokens[L]][u8 mask[L]]
    with (out_dir / "onpolicy_v2_seqs.bin").open("wb") as f:
        f.write(struct.pack("<I", len(seqs_buf)))
        for pid, ids_u32, mask_u8 in seqs_buf:
            f.write(struct.pack("<II", pid, len(ids_u32)))
            f.write(ids_u32.tobytes())
            f.write(mask_u8.tobytes())
    vol_out.commit()
    print(
        f"onpolicy_v2 done: {len(seqs_buf)} seqs ({tot_gen:,} pure Ornith tokens, dropped {dedup_drops} exact dups) "
        f"in {dt:.1f}s ({tot_gen/dt:.1f} tok/s) | 65,536 vocab coverage = {gen_cov*100:.3f}%",
        flush=True,
    )


@app.function(
    image=train_image,
    gpu="H200",
    timeout=60 * 60 * 5,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=128 * 1024,
)
def train_v2_64k(
    chunk_tokens: int = 1_200_000,
    total_chunks: int = 36,
    epochs_per_chunk: int = 3,
    batch_size: int = 12,
    window: int = 256,
    rollout_k: int = 4,
    lr: float = 5e-4,
    head_lr: float = 6e-5,
):
    import gc
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    data_dir = Path("/vol/data_64k")
    ckpt_dir = Path("/vol/ckpt_64k")
    ckpt_last_dir = Path("/vol/ckpt_64k_last")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last_dir.mkdir(parents=True, exist_ok=True)

    target_ids_np = np.load(data_dir / "target_ids_65536.npy")
    assert len(target_ids_np) == DRAFT_VOCAB_V2
    d2t_np = target_ids_np - np.arange(DRAFT_VOCAB_V2, dtype=np.int64)

    # Read pure on-policy sequences grouped by prompt_id so val never leaks n=3 siblings
    by_pid: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    with (data_dir / "onpolicy_v2_seqs.bin").open("rb") as f:
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            pid, L = struct.unpack("<II", f.read(8))
            ids = np.frombuffer(f.read(L * 4), dtype=np.uint32).copy()
            mask = np.frombuffer(f.read(L), dtype=np.uint8).copy()
            if L >= 64:
                by_pid.setdefault(pid, []).append((ids, mask))

    pids = list(by_pid.keys())
    random.Random(777).shuffle(pids)
    val_pids = set(pids[:80])
    val_seqs = [by_pid[pid][0] for pid in val_pids]
    train_seqs = [seq for pid in pids[80:] for seq in by_pid[pid]]
    random.Random(777).shuffle(train_seqs)
    print(f"pure-onpolicy v2: val={len(val_seqs)} (disjoint pids), train={len(train_seqs)} seqs", flush=True)

    tok, teacher, backbone = _load_teacher(torch)
    target_ids_t = torch.from_numpy(target_ids_np).cuda()
    target_embed = backbone.embed_tokens.weight.detach()
    full_vocab = int(target_embed.shape[0])
    target_head_64k = teacher.lm_head.weight.detach()[target_ids_t].contiguous()  # [65536, 2048] bf16

    Eagle3Scratch = _build_eagle3_classes(torch, nn, F)
    draft = Eagle3Scratch(
        hidden_size=2048,
        ffn_size=FFN_V2,
        n_head=16,
        head_dim=256,
        draft_vocab=DRAFT_VOCAB_V2,
        init_head=target_head_64k,
    ).cuda().float()

    new_t2d_np = np.zeros(full_vocab, dtype=bool)
    new_t2d_np[target_ids_np] = True

    def save_ckpt(tag: str = "best", dst_dir: Path = ckpt_dir):
        d = {
            "d2t": torch.from_numpy(d2t_np.astype(np.int64)),
            "t2d": torch.from_numpy(new_t2d_np),
            "fc.weight": draft.fc.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.input_layernorm.weight": draft.input_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.hidden_norm.weight": draft.hidden_norm.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.q_proj.weight": draft.q_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.k_proj.weight": draft.k_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.v_proj.weight": draft.v_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.o_proj.weight": draft.o_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.post_attention_layernorm.weight": draft.post_attention_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.gate_proj.weight": draft.gate_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.up_proj.weight": draft.up_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.down_proj.weight": draft.down_proj.weight.data.to(torch.bfloat16).cpu(),
            "norm.weight": draft.norm.data.to(torch.bfloat16).cpu(),
            "lm_head.weight": draft.lm_head.weight.data.to(torch.bfloat16).cpu(),
        }
        from safetensors.torch import save_file
        save_file(d, str(dst_dir / "model.safetensors"))
        cfg = {
            "architectures": ["LlamaForCausalLMEagle3"],
            "draft_vocab_size": DRAFT_VOCAB_V2,
            "hidden_size": 2048,
            "intermediate_size": FFN_V2,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 256,
            "num_hidden_layers": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "vocab_size": full_vocab,
        }
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        vol_out.commit()
        print(f"Saved checkpoint ({tag}) -> {dst_dir}", flush=True)

    # Calibrate total_steps realistically for bucketed ~batch_size=12 sequences
    avg_len = sum(len(s[0]) for s in train_seqs[:1000]) / max(1, min(1000, len(train_seqs)))
    est_batches_per_ep = max(1, int((chunk_tokens / max(64.0, avg_len)) / batch_size))
    total_steps = max(200, total_chunks * epochs_per_chunk * est_batches_per_ep)
    body_params = [p for n, p in draft.named_parameters() if not n.startswith("lm_head.")]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": lr}, {"params": [draft.lm_head.weight], "lr": head_lr}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    warmup = max(50, total_steps // 25)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) if s < warmup else max(
            0.05, 0.5 * (1.0 + math.cos(math.pi * min(s - warmup, total_steps - warmup) / max(1, total_steps - warmup)))
        ),
    )

    def extract_chunk_to_ram(seq_slice):
        buf = []
        ts = time.perf_counter()
        n_toks = 0
        # Length-sort + token-budget dynamic batching cuts padding ~35% -> ~35-42k tok/s on H200
        ordered = sorted(seq_slice, key=lambda x: len(x[0]))
        i = 0
        while i < len(ordered):
            grp = []
            max_l = 0
            while i < len(ordered) and len(grp) < 20:
                cand_l = len(ordered[i][0])
                new_max = max(max_l, cand_l)
                if grp and (len(grp) + 1) * new_max > 10240:
                    break
                grp.append(ordered[i])
                max_l = new_max
                i += 1
            ids_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            attn_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            for bi, (ids, _) in enumerate(grp):
                ids_b[bi, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
                attn_b[bi, : len(ids)] = 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(input_ids=ids_b, attention_mask=attn_b, output_hidden_states=True, use_cache=False)
                last_h = out.last_hidden_state
                aux_cat = torch.cat([out.hidden_states[l] for l in AUX_LAYERS], dim=-1)
            for bi, (ids, lmask) in enumerate(grp):
                L = len(ids)
                buf.append({
                    "ids": torch.from_numpy(ids.astype(np.int32)),
                    "mask": torch.from_numpy(lmask),
                    "aux": aux_cat[bi, :L].to(torch.float16).cpu(),
                    "tgt_h": last_h[bi, :L].to(torch.float16).cpu(),
                })
                n_toks += L
        dt = time.perf_counter() - ts
        print(f"extracted {n_toks:,} tokens in {dt:.1f}s ({n_toks/dt:,.0f} tok/s)", flush=True)
        return buf

    @torch.no_grad()
    def eval_buf(buf):
        draft.eval()
        hits = [0.0] * rollout_k
        cnts = [0] * rollout_k
        kl0_sum = 0.0
        n_ok = 0
        for item in buf:
            L = item["ids"].numel()
            W = min(256, L - rollout_k - 1)
            if W < 16:
                continue
            nz = (item["mask"] > 0).nonzero(as_tuple=False)
            t0 = int(nz[0].item()) - 16 if nz.numel() > 0 else 0
            t0 = max(0, min(t0, L - W - rollout_k - 1))
            ids = item["ids"][t0 : t0 + W + rollout_k + 1].long().cuda().unsqueeze(0)
            aux = item["aux"][t0 : t0 + W].cuda().unsqueeze(0).bfloat16()
            tgt_h = item["tgt_h"][t0 : t0 + W + rollout_k + 1].cuda().unsqueeze(0).bfloat16()
            lmask = item["mask"][t0 : t0 + W + rollout_k + 1].cuda().unsqueeze(0)
            pos0 = torch.arange(t0, t0 + W, device="cuda").unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = draft.fc(aux)
                kv_hist = []
                for k in range(rollout_k):
                    e_k = target_embed[ids[:, 1 + k : 1 + k + W]]
                    h, logits = draft.step_layer(e_k, h, pos0 + k, kv_hist, k)
                    tgt_logits = F.linear(tgt_h[:, 1 + k : 1 + k + W], target_head_64k)
                    tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                    pred_lp = F.log_softmax(logits.float(), dim=-1)
                    m = lmask[:, 1 + k : 1 + k + W] > 0
                    if m.sum() == 0:
                        continue
                    kl = -(tgt_lp.exp() * (pred_lp - tgt_lp)).sum(dim=-1)
                    if k == 0:
                        kl0_sum += float(kl[m].mean().item())
                        n_ok += 1
                    agree = (logits.argmax(-1) == tgt_logits.argmax(-1)) & m
                    hits[k] += float(agree.sum().item())
                    cnts[k] += int(m.sum().item())
        draft.train()
        accs = [100.0 * hits[k] / max(1, cnts[k]) for k in range(rollout_k)]
        return kl0_sum / max(1, n_ok), accs

    print(f"Extracting fixed validation buffer (total_steps~{total_steps}, FFN={FFN_V2}, vocab={DRAFT_VOCAB_V2})...", flush=True)
    val_buf = extract_chunk_to_ram(val_seqs)
    step_weights = [1.0, 0.85, 0.70, 0.55][:rollout_k]
    global_step = 0
    best_score = 0.0
    rng = random.Random(321)
    seq_cursor = 0

    for c_idx in range(total_chunks):
        chunk_list = []
        tok_acc = 0
        while tok_acc < chunk_tokens:
            if seq_cursor >= len(train_seqs):
                rng.shuffle(train_seqs)
                seq_cursor = 0
            chunk_list.append(train_seqs[seq_cursor])
            tok_acc += len(train_seqs[seq_cursor][0])
            seq_cursor += 1
        buf = extract_chunk_to_ram(chunk_list)

        draft.train()
        for ep in range(epochs_per_chunk):
            order = sorted(range(len(buf)), key=lambda si: buf[si]["ids"].numel() + rng.randint(0, 48))
            batches = [order[bi : bi + batch_size] for bi in range(0, len(order), batch_size) if len(order[bi : bi + batch_size]) >= 2]
            rng.shuffle(batches)
            for grp_idx in batches:
                B = len(grp_idx)
                min_l = min(buf[si]["ids"].numel() for si in grp_idx)
                W = min(window, min_l - rollout_k - 1)
                if W < 24:
                    continue
                ids_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.long)
                aux_w = torch.zeros((B, W, 6144), dtype=torch.float16)
                tgt_w = torch.zeros((B, W + rollout_k + 1, 2048), dtype=torch.float16)
                wt_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.float32)
                pos_w = torch.zeros((B, W), dtype=torch.long)
                for b, si in enumerate(grp_idx):
                    item = buf[si]
                    L = item["ids"].numel()
                    max_t0 = L - W - rollout_k - 1
                    t0 = rng.randint(0, max(0, max_t0))
                    ids_w[b] = item["ids"][t0 : t0 + W + rollout_k + 1].long()
                    aux_w[b] = item["aux"][t0 : t0 + W]
                    tgt_w[b] = item["tgt_h"][t0 : t0 + W + rollout_k + 1]
                    m = item["mask"][t0 : t0 + W + rollout_k + 1].float()
                    # Focus overwhelmingly on generated assistant tokens (weight 1.0 vs 0.1 prompt)
                    wt_w[b] = torch.where(m > 0, 1.0, 0.1)
                    pos_w[b] = torch.arange(t0, t0 + W, dtype=torch.long)

                ids_w = ids_w.cuda(non_blocking=True)
                aux_w = aux_w.cuda(non_blocking=True).bfloat16()
                tgt_w = tgt_w.cuda(non_blocking=True).bfloat16()
                wt_w = wt_w.cuda(non_blocking=True)
                pos_w = pos_w.cuda(non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = draft.fc(aux_w)
                    kv_hist = []
                    loss_total = 0.0
                    step_acc0 = 0.0
                    for k in range(rollout_k):
                        e_k = target_embed[ids_w[:, 1 + k : 1 + k + W]]
                        h, logits = draft.step_layer(e_k, h, pos_w + k, kv_hist, k)
                        with torch.no_grad():
                            tgt_logits = F.linear(tgt_w[:, 1 + k : 1 + k + W], target_head_64k)
                            tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                        pred_lp = F.log_softmax(logits.float(), dim=-1)
                        kl = F.kl_div(pred_lp, tgt_lp, log_target=True, reduction="none").sum(dim=-1)
                        w_k = wt_w[:, 1 + k : 1 + k + W]
                        kl_mean = (kl * w_k).sum() / w_k.sum().clamp_min(1.0)
                        loss_total = loss_total + step_weights[k] * kl_mean
                        if k == 0:
                            step_acc0 = float((logits.argmax(-1) == tgt_logits.argmax(-1)).float().mean().item() * 100.0)

                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                opt.step()
                sched.step()
                global_step += 1

                if global_step % 50 == 0 or global_step == 1:
                    print(
                        f"v2 chunk {c_idx+1}/{total_chunks} ep {ep+1} step {global_step} "
                        f"kl={loss_total.item():.4f} acc1={step_acc0:.1f}% lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        kl_v, accs_v = eval_buf(val_buf)
        print(f"VAL_V2@chunk{c_idx+1}: kl0={kl_v:.4f}, acc={['%.1f%%' % a for a in accs_v]}", flush=True)
        score = sum(accs_v)
        if score >= best_score:
            best_score = score
            save_ckpt(f"best_v2_chunk{c_idx+1}", ckpt_dir)
        elif c_idx + 1 == total_chunks:
            save_ckpt(f"last_v2_chunk{c_idx+1}", ckpt_last_dir)
        del buf
        gc.collect()


@app.function(
    image=train_image,
    timeout=1800,
    volumes={"/vol": vol_out, "/fq": vol_fq},
    secrets=_SECRETS,
    memory=16 * 1024,
)
def prep_v2_ext(num_t06: int = 6200, num_t00: int = 2800):
    """Collect 9,000 strictly non-overlapping new unique prompts across RU/Code/EN."""
    import re
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = Path("/vol/data_64k")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def norm_key(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    seen = set()
    for existing in (out_dir / "prompts_t06.jsonl", out_dir / "prompts_t00.jsonl"):
        if existing.exists():
            for l in existing.open():
                seen.add(norm_key(json.loads(l)["prompt"]))
    print(f"Loaded {len(seen)} existing unique prompt keys to exclude", flush=True)

    buckets: Dict[str, List[Tuple[str, str]]] = {"ru": [], "code": [], "en": []}

    def try_add(bucket: str, p: str, cap: int) -> bool:
        if len(buckets[bucket]) >= cap:
            return False
        p = (p or "").strip()
        if len(p) < 12 or len(p) > 2800:
            return False
        k = norm_key(p)
        if k in seen:
            return False
        n_tok = len(tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False))
        if not (12 <= n_tok <= 700):
            return False
        seen.add(k)
        buckets[bucket].append((bucket, p))
        return True

    def extract_prompt(row: dict) -> str:
        if "messages" in row and isinstance(row["messages"], list):
            for m in row["messages"]:
                if m.get("role") == "user" and m.get("content"):
                    return str(m["content"])
        if "conversations" in row and isinstance(row["conversations"], list):
            for m in row["conversations"]:
                if m.get("from") in ("human", "user") and m.get("value"):
                    return str(m["value"])
        for k in ("prompt", "instruction", "query", "question", "input"):
            if row.get(k):
                txt = str(row[k])
                if k == "instruction" and row.get("input"):
                    txt = f"{txt}\n{row['input']}"
                return txt
        return ""

    # 1. Russian instructions
    try:
        for item in load_dataset("d0rj/alpaca-cleaned-ru", split="train", streaming=True):
            try_add("ru", extract_prompt(item), 3500)
            if len(buckets["ru"]) >= 3500:
                break
    except Exception as e:
        print(f"warn alpaca-ru: {e}", flush=True)

    # 2. Code tasks
    for ds_name, subset in [
        ("m-a-p/CodeFeedback-Filtered-Instruction", None),
        ("OpenCoder-LLM/opc-sft-stage2", "educational_instruct"),
    ]:
        try:
            ds = load_dataset(ds_name, subset, split="train", streaming=True) if subset else load_dataset(ds_name, split="train", streaming=True)
            for item in ds:
                try_add("code", extract_prompt(item), 3500)
                if len(buckets["code"]) >= 3500:
                    break
        except Exception as e:
            print(f"warn {ds_name}: {e}", flush=True)

    # 3. English chat
    try:
        for item in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
            try_add("en", extract_prompt(item), 3000)
            if len(buckets["en"]) >= 3000:
                break
    except Exception as e:
        print(f"warn ultrachat: {e}", flush=True)

    # 4. Top up from /fq/dataset_250k_ultimate_master.jsonl & master_20k
    for fq_name in ("dataset_250k_ultimate_master.jsonl", "dataset_master_20k_unique.jsonl"):
        fq_path = Path("/fq") / fq_name
        if not fq_path.exists():
            continue
        with fq_path.open() as f:
            for line in f:
                if len(buckets["ru"]) >= 3800 and len(buckets["code"]) >= 3800 and len(buckets["en"]) >= 3000:
                    break
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                p = extract_prompt(row)
                has_cyr = any("\u0400" <= c <= "\u04ff" for c in p)
                has_code = any(tok_s in p for tok_s in ("```", "def ", "fn ", "class ", "import ", "SELECT ", "{", "function "))
                if has_cyr:
                    try_add("ru", p, 3800)
                elif has_code:
                    try_add("code", p, 3800)
                else:
                    try_add("en", p, 3000)

    all_p = buckets["ru"] + buckets["code"] + buckets["en"]
    random.Random(999).shuffle(all_p)
    need = num_t06 + num_t00
    assert len(all_p) >= need, f"Only collected {len(all_p)} new unique prompts (< {need})"
    all_p = all_p[:need]

    t06_list = all_p[:num_t06]
    t00_list = all_p[num_t06:]
    with (out_dir / "prompts_ext_t06.jsonl").open("w") as f:
        for pid, (bkt, p) in enumerate(t06_list, start=20000):
            f.write(json.dumps({"pid": pid, "bucket": bkt, "prompt": p}, ensure_ascii=False) + "\n")
    with (out_dir / "prompts_ext_t00.jsonl").open("w") as f:
        for pid, (bkt, p) in enumerate(t00_list, start=20000 + len(t06_list)):
            f.write(json.dumps({"pid": pid, "bucket": bkt, "prompt": p}, ensure_ascii=False) + "\n")
    vol_out.commit()
    print(f"prep_v2_ext done: ru={len(buckets['ru'])}, code={len(buckets['code'])}, en={len(buckets['en'])} | saved t06={len(t06_list)} (3x), t00={len(t00_list)} (1x)", flush=True)


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=1800,
    max_containers=3,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=64 * 1024,
)
def gen_onpolicy_v2_ext(shard_idx: int = 0, num_shards: int = 3, max_tokens: int = 512, n_t06: int = 3):
    """Sharded parallel generation across 3x H200 GPUs (~6-7 min total wall-clock)."""
    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path("/vol/data_64k")
    vol_out.reload()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    t06_rows = [json.loads(l) for i, l in enumerate((out_dir / "prompts_ext_t06.jsonl").open()) if i % num_shards == shard_idx]
    t00_rows = [json.loads(l) for i, l in enumerate((out_dir / "prompts_ext_t00.jsonl").open()) if i % num_shards == shard_idx]

    def fmt(p: str) -> str:
        return f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=1536,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    sp_t06 = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens, n=n_t06)
    sp_t00 = SamplingParams(temperature=0.0, max_tokens=max_tokens, n=1)

    t0 = time.perf_counter()
    print(f"[shard {shard_idx}/{num_shards}] generating {len(t06_rows)} x{n_t06} (T=0.6) + {len(t00_rows)} (T=0.0)...", flush=True)
    outs_06 = llm.generate([fmt(r["prompt"]) for r in t06_rows], sp_t06)
    outs_00 = llm.generate([fmt(r["prompt"]) for r in t00_rows], sp_t00)
    dt = time.perf_counter() - t0

    seqs_buf = []
    tot_gen = 0
    dedup_drops = 0
    for row, out in list(zip(t06_rows, outs_06)) + list(zip(t00_rows, outs_00)):
        p_ids = tok.encode(fmt(row["prompt"]), add_special_tokens=False)
        seen_gen = set()
        for comp in out.outputs:
            g_ids = list(comp.token_ids)
            if len(g_ids) < 16:
                continue
            gk = tuple(g_ids[:32]) + (len(g_ids),)
            if gk in seen_gen:
                dedup_drops += 1
                continue
            seen_gen.add(gk)
            full_ids = (p_ids + g_ids)[:1024]
            mask = ([0] * len(p_ids) + [1] * len(g_ids))[:1024]
            tot_gen += sum(mask)
            seqs_buf.append((row["pid"], np.asarray(full_ids, dtype=np.uint32), np.asarray(mask, dtype=np.uint8)))

    out_path = out_dir / f"onpolicy_v2_ext_s{shard_idx}.bin"
    with out_path.open("wb") as f:
        f.write(struct.pack("<I", len(seqs_buf)))
        for pid, ids_u32, mask_u8 in seqs_buf:
            f.write(struct.pack("<II", pid, len(ids_u32)))
            f.write(ids_u32.tobytes())
            f.write(mask_u8.tobytes())
    vol_out.commit()
    print(
        f"[shard {shard_idx}] done: {len(seqs_buf)} seqs ({tot_gen:,} gen tokens, dropped {dedup_drops} dups) in {dt:.1f}s ({tot_gen/dt:.1f} tok/s)",
        flush=True,
    )
    return len(seqs_buf), tot_gen


@app.function(
    image=train_image,
    gpu="H200",
    timeout=60 * 60 * 4,
    volumes={"/vol": vol_out},
    secrets=_SECRETS,
    memory=128 * 1024,
)
def train_v2_25m(
    chunk_tokens: int = 1_250_000,
    ext_chunks: int = 7,
    total_chunks: int = 18,
    epochs_per_chunk: int = 3,
    batch_size: int = 12,
    window: int = 256,
    rollout_k: int = 4,
    lr: float = 1.5e-4,
    head_lr: float = 2e-5,
):
    """Continue 64k EAGLE-3 training over all 25M+ unique Ornith tokens (starting from /vol/ckpt_64k)."""
    import gc
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    data_dir = Path("/vol/data_64k")
    init_ckpt_dir = Path("/vol/ckpt_64k")
    ckpt_dir = Path("/vol/ckpt_64k_25m")
    ckpt_last_dir = Path("/vol/ckpt_64k_25m_last")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last_dir.mkdir(parents=True, exist_ok=True)

    target_ids_np = np.load(data_dir / "target_ids_65536.npy")
    assert len(target_ids_np) == DRAFT_VOCAB_V2
    d2t_np = target_ids_np - np.arange(DRAFT_VOCAB_V2, dtype=np.int64)

    def load_bin(path: Path):
        by_pid: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        gen_tok = 0
        with path.open("rb") as f:
            (n,) = struct.unpack("<I", f.read(4))
            for _ in range(n):
                pid, L = struct.unpack("<II", f.read(8))
                ids = np.frombuffer(f.read(L * 4), dtype=np.uint32).copy()
                mask = np.frombuffer(f.read(L), dtype=np.uint8).copy()
                gen_tok += int(mask.sum())
                if L >= 64:
                    by_pid.setdefault(pid, []).append((ids, mask))
        return by_pid, gen_tok

    base_pids, gen1 = load_bin(data_dir / "onpolicy_v2_seqs.bin")
    ext_files = sorted(data_dir.glob("onpolicy_v2_ext_s*.bin"))
    if not ext_files and (data_dir / "onpolicy_v2_ext_seqs.bin").exists():
        ext_files = [data_dir / "onpolicy_v2_ext_seqs.bin"]
    assert ext_files, "No onpolicy_v2_ext shard files found!"
    ext_pids: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    gen2 = 0
    for ep_path in ext_files:
        d_sub, g_sub = load_bin(ep_path)
        gen2 += g_sub
        for k_pid, v_list in d_sub.items():
            ext_pids.setdefault(k_pid, []).extend(v_list)

    # Keep IDENTICAL 80 val_seqs from train_v2_64k for exact apples-to-apples evaluation
    pids = list(base_pids.keys())
    random.Random(777).shuffle(pids)
    val_pids = set(pids[:80])
    val_seqs = [base_pids[pid][0] for pid in val_pids]

    base_train = [seq for pid in pids[80:] for seq in base_pids[pid]]
    ext_train = [seq for pid, s_list in ext_pids.items() for seq in s_list]
    all_train = base_train + ext_train
    random.Random(999).shuffle(ext_train)
    random.Random(999).shuffle(all_train)
    print(
        f"25M+ pure-onpolicy pool: gen1={gen1:,} + gen2={gen2:,} = {gen1+gen2:,} unique Ornith tokens | "
        f"val={len(val_seqs)}, ext_train={len(ext_train)}, full_train={len(all_train)}",
        flush=True,
    )

    tok, teacher, backbone = _load_teacher(torch)
    target_ids_t = torch.from_numpy(target_ids_np).cuda()
    target_embed = backbone.embed_tokens.weight.detach()
    full_vocab = int(target_embed.shape[0])
    target_head_64k = teacher.lm_head.weight.detach()[target_ids_t].contiguous()

    Eagle3Scratch = _build_eagle3_classes(torch, nn, F)
    draft = Eagle3Scratch(
        hidden_size=2048,
        ffn_size=FFN_V2,
        n_head=16,
        head_dim=256,
        draft_vocab=DRAFT_VOCAB_V2,
        init_head=target_head_64k,
    ).cuda().float()

    # Load pretrained /vol/ckpt_64k weights into draft
    st = load_file(str(init_ckpt_dir / "model.safetensors"))
    with torch.no_grad():
        draft.fc.weight.copy_(st["fc.weight"].float().cuda())
        draft.input_layernorm.copy_(st["midlayer.input_layernorm.weight"].float().cuda())
        draft.hidden_norm.copy_(st["midlayer.hidden_norm.weight"].float().cuda())
        draft.q_proj.weight.copy_(st["midlayer.self_attn.q_proj.weight"].float().cuda())
        draft.k_proj.weight.copy_(st["midlayer.self_attn.k_proj.weight"].float().cuda())
        draft.v_proj.weight.copy_(st["midlayer.self_attn.v_proj.weight"].float().cuda())
        draft.o_proj.weight.copy_(st["midlayer.self_attn.o_proj.weight"].float().cuda())
        draft.post_attention_layernorm.copy_(st["midlayer.post_attention_layernorm.weight"].float().cuda())
        draft.gate_proj.weight.copy_(st["midlayer.mlp.gate_proj.weight"].float().cuda())
        draft.up_proj.weight.copy_(st["midlayer.mlp.up_proj.weight"].float().cuda())
        draft.down_proj.weight.copy_(st["midlayer.mlp.down_proj.weight"].float().cuda())
        draft.norm.copy_(st["norm.weight"].float().cuda())
        draft.lm_head.weight.copy_(st["lm_head.weight"].float().cuda())
    del st
    print("Loaded weights from /vol/ckpt_64k for 25M continuation", flush=True)

    new_t2d_np = np.zeros(full_vocab, dtype=bool)
    new_t2d_np[target_ids_np] = True

    def save_ckpt(tag: str = "best", dst_dir: Path = ckpt_dir):
        d = {
            "d2t": torch.from_numpy(d2t_np.astype(np.int64)),
            "t2d": torch.from_numpy(new_t2d_np),
            "fc.weight": draft.fc.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.input_layernorm.weight": draft.input_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.hidden_norm.weight": draft.hidden_norm.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.q_proj.weight": draft.q_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.k_proj.weight": draft.k_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.v_proj.weight": draft.v_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.self_attn.o_proj.weight": draft.o_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.post_attention_layernorm.weight": draft.post_attention_layernorm.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.gate_proj.weight": draft.gate_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.up_proj.weight": draft.up_proj.weight.data.to(torch.bfloat16).cpu(),
            "midlayer.mlp.down_proj.weight": draft.down_proj.weight.data.to(torch.bfloat16).cpu(),
            "norm.weight": draft.norm.data.to(torch.bfloat16).cpu(),
            "lm_head.weight": draft.lm_head.weight.data.to(torch.bfloat16).cpu(),
        }
        save_file(d, str(dst_dir / "model.safetensors"))
        cfg = {
            "architectures": ["LlamaForCausalLMEagle3"],
            "draft_vocab_size": DRAFT_VOCAB_V2,
            "hidden_size": 2048,
            "intermediate_size": FFN_V2,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 256,
            "num_hidden_layers": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "vocab_size": full_vocab,
        }
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        vol_out.commit()
        print(f"Saved checkpoint ({tag}) -> {dst_dir}", flush=True)

    avg_len = sum(len(s[0]) for s in all_train[:1000]) / max(1, min(1000, len(all_train)))
    est_batches_per_ep = max(1, int((chunk_tokens / max(64.0, avg_len)) / batch_size))
    total_steps = max(200, total_chunks * epochs_per_chunk * est_batches_per_ep)
    body_params = [p for n, p in draft.named_parameters() if not n.startswith("lm_head.")]
    opt = torch.optim.AdamW(
        [{"params": body_params, "lr": lr}, {"params": [draft.lm_head.weight], "lr": head_lr}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    warmup = max(50, total_steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) if s < warmup else max(
            0.08, 0.5 * (1.0 + math.cos(math.pi * min(s - warmup, total_steps - warmup) / max(1, total_steps - warmup)))
        ),
    )

    def extract_chunk_to_ram(seq_slice):
        buf = []
        ts = time.perf_counter()
        n_toks = 0
        # Length-sort + token-budget dynamic batching cuts padding ~35% -> ~35-42k tok/s on H200
        ordered = sorted(seq_slice, key=lambda x: len(x[0]))
        i = 0
        while i < len(ordered):
            grp = []
            max_l = 0
            while i < len(ordered) and len(grp) < 20:
                cand_l = len(ordered[i][0])
                new_max = max(max_l, cand_l)
                if grp and (len(grp) + 1) * new_max > 10240:
                    break
                grp.append(ordered[i])
                max_l = new_max
                i += 1
            ids_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            attn_b = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
            for bi, (ids, _) in enumerate(grp):
                ids_b[bi, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
                attn_b[bi, : len(ids)] = 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(input_ids=ids_b, attention_mask=attn_b, output_hidden_states=True, use_cache=False)
                last_h = out.last_hidden_state
                aux_cat = torch.cat([out.hidden_states[l] for l in AUX_LAYERS], dim=-1)
            for bi, (ids, lmask) in enumerate(grp):
                L = len(ids)
                buf.append({
                    "ids": torch.from_numpy(ids.astype(np.int32)),
                    "mask": torch.from_numpy(lmask),
                    "aux": aux_cat[bi, :L].to(torch.float16).cpu(),
                    "tgt_h": last_h[bi, :L].to(torch.float16).cpu(),
                })
                n_toks += L
        dt = time.perf_counter() - ts
        print(f"extracted {n_toks:,} tokens in {dt:.1f}s ({n_toks/dt:,.0f} tok/s)", flush=True)
        return buf

    @torch.no_grad()
    def eval_buf(buf):
        draft.eval()
        hits = [0.0] * rollout_k
        cnts = [0] * rollout_k
        kl0_sum = 0.0
        n_ok = 0
        for item in buf:
            L = item["ids"].numel()
            W = min(256, L - rollout_k - 1)
            if W < 16:
                continue
            nz = (item["mask"] > 0).nonzero(as_tuple=False)
            t0 = int(nz[0].item()) - 16 if nz.numel() > 0 else 0
            t0 = max(0, min(t0, L - W - rollout_k - 1))
            ids = item["ids"][t0 : t0 + W + rollout_k + 1].long().cuda().unsqueeze(0)
            aux = item["aux"][t0 : t0 + W].cuda().unsqueeze(0).bfloat16()
            tgt_h = item["tgt_h"][t0 : t0 + W + rollout_k + 1].cuda().unsqueeze(0).bfloat16()
            lmask = item["mask"][t0 : t0 + W + rollout_k + 1].cuda().unsqueeze(0)
            pos0 = torch.arange(t0, t0 + W, device="cuda").unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = draft.fc(aux)
                kv_hist = []
                for k in range(rollout_k):
                    e_k = target_embed[ids[:, 1 + k : 1 + k + W]]
                    h, logits = draft.step_layer(e_k, h, pos0 + k, kv_hist, k)
                    tgt_logits = F.linear(tgt_h[:, 1 + k : 1 + k + W], target_head_64k)
                    tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                    pred_lp = F.log_softmax(logits.float(), dim=-1)
                    m = lmask[:, 1 + k : 1 + k + W] > 0
                    if m.sum() == 0:
                        continue
                    kl = -(tgt_lp.exp() * (pred_lp - tgt_lp)).sum(dim=-1)
                    if k == 0:
                        kl0_sum += float(kl[m].mean().item())
                        n_ok += 1
                    agree = (logits.argmax(-1) == tgt_logits.argmax(-1)) & m
                    hits[k] += float(agree.sum().item())
                    cnts[k] += int(m.sum().item())
        draft.train()
        accs = [100.0 * hits[k] / max(1, cnts[k]) for k in range(rollout_k)]
        return kl0_sum / max(1, n_ok), accs

    val_buf = extract_chunk_to_ram(val_seqs)
    kl_init, accs_init = eval_buf(val_buf)
    print(f"VAL_INIT@ckpt64k: kl0={kl_init:.4f}, acc={['%.1f%%' % a for a in accs_init]}", flush=True)
    best_score = sum(accs_init)
    save_ckpt("init_from_ckpt64k", ckpt_dir)

    step_weights = [1.0, 0.85, 0.70, 0.55][:rollout_k]
    global_step = 0
    rng = random.Random(999)
    ext_cursor = 0
    full_cursor = 0

    for c_idx in range(total_chunks):
        chunk_list = []
        tok_acc = 0
        # First ext_chunks walk 100% through new +8.5M sequences; remaining chunks mix entire 25M+ pool
        if c_idx < ext_chunks:
            while tok_acc < chunk_tokens:
                if ext_cursor >= len(ext_train):
                    rng.shuffle(ext_train)
                    ext_cursor = 0
                chunk_list.append(ext_train[ext_cursor])
                tok_acc += len(ext_train[ext_cursor][0])
                ext_cursor += 1
        else:
            while tok_acc < chunk_tokens:
                if full_cursor >= len(all_train):
                    rng.shuffle(all_train)
                    full_cursor = 0
                chunk_list.append(all_train[full_cursor])
                tok_acc += len(all_train[full_cursor][0])
                full_cursor += 1
        buf = extract_chunk_to_ram(chunk_list)

        draft.train()
        for ep in range(epochs_per_chunk):
            order = sorted(range(len(buf)), key=lambda si: buf[si]["ids"].numel() + rng.randint(0, 48))
            batches = [order[bi : bi + batch_size] for bi in range(0, len(order), batch_size) if len(order[bi : bi + batch_size]) >= 2]
            rng.shuffle(batches)
            for grp_idx in batches:
                B = len(grp_idx)
                min_l = min(buf[si]["ids"].numel() for si in grp_idx)
                W = min(window, min_l - rollout_k - 1)
                if W < 24:
                    continue
                ids_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.long)
                aux_w = torch.zeros((B, W, 6144), dtype=torch.float16)
                tgt_w = torch.zeros((B, W + rollout_k + 1, 2048), dtype=torch.float16)
                wt_w = torch.zeros((B, W + rollout_k + 1), dtype=torch.float32)
                pos_w = torch.zeros((B, W), dtype=torch.long)
                for b, si in enumerate(grp_idx):
                    item = buf[si]
                    L = item["ids"].numel()
                    t0 = rng.randint(0, max(0, L - W - rollout_k - 1))
                    ids_w[b] = item["ids"][t0 : t0 + W + rollout_k + 1].long()
                    aux_w[b] = item["aux"][t0 : t0 + W]
                    tgt_w[b] = item["tgt_h"][t0 : t0 + W + rollout_k + 1]
                    m = item["mask"][t0 : t0 + W + rollout_k + 1].float()
                    wt_w[b] = torch.where(m > 0, 1.0, 0.1)
                    pos_w[b] = torch.arange(t0, t0 + W, dtype=torch.long)

                ids_w = ids_w.cuda(non_blocking=True)
                aux_w = aux_w.cuda(non_blocking=True).bfloat16()
                tgt_w = tgt_w.cuda(non_blocking=True).bfloat16()
                wt_w = wt_w.cuda(non_blocking=True)
                pos_w = pos_w.cuda(non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = draft.fc(aux_w)
                    kv_hist = []
                    loss_total = 0.0
                    step_acc0 = 0.0
                    for k in range(rollout_k):
                        e_k = target_embed[ids_w[:, 1 + k : 1 + k + W]]
                        h, logits = draft.step_layer(e_k, h, pos_w + k, kv_hist, k)
                        with torch.no_grad():
                            tgt_logits = F.linear(tgt_w[:, 1 + k : 1 + k + W], target_head_64k)
                            tgt_lp = F.log_softmax(tgt_logits.float(), dim=-1)
                        pred_lp = F.log_softmax(logits.float(), dim=-1)
                        kl = F.kl_div(pred_lp, tgt_lp, log_target=True, reduction="none").sum(dim=-1)
                        w_k = wt_w[:, 1 + k : 1 + k + W]
                        kl_mean = (kl * w_k).sum() / w_k.sum().clamp_min(1.0)
                        loss_total = loss_total + step_weights[k] * kl_mean
                        if k == 0:
                            step_acc0 = float((logits.argmax(-1) == tgt_logits.argmax(-1)).float().mean().item() * 100.0)

                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                opt.step()
                sched.step()
                global_step += 1

                if global_step % 50 == 0 or global_step == 1:
                    print(
                        f"25M chunk {c_idx+1}/{total_chunks} ep {ep+1} step {global_step} "
                        f"kl={loss_total.item():.4f} acc1={step_acc0:.1f}% lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        kl_v, accs_v = eval_buf(val_buf)
        print(f"VAL_25M@chunk{c_idx+1}: kl0={kl_v:.4f}, acc={['%.1f%%' % a for a in accs_v]}", flush=True)
        score = sum(accs_v)
        if score >= best_score:
            best_score = score
            save_ckpt(f"best_25m_chunk{c_idx+1}", ckpt_dir)
        elif c_idx + 1 == total_chunks:
            save_ckpt(f"last_25m_chunk{c_idx+1}", ckpt_last_dir)
        del buf
        gc.collect()


@app.local_entrypoint()
def main(action: str = "smoke"):
    if action == "smoke":
        smoke_test.remote()
    elif action == "diag":
        diag_parity.remote()
    elif action == "prep-data":
        prep_data.remote()
    elif action == "gen-onpolicy":
        gen_onpolicy.remote()
    elif action == "train":
        train_from_scratch.remote()
    elif action == "prep-v2":
        prep_v2.remote()
    elif action == "gen-v2":
        gen_onpolicy_v2.remote()
    elif action == "train-v2":
        train_v2_64k.remote()
    elif action == "prep-v2-ext":
        prep_v2_ext.remote()
    elif action == "gen-v2-ext":
        res = list(gen_onpolicy_v2_ext.map([0, 1, 2]))
        tot_seqs = sum(r[0] for r in res)
        tot_toks = sum(r[1] for r in res)
        print(f"ALL 3 H200 shards done: {tot_seqs} seqs, {tot_toks:,} new pure Ornith tokens!", flush=True)
    elif action == "train-v2-25m":
        train_v2_25m.remote()
    else:
        raise ValueError(f"Unknown action: {action}")
