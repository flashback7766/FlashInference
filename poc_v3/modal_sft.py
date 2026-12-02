"""Short SFT smoke-run for ACED / FlashLM-PoC-620M on Modal H100.

Packs EN + RU multi-turn dialogs into seq_len=2048 chunks with:
  - per-dialog seg_ids (Turn-Reset isolation across packed examples)
  - loss masking (-100) on user prompts so gradients only train assistant replies + <|endoftext|>

Usage:
  python3 -m modal run --detach poc_v3/modal_sft.py --resume /data/checkpoints/exp4_step3159.pt --steps 200
"""

import math
import time
from pathlib import Path

import modal

app = modal.App("flashmoe-v3-sft")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.6.0",
        "triton>=3.2.0",
        "flash-linear-attention",
        "datasets>=2.20.0",
        "tokenizers>=0.20.0",
        "numpy>=1.26.0",
    )
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .add_local_dir(Path(__file__).parent, remote_path="/root/poc_v3")
)


def load_sft_dialogs(max_en: int = 12000, max_ru: int = 6000):
    from datasets import load_dataset

    dialogs = []

    # 1. Clean, concise English dialogs (smol-smoltalk -> alpaca-cleaned fallback)
    for ds_name, split_name in (("HuggingFaceTB/smol-smoltalk", "train"), ("yahma/alpaca-cleaned", "train")):
        if len(dialogs) >= max_en:
            break
        try:
            ds_en = load_dataset(ds_name, split=split_name, streaming=True)
            for row in ds_en:
                if "messages" in row and row["messages"]:
                    turns = []
                    for m in row["messages"]:
                        role = m.get("role", "")
                        content = (m.get("content") or "").strip()
                        if role in ("user", "assistant") and content:
                            turns.append((role, content))
                    if len(turns) >= 2 and turns[0][0] == "user":
                        dialogs.append(turns)
                else:
                    inst = (row.get("instruction") or "").strip()
                    inp = (row.get("input") or "").strip()
                    out = (row.get("output") or "").strip()
                    if inst and out:
                        u = f"{inst}\n{inp}".strip() if inp else inst
                        dialogs.append([("user", u), ("assistant", out)])
                if len(dialogs) >= max_en:
                    break
            print(f"[SFT] Loaded {len(dialogs)} EN dialogs (via {ds_name})")
        except Exception as e:
            print(f"[SFT] {ds_name} skipped: {e}")

    # 2. Russian dialogs
    ru_loaded = 0
    for ds_name in ("d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"):
        if ru_loaded >= max_ru:
            break
        try:
            ds_ru = load_dataset(ds_name, split="train", streaming=True)
            for row in ds_ru:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out:
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    dialogs.append([("user", u), ("assistant", out)])
                    ru_loaded += 1
                    if ru_loaded >= max_ru:
                        break
            print(f"[SFT] Loaded {ru_loaded} RU dialogs (via {ds_name})")
        except Exception as e:
            print(f"[SFT] {ds_name} skipped: {e}")

    return dialogs


def pack_sft_examples(dialogs, tokenizer, seq_len: int = 2048):
    import random
    import torch

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    random.Random(42).shuffle(dialogs)

    packed_x, packed_y, packed_seg = [], [], []
    cur_x, cur_y, cur_seg = [], [], []
    seg_id = 0

    for turns in dialogs:
        d_x, d_y = [], []
        for role, content in turns:
            if role == "user":
                ids = tokenizer.encode(f"User: {content}\nAssistant: ").ids
                d_x.extend(ids)
                d_y.extend([-100] * len(ids))
            else:
                ids = tokenizer.encode(content).ids + [eos_id]
                d_x.extend(ids)
                d_y.extend(ids)
        if len(d_x) > seq_len:
            d_x = d_x[:seq_len]
            d_y = d_y[:seq_len]
        if not any(v != -100 for v in d_y):
            continue

        if len(cur_x) + len(d_x) > seq_len:
            rem = seq_len - len(cur_x)
            cur_x.extend([pad_id] * rem)
            cur_y.extend([-100] * rem)
            cur_seg.extend([seg_id] * rem)
            packed_x.append(cur_x)
            packed_y.append(cur_y)
            packed_seg.append(cur_seg)
            cur_x, cur_y, cur_seg = [], [], []
            seg_id = 0

        cur_x.extend(d_x)
        cur_y.extend(d_y)
        cur_seg.extend([seg_id] * len(d_x))
        seg_id += 1

    if cur_x and any(v != -100 for v in cur_y):
        rem = seq_len - len(cur_x)
        cur_x.extend([pad_id] * rem)
        cur_y.extend([-100] * rem)
        cur_seg.extend([seg_id] * rem)
        packed_x.append(cur_x)
        packed_y.append(cur_y)
        packed_seg.append(cur_seg)

    return (
        torch.tensor(packed_x, dtype=torch.long),
        torch.tensor(packed_y, dtype=torch.long),
        torch.tensor(packed_seg, dtype=torch.long),
    )


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/data": vol})
def run_sft(
    resume: str = "/data/checkpoints/exp4_step3159.pt",
    out_ckpt: str = "/data/checkpoints/exp4_sft2_step1500.pt",
    steps: int = 1500,
    seq_len: int = 2048,
    mb: int = 8,
    ga: int = 4,
    lr: float = 2e-4,
):
    import sys
    sys.path.insert(0, "/root/poc_v3")
    import torch
    from tokenizers import Tokenizer
    from config import poc_modal
    from model import CEDModel

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    cfg = poc_modal()
    cfg.use_grouped_mm = hasattr(torch, "_grouped_mm")
    cfg.use_kda = True

    model = CEDModel(cfg).to(device=device, dtype=torch.bfloat16)
    ckpt = torch.load(resume, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    print(f"[SFT] Loaded weights from {resume}")

    tokenizer = Tokenizer.from_file("/data/tokenizer_49k.json")
    dialogs = load_sft_dialogs()
    px, py, pseg = pack_sft_examples(dialogs, tokenizer, seq_len=seq_len)
    n_seqs = px.size(0)
    print(f"[SFT] Packed {len(dialogs)} dialogs -> {n_seqs} sequences of len {seq_len}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    warmup = max(1, steps // 10)
    t0 = time.perf_counter()
    total_toks = 0

    for step in range(steps):
        if step < warmup:
            lr_mult = (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mult

        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(ga):
            idx = torch.randint(0, n_seqs, (mb,))
            x = px[idx].to(device, non_blocking=True)
            y = py[idx].to(device, non_blocking=True)
            seg = pseg[idx].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, labels=y, seg_ids=seg)
                (loss / ga).backward()
                loss_acc += loss.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_toks += mb * ga * seq_len

        if step % 50 == 0 or step + 1 == steps:
            dt = time.perf_counter() - t0
            print(f"[SFT] step={step}/{steps} loss={loss_acc:.4f} tok/s={total_toks / max(dt, 1e-6):,.0f}")
        if step > 0 and step % 500 == 0:
            mid_path = Path(f"/data/checkpoints/exp4_sft2_step{step}.pt")
            mid_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"exp": "exp4_sft", "step": step, "model": model.state_dict()}, mid_path)
            vol.commit()
            print(f"[SFT] Saved intermediate {mid_path}")

    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"exp": "exp4_sft", "step": steps, "model": model.state_dict()}, out_path)
    vol.commit()
    print(f"[SFT] Saved {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")


@app.local_entrypoint()
def main(
    resume: str = "/data/checkpoints/exp4_step3159.pt",
    out_ckpt: str = "/data/checkpoints/exp4_sft2_step1500.pt",
    steps: int = 1500,
):
    run_sft.remote(resume=resume, out_ckpt=out_ckpt, steps=steps)
