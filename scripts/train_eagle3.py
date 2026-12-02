#!/usr/bin/env python3
"""
Fine-tune an EAGLE-3 speculative drafter (LlamaForCausalLMEagle3) on hidden states
and top-k target distributions dumped by `flashmoe dump-eagle3-data`.

Supports bilingual draft vocabulary expansion (`d2t` + target `lm_head.weight` row init)
and exact Training-Time Test multi-step rollout KL distillation matching FlashInference's
Vulkan EAGLE-3 runtime (`eagle3_gpu.rs`).
"""

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure-Python Safetensors I/O (zero external dependency beyond torch + numpy)
# ---------------------------------------------------------------------------

_ST_DTYPE_FROM_TORCH = {
    torch.float32: ("F32", 4),
    torch.bfloat16: ("BF16", 2),
    torch.float16: ("F16", 2),
    torch.int64: ("I64", 8),
    torch.int32: ("I32", 4),
    torch.bool: ("BOOL", 1),
}


def load_safetensors(path: Path) -> Dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        f.seek(0, os.SEEK_END)
        data_bytes = f.tell() - data_start
        f.seek(data_start)
        raw_buf = f.read(data_bytes)

    out: Dict[str, torch.Tensor] = {}
    mv = memoryview(raw_buf)
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        s, e = meta["data_offsets"]
        chunk = mv[s:e]
        if dtype_str == "BF16":
            arr = np.frombuffer(chunk, dtype=np.uint16).copy()
            t = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        elif dtype_str == "F16":
            arr = np.frombuffer(chunk, dtype=np.float16).copy()
            t = torch.from_numpy(arr).reshape(shape)
        elif dtype_str == "F32":
            arr = np.frombuffer(chunk, dtype=np.float32).copy()
            t = torch.from_numpy(arr).reshape(shape)
        elif dtype_str == "I64":
            arr = np.frombuffer(chunk, dtype=np.int64).copy()
            t = torch.from_numpy(arr).reshape(shape)
        elif dtype_str == "BOOL":
            arr = np.frombuffer(chunk, dtype=np.bool_).copy()
            t = torch.from_numpy(arr).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
        out[name] = t
    return out


def save_safetensors(path: Path, tensors: Dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        st_dtype, _ = _ST_DTYPE_FROM_TORCH[t.dtype]
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.bool:
            raw = t.numpy().astype(np.bool_).tobytes()
        else:
            raw = t.numpy().tobytes()
        pad = (-len(raw)) % 8
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        if pad:
            blobs.append(b"\x00" * pad)
        offset = end + pad

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_hdr = (-len(header_bytes)) % 8
    if pad_hdr:
        header_bytes += b" " * pad_hdr
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------------------
# Dataset Loader (`E3DS0001` from `flashmoe dump-eagle3-data`)
# ---------------------------------------------------------------------------


def load_dumps(dump_dirs: List[Path]):
    seqs = []
    n_embd = n_vocab = top_k = None
    corpus_hist = None
    top1_hist = None
    embed_f16 = None
    lm_head_f16 = None

    for d in dump_dirs:
        ch = np.fromfile(d / "corpus_hist.bin", dtype=np.uint32).astype(np.int64)
        th = np.fromfile(d / "top1_hist.bin", dtype=np.uint32).astype(np.int64)
        corpus_hist = ch if corpus_hist is None else (corpus_hist + ch)
        top1_hist = th if top1_hist is None else (top1_hist + th)

        if embed_f16 is None and (d / "embed_f16.bin").exists():
            # Keep memory-mapped in float16 so RAM overhead is near zero.
            sz = (d / "embed_f16.bin").stat().st_size
            with open(d / "dataset.bin", "rb") as f:
                magic = f.read(8)
                assert magic == b"E3DS0001", f"bad magic: {magic!r}"
                ne, nv, tk = struct.unpack("<III", f.read(12))
            embed_f16 = np.memmap(d / "embed_f16.bin", dtype=np.float16, mode="r", shape=(nv, ne))
            if (d / "lm_head_f16.bin").exists():
                lm_head_f16 = np.memmap(d / "lm_head_f16.bin", dtype=np.float16, mode="r", shape=(nv, ne))

        with open(d / "dataset.bin", "rb") as f:
            magic = f.read(8)
            assert magic == b"E3DS0001", f"bad magic in {d}: {magic!r}"
            ne, nv, tk, l0, l1, l2, n_seqs = struct.unpack("<IIIIIII", f.read(28))
            if n_embd is None:
                n_embd, n_vocab, top_k = ne, nv, tk
            else:
                assert (ne, nv, tk) == (n_embd, n_vocab, top_k)

            for _ in range(n_seqs):
                (L,) = struct.unpack("<I", f.read(4))
                tokens = np.frombuffer(f.read(L * 4), dtype=np.uint32).copy()
                aux_f16 = np.frombuffer(f.read(L * 3 * ne * 2), dtype=np.float16).reshape(L, 3 * ne).copy()
                topk_ids = np.frombuffer(f.read(L * tk * 4), dtype=np.uint32).reshape(L, tk).copy()
                topk_probs = np.frombuffer(f.read(L * tk * 2), dtype=np.float16).reshape(L, tk).copy()
                seqs.append({
                    "tokens": tokens,
                    "aux_f16": aux_f16,
                    "topk_ids": topk_ids,
                    "topk_probs": topk_probs,
                })

    assert embed_f16 is not None, "embed_f16.bin not found in dump_dirs"
    return {
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "top_k": top_k,
        "seqs": seqs,
        "corpus_hist": corpus_hist,
        "top1_hist": top1_hist,
        "embed_f16": embed_f16,
        "lm_head_f16": lm_head_f16,
    }


# ---------------------------------------------------------------------------
# Vocabulary Expansion (`d2t` + `lm_head` Init)
# ---------------------------------------------------------------------------


def build_bilingual_vocab(
    orig_st: Dict[str, torch.Tensor],
    corpus_hist: np.ndarray,
    top1_hist: np.ndarray,
    n_vocab: int,
    target_draft_vocab: int,
    lm_head_f16: np.memmap,
):
    orig_d2t = orig_st["d2t"].numpy().astype(np.int64)
    orig_n = len(orig_d2t)
    orig_target_ids = np.arange(orig_n, dtype=np.int64) + orig_d2t

    if target_draft_vocab < orig_n:
        raise ValueError(f"draft_vocab {target_draft_vocab} < orig {orig_n}")

    in_orig = np.zeros(n_vocab, dtype=bool)
    in_orig[orig_target_ids] = True

    scores = corpus_hist.astype(np.float64) + 2.0 * top1_hist.astype(np.float64)
    scores[in_orig] = -1.0
    extra_needed = target_draft_vocab - orig_n
    if extra_needed > 0:
        cand = np.argsort(-scores, kind="stable")[:extra_needed]
        # Append sorted extra IDs after orig_target_ids so pretrained rows 0..32000 stay aligned.
        cand_sorted = np.sort(cand)
        new_target_ids = np.concatenate([orig_target_ids, cand_sorted])
    else:
        new_target_ids = orig_target_ids

    new_d2t = new_target_ids - np.arange(target_draft_vocab, dtype=np.int64)
    new_t2d = np.zeros(n_vocab, dtype=bool)
    new_t2d[new_target_ids] = True

    target_to_draft = np.full(n_vocab, -1, dtype=np.int64)
    target_to_draft[new_target_ids] = np.arange(target_draft_vocab, dtype=np.int64)

    # Coverage diagnostics
    tot_corpus = max(1, int(corpus_hist.sum()))
    tot_top1 = max(1, int(top1_hist.sum()))
    old_corp_cov = corpus_hist[orig_target_ids].sum() / tot_corpus
    new_corp_cov = corpus_hist[new_target_ids].sum() / tot_corpus
    old_top1_cov = top1_hist[orig_target_ids].sum() / tot_top1
    new_top1_cov = top1_hist[new_target_ids].sum() / tot_top1
    print(
        f"vocab coverage ({orig_n} -> {target_draft_vocab}): "
        f"corpus {old_corp_cov*100:.2f}% -> {new_corp_cov*100:.2f}% | "
        f"top1 {old_top1_cov*100:.2f}% -> {new_top1_cov*100:.2f}%",
        flush=True,
    )

    # Initialize lm_head: existing 32k from orig checkpoint + extra rows projected into
    # SpecForge's rotated latent space via Ridge linear fit R from Ornith output.weight.
    orig_head = orig_st["lm_head.weight"].float()
    if extra_needed > 0:
        assert lm_head_f16 is not None, "lm_head_f16.bin needed to initialize expanded vocab"
        X = torch.from_numpy(lm_head_f16[orig_target_ids].astype(np.float32).copy())
        reg = 1.0 * torch.eye(X.shape[1], dtype=torch.float32)
        R = torch.linalg.solve(X.T @ X + reg, X.T @ orig_head)
        extra_x = torch.from_numpy(lm_head_f16[new_target_ids[orig_n:]].astype(np.float32).copy())
        extra_rows = extra_x @ R
        # Avoid amplifying estimation noise in newly projected rows above pretrained scale.
        raw_scale = (orig_head.norm(dim=-1).mean() / extra_rows.norm(dim=-1).mean().clamp_min(1e-6)).item()
        scale = min(1.0, raw_scale)
        extra_rows = extra_rows * scale
        print(
            f"projected {extra_needed} new lm_head rows via Ridge lstsq (scale={scale:.3f}, raw={raw_scale:.3f})",
            flush=True,
        )
        init_head = torch.cat([orig_head, extra_rows], dim=0)
    else:
        init_head = orig_head.clone()

    return new_target_ids, new_d2t, new_t2d, target_to_draft, init_head


# ---------------------------------------------------------------------------
# Exact EAGLE-3 Model (matches crates/flashmoe-core/src/runtime/eagle3_gpu.rs)
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


def apply_half_split_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [B, 1, T, D/2]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Eagle3DraftModel(nn.Module):
    def __init__(self, cfg: dict, orig_st: Dict[str, torch.Tensor], init_head: torch.Tensor):
        super().__init__()
        self.hidden_size = cfg["hidden_size"]
        self.n_head = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.ffn_size = cfg["intermediate_size"]
        self.draft_vocab = init_head.shape[0]
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 10_000_000.0))

        self.fc = nn.Linear(3 * self.hidden_size, self.hidden_size, bias=False)
        self.input_layernorm = nn.Parameter(orig_st["midlayer.input_layernorm.weight"].float().clone())
        self.hidden_norm = nn.Parameter(orig_st["midlayer.hidden_norm.weight"].float().clone())
        self.q_proj = nn.Linear(2 * self.hidden_size, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(2 * self.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(2 * self.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, self.hidden_size, bias=False)
        self.post_attention_layernorm = nn.Parameter(
            orig_st["midlayer.post_attention_layernorm.weight"].float().clone()
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.ffn_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.ffn_size, bias=False)
        self.down_proj = nn.Linear(self.ffn_size, self.hidden_size, bias=False)
        self.norm = nn.Parameter(orig_st["norm.weight"].float().clone())
        self.lm_head = nn.Linear(self.hidden_size, self.draft_vocab, bias=False)

        with torch.no_grad():
            self.fc.weight.copy_(orig_st["fc.weight"].float())
            self.q_proj.weight.copy_(orig_st["midlayer.self_attn.q_proj.weight"].float())
            self.k_proj.weight.copy_(orig_st["midlayer.self_attn.k_proj.weight"].float())
            self.v_proj.weight.copy_(orig_st["midlayer.self_attn.v_proj.weight"].float())
            self.o_proj.weight.copy_(orig_st["midlayer.self_attn.o_proj.weight"].float())
            self.gate_proj.weight.copy_(orig_st["midlayer.mlp.gate_proj.weight"].float())
            self.up_proj.weight.copy_(orig_st["midlayer.mlp.up_proj.weight"].float())
            self.down_proj.weight.copy_(orig_st["midlayer.mlp.down_proj.weight"].float())
            self.lm_head.weight.copy_(init_head.float())

        half = self.head_dim // 2
        inv_freq = self.rope_theta ** (-torch.arange(0, half, dtype=torch.float32) * 2.0 / self.head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope_cos_sin(self, positions: torch.Tensor):
        # positions: [B, T]
        angles = positions.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def step_layer(
        self,
        e: torch.Tensor,
        h: torch.Tensor,
        positions: torch.Tensor,
        kv_hist: List[Tuple[torch.Tensor, torch.Tensor]],
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, W, _ = h.shape
        en = rms_norm(e, self.input_layernorm, self.eps)
        hn = rms_norm(h, self.hidden_norm, self.eps)
        x = torch.cat([en, hn], dim=-1)

        q = self.q_proj(x).view(B, W, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, W, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, W, self.n_kv, self.head_dim).transpose(1, 2)

        cos, sin = self.rope_cos_sin(positions)
        q = apply_half_split_rope(q, cos, sin)
        k = apply_half_split_rope(k, cos, sin)

        kv_hist.append((k, v))
        if step_idx == 0:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            k_cat = torch.cat([kv[0] for kv in kv_hist], dim=2)
            v_cat = torch.cat([kv[1] for kv in kv_hist], dim=2)
            mask = torch.full((W, (step_idx + 1) * W), float("-inf"), device=q.device, dtype=q.dtype)
            # Step 0 block: causal j <= i
            tril = torch.tril(torch.ones(W, W, device=q.device, dtype=torch.bool))
            mask[:, :W] = mask[:, :W].masked_fill(tril, 0.0)
            # Subsequent rollout blocks: self-only diagonal j == i
            diag = torch.eye(W, device=q.device, dtype=torch.bool)
            for m in range(1, step_idx + 1):
                mask[:, m * W : (m + 1) * W] = mask[:, m * W : (m + 1) * W].masked_fill(diag, 0.0)
            attn = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=mask)

        attn_out = attn.transpose(1, 2).contiguous().view(B, W, self.n_head * self.head_dim)
        # Note: residual adds to `h` (slot 0 in eagle3_gpu.rs `add_norm_attn`), not `e`.
        h_mid = h + self.o_proj(attn_out)
        post = rms_norm(h_mid, self.post_attention_layernorm, self.eps)
        mlp_out = self.down_proj(F.silu(self.gate_proj(post)) * self.up_proj(post))
        h_out = h_mid + mlp_out
        logits = self.lm_head(rms_norm(h_out, self.norm, self.eps))
        return h_out, logits, k, v

    def to_safetensors_dict(self, new_d2t: np.ndarray, new_t2d: np.ndarray) -> Dict[str, torch.Tensor]:
        return {
            "d2t": torch.from_numpy(new_d2t.astype(np.int64)),
            "t2d": torch.from_numpy(new_t2d.astype(np.bool_)),
            "fc.weight": self.fc.weight.data.to(torch.bfloat16),
            "midlayer.input_layernorm.weight": self.input_layernorm.data.to(torch.bfloat16),
            "midlayer.hidden_norm.weight": self.hidden_norm.data.to(torch.bfloat16),
            "midlayer.self_attn.q_proj.weight": self.q_proj.weight.data.to(torch.bfloat16),
            "midlayer.self_attn.k_proj.weight": self.k_proj.weight.data.to(torch.bfloat16),
            "midlayer.self_attn.v_proj.weight": self.v_proj.weight.data.to(torch.bfloat16),
            "midlayer.self_attn.o_proj.weight": self.o_proj.weight.data.to(torch.bfloat16),
            "midlayer.post_attention_layernorm.weight": self.post_attention_layernorm.data.to(torch.bfloat16),
            "midlayer.mlp.gate_proj.weight": self.gate_proj.weight.data.to(torch.bfloat16),
            "midlayer.mlp.up_proj.weight": self.up_proj.weight.data.to(torch.bfloat16),
            "midlayer.mlp.down_proj.weight": self.down_proj.weight.data.to(torch.bfloat16),
            "norm.weight": self.norm.data.to(torch.bfloat16),
            "lm_head.weight": self.lm_head.weight.data.to(torch.bfloat16),
        }


# ---------------------------------------------------------------------------
# Batch Sampling + KL Distillation + Eval
# ---------------------------------------------------------------------------


def map_topk_targets(
    topk_ids: np.ndarray,
    topk_probs: np.ndarray,
    target_to_draft: np.ndarray,
):
    # topk_ids, topk_probs: [B, W, K]
    draft_ids = target_to_draft[topk_ids]  # -1 where unmapped
    valid = draft_ids >= 0
    probs = np.where(valid, topk_probs.astype(np.float32), 0.0)
    top1_valid = valid[..., 0]
    row_sum = probs.sum(axis=-1, keepdims=True)
    probs = np.where(row_sum > 1e-8, probs / np.maximum(row_sum, 1e-8), 0.0)
    safe_ids = np.where(valid, draft_ids, 0)
    return (
        torch.from_numpy(safe_ids),
        torch.from_numpy(probs),
        torch.from_numpy(top1_valid & (row_sum[..., 0] > 1e-8)),
    )


def topk_kl_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_probs: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, float, int]:
    # logits: [B, W, V]
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        return logits.sum() * 0.0, 0.0, 0
    log_p = F.log_softmax(logits.float(), dim=-1)
    gathered_lp = torch.gather(log_p, dim=-1, index=target_ids)
    # Cross-entropy over sparse target distribution: -sum(p_tgt * log p_draft)
    ce = -(target_probs * gathered_lp).sum(dim=-1)
    loss = (ce * mask.float()).sum() / n_valid
    with torch.no_grad():
        pred_top1 = logits.argmax(dim=-1)
        acc = float(((pred_top1 == target_ids[..., 0]) & mask).sum().item())
    return loss, acc, n_valid


def sample_windows(
    seqs: List[dict],
    indices: List[int],
    rng: np.random.Generator,
    batch_size: int,
    window: int,
    rollout_k: int,
    embed_f16: np.memmap,
    target_to_draft: np.ndarray,
):
    valid_pool = [i for i in indices if len(seqs[i]["tokens"]) > rollout_k + 4]
    chosen = rng.choice(valid_pool, size=batch_size, replace=True)
    W = window
    B = batch_size

    tok_win = np.zeros((B, W + rollout_k + 1), dtype=np.int64)
    aux_win = np.zeros((B, W, seqs[0]["aux_f16"].shape[1]), dtype=np.float32)
    pos_win = np.zeros((B, W), dtype=np.int64)
    tk = seqs[0]["topk_ids"].shape[1]
    tgt_ids_steps = [np.zeros((B, W, tk), dtype=np.int64) for _ in range(rollout_k)]
    tgt_probs_steps = [np.zeros((B, W, tk), dtype=np.float32) for _ in range(rollout_k)]
    # Weight/validity mask for positions inside padding if seq shorter than W + rollout_k + 1.
    len_mask = np.zeros((B, W), dtype=bool)

    for b, si in enumerate(chosen):
        seq = seqs[si]
        L = len(seq["tokens"])
        max_usable = L - rollout_k - 1
        if max_usable <= W:
            t0 = 0
            cur_w = max_usable
        else:
            t0 = int(rng.integers(0, max_usable - W + 1))
            cur_w = W
        tok_win[b, : cur_w + rollout_k + 1] = seq["tokens"][t0 : t0 + cur_w + rollout_k + 1]
        aux_win[b, :cur_w] = seq["aux_f16"][t0 : t0 + cur_w].astype(np.float32)
        pos_win[b, :cur_w] = np.arange(t0, t0 + cur_w, dtype=np.int64)
        len_mask[b, :cur_w] = True
        for k in range(rollout_k):
            s = t0 + 1 + k
            tgt_ids_steps[k][b, :cur_w] = seq["topk_ids"][s : s + cur_w]
            tgt_probs_steps[k][b, :cur_w] = seq["topk_probs"][s : s + cur_w].astype(np.float32)

    embeds = torch.from_numpy(embed_f16[tok_win].astype(np.float32).copy())
    aux_t = torch.from_numpy(aux_win)
    pos_t = torch.from_numpy(pos_win)
    len_mask_t = torch.from_numpy(len_mask)

    step_targets = []
    for k in range(rollout_k):
        ids_t, probs_t, m_t = map_topk_targets(tgt_ids_steps[k], tgt_probs_steps[k], target_to_draft)
        step_targets.append((ids_t, probs_t, m_t & len_mask_t))
    return embeds, aux_t, pos_t, step_targets


@torch.no_grad()
def evaluate(
    model: Eagle3DraftModel,
    seqs: List[dict],
    val_indices: List[int],
    embed_f16: np.memmap,
    target_to_draft: np.ndarray,
    rollout_k: int = 2,
    max_seqs: int = 24,
    device: torch.device = torch.device("cpu"),
):
    model.eval()
    tot_loss = 0.0
    tot_hits = [0.0] * rollout_k
    tot_cnts = [0] * rollout_k
    tot_all = [0] * rollout_k
    eval_cnt = 0
    for si in val_indices[:max_seqs]:
        seq = seqs[si]
        L = min(len(seq["tokens"]), 256)
        W = L - rollout_k - 1
        if W < 8:
            continue
        eval_cnt += 1
        toks = seq["tokens"][: L]
        embeds = torch.from_numpy(embed_f16[toks].astype(np.float32).copy()).unsqueeze(0).to(device)
        aux = torch.from_numpy(seq["aux_f16"][:W].astype(np.float32).copy()).unsqueeze(0).to(device)
        pos0 = torch.arange(W, dtype=torch.int64, device=device).unsqueeze(0)
        h = model.fc(aux)
        kv_hist = []
        for k in range(rollout_k):
            e_k = embeds[:, 1 + k : 1 + k + W]
            h, logits, _, _ = model.step_layer(e_k, h, pos0 + k, kv_hist, k)
            ids_t, probs_t, m_t = map_topk_targets(
                seq["topk_ids"][1 + k : 1 + k + W][None, ...],
                seq["topk_probs"][1 + k : 1 + k + W][None, ...],
                target_to_draft,
            )
            loss_k, acc_k, cnt_k = topk_kl_loss(logits, ids_t.to(device), probs_t.to(device), m_t.to(device))
            if k == 0:
                tot_loss += float(loss_k.item())
            tot_hits[k] += acc_k
            tot_cnts[k] += cnt_k
            tot_all[k] += W
    mapped_accs = [100.0 * tot_hits[k] / max(1, tot_cnts[k]) for k in range(rollout_k)]
    uncond_accs = [100.0 * tot_hits[k] / max(1, tot_all[k]) for k in range(rollout_k)]
    return tot_loss / max(1, eval_cnt), mapped_accs, uncond_accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, default=Path("/home/flashback/ai-models/eagle3-qwen35-35b-a3b"))
    ap.add_argument("--dump-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--draft-vocab", type=int, default=49152)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--rollout-k", type=int, default=2)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--lr-fc", type=float, default=2e-4)
    ap.add_argument("--lr-mid", type=float, default=6e-5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    cfg = json.loads((args.base_dir / "config.json").read_text())
    orig_st = load_safetensors(args.base_dir / "model.safetensors")
    data = load_dumps(args.dump_dir)
    seqs = data["seqs"]
    print(f"loaded {len(seqs)} sequences ({sum(len(s['tokens']) for s in seqs)} tokens) on device={device}", flush=True)

    new_target_ids, new_d2t, new_t2d, target_to_draft, init_head = build_bilingual_vocab(
        orig_st,
        data["corpus_hist"],
        data["top1_hist"],
        data["n_vocab"],
        args.draft_vocab,
        data["lm_head_f16"],
    )

    model = Eagle3DraftModel(cfg, orig_st, init_head).to(device)
    n_seqs = len(seqs)
    perm = rng.permutation(n_seqs)
    n_val = max(12, min(24, n_seqs // 10))
    val_idx = perm[:n_val].tolist()
    train_idx = perm[n_val:].tolist()

    val_loss0, val_acc0, val_uacc0 = evaluate(
        model, seqs, val_idx, data["embed_f16"], target_to_draft, rollout_k=args.rollout_k, device=device
    )
    print(
        f"init val: loss0={val_loss0:.4f}, uncond_acc={['%.1f%%' % a for a in val_uacc0]} "
        f"(mapped={['%.1f%%' % a for a in val_acc0]})",
        flush=True,
    )
    if args.eval_only:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(cfg)
    out_cfg["draft_vocab_size"] = args.draft_vocab
    (args.out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2))

    head_params = [model.lm_head.weight, model.norm]
    fc_params = [model.fc.weight]
    mid_params = [
        model.input_layernorm,
        model.hidden_norm,
        model.q_proj.weight,
        model.k_proj.weight,
        model.v_proj.weight,
        model.o_proj.weight,
        model.post_attention_layernorm,
        model.gate_proj.weight,
        model.up_proj.weight,
        model.down_proj.weight,
    ]
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head},
            {"params": fc_params, "lr": args.lr_fc},
            {"params": mid_params, "lr": args.lr_mid},
        ],
        weight_decay=0.01,
    )
    warmup = max(2, min(args.warmup, args.steps // 4))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    step_weights = [1.0, 0.5, 0.25][: args.rollout_k]
    t_start = time.perf_counter()
    best_acc = sum(val_uacc0)
    use_amp = device.type == "cuda"

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        embeds, aux, pos0, step_targets = sample_windows(
            seqs, train_idx, rng, args.batch_size, args.window, args.rollout_k, data["embed_f16"], target_to_draft
        )
        embeds = embeds.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        pos0 = pos0.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = model.fc(aux)
            kv_hist = []
            loss_total = 0.0
            step_accs = []
            for k in range(args.rollout_k):
                e_k = embeds[:, 1 + k : 1 + k + args.window]
                h, logits, _, _ = model.step_layer(e_k, h, pos0 + k, kv_hist, k)
                ids_t, probs_t, m_t = step_targets[k]
                l_k, acc_k, cnt_k = topk_kl_loss(
                    logits, ids_t.to(device), probs_t.to(device), m_t.to(device)
                )
                loss_total = loss_total + step_weights[k] * l_k
                step_accs.append(100.0 * acc_k / max(1, cnt_k))

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 10 == 0 or step == 1:
            el = time.perf_counter() - t_start
            sps = step / max(1e-6, el)
            eta = (args.steps - step) / max(1e-6, sps)
            print(
                f"step {step:3d}/{args.steps} loss={loss_total.item():.4f} "
                f"train_acc={['%.1f%%' % a for a in step_accs]} ({el:.1f}s, {1.0/sps:.2f}s/step, eta {eta:.0f}s)",
                flush=True,
            )

        if step % 40 == 0 or step == args.steps:
            val_loss, val_acc, val_uacc = evaluate(
                model, seqs, val_idx, data["embed_f16"], target_to_draft, rollout_k=args.rollout_k, device=device
            )
            print(
                f"eval@{step}: loss0={val_loss:.4f}, uncond_acc={['%.1f%%' % a for a in val_uacc]} "
                f"(mapped={['%.1f%%' % a for a in val_acc]})",
                flush=True,
            )
            if sum(val_uacc) >= best_acc or step == args.steps:
                best_acc = max(best_acc, sum(val_uacc))
                save_safetensors(args.out_dir / "model.safetensors", model.to_safetensors_dict(new_d2t, new_t2d))
                print(f"saved checkpoint -> {args.out_dir / 'model.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
