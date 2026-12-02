#!/usr/bin/env python3
"""Export a FlashLM / ACED (poc_v3 CEDModel or ACEDv2Model) checkpoint to GGUF v3.

Supports:
  - v1 (`modal`, `tiny`) F32 export (exact reference)
  - v2 (`v2_1b5`, `v2_poc`, `v2_tiny`) F32 or mixed imatrix-IQ4_XS + Q8_0 export
    with optional tokenizer_64k.json embedding into GGUF metadata.
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import (  # noqa: E402
    ModelConfig,
    ModelConfigV2,
    poc_modal,
    poc_tiny,
    v2_1b5,
    v2_poc,
    v2_tiny,
)

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_IQ4_XS = 23

# GGUF metadata value types
T_UINT32 = 4
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9

IQ4NL_TABLE = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def quantize_q8_0(tensor: torch.Tensor) -> bytes:
    """Quantize a tensor (last dim % 32 == 0) to GGML Q8_0 (34 bytes per 32 elems)."""
    t = tensor.detach().to(torch.float32).cpu().contiguous()
    assert t.shape[-1] % 32 == 0, f"Q8_0 requires last dim % 32 == 0, got {t.shape}"
    blocks = t.view(-1, 32)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    chunk = 131072
    for s in range(0, n_blocks, chunk):
        b = blocks[s : s + chunk]
        max_abs = b.abs().amax(dim=1, keepdim=True)
        d = max_abs / 127.0
        d_f16 = d.to(torch.float16)
        inv_d = torch.where(max_abs > 0.0, 127.0 / max_abs.clamp(min=1e-30), 0.0)
        q = (b * inv_d).round().clamp(-127.0, 127.0).to(torch.int8)
        d_u8 = d_f16.numpy().view(np.uint8).reshape(-1, 2)
        q_u8 = q.numpy().view(np.uint8).reshape(-1, 32)
        out[s : s + b.shape[0], 0:2] = d_u8
        out[s : s + b.shape[0], 2:34] = q_u8
    return out.tobytes()


def quantize_iq4xs(tensor: torch.Tensor, imatrix: Optional[torch.Tensor] = None) -> bytes:
    """Quantize a tensor (last dim % 256 == 0) to GGML IQ4_XS (136 bytes per 256 elems).

    Uses the exact 136-byte block layout from crates/flashmoe-core/src/gemv.rs.
    When `imatrix` (E[x^2] per input channel) is provided, refines each 32-element
    sub-block scale via importance-weighted alternating minimization.
    """
    t = tensor.detach().to(torch.float32).cpu().contiguous()
    n_in = t.shape[-1]
    assert n_in % 256 == 0, f"IQ4_XS requires last dim % 256 == 0, got {t.shape}"
    n_sb = n_in // 256
    blocks = t.view(-1, 8, 32)
    n_blocks = blocks.shape[0]

    if imatrix is not None:
        imp = imatrix.detach().to(torch.float32).cpu().contiguous()
        if imp.ndim == 1:
            assert imp.shape[0] == n_in
            imp_blocks = imp.view(1, n_sb, 8, 32).expand(n_blocks // n_sb, n_sb, 8, 32).reshape(n_blocks, 8, 32)
        elif imp.ndim == 2 and t.ndim == 3:
            # Per-expert imatrix: (E, n_in), t is (E, n_out, n_in)
            E, n_out, _ = t.shape
            assert imp.shape == (E, n_in)
            imp_blocks = imp.view(E, 1, n_sb, 8, 32).expand(E, n_out, n_sb, 8, 32).reshape(n_blocks, 8, 32)
        else:
            imp_blocks = imp.expand_as(t).reshape(n_blocks, 8, 32)
        imp_blocks = imp_blocks.clamp(min=1e-8)
    else:
        imp_blocks = None

    iq4nl = torch.tensor(IQ4NL_TABLE, dtype=torch.float32)
    out = np.empty((n_blocks, 136), dtype=np.uint8)
    chunk = 65536
    for s in range(0, n_blocks, chunk):
        b = blocks[s : s + chunk]  # (C, 8, 32)
        min_v = b.amin(dim=-1).clamp(max=0.0)
        max_v = b.amax(dim=-1).clamp(min=0.0)
        dl_req = torch.maximum(-min_v / 127.0, max_v / 113.0)  # (C, 8)

        if imp_blocks is not None:
            w_imp = imp_blocks[s : s + b.shape[0]]  # (C, 8, 32)
            dl = dl_req.clone()
            for _ in range(4):
                inv = torch.where(dl > 1e-12, 1.0 / dl.clamp(min=1e-12), 0.0).unsqueeze(-1)
                x = b * inv
                qi = (x.unsqueeze(-1) - iq4nl).abs().argmin(dim=-1)
                qv = iq4nl[qi]
                num = (w_imp * b * qv).sum(dim=-1)
                den = (w_imp * qv * qv).sum(dim=-1)
                dl = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=0.0), dl)
            dl_req = dl

        max_dl = dl_req.amax(dim=-1, keepdim=True)  # (C, 1)
        d = torch.where(max_dl > 0.0, max_dl / 31.0, 0.0)
        d_f16 = d.to(torch.float16)
        d_act = d_f16.to(torch.float32)  # (C, 1)

        ls_signed = torch.where(
            d_act > 0.0,
            (dl_req / d_act.clamp(min=1e-30)).round().clamp(1.0, 31.0),
            0.0,
        ).to(torch.int32)  # (C, 8)
        ls = ls_signed + 32  # (C, 8)
        dl_act = d_act * ls_signed.to(torch.float32)  # (C, 8)
        inv_dl = torch.where(dl_act > 0.0, 1.0 / dl_act.clamp(min=1e-30), 0.0).unsqueeze(-1)
        x = b * inv_dl  # (C, 8, 32)
        qi = (x.unsqueeze(-1) - iq4nl).abs().argmin(dim=-1).to(torch.uint8)  # (C, 8, 32)

        packed = (qi[:, :, :16] | (qi[:, :, 16:] << 4)).reshape(-1, 128).numpy()
        ls_np = ls.numpy().astype(np.uint16)
        scales_h = np.zeros((b.shape[0],), dtype=np.uint16)
        scales_l = np.zeros((b.shape[0], 4), dtype=np.uint8)
        for ib in range(8):
            scales_l[:, ib // 2] |= ((ls_np[:, ib] & 0x0F).astype(np.uint8)) << (4 * (ib % 2))
            scales_h |= ((ls_np[:, ib] >> 4) & 0x03) << (2 * ib)

        c = b.shape[0]
        out[s : s + c, 0:2] = d_f16.numpy().view(np.uint8).reshape(c, 2)
        out[s : s + c, 2:4] = scales_h.view(np.uint8).reshape(c, 2)
        out[s : s + c, 4:8] = scales_l
        out[s : s + c, 8:136] = packed

    return out.tobytes()


class GgufWriter:
    def __init__(self, path: Path):
        self.path = path
        self.meta: list[tuple[str, int, object]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_u32(self, key: str, value: int) -> None:
        assert 0 <= value < 2**32, key
        self.meta.append((key, T_UINT32, int(value)))

    def add_f32(self, key: str, value: float) -> None:
        self.meta.append((key, T_FLOAT32, float(value)))

    def add_bool(self, key: str, value: bool) -> None:
        self.meta.append((key, T_BOOL, bool(value)))

    def add_str(self, key: str, value: str) -> None:
        self.meta.append((key, T_STRING, value))

    def add_u32_array(self, key: str, values: list[int]) -> None:
        self.meta.append((key, T_ARRAY, (T_UINT32, [int(v) for v in values])))

    def add_str_array(self, key: str, values: list[str]) -> None:
        self.meta.append((key, T_ARRAY, (T_STRING, list(values))))

    def add_tensor(
        self,
        name: str,
        tensor: torch.Tensor,
        ggml_type: int = GGML_TYPE_F32,
        imatrix: Optional[torch.Tensor] = None,
    ) -> None:
        t = tensor.detach().to(torch.float32).cpu().contiguous()
        if t.ndim == 0:
            t = t.reshape(1)
        dims = tuple(reversed(t.shape))
        if ggml_type == GGML_TYPE_F32:
            data = t.numpy().tobytes()
        elif ggml_type == GGML_TYPE_Q8_0:
            data = quantize_q8_0(t)
        elif ggml_type == GGML_TYPE_IQ4_XS:
            data = quantize_iq4xs(t, imatrix=imatrix)
        else:
            raise ValueError(f"unsupported ggml_type {ggml_type}")
        self.tensors.append((name, dims, ggml_type, data))

    def write(self) -> None:
        def w_str(f, s: str) -> None:
            b = s.encode("utf-8")
            f.write(struct.pack("<Q", len(b)))
            f.write(b)

        def align(n: int) -> int:
            return (n + ALIGNMENT - 1) & ~(ALIGNMENT - 1)

        offsets = []
        cur = 0
        for _, _, _, data in self.tensors:
            offsets.append(cur)
            cur = align(cur + len(data))

        with open(self.path, "wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<I", GGUF_VERSION))
            f.write(struct.pack("<Q", len(self.tensors)))
            f.write(struct.pack("<Q", len(self.meta)))

            for key, kind, value in self.meta:
                w_str(f, key)
                f.write(struct.pack("<I", kind))
                if kind == T_UINT32:
                    f.write(struct.pack("<I", value))
                elif kind == T_FLOAT32:
                    f.write(struct.pack("<f", value))
                elif kind == T_BOOL:
                    f.write(struct.pack("<B", 1 if value else 0))
                elif kind == T_STRING:
                    w_str(f, value)
                elif kind == T_ARRAY:
                    elem_kind, items = value
                    f.write(struct.pack("<IQ", elem_kind, len(items)))
                    if elem_kind == T_UINT32:
                        f.write(struct.pack(f"<{len(items)}I", *items))
                    elif elem_kind == T_STRING:
                        for s in items:
                            w_str(f, s)
                    else:
                        raise AssertionError(elem_kind)
                else:
                    raise AssertionError(kind)

            for (name, dims, ggml_type, _), off in zip(self.tensors, offsets):
                w_str(f, name)
                f.write(struct.pack("<I", len(dims)))
                for d in dims:
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<I", ggml_type))
                f.write(struct.pack("<Q", off))

            pos = f.tell()
            f.write(b"\x00" * (align(pos) - pos))
            data_start = f.tell()
            for (_, _, _, data), off in zip(self.tensors, offsets):
                cur_off = f.tell() - data_start
                if cur_off < off:
                    f.write(b"\x00" * (off - cur_off))
                f.write(data)
            pad = align(f.tell()) - f.tell()
            f.write(b"\x00" * pad)


def expect(weights: dict[str, torch.Tensor], name: str, shape: tuple[int, ...]) -> torch.Tensor:
    if name not in weights:
        raise KeyError(f"checkpoint is missing tensor '{name}'")
    t = weights[name]
    if tuple(t.shape) != shape:
        raise ValueError(f"'{name}': expected shape {shape}, got {tuple(t.shape)}")
    return t


def build_map(cfg: ModelConfig, weights: dict[str, torch.Tensor]):
    """Yield (gguf_name, tensor) pairs for the Anzu schema."""
    d = cfg.d_model
    hd = cfg.head_dim
    q_dim = cfg.n_heads * hd
    kv_dim = cfg.n_kv_heads * hd

    yield "token_embd.weight", expect(weights, "embed.weight", (cfg.vocab_size, d))
    yield "output.weight", expect(weights, "lm_head.weight", (cfg.vocab_size, d))
    yield "enc_norm.weight", expect(weights, "enc_norm.weight", (d,))
    yield "dec_norm.weight", expect(weights, "dec_norm.weight", (d,))
    yield "kv_low_proj.weight", expect(weights, "kv_low_proj.weight", (2 * cfg.kv_low_dim, d))
    yield "kv_high_proj.weight", expect(weights, "kv_high_proj.weight", (2 * cfg.kv_high_dim, d))

    for i in range(cfg.enc_layers):
        src = f"enc_layers.{i}"
        dst = f"enc.{i}"
        yield f"{dst}.attn_norm.weight", expect(weights, f"{src}.n1.weight", (d,))
        yield f"{dst}.ffn_norm.weight", expect(weights, f"{src}.n2.weight", (d,))
        yield f"{dst}.ffn_gate_up.weight", expect(weights, f"{src}.ffn.w_gate_up.weight", (2 * cfg.enc_ffn, d))
        yield f"{dst}.ffn_down.weight", expect(weights, f"{src}.ffn.w_down.weight", (d, cfg.enc_ffn))

        is_kda = cfg.use_kda and (i % 4) != 3
        if is_kda:
            for proj in ("q", "k", "v", "g", "o"):
                yield f"{dst}.kda_{proj}.weight", expect(weights, f"{src}.attn.{proj}_proj.weight", (q_dim, d))
            yield f"{dst}.kda_beta.weight", expect(weights, f"{src}.attn.beta_proj.weight", (cfg.n_heads, d))
            yield f"{dst}.kda_a_log", expect(weights, f"{src}.attn.a_log", (q_dim,))
            yield f"{dst}.kda_dt_bias", expect(weights, f"{src}.attn.dt_bias", (q_dim,))
            yield f"{dst}.kda_q_norm.weight", expect(weights, f"{src}.attn.q_norm.weight", (hd,))
            yield f"{dst}.kda_k_norm.weight", expect(weights, f"{src}.attn.k_norm.weight", (hd,))
        else:
            for proj in ("q", "k", "v", "o", "g"):
                out_dim = kv_dim if proj in ("k", "v") else q_dim
                yield f"{dst}.attn_{proj}.weight", expect(weights, f"{src}.attn.{proj}_proj.weight", (out_dim, d))
            yield f"{dst}.attn_q_norm.weight", expect(weights, f"{src}.attn.q_norm.weight", (hd,))
            yield f"{dst}.attn_k_norm.weight", expect(weights, f"{src}.attn.k_norm.weight", (hd,))

    for i in range(cfg.dec_layers):
        src = f"dec_layers.{i}"
        dst = f"dec.{i}"
        yield f"{dst}.attn_norm.weight", expect(weights, f"{src}.n1.weight", (d,))
        yield f"{dst}.ffn_norm.weight", expect(weights, f"{src}.n2.weight", (d,))
        yield f"{dst}.ffn_gate_inp.weight", expect(weights, f"{src}.moe.router.weight", (cfg.n_experts, d))
        yield f"{dst}.ffn_gate_up_shexp.weight", expect(weights, f"{src}.moe.shared.w_gate_up.weight", (2 * cfg.shared_ffn, d))
        yield f"{dst}.ffn_down_shexp.weight", expect(weights, f"{src}.moe.shared.w_down.weight", (d, cfg.shared_ffn))
        # PoC packs experts as [E, in, out]; GGUF linear wants [out, in, E]
        yield f"{dst}.ffn_gate_up_exps.weight", expect(weights, f"{src}.moe.w_gate_up", (cfg.n_experts, d, 2 * cfg.exp_ffn)).transpose(1, 2).contiguous()
        yield f"{dst}.ffn_down_exps.weight", expect(weights, f"{src}.moe.w_down", (cfg.n_experts, cfg.exp_ffn, d)).transpose(1, 2).contiguous()
        yield f"{dst}.ffn_exp_bias", expect(weights, f"{src}.moe.expert_bias", (cfg.n_experts,))

        if (i % 2) == 1:
            # Global cross-attention layer
            yield f"{dst}.cross_q.weight", expect(weights, f"{src}.mixer.q_proj.weight", (q_dim, d))
            yield f"{dst}.cross_g.weight", expect(weights, f"{src}.mixer.g_proj.weight", (q_dim, d))
            yield f"{dst}.cross_o.weight", expect(weights, f"{src}.mixer.o_proj.weight", (d, q_dim))
            yield f"{dst}.cross_q_norm.weight", expect(weights, f"{src}.mixer.q_norm.weight", (hd,))
        else:
            for proj in ("q", "k", "v", "o", "g"):
                out_dim = kv_dim if proj in ("k", "v") else q_dim
                yield f"{dst}.attn_{proj}.weight", expect(weights, f"{src}.mixer.{proj}_proj.weight", (out_dim, d))
            yield f"{dst}.attn_q_norm.weight", expect(weights, f"{src}.mixer.q_norm.weight", (hd,))
            yield f"{dst}.attn_k_norm.weight", expect(weights, f"{src}.mixer.k_norm.weight", (hd,))


def build_map_v2(cfg: ModelConfigV2, weights: dict[str, torch.Tensor]):
    """Yield (gguf_name, tensor) pairs for ACEDv2Model."""
    d = cfg.d_model
    hd = cfg.head_dim
    q_dim = cfg.n_heads * hd
    kv_dim = cfg.n_kv_heads * hd
    kda_dim = cfg.kda_heads * cfg.kda_head_dim

    yield "token_embd.weight", expect(weights, "embed.weight", (cfg.vocab_size, d))
    yield "output.weight", expect(weights, "lm_head.weight", (cfg.vocab_size, d))
    yield "enc_norm.weight", expect(weights, "enc_norm.weight", (d,))
    yield "dec_norm.weight", expect(weights, "dec_norm.weight", (d,))
    yield "kv_global_proj.weight", expect(weights, "kv_global_proj.weight", (2 * cfg.kv_global_dim, d))

    if cfg.use_residual_bridge:
        yield "bridge_proj.weight", expect(weights, "bridge_proj.weight", (d, d))
        yield "emb_norm.weight", expect(weights, "emb_norm.weight", (d,))
        yield "bridge_emb_alpha", expect(weights, "bridge_emb_alpha", ()).reshape(1)

    for i in range(cfg.enc_layers):
        src = f"enc_layers.{i}"
        dst = f"enc.{i}"
        yield f"{dst}.attn_norm.weight", expect(weights, f"{src}.n1.weight", (d,))
        yield f"{dst}.ffn_norm.weight", expect(weights, f"{src}.n2.weight", (d,))
        yield f"{dst}.ffn_gate_up.weight", expect(weights, f"{src}.ffn.w_gate_up.weight", (2 * cfg.enc_ffn, d))
        yield f"{dst}.ffn_down.weight", expect(weights, f"{src}.ffn.w_down.weight", (d, cfg.enc_ffn))

        is_kda = cfg.use_kda and ((i % 4) != 3) and (i != cfg.enc_layers - 1)
        if is_kda:
            for proj in ("q", "k", "v", "g", "o"):
                out_d = d if proj == "o" else kda_dim
                in_d = kda_dim if proj == "o" else d
                yield f"{dst}.kda_{proj}.weight", expect(weights, f"{src}.attn.{proj}_proj.weight", (out_d, in_d))
            yield f"{dst}.kda_beta.weight", expect(weights, f"{src}.attn.beta_proj.weight", (cfg.kda_heads, d))
            yield f"{dst}.kda_a_log", expect(weights, f"{src}.attn.a_log", (kda_dim,))
            yield f"{dst}.kda_dt_bias", expect(weights, f"{src}.attn.dt_bias", (kda_dim,))
            if cfg.use_kda_conv4:
                yield f"{dst}.kda_qkv_conv.weight", expect(weights, f"{src}.attn.qkv_conv.weight", (3 * kda_dim, 1, 4))
            if cfg.use_kda_out_gate:
                yield f"{dst}.kda_out_gate.weight", expect(weights, f"{src}.attn.out_gate_proj.weight", (kda_dim, d))
        else:
            for proj in ("q", "k", "v", "o", "g"):
                out_dim = kv_dim if proj in ("k", "v") else (d if proj == "o" else q_dim)
                in_dim = q_dim if proj == "o" else d
                yield f"{dst}.attn_{proj}.weight", expect(weights, f"{src}.attn.{proj}_proj.weight", (out_dim, in_dim))
            yield f"{dst}.attn_q_norm.weight", expect(weights, f"{src}.attn.q_norm.weight", (hd,))
            yield f"{dst}.attn_k_norm.weight", expect(weights, f"{src}.attn.k_norm.weight", (hd,))

    swa_set = set(cfg.dec_swa_layers)
    for i in range(cfg.dec_layers):
        src = f"dec_layers.{i}"
        dst = f"dec.{i}"
        yield f"{dst}.attn_norm.weight", expect(weights, f"{src}.n1.weight", (d,))
        yield f"{dst}.ffn_norm.weight", expect(weights, f"{src}.n2.weight", (d,))
        yield f"{dst}.ffn_gate_inp.weight", expect(weights, f"{src}.moe.router.weight", (cfg.n_experts, d))
        yield f"{dst}.ffn_gate_up_shexp.weight", expect(weights, f"{src}.moe.shared.w_gate_up.weight", (2 * cfg.shared_ffn, d))
        yield f"{dst}.ffn_down_shexp.weight", expect(weights, f"{src}.moe.shared.w_down.weight", (d, cfg.shared_ffn))
        yield f"{dst}.ffn_gate_inp_shexp.weight", expect(weights, f"{src}.moe.shared_gate.weight", (1, d))
        # PoC packs experts as [E, in, out]; GGUF linear wants [out, in, E] (torch [E, out, in])
        yield f"{dst}.ffn_gate_up_exps.weight", expect(weights, f"{src}.moe.w_gate_up", (cfg.n_experts, d, 2 * cfg.exp_ffn)).transpose(1, 2).contiguous()
        yield f"{dst}.ffn_down_exps.weight", expect(weights, f"{src}.moe.w_down", (cfg.n_experts, cfg.exp_ffn, d)).transpose(1, 2).contiguous()
        yield f"{dst}.ffn_exp_bias", expect(weights, f"{src}.moe.expert_bias", (cfg.n_experts,))

        if i in swa_set:
            for proj in ("q", "k", "v", "o", "g"):
                out_dim = kv_dim if proj in ("k", "v") else (d if proj == "o" else q_dim)
                in_dim = q_dim if proj == "o" else d
                yield f"{dst}.attn_{proj}.weight", expect(weights, f"{src}.mixer.{proj}_proj.weight", (out_dim, in_dim))
            yield f"{dst}.attn_q_norm.weight", expect(weights, f"{src}.mixer.q_norm.weight", (hd,))
            yield f"{dst}.attn_k_norm.weight", expect(weights, f"{src}.mixer.k_norm.weight", (hd,))
        else:
            yield f"{dst}.cross_q.weight", expect(weights, f"{src}.mixer.q_proj.weight", (q_dim, d))
            yield f"{dst}.cross_g.weight", expect(weights, f"{src}.mixer.g_proj.weight", (q_dim, d))
            yield f"{dst}.cross_o.weight", expect(weights, f"{src}.mixer.o_proj.weight", (d, q_dim))
            yield f"{dst}.cross_q_norm.weight", expect(weights, f"{src}.mixer.q_norm.weight", (hd,))
            if cfg.use_cross_k_norm:
                yield f"{dst}.cross_k_norm.weight", expect(weights, f"{src}.mixer.k_norm.weight", (hd,))
            if cfg.use_null_sink:
                yield f"{dst}.cross_null_sink", expect(weights, f"{src}.mixer.null_sink", (cfg.n_heads,))


def add_tokenizer_meta(w: GgufWriter, tok_path: Path, vocab_size: int) -> None:
    """Embed HuggingFace tokenizer.json (GPT-2 BPE) into GGUF tokenizer.ggml.* metadata."""
    with open(tok_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    vocab_dict: dict[str, int] = tok_data["model"]["vocab"]
    tokens = [""] * vocab_size
    for text, idx in vocab_dict.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = text

    token_type = [1] * vocab_size  # 1 = normal
    for item in tok_data.get("added_tokens", []):
        idx = int(item["id"])
        if 0 <= idx < vocab_size:
            tokens[idx] = item["content"]
            if item.get("special", False):
                token_type[idx] = 3  # 3 = control / special

    raw_merges = tok_data["model"].get("merges", [])
    merges = [" ".join(m) if isinstance(m, (list, tuple)) else str(m) for m in raw_merges]

    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_u32_array("tokenizer.ggml.token_type", token_type)
    w.add_str_array("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.bos_token_id", 0)
    w.add_u32("tokenizer.ggml.eos_token_id", 0)
    w.add_u32("tokenizer.ggml.padding_token_id", 1)


DEFAULT_CALIB_PROMPTS = [
    # English reasoning & technical
    (
        "Explain how a mixture-of-experts transformer routes tokens to experts, why load balancing "
        "matters during pretraining, and how auxiliary-loss-free bias updates prevent router collapse "
        "without distorting the cross-entropy objective. Include the exact math for top-k gating."
    ),
    # Russian prose & technical
    (
        "Объясни подробно, как работает механизм внимания с группировкой запросов (GQA) и почему "
        "квантование весов в формат IQ4_XS с матрицей важности (imatrix) сохраняет качество модели "
        "лучше, чем обычное равномерное квантование по блокам. Приведи краткий пример."
    ),
    # Code (Python + Rust)
    (
        "```python\n"
        "def quantize_block(w: np.ndarray, imp: np.ndarray) -> tuple[float, np.ndarray]:\n"
        "    dl = max(-w.min() / 127.0, w.max() / 113.0)\n"
        "    for _ in range(4):\n"
        "        q = np.argmin(np.abs(w[:, None] / max(dl, 1e-12) - IQ4NL[None, :]), axis=-1)\n"
        "        qv = IQ4NL[q]\n"
        "        dl = float((imp * w * qv).sum() / max((imp * qv * qv).sum(), 1e-12))\n"
        "    return dl, q\n"
        "```\n"
        "```rust\n"
        "pub fn dequant_iq4xs(block: &[u8; 136], out: &mut [f32; 256]) {\n"
        "    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();\n"
        "    for ib in 0..8 { /* ... */ }\n"
        "}\n"
        "```"
    ),
    # ChatML multi-turn EN + RU + tool-like structure
    (
        "<|im_start|>system\nYou are FlashLM, a concise bilingual assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite a short SQL query to find the top 5 customers by revenue in 2025, "
        "и переведи объяснение на русский.<|im_end|>\n"
        "<|im_start|>assistant\n<|think|>Let's group orders by customer_id, filter by year 2025, "
        "and order descending by SUM(amount).<|/think|>"
        "```sql\nSELECT customer_id, SUM(amount) AS total_revenue\nFROM orders\n"
        "WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01'\n"
        "GROUP BY customer_id\nORDER BY total_revenue DESC\nLIMIT 5;\n```\n"
        "Этот запрос суммирует заказы за 2025 год по каждому клиенту и возвращает 5 лидеров по выручке.<|im_end|>"
    ),
    # English math & science
    (
        "Given a discrete-time linear recurrence h_t = alpha_t * h_{t-1} + beta_t * (k_t^T v_t), "
        "derive the chunked parallel scan form for sequence length T=4096 with chunk size C=64, "
        "and analyze the memory bandwidth vs FLOP tradeoff on modern GPUs."
    ),
    # Russian ChatML
    (
        "<|im_start|>user\nНапиши функцию на Python для бинарного поиска с обработкой граничных случаев.<|im_end|>\n"
        "<|im_start|>assistant\n```python\ndef binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n```\n<|im_end|>"
    ),
]


def collect_imatrix(
    cfg: ModelConfigV2,
    weights: dict[str, torch.Tensor],
    tok_path: Path,
) -> dict[str, torch.Tensor]:
    """Run a CPU calibration pass on ACEDv2Model to collect per-input-channel E[x^2]."""
    from tokenizers import Tokenizer  # type: ignore
    from model_v2 import ACEDv2Model, AuxLossFreeMoEV2  # noqa: E402

    t0 = time.time()
    cal_cfg = ModelConfigV2(**{**cfg.__dict__, "use_grouped_mm": False})
    model = ACEDv2Model(cal_cfg)
    model.load_state_dict(weights, strict=True)
    model.to(dtype=torch.bfloat16)
    model.eval()

    # Map nn.Linear module -> GGUF tensor name
    mod_to_gguf: dict[nn.Module, str] = {}
    mod_to_gguf[model.kv_global_proj] = "kv_global_proj.weight"
    if model.bridge_proj is not None:
        mod_to_gguf[model.bridge_proj] = "bridge_proj.weight"
    for i, layer in enumerate(model.enc_layers):
        dst = f"enc.{i}"
        mod_to_gguf[layer.ffn.w_gate_up] = f"{dst}.ffn_gate_up.weight"
        mod_to_gguf[layer.ffn.w_down] = f"{dst}.ffn_down.weight"
        if layer.use_kda:
            for proj in ("q", "k", "v", "g", "o"):
                mod_to_gguf[getattr(layer.attn, f"{proj}_proj")] = f"{dst}.kda_{proj}.weight"
            if cal_cfg.use_kda_out_gate:
                mod_to_gguf[layer.attn.out_gate_proj] = f"{dst}.kda_out_gate.weight"
        else:
            for proj in ("q", "k", "v", "o", "g"):
                mod_to_gguf[getattr(layer.attn, f"{proj}_proj")] = f"{dst}.attn_{proj}.weight"
    for i, layer in enumerate(model.dec_layers):
        dst = f"dec.{i}"
        mod_to_gguf[layer.moe.shared.w_gate_up] = f"{dst}.ffn_gate_up_shexp.weight"
        mod_to_gguf[layer.moe.shared.w_down] = f"{dst}.ffn_down_shexp.weight"
        if layer.is_self_swa:
            for proj in ("q", "k", "v", "o", "g"):
                mod_to_gguf[getattr(layer.mixer, f"{proj}_proj")] = f"{dst}.attn_{proj}.weight"
        else:
            for proj in ("q", "g", "o"):
                mod_to_gguf[getattr(layer.mixer, f"{proj}_proj")] = f"{dst}.cross_{proj}.weight"

    acc_sum: dict[str, torch.Tensor] = {}
    acc_cnt: dict[str, torch.Tensor] = {}
    hooks = []

    def make_linear_hook(gname: str):
        def hook(_mod, inputs):
            x = inputs[0].detach().to(torch.float32)
            x2 = (x * x).reshape(-1, x.shape[-1])
            s = x2.sum(dim=0)
            c = torch.tensor(float(x2.shape[0]), dtype=torch.float32)
            if gname not in acc_sum:
                acc_sum[gname] = s
                acc_cnt[gname] = c
            else:
                acc_sum[gname] += s
                acc_cnt[gname] += c

        return hook

    for mod, gname in mod_to_gguf.items():
        hooks.append(mod.register_forward_pre_hook(make_linear_hook(gname)))

    def make_moe_hook(layer_idx: int):
        gu_name = f"dec.{layer_idx}.ffn_gate_up_exps.weight"
        dn_name = f"dec.{layer_idx}.ffn_down_exps.weight"

        def hook(mod: AuxLossFreeMoEV2, inputs, _out):
            x = inputs[0].detach()
            x_flat = x.reshape(-1, x.shape[-1])
            with torch.no_grad():
                logits = mod.router(x_flat) + mod.expert_bias.to(x_flat.dtype)
                topk_idx = logits.topk(mod.top_k, dim=-1).indices
                if gu_name not in acc_sum:
                    acc_sum[gu_name] = torch.zeros((mod.n_experts, cal_cfg.d_model), dtype=torch.float32)
                    acc_cnt[gu_name] = torch.zeros((mod.n_experts, 1), dtype=torch.float32)
                    acc_sum[dn_name] = torch.zeros((mod.n_experts, cal_cfg.exp_ffn), dtype=torch.float32)
                    acc_cnt[dn_name] = torch.zeros((mod.n_experts, 1), dtype=torch.float32)
                for e in range(mod.n_experts):
                    mask = topk_idx == e
                    if not mask.any():
                        continue
                    tok_idx, _ = torch.where(mask)
                    xe = x_flat[tok_idx]
                    xe_f = xe.to(torch.float32)
                    acc_sum[gu_name][e] += (xe_f * xe_f).sum(dim=0)
                    acc_cnt[gu_name][e, 0] += float(xe_f.shape[0])
                    gu = xe @ mod.w_gate_up[e]
                    g, u = gu.chunk(2, dim=-1)
                    act = (F.silu(g) * u).to(torch.float32)
                    acc_sum[dn_name][e] += (act * act).sum(dim=0)
                    acc_cnt[dn_name][e, 0] += float(act.shape[0])

        return hook

    for i, layer in enumerate(model.dec_layers):
        hooks.append(layer.moe.register_forward_hook(make_moe_hook(i)))

    tokenizer = Tokenizer.from_file(str(tok_path))
    total_tokens = 0
    with torch.inference_mode():
        for idx, prompt in enumerate(DEFAULT_CALIB_PROMPTS):
            ids = tokenizer.encode(prompt).ids
            if len(ids) < 16:
                continue
            inp = torch.tensor([ids], dtype=torch.long)
            total_tokens += len(ids)
            model(input_ids=inp, return_hidden=True)
            print(f"  calib prompt {idx + 1}/{len(DEFAULT_CALIB_PROMPTS)}: {len(ids)} tokens", flush=True)

    for h in hooks:
        h.remove()

    imatrix: dict[str, torch.Tensor] = {}
    for gname, s in acc_sum.items():
        c = acc_cnt[gname]
        if s.ndim == 2:
            # For any expert with 0 tokens, fall back to mean over active experts
            active = (c.squeeze(-1) > 0)
            imp = torch.where(c > 0, s / c.clamp(min=1.0), 0.0)
            if active.any() and not active.all():
                mean_imp = imp[active].mean(dim=0, keepdim=True)
                imp = torch.where(c > 0, imp, mean_imp)
            elif not active.any():
                imp = torch.ones_like(s)
            imatrix[gname] = imp.clamp(min=1e-8)
        else:
            imatrix[gname] = (s / c.clamp(min=1.0)).clamp(min=1e-8)

    print(
        f"  imatrix calibration done: {total_tokens} tokens, {len(imatrix)} tensors in {time.time() - t0:.1f}s",
        flush=True,
    )
    return imatrix


def choose_ggml_type_v2(name: str, tensor: torch.Tensor, quant: str) -> int:
    """Select GGML type for a v2 tensor."""
    if quant == "f32" or tensor.ndim < 2:
        return GGML_TYPE_F32
    n_in = tensor.shape[-1]
    keep_q8 = (
        name == "token_embd.weight"
        or name == "output.weight"
        or name == "kv_global_proj.weight"
        or name == "bridge_proj.weight"
        or name.endswith(".ffn_gate_inp.weight")
        or name.endswith(".ffn_gate_inp_shexp.weight")
        or name.endswith(".kda_beta.weight")
    )
    if quant == "iq4_xs":
        if not keep_q8 and n_in % 256 == 0:
            return GGML_TYPE_IQ4_XS
        if n_in % 32 == 0:
            return GGML_TYPE_Q8_0
        return GGML_TYPE_F32
    if quant == "q8_0":
        return GGML_TYPE_Q8_0 if n_in % 32 == 0 else GGML_TYPE_F32
    raise ValueError(f"unknown quant mode: {quant}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", choices=("modal", "tiny", "v2_1b5", "v2_poc", "v2_tiny"), default="modal")
    ap.add_argument("--kda", action="store_true", help="export with KDA encoder layers (v1 Exp 3/4)")
    ap.add_argument("--tokenizer", type=Path, default=None, help="path to tokenizer.json to embed in GGUF")
    ap.add_argument("--quant", choices=("f32", "q8_0", "iq4_xs"), default="f32")
    ap.add_argument("--imatrix", action="store_true", help="run calibration pass for imatrix-weighted IQ4_XS")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    is_v2 = args.config.startswith("v2_")
    if args.config == "modal":
        cfg = poc_modal()
        cfg.use_kda = args.kda
    elif args.config == "tiny":
        cfg = poc_tiny()
        cfg.use_kda = args.kda
    elif args.config == "v2_1b5":
        cfg = v2_1b5()
    elif args.config == "v2_poc":
        cfg = v2_poc()
    else:
        cfg = v2_tiny()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        weights = ckpt["model"]
        step = ckpt.get("step", "?")
        val_loss = ckpt.get("val_loss", ckpt.get("val_ce", float("nan")))
    else:
        weights = ckpt
        step = "?"
        val_loss = float("nan")

    default_names = {
        "modal": "FlashLM-PoC-620M",
        "tiny": "FlashLM-PoC-tiny",
        "v2_1b5": "FlashLM-1.5B-A0.3B",
        "v2_poc": "FlashLM-v2-PoC-620M",
        "v2_tiny": "FlashLM-v2-tiny",
    }
    name = args.name or default_names[args.config]
    w = GgufWriter(args.out)
    w.add_str("general.architecture", "aced")
    w.add_str("general.name", name)

    if is_v2:
        assert isinstance(cfg, ModelConfigV2)
        w.add_u32("aced.version", 2)
        w.add_u32("aced.vocab_size", cfg.vocab_size)
        w.add_u32("aced.embedding_length", cfg.d_model)
        w.add_u32("aced.attention.head_count", cfg.n_heads)
        w.add_u32("aced.attention.head_count_kv", cfg.n_kv_heads)
        w.add_u32("aced.attention.key_length", cfg.head_dim)
        w.add_u32("aced.kda.head_count", cfg.kda_heads)
        w.add_u32("aced.kda.key_length", cfg.kda_head_dim)
        w.add_u32("aced.encoder.block_count", cfg.enc_layers)
        w.add_u32("aced.encoder.feed_forward_length", cfg.enc_ffn)
        w.add_u32("aced.encoder.kda_period", 4)
        w.add_u32("aced.decoder.block_count", cfg.dec_layers)
        w.add_u32_array("aced.decoder.swa_layers", list(cfg.dec_swa_layers))
        w.add_u32("aced.expert_count", cfg.n_experts)
        w.add_u32("aced.expert_used_count", cfg.top_k)
        w.add_u32("aced.expert_feed_forward_length", cfg.exp_ffn)
        w.add_u32("aced.expert_shared_feed_forward_length", cfg.shared_ffn)
        w.add_u32("aced.global_kv.dim", cfg.kv_global_dim)
        w.add_u32("aced.global_kv.heads", cfg.kv_global_heads)
        w.add_u32("aced.global_kv.nope_heads", cfg.kv_global_nope_heads)
        w.add_u32("aced.attention.sliding_window", cfg.swa_window)
        w.add_u32("aced.context_length", 131072 if cfg.rope_theta >= 1_000_000.0 else cfg.train_seq_len)
        w.add_f32("aced.rope.freq_base", cfg.rope_theta)
        w.add_u32_array("aced.rope.imrope_sections", list(cfg.imrope_sections))
        w.add_f32("aced.attention.layer_norm_rms_epsilon", 1e-6)
        w.add_bool("aced.use_kda", cfg.use_kda)
        w.add_bool("aced.use_kda_conv4", cfg.use_kda_conv4)
        w.add_bool("aced.use_kda_out_gate", cfg.use_kda_out_gate)
        w.add_bool("aced.use_residual_bridge", cfg.use_residual_bridge)
        w.add_bool("aced.use_causal_le_cross", cfg.use_causal_le_cross)
        w.add_bool("aced.use_cross_k_norm", cfg.use_cross_k_norm)
        w.add_bool("aced.use_null_sink", cfg.use_null_sink)
        w.add_bool("aced.use_log_n", cfg.use_log_n)
        w.add_u32("aced.source_step", int(step) if str(step).isdigit() else 0)
    else:
        assert isinstance(cfg, ModelConfig)
        w.add_u32("aced.vocab_size", cfg.vocab_size)
        w.add_u32("aced.embedding_length", cfg.d_model)
        w.add_u32("aced.attention.head_count", cfg.n_heads)
        w.add_u32("aced.attention.head_count_kv", cfg.n_kv_heads)
        w.add_u32("aced.attention.key_length", cfg.head_dim)
        w.add_u32("aced.encoder.block_count", cfg.enc_layers)
        w.add_u32("aced.encoder.feed_forward_length", cfg.enc_ffn)
        w.add_u32("aced.encoder.kda_period", 4)
        w.add_u32("aced.decoder.block_count", cfg.dec_layers)
        w.add_u32("aced.decoder.cross_high_start", cfg.dec_layers // 3)
        w.add_u32("aced.decoder.cross_high_end", cfg.dec_layers - 3)
        w.add_u32("aced.expert_count", cfg.n_experts)
        w.add_u32("aced.expert_used_count", cfg.top_k)
        w.add_u32("aced.expert_feed_forward_length", cfg.exp_ffn)
        w.add_u32("aced.expert_shared_feed_forward_length", cfg.shared_ffn)
        w.add_u32("aced.global_kv.low_dim", cfg.kv_low_dim)
        w.add_u32("aced.global_kv.high_dim", cfg.kv_high_dim)
        w.add_u32("aced.global_kv.low_layer", cfg.kv_low_layer)
        w.add_u32("aced.attention.sliding_window", cfg.swa_window)
        w.add_u32("aced.context_length", 4096)
        w.add_f32("aced.rope.freq_base", 10_000_000.0)
        w.add_f32("aced.attention.layer_norm_rms_epsilon", 1e-6)
        w.add_f32("aced.aux_enc_weight", cfg.aux_enc_weight)
        w.add_f32("aced.expert_bias_lr", cfg.aux_bias_lr)
        w.add_bool("aced.use_kda", cfg.use_kda)
        w.add_bool("aced.use_kv_ste", cfg.use_kv_ste)
        w.add_u32("aced.source_step", int(step) if str(step).isdigit() else 0)

    if args.tokenizer is not None:
        add_tokenizer_meta(w, args.tokenizer, cfg.vocab_size)

    imatrix: dict[str, torch.Tensor] = {}
    if is_v2 and args.imatrix and args.quant == "iq4_xs":
        if args.tokenizer is None:
            raise ValueError("--imatrix requires --tokenizer")
        print("Running imatrix calibration pass...", flush=True)
        imatrix = collect_imatrix(cfg, weights, args.tokenizer)

    seen = set()
    counts = {GGML_TYPE_F32: 0, GGML_TYPE_Q8_0: 0, GGML_TYPE_IQ4_XS: 0}
    mapper = build_map_v2(cfg, weights) if is_v2 else build_map(cfg, weights)
    for tensor_name, tensor in mapper:
        if tensor_name in seen:
            raise ValueError(f"duplicate tensor name '{tensor_name}'")
        seen.add(tensor_name)
        gtype = choose_ggml_type_v2(tensor_name, tensor, args.quant) if is_v2 else GGML_TYPE_F32
        counts[gtype] += 1
        w.add_tensor(tensor_name, tensor, ggml_type=gtype, imatrix=imatrix.get(tensor_name))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    w.write()

    total = sum(int(np.prod(d)) for _, d, _, _ in w.tensors)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e9:.3f} GB, {args.out.stat().st_size} bytes)")
    print(
        f"  tensors: {len(w.tensors)} (IQ4_XS={counts[GGML_TYPE_IQ4_XS]}, Q8_0={counts[GGML_TYPE_Q8_0]}, "
        f"F32={counts[GGML_TYPE_F32]}), params: {total / 1e6:.1f}M, step: {step}, val_loss: {val_loss}"
    )


if __name__ == "__main__":
    main()
