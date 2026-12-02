"""ACED v2 (FlashLM) model implementation.

Incorporates all post-PoC v2 architecture fixes:
- O(1) Encoder (KDA/GDN with conv4, output gate, hd=128, fixed scale & decay + SWA)
- Strict seg_ids/cu_seqlens document isolation & segment-reset 3D IMRoPE
- Causal Residual Bridge (enc_out + normalized embed) & j <= i Global Cross-Attention
- Unified KV_global (IMRoPE + NoPE heads) with k_norm, Log-N scaling, Null-Sink
- Minimal upper Self-SWA decoder topology enabling Suffix-Only Prefill
- Gated compact shared expert, once-per-step clamped AuxLossFree bias, router z-loss
- Native inputs_embeds support for mmproj & zero-overhead CET hook layer
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfigV2


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def fake_quant_sym_ste(x: torch.Tensor, qmax: int, group_size: int = 32) -> torch.Tensor:
    """Per-group symmetric fake quantization with Straight-Through Estimator."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % group_size != 0:
        return x
    xg = x.view(*orig_shape[:-1], d // group_size, group_size)
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    q = torch.clamp(torch.round(xg / scale), -qmax, qmax) * scale
    q = q.view(orig_shape)
    return x + (q - x).detach()


def compute_segment_positions(seg_ids: Optional[torch.Tensor], b: int, t: int, device: torch.device) -> torch.Tensor:
    """Return 0-based token positions within each segment [B, T]."""
    base = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t)
    if seg_ids is None:
        return base
    is_start = torch.zeros_like(seg_ids, dtype=torch.bool)
    is_start[:, 1:] = seg_ids[:, 1:] != seg_ids[:, :-1]
    start_pos = torch.where(is_start, base, torch.zeros_like(base))
    seg_origin = torch.cummax(start_pos, dim=1).values
    return base - seg_origin


def build_imrope_cache(
    pos_ids: torch.Tensor,
    head_dim: int,
    sections: Tuple[int, int, int] = (11, 11, 10),
    theta: float = 10_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 3D Interleaved/Sectioned mRoPE (cos, sin) of shape [B, 1, T, head_dim // 2].

    `pos_ids` may be [B, T] (text: t=h=w=pos) or [B, 3, T] (3D multimodal coordinates).
    """
    half = head_dim // 2
    s_sum = sum(sections)
    if s_sum != half:
        # Scale proportionally if tiny/custom head_dim does not sum to 32
        s0 = max(1, (half * sections[0]) // s_sum)
        s1 = max(1, (half * sections[1]) // s_sum)
        s2 = half - s0 - s1
        sections = (s0, s1, s2)

    if pos_ids.ndim == 2:
        pos_3d = pos_ids.unsqueeze(1).expand(-1, 3, -1).float()
    else:
        pos_3d = pos_ids.float()

    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=pos_3d.device, dtype=torch.float32) / half))
    freqs_list = []
    offset = 0
    for axis, sec in enumerate(sections):
        if sec <= 0:
            continue
        f_sec = pos_3d[:, axis, :, None] * inv_freq[None, None, offset : offset + sec]
        freqs_list.append(f_sec)
        offset += sec
    freqs = torch.cat(freqs_list, dim=-1)  # [B, T, half]
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_heads: Optional[int] = None,
) -> torch.Tensor:
    """Apply rotary embeddings to [B, H, T, D] (or only the first `rot_heads` heads)."""
    if rot_heads is not None and rot_heads < x.shape[1]:
        x_rot = x[:, :rot_heads]
        x_nope = x[:, rot_heads:]
        half = x_rot.shape[-1] // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        c = cos.to(x.dtype)
        s = sin.to(x.dtype)
        rotated = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        return torch.cat([rotated, x_nope], dim=1)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def build_varlen_cu_seqlens(seg_ids: Optional[torch.Tensor], b: int, t: int, device: torch.device) -> torch.Tensor:
    """Build monotonic cu_seqlens over flattened (B * T) batch+segment boundaries."""
    if seg_ids is None:
        return torch.arange(0, (b + 1) * t, step=t, device=device, dtype=torch.int32)
    flat_seg = seg_ids + (torch.arange(b, device=device, dtype=seg_ids.dtype).unsqueeze(1) * (t + 1))
    flat_seg = flat_seg.reshape(-1)
    diff = torch.ones(b * t, device=device, dtype=torch.bool)
    diff[1:] = flat_seg[1:] != flat_seg[:-1]
    starts = torch.nonzero(diff, as_tuple=False).squeeze(-1).to(torch.int32)
    end = torch.tensor([b * t], device=device, dtype=torch.int32)
    return torch.cat([starts, end], dim=0)


def causal_conv4_silu(
    x: torch.Tensor,
    conv: nn.Conv1d,
    seg_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply causal depthwise conv1d(k=4) + SiLU with segment-boundary isolation."""
    # x: [B, T, C]
    b, t, c = x.shape
    xt = x.transpose(1, 2)  # [B, C, T]
    if seg_ids is None:
        # Depthwise conv with left-pad=3, trimmed to T
        y = F.conv1d(F.pad(xt, (3, 0)), conv.weight, conv.bias, groups=c)
        return F.silu(y).transpose(1, 2)

    # Zero out taps from prior segments directly (exact equivalence to per-segment padding)
    w = conv.weight.squeeze(1)  # [C, 4]
    acc = xt * w[:, 3:4]
    for lag in (1, 2, 3):
        shifted = torch.zeros_like(xt)
        same_seg = torch.zeros((b, 1, t), device=x.device, dtype=torch.bool)
        if t > lag:
            shifted[:, :, lag:] = xt[:, :, :-lag]
            same_seg[:, :, lag:] = (seg_ids[:, lag:] == seg_ids[:, :-lag]).unsqueeze(1)
        acc = acc + torch.where(same_seg, shifted, torch.zeros_like(shifted)) * w[:, 3 - lag : 4 - lag]
    if conv.bias is not None:
        acc = acc + conv.bias.view(1, c, 1)
    return F.silu(acc).transpose(1, 2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class KimiDeltaAttentionV2(nn.Module):
    """KDA v2: causal depthwise conv4, unified scale=1/sqrt(hd), hd=128 support, output gate."""

    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.n_heads = cfg.kda_heads
        self.head_dim = cfg.kda_head_dim
        self.kda_dim = self.n_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.decay_max = cfg.kda_decay_max
        self.use_conv4 = cfg.use_kda_conv4
        self.use_out_gate = cfg.use_kda_out_gate

        self.q_proj = nn.Linear(cfg.d_model, self.kda_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.kda_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kda_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, self.kda_dim, bias=False)
        self.beta_proj = nn.Linear(cfg.d_model, self.n_heads, bias=False)
        self.a_log = nn.Parameter(torch.zeros(self.kda_dim))
        self.dt_bias = nn.Parameter(torch.zeros(self.kda_dim))
        if self.use_conv4:
            self.qkv_conv = nn.Conv1d(
                3 * self.kda_dim, 3 * self.kda_dim, kernel_size=4, groups=3 * self.kda_dim, bias=False
            )
        else:
            self.qkv_conv = None
        if self.use_out_gate:
            self.out_gate_proj = nn.Linear(cfg.d_model, self.kda_dim, bias=False)
        else:
            self.out_gate_proj = None
        self.o_proj = nn.Linear(self.kda_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q_raw = self.q_proj(x)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        if self.qkv_conv is not None:
            qkv = causal_conv4_silu(torch.cat([q_raw, k_raw, v_raw], dim=-1), self.qkv_conv, seg_ids=seg_ids)
            q_raw, k_raw, v_raw = qkv.split(self.kda_dim, dim=-1)

        q = F.normalize(q_raw.view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k_raw.view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1).to(x.dtype)
        v = v_raw.view(b, t, self.n_heads, self.head_dim)

        g = -F.softplus(self.g_proj(x).float() + self.dt_bias.float()) * torch.exp(self.a_log.float().clamp(-10.0, 4.0))
        g = g.clamp(min=-15.0, max=self.decay_max).view(b, t, self.n_heads, self.head_dim)
        beta = torch.sigmoid(self.beta_proj(x).float()).to(x.dtype)

        used_cuda_kda = False
        chunk_kda = _get_chunk_kda() if x.is_cuda else None
        if chunk_kda is not None:
            if b == 1 or cu_seqlens is not None:
                cs = cu_seqlens if cu_seqlens is not None else build_varlen_cu_seqlens(seg_ids, b, t, x.device)
                qf = q.reshape(1, b * t, self.n_heads, self.head_dim)
                kf = k.reshape(1, b * t, self.n_heads, self.head_dim)
                vf = v.reshape(1, b * t, self.n_heads, self.head_dim)
                gf = g.reshape(1, b * t, self.n_heads, self.head_dim)
                bf = beta.reshape(1, b * t, self.n_heads)
                out_f, _ = chunk_kda(qf, kf, vf, gf, bf, scale=self.scale, cu_seqlens=cs)
                out = out_f.reshape(b, t, self.kda_dim)
            else:
                out_f, _ = chunk_kda(q, k, v, g, beta, scale=self.scale)
                out = out_f.reshape(b, t, self.kda_dim)
            used_cuda_kda = True

        if not used_cuda_kda:
            # Exact FP32 state recurrence matching chunk_kda (scale = head_dim ** -0.5)
            s = torch.zeros(b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
            outs = []
            decay = torch.exp(g)
            q_f, k_f, v_f, beta_f = q.float(), k.float(), v.float(), beta.float()
            for ti in range(t):
                if seg_ids is not None and ti > 0:
                    reset = (seg_ids[:, ti] != seg_ids[:, ti - 1])[:, None, None, None]
                    s = torch.where(reset, torch.zeros_like(s), s)
                qt = q_f[:, ti] * self.scale
                kt = k_f[:, ti]
                vt = v_f[:, ti]
                bt = beta_f[:, ti].unsqueeze(-1)
                s = s * decay[:, ti].unsqueeze(-1)
                kv_mem = torch.einsum("bhd,bhde->bhe", kt, s)
                delta = (vt - kv_mem) * bt
                s = s + torch.einsum("bhd,bhe->bhde", kt, delta)
                outs.append(torch.einsum("bhd,bhde->bhe", qt, s))
            out = torch.stack(outs, dim=1).reshape(b, t, self.kda_dim).to(x.dtype)

        if self.out_gate_proj is not None:
            out = out * torch.sigmoid(self.out_gate_proj(x))
        return self.o_proj(out)


_CHUNK_KDA = None
_CHUNK_KDA_TRIED = False


def _get_chunk_kda():
    global _CHUNK_KDA, _CHUNK_KDA_TRIED
    if not _CHUNK_KDA_TRIED:
        _CHUNK_KDA_TRIED = True
        try:
            from fla.ops.kda import chunk_kda  # type: ignore

            _CHUNK_KDA = chunk_kda
        except ImportError:
            _CHUNK_KDA = None
    return _CHUNK_KDA


_COMPILED_FLEX_ATTN = None
_HAS_FA4 = None


def _has_fa4() -> bool:
    global _HAS_FA4
    if _HAS_FA4 is None:
        try:
            import flash_attn.cute  # type: ignore  # noqa: F401

            _HAS_FA4 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 9
        except Exception:
            _HAS_FA4 = False
    return _HAS_FA4


def _get_compiled_flex_attn():
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        from torch.nn.attention.flex_attention import flex_attention  # type: ignore

        _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTN


def _attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_mask: Optional[torch.Tensor] = None,
    block_mask=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run compiled FlexAttention on CUDA when block_mask is supplied, or exact SDPA fallback."""
    if block_mask is not None and q.is_cuda:
        if torch.compiler.is_compiling():
            from torch.nn.attention.flex_attention import flex_attention  # type: ignore

            flex_fn = flex_attention
        else:
            flex_fn = _get_compiled_flex_attn()
        rep = q.shape[1] // k.shape[1]
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        k_opts = {"BACKEND": "FLASH"} if (_has_fa4() and (q.shape[2] % 256 == 0) and (k.shape[2] % 256 == 0)) else None
        try:
            from torch.nn.attention.flex_attention import AuxRequest  # type: ignore

            out, aux = flex_fn(q, k_exp, v_exp, block_mask=block_mask, scale=scale, return_aux=AuxRequest(lse=True), kernel_options=k_opts)
            return out, aux.lse
        except ImportError:
            out, lse = flex_fn(q, k_exp, v_exp, block_mask=block_mask, scale=scale, return_lse=True, kernel_options=k_opts)
            return out, lse

    rep = q.shape[1] // k.shape[1]
    k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.matmul(probs, v_exp)
    return out, lse


class GatedSelfAttentionV2(nn.Module):
    """Causal SWA Gated Self-Attention with QK-RMSNorm & 3D IMRoPE."""

    def __init__(self, cfg: ModelConfigV2, swa_window: Optional[int]):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.swa_window = swa_window
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seg_ids: Optional[torch.Tensor] = None,
        block_mask=None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.g_proj(x))

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if block_mask is not None and x.is_cuda:
            attn, _ = _attention_with_lse(q, k, v, scale=self.scale, block_mask=block_mask)
        elif seg_ids is None and self.swa_window is None:
            rep = self.n_heads // self.n_kv_heads
            k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
            v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
            attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scale)
        else:
            idx = torch.arange(t, device=x.device)
            causal = idx[:, None] >= idx[None, :]
            if self.swa_window is not None:
                causal = causal & ((idx[:, None] - idx[None, :]) < self.swa_window)
            if seg_ids is not None:
                same_seg = seg_ids[:, :, None] == seg_ids[:, None, :]
                mask = causal[None, None, :, :] & same_seg[:, None, :, :]
            else:
                mask = causal[None, None, :, :]
            rep = self.n_heads // self.n_kv_heads
            k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
            v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
            attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=self.scale)

        out = attn.transpose(1, 2).contiguous().view(b, t, -1) * gate
        return self.o_proj(out)


class GlobalCrossAttentionV2(nn.Module):
    """Unified Global Cross-Attention with k_norm, j <= i mask, hybrid IMRoPE+NoPE, Log-N & Null-Sink."""

    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.kv_heads = cfg.kv_global_heads
        self.nope_kv_heads = cfg.kv_global_nope_heads
        self.rot_kv_heads = self.kv_heads - self.nope_kv_heads
        self.rot_q_heads = (self.n_heads // self.kv_heads) * self.rot_kv_heads
        self.train_seq_len = cfg.train_seq_len
        self.causal_le = cfg.use_causal_le_cross
        self.use_k_norm = cfg.use_cross_k_norm
        self.use_log_n = cfg.use_log_n
        self.use_null_sink = cfg.use_null_sink

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim) if self.use_k_norm else None
        self.null_sink = nn.Parameter(torch.zeros(self.n_heads)) if self.use_null_sink else None

    def _compute_log_n_scale(self, t: int) -> float:
        base = self.head_dim ** -0.5
        if not self.use_log_n or t <= self.train_seq_len:
            return base
        return base * max(1.0, math.log(float(t)) / math.log(float(self.train_seq_len)))

    def forward(
        self,
        x: torch.Tensor,
        k_lat: torch.Tensor,
        v_lat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seg_ids: Optional[torch.Tensor] = None,
        block_mask=None,
        quest_top_m: Optional[int] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = k_lat.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        v = v_lat.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.g_proj(x))

        # Apply IMRoPE only to positional heads; leave NoPE heads unrotated
        if self.rot_kv_heads > 0:
            q = apply_rope(q, cos, sin, rot_heads=self.rot_q_heads)
            k = apply_rope(k, cos, sin, rot_heads=self.rot_kv_heads)

        scale = self._compute_log_n_scale(t)

        if block_mask is not None and x.is_cuda and quest_top_m is None:
            attn, lse = _attention_with_lse(q, k, v, scale=scale, block_mask=block_mask)
        else:
            idx = torch.arange(t, device=x.device)
            if self.causal_le:
                causal = idx[:, None] >= idx[None, :]
            else:
                causal = idx[:, None] > idx[None, :]
                causal = causal.clone()
                causal[0, 0] = True
            if seg_ids is not None:
                same_seg = seg_ids[:, :, None] == seg_ids[:, None, :]
                mask = causal[None, None, :, :] & same_seg[:, None, :, :]
            else:
                mask = causal[None, None, :, :].expand(b, 1, t, t)

            # Optional post-hoc Quest Block-Sparse selection on NoPE heads (B=64 blocks + sink + local)
            if quest_top_m is not None and t > 64:
                mask = self._apply_quest_mask(q, k, mask, top_m=quest_top_m, block_size=64)

            attn, lse = _attention_with_lse(q, k, v, scale=scale, attn_mask=mask)

        if self.null_sink is not None and lse is not None:
            sink_scale = torch.sigmoid(lse.float() - self.null_sink.view(1, self.n_heads, 1)).unsqueeze(-1).to(attn.dtype)
            attn = attn * sink_scale

        out = attn.transpose(1, 2).contiguous().view(b, t, -1) * gate
        return self.o_proj(out)

    @torch.no_grad()
    def _apply_quest_mask(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        base_mask: torch.Tensor,
        top_m: int,
        block_size: int = 64,
    ) -> torch.Tensor:
        """Select Top-M blocks using NoPE KV heads with sink + recent block pinning."""
        b, _, t, hd = q.shape
        n_blocks = (t + block_size - 1) // block_size
        if n_blocks <= top_m:
            return base_mask
        pad_t = n_blocks * block_size - t
        k_use = k[:, self.rot_kv_heads :] if self.nope_kv_heads > 0 else k
        q_use = q[:, self.rot_q_heads :] if self.nope_kv_heads > 0 else q
        if pad_t > 0:
            k_pad = F.pad(k_use, (0, 0, 0, pad_t))
        else:
            k_pad = k_use
        k_blk = k_pad.view(b, k_use.shape[1], n_blocks, block_size, hd)
        k_min = k_blk.amin(dim=3)
        k_max = k_blk.amax(dim=3)
        rep = q_use.shape[1] // k_use.shape[1]
        k_min_e = k_min.repeat_interleave(rep, dim=1) if rep > 1 else k_min
        k_max_e = k_max.repeat_interleave(rep, dim=1) if rep > 1 else k_max
        # Upper-bound block score max over NoPE query heads -> [B, T, n_blocks]
        q_pos = F.relu(q_use).unsqueeze(3)
        q_neg = F.relu(-q_use).unsqueeze(3)
        ub = (
            torch.einsum("bhtd,bhnd->bhtn", q_pos.squeeze(3).float(), k_max_e.float())
            - torch.einsum("bhtd,bhnd->bhtn", q_neg.squeeze(3).float(), k_min_e.float())
        ).amax(dim=1)
        blk_idx = torch.arange(n_blocks, device=q.device)
        q_blk = torch.arange(t, device=q.device) // block_size
        causal_blk = blk_idx[None, :] <= q_blk[:, None]
        ub = ub.masked_fill(~causal_blk.unsqueeze(0), float("-inf"))
        _, topk_blk = torch.topk(ub, min(top_m, n_blocks), dim=-1)
        sel = torch.zeros((b, t, n_blocks), device=q.device, dtype=torch.bool)
        sel.scatter_(2, topk_blk, True)
        # Pin first 2 sink blocks and recent 8 local blocks
        sel[:, :, : min(2, n_blocks)] = True
        for offset in range(8):
            idx_local = (q_blk - offset).clamp(min=0)
            sel.scatter_(2, idx_local.view(1, t, 1).expand(b, t, 1), True)
        tok_sel = sel.repeat_interleave(block_size, dim=2)[:, :, :t]
        return base_mask & tok_sel.unsqueeze(1)


class AuxLossFreeMoEV2(nn.Module):
    """AuxLossFree MoE v2 with gated compact shared expert and optimizer-step bias updates."""

    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.bias_lr = cfg.aux_bias_lr
        self.z_weight = cfg.router_z_loss_weight
        self.use_grouped_mm = cfg.use_grouped_mm

        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))
        self.register_buffer("_accum_counts", torch.zeros(cfg.n_experts), persistent=False)
        self.shared = SwiGLU(cfg.d_model, cfg.shared_ffn)
        self.shared_gate = nn.Linear(cfg.d_model, 1, bias=False)
        self.w_gate_up = nn.Parameter(
            torch.empty(cfg.n_experts, cfg.d_model, cfg.exp_ffn * 2).normal_(std=0.02)
        )
        self.w_down = nn.Parameter(
            torch.empty(cfg.n_experts, cfg.exp_ffn, cfg.d_model).normal_(std=0.02 / math.sqrt(2 * cfg.dec_layers))
        )

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.view(-1, d)
        logits = self.router(x_flat)
        z_loss = (logits.float().logsumexp(dim=-1).square().mean()) * self.z_weight

        scores = torch.sigmoid(logits)
        biased = scores + self.expert_bias.to(scores.dtype)
        _, topk_idx = torch.topk(biased, self.top_k, dim=-1)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        flat_exp = topk_idx.reshape(-1)
        counts_i32 = None
        if self.use_grouped_mm and x_flat.is_cuda:
            counts_i32 = torch.zeros(self.n_experts, device=flat_exp.device, dtype=torch.int32)
            counts_i32.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int32))

        if self.training:
            with torch.no_grad():
                if valid_mask is None:
                    if counts_i32 is not None:
                        counts = counts_i32.float()
                    else:
                        counts = torch.zeros(self.n_experts, device=flat_exp.device, dtype=torch.float32)
                        counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.float32))
                else:
                    w_mask = valid_mask.reshape(-1, 1).expand_as(topk_idx).reshape(-1).float()
                    counts = torch.zeros(self.n_experts, device=topk_idx.device, dtype=torch.float32)
                    counts.scatter_add_(0, flat_exp, w_mask)
                self._accum_counts.add_(counts)

        sh_gate = torch.sigmoid(self.shared_gate(x_flat))
        out = self.shared(x_flat) * sh_gate

        if self.use_grouped_mm and x_flat.is_cuda:
            order = torch.argsort(flat_exp.to(torch.int32), stable=False)
            tok_order = order // self.top_k
            x_sorted = x_flat[tok_order].bfloat16()
            offs = torch.cumsum(counts_i32, dim=0, dtype=torch.int32)
            gu = torch._grouped_mm(x_sorted, self.w_gate_up.bfloat16(), offs=offs)
            g, u = gu.chunk(2, dim=-1)
            ye = torch._grouped_mm(F.silu(g) * u, self.w_down.bfloat16(), offs=offs)
            w_sorted = topk_w.reshape(-1)[order].unsqueeze(-1).to(ye.dtype)
            routed_out = torch.zeros_like(x_flat)
            routed_out.index_add_(0, tok_order, (ye * w_sorted).to(routed_out.dtype))
            return (out + routed_out).view(b, t, d), z_loss

        routed_out = torch.zeros_like(x_flat)
        for e in range(self.n_experts):
            mask = topk_idx == e
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            xe = x_flat[tok_idx]
            gu = xe @ self.w_gate_up[e]
            g, u = gu.chunk(2, dim=-1)
            ye = (F.silu(g) * u) @ self.w_down[e]
            w_scale = topk_w[tok_idx, k_pos].unsqueeze(-1).to(ye.dtype)
            routed_out.index_add_(0, tok_idx, (ye * w_scale).to(routed_out.dtype))
        return (out + routed_out).view(b, t, d), z_loss

    @torch.no_grad()
    def apply_accumulated_bias_update(self) -> None:
        """Apply bounded proportional load-balancing update once per optimizer step."""
        total = self._accum_counts.sum()
        has_data = (total > 0).to(self.expert_bias.dtype)
        target = self._accum_counts.mean().clamp(min=1.0)
        rel_err = (target - self._accum_counts) / target
        self.expert_bias.add_(self.bias_lr * rel_err.clamp(-2.0, 2.0) * has_data)
        self.expert_bias.clamp_(-6.0, 6.0)
        self._accum_counts.zero_()
        return
        deadzone = rel_err.abs() < 0.05
        delta = torch.where(deadzone, torch.zeros_like(rel_err), rel_err.clamp(-1.0, 1.0))
        self.expert_bias.add_(self.bias_lr * delta)
        self.expert_bias.sub_(self.expert_bias.mean())
        self.expert_bias.clamp_(-0.3, 0.3)
        self._accum_counts.zero_()


class EncoderBlockV2(nn.Module):
    def __init__(self, cfg: ModelConfigV2, swa_window: int, use_kda: bool):
        super().__init__()
        self.use_kda = use_kda
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = KimiDeltaAttentionV2(cfg) if use_kda else GatedSelfAttentionV2(cfg, swa_window=swa_window)
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.enc_ffn)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seg_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        block_mask=None,
    ) -> torch.Tensor:
        if self.use_kda:
            x = x + self.attn(self.n1(x), cos, sin, seg_ids=seg_ids, cu_seqlens=cu_seqlens)
        else:
            x = x + self.attn(self.n1(x), cos, sin, seg_ids=seg_ids, block_mask=block_mask)
        x = x + self.ffn(self.n2(x))
        return x


class DecoderBlockV2(nn.Module):
    def __init__(self, cfg: ModelConfigV2, is_self_swa: bool):
        super().__init__()
        self.is_self_swa = is_self_swa
        self.n1 = RMSNorm(cfg.d_model)
        self.mixer = GatedSelfAttentionV2(cfg, swa_window=cfg.swa_window) if is_self_swa else GlobalCrossAttentionV2(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.moe = AuxLossFreeMoEV2(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_lat: Optional[torch.Tensor] = None,
        v_lat: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        swa_block_mask=None,
        cross_block_mask=None,
        valid_mask: Optional[torch.Tensor] = None,
        quest_top_m: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_self_swa:
            x = x + self.mixer(self.n1(x), cos, sin, seg_ids=seg_ids, block_mask=swa_block_mask)
        else:
            x = x + self.mixer(
                self.n1(x),
                k_lat,
                v_lat,
                cos,
                sin,
                seg_ids=seg_ids,
                block_mask=cross_block_mask,
                quest_top_m=quest_top_m,
            )
        moe_out, z_loss = self.moe(self.n2(x), valid_mask=valid_mask)
        x = x + moe_out
        return x, z_loss


class ACEDv2Model(nn.Module):
    """ACED v2: O(1) Encoder + Unified KV_global + Causal Residual Bridge + Upper Self-SWA MoE Decoder."""

    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # 3:1 Encoder schedule (SWA on enc.3, enc.7, ..., enc.last) -> strictly O(1)
        self.enc_layers = nn.ModuleList(
            [
                EncoderBlockV2(
                    cfg,
                    swa_window=cfg.swa_window,
                    use_kda=cfg.use_kda and ((i % 4) != 3) and (i != cfg.enc_layers - 1),
                )
                for i in range(cfg.enc_layers)
            ]
        )
        self.enc_norm = RMSNorm(cfg.d_model)
        self.kv_global_proj = nn.Linear(cfg.d_model, 2 * cfg.kv_global_dim, bias=False)

        if cfg.use_residual_bridge:
            self.bridge_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.emb_norm = RMSNorm(cfg.d_model)
            self.bridge_emb_alpha = nn.Parameter(torch.tensor(0.5))
        else:
            self.bridge_proj = None
            self.emb_norm = None
            self.bridge_emb_alpha = None

        swa_set = set(cfg.dec_swa_layers)
        self.dec_layers = nn.ModuleList(
            [DecoderBlockV2(cfg, is_self_swa=(i in swa_set)) for i in range(cfg.dec_layers)]
        )
        self.dec_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    @torch.no_grad()
    def update_moe_biases(self) -> None:
        for layer in self.dec_layers:
            layer.moe.apply_accumulated_bias_update()

    def _build_block_masks(
        self,
        b: int,
        t: int,
        device: torch.device,
        seg_ids: Optional[torch.Tensor],
    ):
        if not (device.type == "cuda"):
            return None, None
        try:
            from torch.nn.attention.flex_attention import create_block_mask  # type: ignore

            w = self.cfg.swa_window
            le_cross = self.cfg.use_causal_le_cross
            if seg_ids is None:
                def swa_mask_mod(batch, head, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)

                def cross_mask_mod(batch, head, q_idx, kv_idx):
                    if le_cross:
                        return q_idx >= kv_idx
                    return (q_idx > kv_idx) | ((q_idx == 0) & (kv_idx == 0))

                bs_mask = 1
            else:
                def swa_mask_mod(batch, head, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w) & (seg_ids[batch, q_idx] == seg_ids[batch, kv_idx])

                def cross_mask_mod(batch, head, q_idx, kv_idx):
                    same = seg_ids[batch, q_idx] == seg_ids[batch, kv_idx]
                    if le_cross:
                        return (q_idx >= kv_idx) & same
                    return ((q_idx > kv_idx) | ((q_idx == 0) & (kv_idx == 0))) & same

                bs_mask = b

            blk_sz = 256 if (_has_fa4() and (t % 256 == 0)) else 128
            swa_bm = create_block_mask(swa_mask_mod, B=bs_mask, H=None, Q_LEN=t, KV_LEN=t, device=device, BLOCK_SIZE=blk_sz)
            cross_bm = create_block_mask(cross_mask_mod, B=bs_mask, H=None, Q_LEN=t, KV_LEN=t, device=device, BLOCK_SIZE=blk_sz)
            return swa_bm, cross_bm
        except Exception:
            return None, None

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        pos_ids: Optional[torch.Tensor] = None,
        quest_top_m: Optional[int] = None,
        kv_quant_bits: Optional[int] = None,
        swa_bm=None,
        cross_bm=None,
        cu_seqlens: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
        if inputs_embeds is None:
            assert input_ids is not None
            emb = self.embed(input_ids)
        else:
            emb = inputs_embeds
        b, t, _ = emb.shape
        device = emb.device

        if pos_ids is None:
            pos_ids = compute_segment_positions(seg_ids, b, t, device)
        cos, sin = build_imrope_cache(
            pos_ids,
            head_dim=self.cfg.head_dim,
            sections=self.cfg.imrope_sections,
            theta=self.cfg.rope_theta,
        )
        if cu_seqlens is None and device.type == "cuda" and self.cfg.use_kda:
            cu_seqlens = build_varlen_cu_seqlens(seg_ids, b, t, device)
        if swa_bm is None or cross_bm is None:
            swa_bm_built, cross_bm_built = self._build_block_masks(b, t, device, seg_ids)
            if swa_bm is None:
                swa_bm = swa_bm_built
            if cross_bm is None:
                cross_bm = cross_bm_built

        h = emb
        for layer in self.enc_layers:
            h = layer(h, cos, sin, seg_ids=seg_ids, cu_seqlens=cu_seqlens, block_mask=swa_bm)

        enc_out = self.enc_norm(h)
        k_glob, v_glob = self.kv_global_proj(enc_out).chunk(2, dim=-1)
        if kv_quant_bits == 8:
            k_glob = fake_quant_sym_ste(k_glob, 127)
            v_glob = fake_quant_sym_ste(v_glob, 127)
        elif kv_quant_bits == 4:
            k_glob = fake_quant_sym_ste(k_glob, 127)
            v_glob = fake_quant_sym_ste(v_glob, 7)

        if self.bridge_proj is not None:
            dec_h = self.bridge_proj(enc_out) + self.bridge_emb_alpha.to(emb.dtype) * self.emb_norm(emb)
        else:
            dec_h = emb

        valid_mask = None
        if input_ids is not None:
            valid_mask = input_ids != self.cfg.pad_token_id
        if labels is not None:
            lbl_valid = labels != -100
            valid_mask = lbl_valid if valid_mask is None else (valid_mask & lbl_valid)

        z_loss_total = emb.new_zeros((), dtype=torch.float32)
        for layer in self.dec_layers:
            dec_h, zl = layer(
                dec_h,
                cos,
                sin,
                k_lat=k_glob,
                v_lat=v_glob,
                seg_ids=seg_ids,
                swa_block_mask=swa_bm,
                cross_block_mask=cross_bm,
                valid_mask=valid_mask,
                quest_top_m=quest_top_m,
            )
            z_loss_total = z_loss_total + zl

        dec_normed = self.dec_norm(dec_h)
        if return_hidden:
            return dec_normed, z_loss_total, {}
        if labels is None:
            return self.lm_head(dec_normed), None, {"z_loss": float(z_loss_total.detach())}

        if dec_normed.is_cuda:
            try:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

                lce = LigerFusedLinearCrossEntropyLoss()
                ce_loss = lce(
                    self.lm_head.weight,
                    dec_normed[:, :-1].reshape(-1, self.cfg.d_model),
                    labels[:, 1:].reshape(-1),
                )
                total = ce_loss + z_loss_total.to(ce_loss.dtype)
                return None, total, {"ce_loss": float(ce_loss.detach()), "z_loss": float(z_loss_total.detach())}
            except ImportError:
                pass

        logits = self.lm_head(dec_normed)
        ce_loss = F.cross_entropy(logits[:, :-1].reshape(-1, self.cfg.vocab_size), labels[:, 1:].reshape(-1))
        total = ce_loss + z_loss_total.to(ce_loss.dtype)
        return logits, total, {"ce_loss": float(ce_loss.detach()), "z_loss": float(z_loss_total.detach())}
