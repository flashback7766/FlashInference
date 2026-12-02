import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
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


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_rope_cache(seq_len: int, dim: int, device: torch.device, theta: float = 10_000_000.0):
    half = dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class AuxLossFreeMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.bias_lr = cfg.aux_bias_lr
        self.use_grouped_mm = cfg.use_grouped_mm
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))
        self.shared = SwiGLU(cfg.d_model, cfg.shared_ffn)
        # Packed 3D expert weights (compatible with torch._grouped_mm and Muon 3D-slice handling)
        self.w_gate_up = nn.Parameter(
            torch.empty(cfg.n_experts, cfg.d_model, cfg.exp_ffn * 2).normal_(std=0.02)
        )
        self.w_down = nn.Parameter(
            torch.empty(cfg.n_experts, cfg.exp_ffn, cfg.d_model).normal_(std=0.02 / math.sqrt(2 * cfg.dec_layers))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        x_flat = x.view(-1, d)
        logits = self.router(x_flat)
        scores = torch.sigmoid(logits)
        # Routing uses bias, weights use unbiased scores
        biased = scores + self.expert_bias
        _, topk_idx = torch.topk(biased, self.top_k, dim=-1)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                target = counts.mean()
                self.expert_bias.add_(self.bias_lr * torch.sign(target - counts))

        out = self.shared(x_flat)
        if self.use_grouped_mm and x_flat.is_cuda:
            flat_exp = topk_idx.reshape(-1)
            order = torch.argsort(flat_exp, stable=False)
            sorted_exp = flat_exp[order]
            tok_order = order // self.top_k
            x_sorted = x_flat[tok_order].bfloat16()
            counts_i32 = torch.bincount(sorted_exp, minlength=self.n_experts).to(torch.int32)
            offs = torch.cumsum(counts_i32, dim=0, dtype=torch.int32)
            gu = torch._grouped_mm(x_sorted, self.w_gate_up.bfloat16(), offs=offs)
            g, u = gu.chunk(2, dim=-1)
            ye = torch._grouped_mm(F.silu(g) * u, self.w_down.bfloat16(), offs=offs)
            w_sorted = topk_w.reshape(-1)[order].unsqueeze(-1).to(ye.dtype)
            routed_out = torch.zeros_like(x_flat)
            routed_out.index_add_(0, tok_order, (ye * w_sorted).to(routed_out.dtype))
            return (out + routed_out).view(b, t, d)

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
        return (out + routed_out).view(b, t, d)


class GatedSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, use_rope: bool = True, swa_window: Optional[int] = None):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.use_rope = use_rope
        self.swa_window = swa_window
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
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.g_proj(x))

        if self.use_rope and cos is not None and sin is not None:
            q = apply_rope(q, cos[:, :, :t], sin[:, :, :t])
            k = apply_rope(k, cos[:, :, :t], sin[:, :, :t])

        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        idx = torch.arange(t, device=x.device)
        causal = idx[:, None] >= idx[None, :]
        if self.swa_window is not None:
            causal = causal & ((idx[:, None] - idx[None, :]) < self.swa_window)
        if seg_ids is not None:
            # Simulated Turn-Reset: isolate attention within each segment
            same_seg = seg_ids[:, :, None] == seg_ids[:, None, :]
            mask = causal[None, None, :, :] & same_seg[:, None, :, :]
        else:
            mask = causal[None, None, :, :]

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = attn.transpose(1, 2).contiguous().view(b, t, -1) * gate
        return self.o_proj(out)


class GlobalCrossAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, kv_dim: int, use_rope: bool):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.kv_heads = kv_dim // self.head_dim
        assert kv_dim % self.head_dim == 0
        self.use_rope = use_rope
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        k_lat: torch.Tensor,
        v_lat: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = k_lat.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v_lat.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.g_proj(x))

        if self.use_rope and cos is not None and sin is not None:
            q = apply_rope(q, cos[:, :, :t], sin[:, :, :t])
            k = apply_rope(k, cos[:, :, :t], sin[:, :, :t])

        rep = self.n_heads // self.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        # Strictly causal on prefix j < i (or j <= i in YOCO; j < i prevents any self-leak)
        idx = torch.arange(t, device=x.device)
        mask = (idx[:, None] > idx[None, :])[None, None, :, :]
        # Position 0 has no j < 0; allow j == 0 for pos 0 to avoid NaN in softmax
        mask = mask.clone()
        mask[:, :, 0, 0] = True

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = attn.transpose(1, 2).contiguous().view(b, t, -1) * gate
        return self.o_proj(out)


class KimiDeltaAttention(nn.Module):
    """KDA (channel-wise forget gate + conv4): uses fla.ops.kda.chunk_kda on GPU, chunkwise PyTorch fallback on CPU."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
        self.a_log = nn.Parameter(torch.zeros(cfg.n_heads * self.head_dim))
        self.dt_bias = nn.Parameter(torch.zeros(cfg.n_heads * self.head_dim))
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos=None, sin=None, seg_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, _ = x.shape
        q = F.normalize(self.q_proj(x).view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(self.k_proj(x).view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1).to(x.dtype)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim)
        # Channel-wise log-decay gate in fp32 (strictly negative, bounded)
        g = -F.softplus(self.g_proj(x).float() + self.dt_bias.float()) * torch.exp(self.a_log.float().clamp(-10.0, 4.0))
        g = g.clamp(min=-15.0, max=-1e-4).view(b, t, self.n_heads, self.head_dim)
        beta = torch.sigmoid(self.beta_proj(x).float()).to(x.dtype)

        try:
            if x.is_cuda:
                from fla.ops.kda import chunk_kda  # type: ignore

                out, _ = chunk_kda(q, k, v, g, beta)
                return self.o_proj(out.reshape(b, t, -1))
        except ImportError:
            pass

        # Pure PyTorch causal delta-rule fallback for CPU sanity tests
        s = torch.zeros(b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype)
        outs = []
        decay = torch.exp(g.clamp(min=-10.0, max=0.0))
        for ti in range(t):
            if seg_ids is not None and ti > 0:
                reset = (seg_ids[:, ti] != seg_ids[:, ti - 1])[:, None, None, None]
                s = torch.where(reset, torch.zeros_like(s), s)
            qt = q[:, ti]  # [B, H, D]
            kt = k[:, ti]
            vt = v[:, ti]
            bt = beta[:, ti][:, :, None]
            s = s * decay[:, ti].unsqueeze(-1)
            kv_mem = torch.einsum("bhd,bhde->bhe", kt, s)
            delta = (vt - kv_mem) * bt
            s = s + torch.einsum("bhd,bhe->bhde", kt, delta)
            outs.append(torch.einsum("bhd,bhde->bhe", qt, s))
        out = torch.stack(outs, dim=1).reshape(b, t, -1)
        return self.o_proj(out)


class EncoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, use_rope: bool, swa_window: Optional[int], use_kda: bool = False):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = (
            KimiDeltaAttention(cfg)
            if use_kda
            else GatedSelfAttention(cfg, use_rope=use_rope, swa_window=swa_window)
        )
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.enc_ffn)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.ffn(self.n2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, is_cross: bool, kv_dim: int, use_rope: bool):
        super().__init__()
        self.is_cross = is_cross
        self.n1 = RMSNorm(cfg.d_model)
        if is_cross:
            self.mixer = GlobalCrossAttention(cfg, kv_dim=kv_dim, use_rope=use_rope)
        else:
            self.mixer = GatedSelfAttention(cfg, use_rope=True, swa_window=cfg.swa_window)
        self.n2 = RMSNorm(cfg.d_model)
        self.moe = AuxLossFreeMoE(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_lat: Optional[torch.Tensor] = None,
        v_lat: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.is_cross:
            x = x + self.mixer(self.n1(x), k_lat, v_lat, cos, sin)
        else:
            x = x + self.mixer(self.n1(x), cos, sin, seg_ids=seg_ids)
        x = x + self.moe(self.n2(x))
        return x


class CEDModel(nn.Module):
    """v3 Asymmetric Causal Encoder-Decoder with 2-level Pre-RoPE Global KV & Simulated Turn-Reset."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.enc_layers = nn.ModuleList(
            [
                EncoderBlock(
                    cfg,
                    use_rope=(i != cfg.enc_layers - 1),  # L_last is NoPE
                    swa_window=cfg.swa_window if i < cfg.enc_layers - 1 else None,
                    use_kda=cfg.use_kda and ((i % 4) != 3),
                )
                for i in range(cfg.enc_layers)
            ]
        )
        self.enc_norm = RMSNorm(cfg.d_model)
        self.kv_low_proj = nn.Linear(cfg.d_model, cfg.kv_low_dim * 2, bias=False)
        self.kv_high_proj = nn.Linear(cfg.d_model, cfg.kv_high_dim * 2, bias=False)

        # L0 = Local Self, L1 = Global Cross (odd layers = Cross)
        self.dec_layers = nn.ModuleList()
        self.dec_uses_high = []
        for i in range(cfg.dec_layers):
            is_cross = (i % 2) == 1
            # Upper copy layers (last two cross layers) read KV_low; middle-upper read KV_high
            use_high = is_cross and (cfg.dec_layers // 3 <= i < cfg.dec_layers - 3)
            kv_dim = cfg.kv_high_dim if use_high else cfg.kv_low_dim
            self.dec_uses_high.append(use_high)
            self.dec_layers.append(
                DecoderBlock(cfg, is_cross=is_cross, kv_dim=kv_dim, use_rope=not use_high)
            )
        self.dec_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t = input_ids.shape
        cos, sin = build_rope_cache(t, self.cfg.head_dim, input_ids.device)
        h = self.embed(input_ids)

        kv_low_src = None
        for i, layer in enumerate(self.enc_layers):
            h = layer(h, cos, sin)
            if i == self.cfg.kv_low_layer:
                kv_low_src = h
        enc_out = self.enc_norm(h)

        k_low, v_low = self.kv_low_proj(kv_low_src).chunk(2, dim=-1)
        k_high, v_high = self.kv_high_proj(enc_out).chunk(2, dim=-1)
        if self.cfg.use_kv_ste:
            k_low = fake_quant_sym_ste(k_low, 127)
            v_low = fake_quant_sym_ste(v_low, 7)
            k_high = fake_quant_sym_ste(k_high, 127)
            v_high = fake_quant_sym_ste(v_high, 7)

        dec_h = self.embed(input_ids)
        for i, layer in enumerate(self.dec_layers):
            if layer.is_cross:
                if self.dec_uses_high[i]:
                    dec_h = layer(dec_h, cos, sin, k_high, v_high)
                else:
                    dec_h = layer(dec_h, cos, sin, k_low, v_low)
            else:
                dec_h = layer(dec_h, cos, sin, seg_ids=seg_ids)

        dec_normed = self.dec_norm(dec_h)
        if labels is None:
            return self.lm_head(dec_normed), None

        if dec_normed.is_cuda:
            try:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

                lce = LigerFusedLinearCrossEntropyLoss()
                dec_loss = lce(
                    self.lm_head.weight,
                    dec_normed[:, :-1].reshape(-1, self.cfg.d_model),
                    labels[:, 1:].reshape(-1),
                )
                enc_loss = lce(
                    self.lm_head.weight,
                    enc_out[:, :-1].reshape(-1, self.cfg.d_model),
                    labels[:, 1:].reshape(-1),
                )
                return None, dec_loss + self.cfg.aux_enc_weight * enc_loss
            except ImportError:
                pass

        logits = self.lm_head(dec_normed)
        dec_loss = F.cross_entropy(logits[:, :-1].reshape(-1, self.cfg.vocab_size), labels[:, 1:].reshape(-1))
        enc_logits = self.lm_head(enc_out)
        enc_loss = F.cross_entropy(enc_logits[:, :-1].reshape(-1, self.cfg.vocab_size), labels[:, 1:].reshape(-1))
        return logits, dec_loss + self.cfg.aux_enc_weight * enc_loss


class BaselineMoEModel(nn.Module):
    """Exp 1 Baseline: Decoder-only MoE with identical 64r top-4 + 1 shared."""

    def __init__(self, cfg: ModelConfig, n_layers: int):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    cfg,
                    is_cross=False,
                    kv_dim=cfg.kv_low_dim,
                    use_rope=(i != n_layers - 1),
                )
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, t = input_ids.shape
        cos, sin = build_rope_cache(t, self.cfg.head_dim, input_ids.device)
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h, cos, sin)
        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, self.cfg.vocab_size), labels[:, 1:].reshape(-1))
        return logits, loss
