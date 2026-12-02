#!/usr/bin/env python3
"""Low-VRAM LoRA SFT + Effort-Regulator Trainer for FlashLM-1.5B-A0.3B on Colab TPU v5e-1, T4 (16GB), or A100/H100.

Supports:
  - Google Colab TPU v5e-1 via torch_xla (native BF16, 100% static-shape MoE & loss, zero XLA recompiles)
  - NVIDIA T4 SM75 (FP16 base + FP32 LoRA + GradScaler) and SM80+ (BF16)
  - Gradient checkpointing on all Enc/Dec blocks + chunked cross-entropy
  - LoRA on dense Attention/KDA/Bridge/Shared/Head Linear layers + per-expert MoE LoRA
  - CQAT STE (--kv-bits 4) preservation during fine-tuning
  - Clean weight merge (`--merge`) producing a checkpoint ready for `poc_v3/export_gguf.py`

Usage (Colab TPU v5e-1 / T4):
  python3 poc_v3/train_lora_t4.py --base base_1b5_bf16.pt --data agentic_sft_2048.npz --out-dir ./out_agentic --steps 600
  python3 poc_v3/train_lora_t4.py --merge --base base_1b5_bf16.pt --lora ./out_agentic/lora_final.pt --out ./agentic_merged_1b5.pt
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
from config import ModelConfigV2, v2_1b5, v2_poc, v2_tiny  # noqa: E402
from model_v2 import ACEDv2Model, AuxLossFreeMoEV2, KimiDeltaAttentionV2, build_imrope_cache, causal_conv4_silu, compute_segment_positions  # noqa: E402

CFG_MAP = {"v2_1b5": v2_1b5, "v2_poc": v2_poc, "v2_tiny": v2_tiny}


def _detect_tpu_backend():
    """Detect native TorchTPU (`torch.device('tpu')`) via torch.accelerator or tensor probe, else legacy `torch_xla`."""
    try:
        try:
            import torch_tpu  # type: ignore  # noqa: F401
        except Exception:
            pass
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            acc = torch.accelerator.current_accelerator()
            if acc is not None and acc.type == "tpu":
                return "tpu_native", None, torch.device("tpu")
        _ = torch.ones(1, device="tpu").cpu()
        return "tpu_native", None, torch.device("tpu")
    except Exception as e_native:
        print(f"[detect] tpu_native unavailable: {e_native}", flush=True)
    try:
        import torch_xla.core.xla_model as xm  # type: ignore
        dev = xm.xla_device()
        return "tpu_xla", xm, dev
    except Exception as e_xla:
        print(f"[detect] tpu_xla unavailable: {e_xla}", flush=True)
    return None, None, None


def _sync_device(backend: str, xm=None) -> None:
    if xm is not None:
        xm.mark_step()
    elif backend == "tpu_native":
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
        elif hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
    elif backend == "cuda":
        torch.cuda.synchronize()


def _try_upload_file(path: Path, url: str | None) -> None:
    if not url:
        return
    try:
        import urllib.request
        data = path.read_bytes()
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/octet-stream")
        req.add_header("Content-Length", str(len(data)))
        with urllib.request.urlopen(req, timeout=60) as resp:
            print(f"[upload] {path.name} -> {resp.status} {resp.read().decode(errors='ignore').strip()}", flush=True)
    except Exception as exc:
        print(f"[upload] warning: failed to push {path.name}: {exc}", flush=True)


class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear with FP32 low-rank trainable matrices A and B."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xd = self.drop(x)
        delta = F.linear(F.linear(xd, self.lora_A.to(xd.dtype)), self.lora_B.to(xd.dtype))
        return out + delta * self.scale


def attach_moe_expert_lora(moe: AuxLossFreeMoEV2, r: int = 8, alpha: float = 16.0, static_xla: bool = False) -> None:
    """Attach per-expert FP32 LoRA adapters to AuxLossFreeMoEV2.

    When static_xla=True, uses static einsum dispatch (zero dynamic shapes, zero `.any()`/`torch.where`)
    so TPU v5e-1 XLA compiles once and never recompiles across batches.
    """
    moe.w_gate_up.requires_grad_(False)
    moe.w_down.requires_grad_(False)
    d = moe.w_gate_up.shape[1]
    two_f = moe.w_gate_up.shape[2]
    f = two_f // 2
    e_cnt = moe.n_experts

    moe.moe_lora_scale = alpha / r
    moe.gu_lora_A = nn.Parameter(torch.empty(e_cnt, d, r, dtype=torch.float32))
    moe.gu_lora_B = nn.Parameter(torch.zeros(e_cnt, r, two_f, dtype=torch.float32))
    moe.dn_lora_A = nn.Parameter(torch.empty(e_cnt, f, r, dtype=torch.float32))
    moe.dn_lora_B = nn.Parameter(torch.zeros(e_cnt, r, d, dtype=torch.float32))
    nn.init.kaiming_uniform_(moe.gu_lora_A, a=math.sqrt(5))
    nn.init.kaiming_uniform_(moe.dn_lora_A, a=math.sqrt(5))

    def forward_with_lora(self: AuxLossFreeMoEV2, x: torch.Tensor, valid_mask=None):
        b, t, d_in = x.shape
        x_flat = x.view(-1, d_in)
        logits = self.router(x_flat)
        z_loss = (logits.float().logsumexp(dim=-1).square().mean()) * self.z_weight

        scores = torch.sigmoid(logits)
        biased = scores + self.expert_bias.to(scores.dtype)
        _, topk_idx = torch.topk(biased, self.top_k, dim=-1)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        if self.training:
            with torch.no_grad():
                flat_exp = topk_idx.reshape(-1)
                oh = F.one_hot(flat_exp, self.n_experts).float()
                if valid_mask is None:
                    counts = oh.sum(dim=0)
                else:
                    w_mask = valid_mask.reshape(-1, 1).expand_as(topk_idx).reshape(-1, 1).float()
                    counts = (oh * w_mask).sum(dim=0)
                self._accum_counts.add_(counts)

        sh_gate = torch.sigmoid(self.shared_gate(x_flat))
        out = self.shared(x_flat) * sh_gate
        sc = self.moe_lora_scale

        if static_xla:
            # 100% static-shape BF16/F32 path for XLA / TPU (zero host sync / dynamic indexing)
            gu_base = torch.einsum("nd,edf->enf", x_flat, self.w_gate_up)
            gu_lo = torch.einsum("nd,edr->enr", x_flat, self.gu_lora_A.to(x_flat.dtype))
            gu_delta = torch.einsum("enr,erf->enf", gu_lo, self.gu_lora_B.to(x_flat.dtype))
            g, u = (gu_base + gu_delta * sc).chunk(2, dim=-1)
            act = F.silu(g) * u
            ye_base = torch.einsum("enf,efd->end", act, self.w_down)
            dn_lo = torch.einsum("enf,efr->enr", act, self.dn_lora_A.to(act.dtype))
            dn_delta = torch.einsum("enr,erd->end", dn_lo, self.dn_lora_B.to(act.dtype))
            ye = ye_base + dn_delta * sc
            weights = (F.one_hot(topk_idx, self.n_experts).to(topk_w.dtype) * topk_w.unsqueeze(-1)).sum(dim=1).to(ye.dtype)
            routed_out = torch.einsum("ne,end->nd", weights, ye)
            return (out + routed_out).view(b, t, d_in), z_loss

        routed_out = torch.zeros_like(x_flat)
        for e in range(self.n_experts):
            mask = topk_idx == e
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            xe = x_flat[tok_idx]
            gu = xe @ self.w_gate_up[e] + ((xe @ self.gu_lora_A[e].to(xe.dtype)) @ self.gu_lora_B[e].to(xe.dtype)) * sc
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            ye = act @ self.w_down[e] + ((act @ self.dn_lora_A[e].to(act.dtype)) @ self.dn_lora_B[e].to(act.dtype)) * sc
            w_scale = topk_w[tok_idx, k_pos].unsqueeze(-1).to(ye.dtype)
            routed_out.index_add_(0, tok_idx, (ye * w_scale).to(routed_out.dtype))
        return (out + routed_out).view(b, t, d_in), z_loss

    moe.forward = MethodType(forward_with_lora, moe)


def apply_lora(
    model: ACEDv2Model,
    r: int = 16,
    alpha: float = 32.0,
    moe_r: int = 8,
    lora_head: bool = True,
    dropout: float = 0.05,
    static_xla: bool = False,
) -> list[str]:
    """Freeze base model and inject LoRA into attention, KDA, FFN, bridge, and MoE experts."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: list[str] = []
    skip_exact = {"embed"}
    if not lora_head:
        skip_exact.add("lm_head")

    def replace_linears(mod: nn.Module, prefix: str = "") -> None:
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if full in skip_exact:
                continue
            if isinstance(child, nn.Linear):
                rank = min(r, child.in_features, child.out_features)
                if full == "lm_head":
                    rank = min(8, rank)
                if rank >= 1 and min(child.in_features, child.out_features) >= 4:
                    setattr(mod, name, LoRALinear(child, r=rank, alpha=alpha if rank == r else float(rank * 2), dropout=dropout))
                    wrapped.append(full)
            elif isinstance(child, AuxLossFreeMoEV2):
                replace_linears(child, full)
                if moe_r > 0:
                    attach_moe_expert_lora(child, r=moe_r, alpha=float(moe_r * 2), static_xla=static_xla)
                    wrapped.append(f"{full}.experts")
            else:
                replace_linears(child, full)

    replace_linears(model)
    return wrapped


def attach_chunked_kda(model: ACEDv2Model, chunk_size: int = 16) -> int:
    """Replace 2048-step scalar recurrence in KimiDeltaAttentionV2 with batched WY chunked matmuls."""
    patched = 0

    def _chunked_forward(
        self: KimiDeltaAttentionV2,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q_raw = self.q_proj(x)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        if self.qkv_conv is not None:
            qkv = causal_conv4_silu(torch.cat([q_raw, k_raw, v_raw], dim=-1), self.qkv_conv, seg_ids=seg_ids)
            q_raw, k_raw, v_raw = qkv.split(self.kda_dim, dim=-1)

        q_f = F.normalize(q_raw.view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1)
        k_f = F.normalize(k_raw.view(b, t, self.n_heads, self.head_dim).float(), p=2, dim=-1)
        v_f = v_raw.view(b, t, self.n_heads, self.head_dim).float()

        g = -F.softplus(self.g_proj(x).float() + self.dt_bias.float()) * torch.exp(self.a_log.float().clamp(-10.0, 4.0))
        g = g.clamp(min=-15.0, max=self.decay_max).view(b, t, self.n_heads, self.head_dim)
        beta_f = torch.sigmoid(self.beta_proj(x).float())

        pad = (chunk_size - (t % chunk_size)) % chunk_size
        if pad > 0:
            q_f = F.pad(q_f, (0, 0, 0, 0, 0, pad))
            k_f = F.pad(k_f, (0, 0, 0, 0, 0, pad))
            v_f = F.pad(v_f, (0, 0, 0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, 0, 0, pad))
            beta_f = F.pad(beta_f, (0, 0, 0, pad))
            seg_p = F.pad(seg_ids, (0, pad), value=-1) if seg_ids is not None else None
        else:
            seg_p = seg_ids

        t_pad = q_f.shape[1]
        nc = t_pad // chunk_size
        C = chunk_size

        qc = (q_f * self.scale).view(b, nc, C, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kc = k_f.view(b, nc, C, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        vc = v_f.view(b, nc, C, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        gc = g.view(b, nc, C, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        bc = beta_f.view(b, nc, C, self.n_heads).permute(0, 1, 3, 2)

        G = gc.cumsum(dim=-2)
        exp_G = torch.exp(G)

        tril_strict = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0)
        eye_c = torch.eye(C, device=x.device, dtype=torch.float32)

        if seg_p is not None:
            sc = seg_p.view(b, nc, C)
            prev_last = torch.cat([sc[:, :1, :1], sc[:, :-1, -1:]], dim=1).squeeze(-1)
            first_diff = sc[:, :, 0] != prev_last
            step_diff = torch.zeros_like(sc, dtype=torch.long)
            step_diff[:, :, 1:] = (sc[:, :, 1:] != sc[:, :, :-1]).long()
            grp = step_diff.cumsum(dim=-1)
            same_seg = (grp[:, :, :, None] == grp[:, :, None, :])[:, :, None, :, :]
            surv_in = ((grp == 0) & (~first_diff[:, :, None]))[:, :, None, :, None].float()
            surv_out = ((grp[:, :, -1] == 0) & (~first_diff))[:, :, None, None, None].float()
            mask_last_grp = (grp == grp[:, :, -1:])[:, :, None, :, None].float()
        else:
            same_seg = torch.ones((1, 1, 1, C, C), device=x.device, dtype=torch.bool)
            surv_in = torch.ones((1, 1, 1, 1, 1), device=x.device, dtype=torch.float32)
            surv_out = torch.ones((1, 1, 1, 1, 1), device=x.device, dtype=torch.float32)
            mask_last_grp = torch.ones((1, 1, 1, 1, 1), device=x.device, dtype=torch.float32)

        mask_incl = tril_incl[None, None, None, :, :] & same_seg
        diff_G = (G[..., :, None, :] - G[..., None, :, :]) * mask_incl[..., None].float()
        dec_pair = torch.exp(diff_G) * mask_incl[..., None].float()

        kk_dot = torch.einsum("bnhijd,bnhjd->bnhij", kc[..., :, None, :] * dec_pair, kc)
        mask_strict = tril_strict[None, None, None, :, :] & same_seg
        A = (kk_dot * bc.unsqueeze(-1)) * mask_strict.float()

        inv_IA = eye_c - A
        Ap = A
        p = 1
        while p < C:
            Ap = torch.matmul(Ap, Ap)
            p *= 2
            if p < C:
                inv_IA = torch.matmul(inv_IA, eye_c + Ap)

        qk_dot = torch.einsum("bnhid,bnhijd,bnhjd->bnhij", qc, dec_pair, kc) * mask_incl.float()
        k_exp = kc * exp_G
        q_exp = qc * exp_G
        k_to_end = kc * (torch.exp(G[..., -1:, :] - G) * mask_last_grp)
        end_decay = exp_G[..., -1, :, None] * surv_out

        s = torch.zeros(b, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        outs = []
        for ci in range(nc):
            kv_in = torch.matmul(k_exp[:, ci], s) * surv_in[:, ci]
            u = (vc[:, ci] - kv_in) * bc[:, ci].unsqueeze(-1)
            w = torch.matmul(inv_IA[:, ci], u)
            out_c = torch.matmul(q_exp[:, ci], s) * surv_in[:, ci] + torch.matmul(qk_dot[:, ci], w)
            outs.append(out_c)
            s = s * end_decay[:, ci] + torch.matmul(k_to_end[:, ci].transpose(-1, -2), w)

        out = torch.stack(outs, dim=1).permute(0, 1, 3, 2, 4).reshape(b, t_pad, self.kda_dim)[:, :t].to(x.dtype)
        if self.out_gate_proj is not None:
            out = out * torch.sigmoid(self.out_gate_proj(x))
        return self.o_proj(out)

    for m in model.modules():
        if isinstance(m, KimiDeltaAttentionV2):
            m.forward = MethodType(_chunked_forward, m)
            patched += 1
    return patched


def extract_lora_state(model: ACEDv2Model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}


def forward_hidden_checkpointed(
    model: ACEDv2Model,
    input_ids: torch.Tensor,
    seg_ids: torch.Tensor | None,
    kv_quant_bits: int | None,
    use_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient ACEDv2Model forward returning final hidden states [B, T, D] + z_loss."""
    emb = model.embed(input_ids)
    b, t, _ = emb.shape
    device = emb.device
    pos_ids = compute_segment_positions(seg_ids, b, t, device)
    cos, sin = build_imrope_cache(pos_ids, model.cfg.head_dim, model.cfg.imrope_sections, model.cfg.rope_theta)
    cu_seqlens = None
    if device.type == "cuda" and model.cfg.use_kda:
        from model_v2 import build_varlen_cu_seqlens
        cu_seqlens = build_varlen_cu_seqlens(seg_ids, b, t, device)

    h = emb
    for layer in model.enc_layers:
        if use_ckpt and model.training:
            h = checkpoint(
                lambda _x, _l=layer: _l(_x, cos, sin, seg_ids=seg_ids, cu_seqlens=cu_seqlens, block_mask=None),
                h,
                use_reentrant=False,
            )
        else:
            h = layer(h, cos, sin, seg_ids=seg_ids, cu_seqlens=cu_seqlens, block_mask=None)

    enc_out = model.enc_norm(h)
    k_glob, v_glob = model.kv_global_proj(enc_out).chunk(2, dim=-1)
    if kv_quant_bits == 8:
        from model_v2 import fake_quant_sym_ste
        k_glob = fake_quant_sym_ste(k_glob.float(), 127).to(k_glob.dtype)
        v_glob = fake_quant_sym_ste(v_glob.float(), 127).to(v_glob.dtype)
    elif kv_quant_bits == 4:
        from model_v2 import fake_quant_sym_ste
        k_glob = fake_quant_sym_ste(k_glob.float(), 127).to(k_glob.dtype)
        v_glob = fake_quant_sym_ste(v_glob.float(), 7).to(v_glob.dtype)

    if model.bridge_proj is not None:
        h_dec = model.bridge_proj(enc_out) + model.bridge_emb_alpha.to(emb.dtype) * model.emb_norm(emb)
    else:
        h_dec = enc_out + emb

    z_total = torch.zeros((), device=device, dtype=torch.float32)
    for layer in model.dec_layers:
        if use_ckpt and model.training:
            h_dec, z_l = checkpoint(
                lambda _x, _l=layer: _l(_x, cos, sin, k_lat=k_glob, v_lat=v_glob, seg_ids=seg_ids),
                h_dec,
                use_reentrant=False,
            )
        else:
            h_dec, z_l = layer(h_dec, cos, sin, k_lat=k_glob, v_lat=v_glob, seg_ids=seg_ids)
        z_total = z_total + z_l.float()

    return model.dec_norm(h_dec), z_total


def chunked_lm_loss(model: ACEDv2Model, hidden: torch.Tensor, labels: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """Compute shifted next-token CE in chunks without F.cross_entropy(-100) or host sync (TPU/XLA-safe)."""
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    y_shift = labels[:, 1:].reshape(-1)
    valid_all = y_shift != -100
    n_valid = valid_all.float().sum().clamp(min=1.0)
    safe_y = torch.where(valid_all, y_shift, torch.zeros_like(y_shift))

    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for s in range(0, h_shift.shape[0], chunk_size):
        hc = h_shift[s : s + chunk_size]
        yc = safe_y[s : s + chunk_size]
        mc = valid_all[s : s + chunk_size].float()
        logits = model.lm_head(hc).float()
        log_probs = F.log_softmax(logits, dim=-1)
        tok_nll = -log_probs.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
        total_loss = total_loss + (tok_nll * mc).sum()
    return total_loss / n_valid


@torch.no_grad()
def _diagnose_nan(model: ACEDv2Model, x: torch.Tensor, y: torch.Tensor, s: torch.Tensor, kv_bits: int | None) -> None:
    """Print exact stage where tensors become non-finite on accelerator."""
    def _chk(name: str, t: torch.Tensor) -> None:
        fin = bool(torch.isfinite(t).all().item())
        amax = float(t.float().abs().max().item()) if fin else float("nan")
        print(f"  [nan-diag] {name}: finite={fin} max_abs={amax:.4g}", flush=True)

    emb = model.embed(x)
    _chk("embed", emb)
    b, t, _ = emb.shape
    pos_ids = compute_segment_positions(s, b, t, emb.device)
    cos, sin = build_imrope_cache(pos_ids, model.cfg.head_dim, model.cfg.imrope_sections, model.cfg.rope_theta)
    _chk("cos", cos)
    h = emb
    for li, layer in enumerate(model.enc_layers):
        h = layer(h, cos, sin, seg_ids=s, cu_seqlens=None, block_mask=None)
        _chk(f"enc[{li}]", h)
    enc_out = model.enc_norm(h)
    _chk("enc_norm", enc_out)
    k_glob, v_glob = model.kv_global_proj(enc_out).chunk(2, dim=-1)
    _chk("k_glob", k_glob)
    _chk("v_glob", v_glob)
    if kv_bits in (4, 8):
        from model_v2 import fake_quant_sym_ste
        k_glob = fake_quant_sym_ste(k_glob.float(), 127).to(k_glob.dtype)
        v_glob = fake_quant_sym_ste(v_glob.float(), 7 if kv_bits == 4 else 127).to(v_glob.dtype)
        _chk("k_glob_q", k_glob)
        _chk("v_glob_q", v_glob)
    h_dec = model.bridge_proj(enc_out) + model.bridge_emb_alpha.to(emb.dtype) * model.emb_norm(emb) if model.bridge_proj is not None else (enc_out + emb)
    _chk("bridge", h_dec)
    for li, layer in enumerate(model.dec_layers):
        h_dec, z_l = layer(h_dec, cos, sin, k_lat=k_glob, v_lat=v_glob, seg_ids=s)
        _chk(f"dec[{li}]", h_dec)
        _chk(f"dec[{li}].z", z_l)
    hn = model.dec_norm(h_dec)
    _chk("dec_norm", hn)
    l0 = chunked_lm_loss(model, hn, y)
    _chk("lm_loss", l0)


def load_base_model(base_path: Path, cfg_override: str | None = None, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32) -> tuple[ACEDv2Model, ModelConfigV2, str]:
    ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    cfg_name = cfg_override or ckpt.get("cfg_name", "v2_1b5")
    cfg = CFG_MAP[cfg_name]()
    cfg.use_grouped_mm = False
    model = ACEDv2Model(cfg)
    sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=dtype)
    return model, cfg, cfg_name


@torch.no_grad()
def merge_lora_to_base(base_path: Path, lora_path: Path, out_path: Path) -> None:
    ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    cfg_name = ckpt.get("cfg_name", "v2_1b5")
    cfg = CFG_MAP[cfg_name]()
    cfg.use_grouped_mm = False
    base_sd = dict(ckpt.get("model") or ckpt.get("state_dict") or ckpt)
    lora_sd = torch.load(lora_path, map_location="cpu", weights_only=False)
    meta = lora_sd.get("meta", {}) if "lora" in lora_sd else {}
    l_weights = lora_sd["lora"] if "lora" in lora_sd else lora_sd

    r_default = meta.get("r", 16)
    alpha_default = meta.get("alpha", 32.0)
    moe_r = meta.get("moe_r", 8)
    moe_alpha = float(moe_r * 2)

    merged = {k: v.clone() for k, v in base_sd.items()}
    linear_prefixes = {lk[: -len(".lora_A")] for lk in l_weights if lk.endswith(".lora_A")}

    n_merged = 0
    for pref in sorted(linear_prefixes):
        w_key = f"{pref}.weight"
        if w_key in merged:
            A = l_weights[f"{pref}.lora_A"].float()
            B = l_weights[f"{pref}.lora_B"].float()
            r_eff = A.shape[0]
            scale = alpha_default / r_eff if r_eff == r_default else float(r_eff * 2) / r_eff
            orig_dtype = merged[w_key].dtype
            merged[w_key] = (merged[w_key].float() + (B @ A) * scale).to(orig_dtype)
            n_merged += 1

    for i in range(cfg.dec_layers):
        p = f"dec_layers.{i}.moe"
        if f"{p}.gu_lora_A" in l_weights:
            ga = l_weights[f"{p}.gu_lora_A"].float()
            gb = l_weights[f"{p}.gu_lora_B"].float()
            da = l_weights[f"{p}.dn_lora_A"].float()
            db = l_weights[f"{p}.dn_lora_B"].float()
            sc = moe_alpha / ga.shape[2]
            merged[f"{p}.w_gate_up"] = (merged[f"{p}.w_gate_up"].float() + torch.bmm(ga, gb) * sc).to(merged[f"{p}.w_gate_up"].dtype)
            merged[f"{p}.w_down"] = (merged[f"{p}.w_down"].float() + torch.bmm(da, db) * sc).to(merged[f"{p}.w_down"].dtype)
            n_merged += 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg_name": cfg_name, "step": ckpt.get("step", 0), "model": merged}, out_path)
    print(f"Merged {n_merged} LoRA adapters into {out_path} ({out_path.stat().st_size / 1e9:.3f} GB)")


def run_quick_sanity() -> None:
    """CPU fast test: tiny model LoRA (static_xla=True) train step + merge exact parity check."""
    import tempfile

    torch.manual_seed(0)
    cfg = v2_tiny()
    cfg.use_grouped_mm = False
    base_m = ACEDv2Model(cfg)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_p = td_p / "base.pt"
        lora_p = td_p / "lora.pt"
        merged_p = td_p / "merged.pt"
        torch.save({"cfg_name": "v2_tiny", "step": 0, "model": base_m.state_dict()}, base_p)

        m, _, _ = load_base_model(base_p, "v2_tiny", torch.device("cpu"), torch.float32)
        attach_chunked_kda(m, chunk_size=16)
        wrapped = apply_lora(m, r=4, alpha=8.0, moe_r=2, lora_head=True, dropout=0.0, static_xla=True)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)

        x = torch.randint(0, cfg.vocab_size, (1, 32))
        y = x.clone()
        y[:, :8] = -100
        seg = torch.ones_like(x)
        seg[:, 16:] = 2
        for _ in range(3):
            opt.zero_grad()
            h, z = forward_hidden_checkpointed(m, x, seg, kv_quant_bits=4, use_ckpt=True)
            loss = chunked_lm_loss(m, h, y, chunk_size=16) + z
            loss.backward()
            opt.step()

        m.eval()
        with torch.no_grad():
            h_lora, _ = forward_hidden_checkpointed(m, x, seg, kv_quant_bits=None, use_ckpt=False)
            logits_lora = m.lm_head(h_lora)

        torch.save({"meta": {"r": 4, "alpha": 8.0, "moe_r": 2}, "lora": extract_lora_state(m)}, lora_p)
        merge_lora_to_base(base_p, lora_p, merged_p)

        m_merged, _, _ = load_base_model(merged_p, "v2_tiny", torch.device("cpu"), torch.float32)
        m_merged.eval()
        with torch.no_grad():
            h_mg, _ = forward_hidden_checkpointed(m_merged, x, seg, kv_quant_bits=None, use_ckpt=False)
            logits_mg = m_merged.lm_head(h_mg)

        diff = (logits_lora - logits_mg).abs().max().item()
        print(f"[QUICK SANITY] wrapped={len(wrapped)} modules | loss={loss.item():.4f} | lora vs merged max_diff={diff:.3e}")
        assert diff < 1e-4, f"LoRA merge mismatch: {diff}"


@torch.no_grad()
def evaluate_val(
    model: ACEDv2Model,
    val_toks: np.ndarray,
    val_lbls: np.ndarray,
    val_segs: np.ndarray,
    device: torch.device,
    kv_bits: int | None,
    backend: str = "cpu",
    xm=None,
    max_rows: int = 8,
    debug_rows: bool = False,
) -> float:
    model.eval()
    losses = []
    for i in range(min(len(val_toks), max_rows)):
        x = torch.from_numpy(val_toks[i : i + 1].astype(np.int64)).to(device)
        raw_y = val_lbls[i : i + 1].astype(np.int64)
        y = torch.from_numpy(np.where(raw_y == 65535, -100, raw_y)).to(device)
        s = torch.from_numpy(val_segs[i : i + 1].astype(np.int64)).to(device)
        h, _ = forward_hidden_checkpointed(model, x, s, kv_bits, use_ckpt=False)
        l = chunked_lm_loss(model, h, y)
        _sync_device(backend, xm)
        lv = float(l.item())
        if debug_rows:
            print(f"  [val] row {i}: ce={lv:.4f}", flush=True)
        if not math.isfinite(lv):
            print(f"[val] Non-finite ce={lv} on row {i}! Running stage diagnostics...", flush=True)
            _diagnose_nan(model, x, y, s, kv_bits)
            raise RuntimeError(f"Aborting: val row {i} ce={lv}")
        losses.append(lv)
    model.train()
    return sum(losses) / max(len(losses), 1)


def train(args: argparse.Namespace) -> None:
    tpu_backend, xm, tpu_dev = _detect_tpu_backend() if not torch.cuda.is_available() else (None, None, None)
    rank = 0
    world_size = 1
    if xm is not None:
        try:
            rank = int(xm.get_ordinal())
            world_size = int(xm.xrt_world_size())
        except Exception:
            rank, world_size = 0, 1
    is_master = rank == 0

    def log(msg: str) -> None:
        if is_master:
            print(msg, flush=True)

    if tpu_dev is not None:
        device = tpu_dev
        backend = tpu_backend
        base_dtype = torch.bfloat16
        static_xla = True
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        backend = "cuda"
        use_bf16 = torch.cuda.is_bf16_supported()
        base_dtype = torch.bfloat16 if use_bf16 else torch.float16
        static_xla = False
    else:
        device = torch.device("cpu")
        backend = "cpu"
        base_dtype = torch.float32
        static_xla = False

    local_accum = max(1, args.grad_accum // max(1, world_size))
    log(
        f"Backend={backend}, device={device}, rank={rank}/{world_size}, base_dtype={base_dtype}, "
        f"static_xla={static_xla}, kv_bits={args.kv_bits}, batch={args.batch_size}, local_accum={local_accum}"
    )

    log(f"[init] loading base checkpoint {args.base}...")
    model, cfg, cfg_name = load_base_model(args.base, args.cfg, device=device, dtype=base_dtype)
    if backend == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
        model._build_block_masks = lambda b, t, dev, seg_ids: (None, None)

    n_kda = 0
    if backend in ("tpu_native", "tpu_xla"):
        try:
            torch.set_float32_matmul_precision("medium")
        except Exception:
            pass
        n_kda = attach_chunked_kda(model, chunk_size=8)
    elif backend == "cuda":
        from model_v2 import _get_chunk_kda
        if _get_chunk_kda() is None:
            n_kda = attach_chunked_kda(model, chunk_size=16)

    wrapped = apply_lora(
        model,
        r=args.r,
        alpha=args.alpha,
        moe_r=args.moe_r,
        lora_head=not args.no_lora_head,
        dropout=args.dropout,
        static_xla=static_xla,
    )
    start_step = 0
    if args.resume_lora is not None and args.resume_lora.exists():
        r_ckpt = torch.load(args.resume_lora, map_location="cpu", weights_only=False)
        r_sd = r_ckpt.get("lora") or r_ckpt
        missing, unexpected = model.load_state_dict(r_sd, strict=False)
        start_step = int(r_ckpt.get("step", 0))
        log(f"[resume] loaded {len(r_sd)} LoRA tensors from {args.resume_lora} (start_step={start_step}, unexpected={len(unexpected)})")
    # Place newly created FP32 LoRA parameters onto target device
    model.to(device=device)
    _sync_device(backend, xm)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    log(f"LoRA wrapped {len(wrapped)} modules (chunked_kda={n_kda}) | trainable={n_train / 1e6:.2f}M / {n_tot / 1e6:.1f}M ({100.0 * n_train / n_tot:.2f}%)")

    ds = np.load(args.data)
    tr_toks, tr_lbls, tr_segs = ds["train_tokens"], ds["train_labels"], ds["train_segs"]
    va_toks, va_lbls, va_segs = ds["val_tokens"], ds["val_labels"], ds["val_segs"]
    log(f"Dataset loaded: train_rows={len(tr_toks)}, val_rows={len(va_toks)}, seq_len={tr_toks.shape[1]}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(backend == "cuda" and base_dtype == torch.float16))

    if is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"cfg_name": cfg_name, "r": args.r, "alpha": args.alpha, "moe_r": args.moe_r}

    if is_master:
        log("[step 0] evaluating initial val_ce...")
        val0 = evaluate_val(model, va_toks, va_lbls, va_segs, device, args.kv_bits, backend=backend, xm=xm, debug_rows=True)
        log(f"[step 0] val_ce={val0:.4f}")
    if xm is not None and world_size > 1:
        xm.rendezvous("init_val")

    model.train()
    rng = np.random.default_rng(1234 + start_step + rank * 100003)
    row_order = rng.permutation(len(tr_toks))
    cursor = 0

    def next_sample():
        nonlocal row_order, cursor
        if cursor + args.batch_size > len(row_order):
            row_order = rng.permutation(len(tr_toks))
            cursor = 0
        idxs = row_order[cursor : cursor + args.batch_size]
        cursor += args.batch_size
        x = torch.from_numpy(tr_toks[idxs].astype(np.int64)).to(device)
        raw_y = tr_lbls[idxs].astype(np.int64)
        y = torch.from_numpy(np.where(raw_y == 65535, -100, raw_y)).to(device)
        s = torch.from_numpy(tr_segs[idxs].astype(np.int64)).to(device)
        return x, y, s

    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        warmup = max(10, args.steps // 15)
        if step <= warmup:
            lr_mul = step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mul = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mul

        opt.zero_grad(set_to_none=True)
        loss_tensor = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(local_accum):
            x, y, s = next_sample()
            if backend == "cuda":
                with torch.amp.autocast("cuda", dtype=base_dtype):
                    h, z = forward_hidden_checkpointed(model, x, s, args.kv_bits, use_ckpt=True)
                    loss = (chunked_lm_loss(model, h, y) + z) / float(local_accum)
                scaler.scale(loss).backward()
            else:
                h, z = forward_hidden_checkpointed(model, x, s, args.kv_bits, use_ckpt=True)
                loss = (chunked_lm_loss(model, h, y) + z) / float(local_accum)
                loss.backward()
            loss_tensor = loss_tensor + loss.detach()
            if xm is not None:
                xm.mark_step()

        if backend == "cuda":
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
        elif xm is not None:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            xm.optimizer_step(opt, barrier=True)
        else:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        model.update_moe_biases()

        if step % args.log_every == 0 or step == start_step + 1:
            _sync_device(backend, xm)
            if is_master:
                loss_val = float(loss_tensor.item())
                dt = time.time() - t0
                toks_s = ((step - start_step) * world_size * args.batch_size * local_accum * tr_toks.shape[1]) / max(dt, 1e-6)
                extra = f" vram={torch.cuda.max_memory_allocated() / 1e9:.2f}GB" if backend == "cuda" else ""
                log(f"[step {step:4d}/{args.steps}] train_loss={loss_val:.4f} lr={args.lr * lr_mul:.2e} tok/s={toks_s:.0f}{extra}")

        if step % args.save_every == 0:
            if xm is not None and world_size > 1:
                xm.rendezvous("before_save")
            if is_master:
                v = evaluate_val(model, va_toks, va_lbls, va_segs, device, args.kv_bits, backend=backend, xm=xm)
                log(f"[step {step:4d}] val_ce={v:.4f}")
                ckpt_p = args.out_dir / f"lora_step_{step:04d}.pt"
                torch.save({"meta": meta, "step": step, "val_ce": v, "lora": extract_lora_state(model)}, ckpt_p)
                _try_upload_file(ckpt_p, args.upload_url)
            if xm is not None and world_size > 1:
                xm.rendezvous("after_save")

    if xm is not None and world_size > 1:
        xm.rendezvous("before_final")
    if is_master:
        val_end = evaluate_val(model, va_toks, va_lbls, va_segs, device, args.kv_bits, backend=backend, xm=xm)
        final_p = args.out_dir / "lora_final.pt"
        torch.save({"meta": meta, "step": args.steps, "val_ce": val_end, "lora": extract_lora_state(model)}, final_p)
        _try_upload_file(final_p, args.upload_url)
        log(f"DONE step={args.steps} val_ce={val_end:.4f} | saved {final_p}")
    if xm is not None and world_size > 1:
        xm.rendezvous("after_final")


def _xla_mp_entry(index: int, args: argparse.Namespace) -> None:
    train(args)


def main() -> None:
    ap = argparse.ArgumentParser(description="TPU v5e-1 / T4 / Colab LoRA SFT Trainer for FlashLM")
    ap.add_argument("--quick-sanity", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--base", type=Path, default=Path("/var/tmp/flashlm_local/base_1b5_bf16.pt"))
    ap.add_argument("--cfg", type=str, default=None)
    ap.add_argument("--data", type=Path, default=Path("/var/tmp/flashlm_local/agentic_sft_2048.npz"))
    ap.add_argument("--lora", type=Path, default=Path("./out_agentic/lora_final.pt"))
    ap.add_argument("--out", type=Path, default=Path("./agentic_merged_1b5.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("./out_agentic"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--moe-r", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--no-lora-head", action="store_true")
    ap.add_argument("--kv-bits", type=int, default=4, choices=[0, 4, 8], help="Preserve CQAT STE (4=Q4V/Q8K)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=150)
    ap.add_argument("--resume-lora", type=Path, default=None, help="Resume LoRA weights and step from checkpoint")
    ap.add_argument("--upload-url", type=str, default=None, help="Optional HTTP POST endpoint to push checkpoints")
    args = ap.parse_args()

    if args.quick_sanity:
        run_quick_sanity()
        return
    if args.merge:
        merge_lora_to_base(args.base, args.lora, args.out)
        return
    if args.kv_bits == 0:
        args.kv_bits = None

    if not torch.cuda.is_available():
        is_native_tpu = (
            hasattr(torch, "accelerator")
            and torch.accelerator.is_available()
            and torch.accelerator.current_accelerator() is not None
            and torch.accelerator.current_accelerator().type == "tpu"
        )
        has_tpu_hw = os.environ.get("PJRT_DEVICE", "").upper() == "TPU" or os.path.exists("/dev/accel0") or os.path.exists("/dev/vfio/0")
        if not is_native_tpu and has_tpu_hw:
            try:
                import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore

                print("[init] Launching torch_xla multiprocessing across TPU chips...", flush=True)
                xmp.spawn(_xla_mp_entry, args=(args,), start_method="fork")
                return
            except Exception as exc:
                print(f"[init] xmp.spawn skipped ({exc}), falling back to single process...", flush=True)
    train(args)


if __name__ == "__main__":
    main()
