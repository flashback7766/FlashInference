"""Modal H100 training & Step-0 Sanity Gate runner for v3 PoC ($34 budget).

Usage:
  modal run poc_v3/modal_train.py --exp step0   # ~$0.50, 200 steps benchmark + sanity gate
  modal run poc_v3/modal_train.py --exp exp1    # ~$8.00, Baseline 14L MoE (AdamW)
  modal run poc_v3/modal_train.py --exp exp2    # ~$10.00, CED + 2-level Global KV (AdamW)
  modal run poc_v3/modal_train.py --exp exp3    # ~$9.00, CED + KDA 3:1 (AdamW)
  modal run poc_v3/modal_train.py --exp exp4    # ~$6.50, Muon3D + AdamW on winner
"""

import math
import time
from pathlib import Path

import modal

app = modal.App("flashmoe-v3-poc")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.6.0",
        "triton>=3.2.0",
        "flash-linear-attention",
        "liger-kernel",
        "transformers",
        "datasets",
        "numpy",
    )
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .add_local_dir(Path(__file__).parent, remote_path="/root/poc_v3")
)


def make_muon_and_adamw(model, lr_muon: float = 0.01, lr_adamw: float = 6e-4):
    """Muon for packed 3D expert matrices only; AdamW for everything else."""
    import torch

    muon_2d, muon_3d, adamw_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 3:
            # Packed MoE expert weights [n_experts, in, out]: slice per expert in Muon
            muon_3d.append(p)
        else:
            adamw_params.append(p)
    return muon_2d, muon_3d, adamw_params, lr_muon, lr_adamw


def newton_schulz_5(g, steps: int = 5):
    """5-step Newton-Schulz orthogonalization for Muon (supports [..., M, N])."""
    import torch

    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = x @ x.transpose(-2, -1)
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x


class Muon3D:
    """Muon optimizer supporting both 2D layers and 3D packed MoE expert tensors."""

    def __init__(self, params_2d, params_3d, lr: float = 0.01, momentum: float = 0.95, wd: float = 0.0):
        import torch

        self.params = list(params_2d) + list(params_3d)
        self.lr = lr
        self.momentum = momentum
        self.wd = wd
        self.buf = {p: torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params}

    @staticmethod
    def _step_tensor(p, g, buf, lr, momentum, wd):
        import torch

        buf.mul_(momentum).add_(g.bfloat16())
        g_ortho = newton_schulz_5(g.bfloat16().add(buf, alpha=momentum))
        # Moonshot RMS scaling: 0.2 * sqrt(max(m, n))
        scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))
        p.data.mul_(1.0 - lr * wd)
        p.data.add_(g_ortho.to(p.dtype), alpha=-lr * scale)

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            self._step_tensor(p, p.grad, self.buf[p], self.lr, self.momentum, self.wd)

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()


@app.function(image=image, gpu="H100", timeout=10800, volumes={"/data": vol})
def run_experiment(
    exp: str = "step0",
    max_steps: int = 200,
    seq_len: int = 4096,
    mb: int = 8,
    ga: int = 8,
    start_step: int = 0,
    resume: str | None = None,
    shards_dir: str = "/data/shards",
):
    import sys
    sys.path.insert(0, "/root/poc_v3")
    import torch
    from config import poc_modal
    from model import BaselineMoEModel, CEDModel
    from optim import Muon3D, make_muon_and_adamw

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    cfg = poc_modal()
    cfg.use_grouped_mm = hasattr(torch, "_grouped_mm")
    cfg.use_kda = exp in ("exp3", "exp4")

    if exp == "exp1":
        model = BaselineMoEModel(cfg, n_layers=14).to(device=device, dtype=torch.bfloat16)
    else:
        model = CEDModel(cfg).to(device=device, dtype=torch.bfloat16)

    use_muon = exp == "exp4"
    if use_muon:
        m2d, m3d, adam_p, lr_m, lr_a = make_muon_and_adamw(model)
        opt_muon = Muon3D(m2d, m3d, lr=lr_m)
        opt_adam = torch.optim.AdamW(adam_p, lr=lr_a, weight_decay=0.1, fused=True)
    else:
        opt_muon = None
        opt_adam = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1, fused=True)

    # Continue training from a weights-only checkpoint (no optimizer state is saved).
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        src_step = ckpt.get("step", "?") if isinstance(ckpt, dict) else "?"
        print(f"[{exp}] resumed weights from {resume} (checkpoint step={src_step}); "
              f"optimizer state is fresh; global step {start_step}..{max_steps}; schedule total={max_steps}")

    tokens_per_step = mb * ga * seq_len
    shard_paths = sorted(Path(shards_dir).glob("shard_*.bin"))
    if len(shard_paths) >= 2 and exp != "step0":
        import numpy as np
        n_val = 2 if len(shard_paths) >= 6 else 1
        train_mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths[:-n_val]]
        val_mm = np.memmap(shard_paths[-1], dtype=np.uint16, mode="r")
        print(f"[{exp}] Shards({shards_dir}): Train={len(train_mmaps)} ({sum(len(m) for m in train_mmaps):,} tok), Val={len(val_mm):,} tok")
    else:
        train_mmaps = None
        val_mm = None

    def sample_batch(is_val: bool = False):
        if train_mmaps is None:
            return torch.randint(0, cfg.vocab_size, (mb, seq_len), device=device)
        batch = []
        for _ in range(mb):
            mm = val_mm if is_val else train_mmaps[int(torch.randint(0, len(train_mmaps), (1,)).item())]
            start = int(torch.randint(0, max(1, len(mm) - seq_len - 1), (1,)).item())
            batch.append(torch.from_numpy(mm[start : start + seq_len].astype("int64")))
        return torch.stack(batch, dim=0).to(device, non_blocking=True)

    @torch.no_grad()
    def run_eval(eval_batches: int = 8):
        model.eval()
        val_losses = []
        passkey_losses = []
        for _ in range(eval_batches):
            vx = sample_batch(is_val=True)
            vseg = (torch.arange(seq_len, device=device) // 2048).unsqueeze(0).expand(mb, -1) if exp != "exp1" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, vloss = model(vx, labels=vx, seg_ids=vseg) if exp != "exp1" else model(vx, labels=vx)
                val_losses.append(vloss.item())
                # Passkey @ 3.5K: plant 6-token key at pos 256..262 and repeat at pos -7..-1
                px = vx.clone()
                key = torch.randint(100, 10000, (mb, 6), device=device)
                px[:, 256:262] = key
                px[:, -7:-1] = key
                plogits, _ = model(px, labels=None, seg_ids=vseg) if exp != "exp1" else model(px, labels=None)
                if plogits is not None:
                    ploss = torch.nn.functional.cross_entropy(
                        plogits[:, -7:-2].reshape(-1, cfg.vocab_size),
                        px[:, -6:-1].reshape(-1),
                    )
                    passkey_losses.append(ploss.item())
        model.train()
        v_mean = sum(val_losses) / max(1, len(val_losses))
        p_mean = sum(passkey_losses) / max(1, len(passkey_losses)) if passkey_losses else 0.0
        return v_mean, p_mean

    warmup_steps = min(200, max(1, max_steps // 10))
    t0 = time.perf_counter()
    total_toks = 0
    for step in range(start_step, max_steps):
        # Cosine LR schedule
        if step < warmup_steps:
            lr_mult = (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt_adam.param_groups:
            pg["lr"] = lr_a * lr_mult
        if opt_muon:
            opt_muon.lr = lr_m * lr_mult

        if opt_muon:
            opt_muon.zero_grad()
        opt_adam.zero_grad()
        loss_acc = 0.0
        for _ in range(ga):
            x = sample_batch(is_val=False)
            seg_ids = None
            if exp != "exp1":
                # Simulated Turn-Reset: random segments [128..512] + 15% long segments [2048]
                s_len = 2048 if (step % 7 == 0) else int(torch.randint(128, 513, (1,)).item())
                seg_ids = (torch.arange(seq_len, device=device) // s_len).unsqueeze(0).expand(mb, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, labels=x, seg_ids=seg_ids) if exp != "exp1" else model(x, labels=x)
                (loss / ga).backward()
                loss_acc += loss.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if opt_muon:
            opt_muon.step()
        opt_adam.step()
        total_toks += tokens_per_step

        if step % 20 == 0 or step + 1 == max_steps:
            dt = time.perf_counter() - t0
            tps = total_toks / max(dt, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"[{exp}] step={step}/{max_steps} loss={loss_acc:.4f} tok/s={tps:,.0f} vram={vram_gb:.1f}GB")
            if math.isnan(loss_acc) or math.isinf(loss_acc):
                raise RuntimeError(f"NaN/Inf detected at step {step}")
            if exp == "step0" and step >= 60 and tps < 100_000:
                print(f"WARNING: throughput {tps:,.0f} tok/s below target, check Triton/grouped_mm kernels!")
        if ((step > 0 and step % 250 == 0) or step + 1 == max_steps) and step > start_step:
            if exp != "step0":
                v_loss, p_loss = run_eval(eval_batches=4)
                print(f"[{exp} EVAL] step={step} val_loss={v_loss:.4f} passkey_loss={p_loss:.4f}")
                if (step % 500 == 0 or step + 1 == max_steps) and step > start_step:
                    ckpt_path = Path(f"/data/checkpoints/{exp}_step{step}.pt")
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "exp": exp,
                            "step": step,
                            "model": model.state_dict(),
                            "val_loss": v_loss,
                            "passkey_loss": p_loss,
                        },
                        ckpt_path,
                    )
                    vol.commit()
                    print(f"[{exp} CKPT] saved {ckpt_path} ({ckpt_path.stat().st_size / 1e9:.2f} GB)")


@app.local_entrypoint()
def main(
    exp: str = "step0",
    steps: int = 200,
    resume: str | None = None,
    start_step: int = 0,
    mb: int = 8,
    ga: int = 8,
    seq_len: int = 4096,
    shards_dir: str = "/data/shards",
):
    run_experiment.remote(
        exp=exp,
        max_steps=steps,
        seq_len=seq_len,
        mb=mb,
        ga=ga,
        start_step=start_step,
        resume=resume,
        shards_dir=shards_dir,
    )
