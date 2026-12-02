import math
import torch


def make_muon_and_adamw(model, lr_muon: float = 0.01, lr_adamw: float = 6e-4):
    """Muon for packed 3D expert matrices only; AdamW for everything else.

    Attention/KDA projections stay on AdamW: Exp 4 showed that applying Muon 2D
    to them at lr=0.015 destabilized training (val_loss 7.85 @500 vs 4.20 for
    AdamW in Exp 3). The blueprint's "Muon3D" means expert tensors, not 2D.
    """
    muon_2d, muon_3d, adamw_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 3:
            # Packed MoE expert weights [n_experts, in, out]: orthogonalize each expert slice
            muon_3d.append(p)
        else:
            adamw_params.append(p)
    return muon_2d, muon_3d, adamw_params, lr_muon, lr_adamw


def newton_schulz_5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization for Muon (supports [..., M, N])."""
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
        self.params = list(params_2d) + list(params_3d)
        self.lr = lr
        self.momentum = momentum
        self.wd = wd
        self.buf = {p: torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params}

    def step(self):
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                buf = self.buf[p]
                buf.mul_(self.momentum).add_(p.grad.bfloat16())
                g_ortho = newton_schulz_5(p.grad.bfloat16().add(buf, alpha=self.momentum))
                scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))
                p.data.mul_(1.0 - self.lr * self.wd)
                p.data.add_(g_ortho.to(p.dtype), alpha=-self.lr * scale)

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
