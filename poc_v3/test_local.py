import torch

from config import poc_modal, poc_tiny
from model import BaselineMoEModel, CEDModel
from optim import Muon3D, make_muon_and_adamw


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_shapes_and_gradients():
    cfg = poc_tiny()
    torch.manual_seed(42)
    b, t = 2, 32
    x = torch.randint(0, cfg.vocab_size, (b, t))
    # Simulated Turn-Reset: 2 segments of 16 tokens
    seg_ids = torch.cat([torch.zeros(b, 16, dtype=torch.long), torch.ones(b, 16, dtype=torch.long)], dim=1)

    ced = CEDModel(cfg)
    opt = torch.optim.AdamW(ced.parameters(), lr=1e-3)
    losses = []
    for step in range(4):
        opt.zero_grad()
        _, loss = ced(x, labels=x, seg_ids=seg_ids)
        assert not torch.isnan(loss) and not torch.isinf(loss), f"NaN/Inf at step {step}"
        loss.backward()
        if step == 0:
            # Verify Encoder L0 and L_low receive non-zero gradients
            g_enc0 = ced.enc_layers[0].attn.q_proj.weight.grad
            g_kv_low = ced.kv_low_proj.weight.grad
            assert g_enc0 is not None and g_enc0.abs().sum() > 0, "Encoder L0 grad is zero!"
            assert g_kv_low is not None and g_kv_low.abs().sum() > 0, "kv_low_proj grad is zero!"
        opt.step()
        losses.append(loss.item())

    base = BaselineMoEModel(cfg, n_layers=6)
    _, base_loss = base(x, labels=x)
    base_loss.backward()

    # Exp 3 & 4 sanity: KDA 3:1 + Muon3D + AdamW
    kda_cfg = poc_tiny()
    kda_cfg.use_kda = True
    ced_kda = CEDModel(kda_cfg)
    m2d, m3d, adam_p, lr_m, lr_a = make_muon_and_adamw(ced_kda)
    assert len(m3d) > 0, "Muon3D must capture 3D MoE expert weights!"
    opt_m = Muon3D(m2d, m3d, lr=lr_m)
    opt_a = torch.optim.AdamW(adam_p, lr=lr_a)
    opt_m.zero_grad()
    opt_a.zero_grad()
    _, kda_loss = ced_kda(x, labels=x, seg_ids=seg_ids)
    kda_loss.backward()
    assert ced_kda.enc_layers[0].attn.a_log.grad is not None, "KDA a_log grad missing!"
    opt_m.step()
    opt_a.step()

    print(f"poc_tiny CED params: {count_params(ced)/1e6:.2f}M, losses: {[round(v, 3) for v in losses]}")
    print(f"poc_tiny CED+KDA+Muon3D params: {count_params(ced_kda)/1e6:.2f}M, loss0: {kda_loss.item():.3f} (3D_tensors={len(m3d)})")
    print(f"poc_tiny Baseline params: {count_params(base)/1e6:.2f}M, loss0: {base_loss.item():.3f}")

    # Check poc_modal exact parameter count on meta device (zero RAM!)
    with torch.device("meta"):
        m_cfg = poc_modal()
        m_ced = CEDModel(m_cfg)
        m_base = BaselineMoEModel(m_cfg, n_layers=14)
        print(f"poc_modal CED total params: {count_params(m_ced)/1e6:.1f}M")
        print(f"poc_modal Baseline total params: {count_params(m_base)/1e6:.1f}M")


if __name__ == "__main__":
    test_shapes_and_gradients()
