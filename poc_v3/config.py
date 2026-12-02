from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str
    vocab_size: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    enc_layers: int
    enc_ffn: int
    dec_layers: int
    n_experts: int
    top_k: int
    exp_ffn: int
    shared_ffn: int
    kv_low_dim: int
    kv_high_dim: int
    kv_low_layer: int
    swa_window: int
    aux_enc_weight: float = 0.1
    aux_bias_lr: float = 1e-3
    use_kv_ste: bool = True
    use_kda: bool = False
    use_grouped_mm: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def poc_tiny() -> ModelConfig:
    """Tiny config for fast CPU sanity & gradient flow tests."""
    return ModelConfig(
        name="poc_tiny",
        vocab_size=1024,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        enc_layers=4,
        enc_ffn=256,
        dec_layers=6,
        n_experts=8,
        top_k=2,
        exp_ffn=64,
        shared_ffn=128,
        kv_low_dim=32,
        kv_high_dim=64,
        kv_low_layer=1,
        swa_window=64,
        aux_enc_weight=0.1,
        use_kv_ste=True,
    )


def poc_modal() -> ModelConfig:
    """Isomorphic proxy for $34 Modal H100 PoC (~578M total / ~109M active)."""
    return ModelConfig(
        name="poc_modal",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        enc_layers=8,
        enc_ffn=1920,
        dec_layers=12,
        n_experts=64,
        top_k=4,
        exp_ffn=256,
        shared_ffn=512,
        kv_low_dim=128,
        kv_high_dim=192,
        kv_low_layer=3,
        swa_window=512,
        aux_enc_weight=0.1,
        use_kv_ste=True,
    )


@dataclass
class ModelConfigV2:
    """ACED v2 configuration supporting O(1) Encoder, Unified KV_global, IMRoPE, Suffix Prefill & CET."""

    name: str
    vocab_size: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    kda_heads: int
    kda_head_dim: int
    enc_layers: int
    enc_ffn: int
    dec_layers: int
    dec_swa_layers: tuple[int, ...]
    n_experts: int
    top_k: int
    exp_ffn: int
    shared_ffn: int
    kv_global_dim: int
    kv_global_nope_heads: int
    swa_window: int
    train_seq_len: int = 4096
    rope_theta: float = 10_000_000.0
    imrope_sections: tuple[int, int, int] = (11, 11, 10)
    kda_decay_max: float = -1e-6
    aux_bias_lr: float = 1e-3
    router_z_loss_weight: float = 1e-4
    pad_token_id: int = 1
    # Ablation & feature toggles
    use_kda: bool = True
    use_kda_conv4: bool = True
    use_kda_out_gate: bool = True
    use_residual_bridge: bool = True
    use_causal_le_cross: bool = True
    use_cross_k_norm: bool = True
    use_null_sink: bool = True
    use_log_n: bool = True
    use_kv_ste: bool = False
    use_grouped_mm: bool = False
    cet_hook_layer: int = 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_global_heads(self) -> int:
        return self.kv_global_dim // self.head_dim


def v2_tiny() -> ModelConfigV2:
    """Tiny CPU sanity config for ACED v2."""
    return ModelConfigV2(
        name="v2_tiny",
        vocab_size=1024,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        kda_heads=2,
        kda_head_dim=64,
        enc_layers=4,
        enc_ffn=256,
        dec_layers=6,
        dec_swa_layers=(4,),
        n_experts=8,
        top_k=2,
        exp_ffn=64,
        shared_ffn=64,
        kv_global_dim=64,
        kv_global_nope_heads=1,
        swa_window=32,
        imrope_sections=(6, 5, 5),
        train_seq_len=128,
    )


def v2_poc() -> ModelConfigV2:
    """PoC-620M (v2): strict validation target before 1.5B-A0.3B pretrain (all dims % 256 == 0)."""
    return ModelConfigV2(
        name="v2_poc",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        kda_heads=6,
        kda_head_dim=128,
        enc_layers=8,
        enc_ffn=1536,
        dec_layers=12,
        dec_swa_layers=(8,),
        n_experts=32,
        top_k=2,
        exp_ffn=512,
        shared_ffn=256,
        kv_global_dim=256,
        kv_global_nope_heads=2,
        swa_window=512,
        imrope_sections=(11, 11, 10),
        train_seq_len=4096,
        use_grouped_mm=True,
    )


def v2_1b5() -> ModelConfigV2:
    """FlashLM-1.5B-A0.3B: 1.503B total, ~312M active non-embed (~0.10B Enc + ~0.21B Dec), 64K vocab."""
    return ModelConfigV2(
        name="v2_1b5",
        vocab_size=65536,
        d_model=1024,
        n_heads=16,
        n_kv_heads=4,
        kda_heads=8,
        kda_head_dim=128,
        enc_layers=8,
        enc_ffn=2560,
        dec_layers=16,
        dec_swa_layers=(12,),
        n_experts=16,
        top_k=2,
        exp_ffn=1536,
        shared_ffn=256,
        kv_global_dim=256,
        kv_global_nope_heads=2,
        swa_window=512,
        imrope_sections=(11, 11, 10),
        train_seq_len=4096,
        use_grouped_mm=True,
    )
