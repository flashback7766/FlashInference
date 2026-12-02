# ACED (FlashCED v3)

**ACED** — кодовое имя архитектуры `FlashCED v3`: асимметричный causal
encoder-decoder с двумя уровнями Global KV и Engram-памятью.

- Движок: **FlashInference**
- Архитектура: **ACED** (`FlashCED v3`)
- Модель: `FlashLM-19B-A2B` (боевая), `FlashLM-PoC-620M` (прокси на Modal)
- Референс: `poc_v3/model.py` (`CEDModel`) — исполняемая спецификация

## 1. Схема PoC (poc_modal)

| Параметр | Значение |
|---|---:|
| vocab | 49 152 |
| d_model / heads / head_dim | 768 / 12 / 64 |
| encoder | 8 dense layers, `KDA 3:1`, SWA `W=512`, `L7 = NoPE` |
| Global KV low | слой `L3`, `d=128`, Pre-RoPE, `Q8_0 K / Q4_0 V` |
| Global KV high | слой `L7`, `d=192`, NoPE, `Q8_0 K / Q4_0 V` |
| decoder | 12 layers: `L0 = Local Self`, odd `= Global Cross` |
| cross high range | `[dec_layers/3, dec_layers-3)` (PoC-формула) |
| MoE | 64 experts top-4, `n_ff=256` + shared `n_ff=512` |
| sliding window | 512 (local self) |
| seq / rope | 4096 / `theta=1e7` |

Encoder layer kinds (`use_kda=true`):

```
i % 4 != 3 && i != last  -> KDA
i % 4 == 3 && i != last  -> SWA (RoPE, W)
i == last                -> NoPE full attention (landmark dense for now)
```

Decoder layer kinds:

```
i % 2 == 0                                -> Local Self (SWA + turn reset)
i % 2 == 1 && high_start <= i < high_end  -> Cross to KV_high (NoPE)
otherwise                                 -> Cross to KV_low  (Pre-RoPE)
```

`high_start = dec_layers / 3`, `high_end = dec_layers - 3` by default.
Для 12 слоёв: low `1,3,9,11`, high `5,7`.
Для 24 слоёв: low `1,3,5,7,21,23`, high `9..19`.

## 2. GGUF-схема

`general.architecture = "aced"`.

### Metadata

| Ключ | Тип | Значение |
|---|---|---|
| `aced.vocab_size` | u32 | размер словаря |
| `aced.embedding_length` | u32 | `d_model` |
| `aced.attention.head_count` | u32 | heads |
| `aced.attention.head_count_kv` | u32 | KV heads local self |
| `aced.attention.key_length` | u32 | head_dim |
| `aced.encoder.block_count` | u32 | dense layers |
| `aced.encoder.feed_forward_length` | u32 | encoder FFN |
| `aced.encoder.kda_period` | u32 | default 4 |
| `aced.decoder.block_count` | u32 | decoder layers |
| `aced.decoder.cross_high_start` | u32 | optional override |
| `aced.decoder.cross_high_end` | u32 | optional override |
| `aced.expert_count` | u32 | routed experts |
| `aced.expert_used_count` | u32 | top-k |
| `aced.expert_feed_forward_length` | u32 | routed FFN |
| `aced.expert_shared_feed_forward_length` | u32 | shared FFN |
| `aced.global_kv.low_dim` | u32 | KV_low dim |
| `aced.global_kv.high_dim` | u32 | KV_high dim |
| `aced.global_kv.low_layer` | u32 | encoder layer index |
| `aced.attention.sliding_window` | u32 | SWA W |
| `aced.rope.freq_base` | f32 | RoPE theta |
| `aced.attention.layer_norm_rms_epsilon` | f32 | eps |
| `aced.aux_enc_weight` | f32 | encoder LM aux loss |
| `aced.expert_bias_lr` | f32 | router bias lr |
| `aced.use_kda` | bool | KDA encoder |
| `aced.use_kv_ste` | bool | fake Q8/Q4 STE |
| `aced.context_length` | u32 | trained seq |

### Tensors

GGUF dims are `[in, out, ...]`; data is row-major with dims[0] fastest,
i.e. `Linear` weights are stored as `[out][in]` (PyTorch `[out, in]` without
transpose). Packed experts are stored as `[E][out][in]` (transpose of the
PyTorch `[E][in][out]`).

```
token_embd.weight                 [d, vocab]
output.weight                     [d, vocab]
enc_norm.weight                   [d]
kv_low_proj.weight                [d, 2*low_dim]
kv_high_proj.weight               [d, 2*high_dim]

enc.{i}.attn_norm.weight          [d]
enc.{i}.ffn_norm.weight           [d]
enc.{i}.ffn_gate_up.weight        [d, 2*enc_ffn]
enc.{i}.ffn_down.weight           [enc_ffn, d]

# KDA (i % 4 != 3):
enc.{i}.kda_q.weight              [d, d]
enc.{i}.kda_k.weight              [d, d]
enc.{i}.kda_v.weight              [d, d]
enc.{i}.kda_g.weight              [d, d]
enc.{i}.kda_o.weight              [d, d]
enc.{i}.kda_beta.weight           [d, heads]
enc.{i}.kda_a_log                 [heads*head_dim]
enc.{i}.kda_dt_bias               [heads*head_dim]
enc.{i}.kda_q_norm.weight         [head_dim]
enc.{i}.kda_k_norm.weight         [head_dim]

# SWA / NoPE:
enc.{i}.attn_q.weight             [d, heads*head_dim]
enc.{i}.attn_k.weight             [d, kv_heads*head_dim]
enc.{i}.attn_v.weight             [d, kv_heads*head_dim]
enc.{i}.attn_o.weight             [heads*head_dim, d]
enc.{i}.attn_g.weight             [d, heads*head_dim]
enc.{i}.attn_q_norm.weight        [head_dim]
enc.{i}.attn_k_norm.weight        [head_dim]

dec.{i}.attn_norm.weight          [d]
dec.{i}.ffn_norm.weight           [d]
dec.{i}.ffn_gate_inp.weight       [d, n_experts]
dec.{i}.ffn_gate_up_shexp.weight  [d, 2*shared_ffn]
dec.{i}.ffn_down_shexp.weight     [shared_ffn, d]
dec.{i}.ffn_gate_up_exps.weight   [d, 2*exp_ffn, n_experts]
dec.{i}.ffn_down_exps.weight      [exp_ffn, d, n_experts]
dec.{i}.ffn_exp_bias              [n_experts]

# Local Self (dec.{i}.attn_q.weight, .attn_k, .attn_v, .attn_o, .attn_g, as above)
# Input norm for both branches: dec.{i}.attn_norm.weight (n1); MoE norm: dec.{i}.ffn_norm.weight (n2)
dec.{i}.attn_q_norm.weight        [head_dim]
dec.{i}.attn_k_norm.weight        [head_dim]

# Global Cross (uses dec.{i}.attn_norm.weight for the input norm):
dec.{i}.cross_q.weight            [d, heads*head_dim]
dec.{i}.cross_g.weight            [d, heads*head_dim]
dec.{i}.cross_o.weight            [heads*head_dim, d]
dec.{i}.cross_q_norm.weight       [head_dim]

dec_norm.weight                   [d]
```

Дополнительные заметки по семантике forward (должны совпадать 1:1 с `poc_v3/model.py`):

- `enc.{i}.kda_q_norm.weight` / `kda_k_norm.weight` и `attn_q_norm/attn_k_norm`: PoC определяет их,
  но KDA нормализует q/k через `F.normalize(p=2)`, а остальные используют RMSNorm; kda_*_norm выгружаются для точности схемы, в forward не участвуют.
- Cross-attention строго causal по префиксу `j < i`; для `i == 0` разрешён ключ `j = 0`.
- Если `aced.use_kv_ste = true`, `k_low/v_low/k_high/v_high` проходят per-32 symmetric fake-quant (K qmax=127, V qmax=7).
- `ffn_exp_bias` добавляется только к sigmoid-скорам при выборе top-k, веса берутся без биаса; `ffn_gate_inp` = router.

## 3. Локальный PoC-пайплайн

```sh
# 1. Экспорт чекпоинта Exp 4 в GGUF (F32, точные bf16 значения, ~2.5 GB для 620M)
python3 poc_v3/export_gguf.py \
  --config modal --kda \
  --checkpoint exp4_step1399.pt \
  --out exp4_step1399.gguf

# 2. Инспекция и forward по token IDs
cargo build --release -p flashmoe
./target/release/flashmoe aced-inspect exp4_step1399.gguf
./target/release/flashmoe aced-forward exp4_step1399.gguf \
  --tokens 1,2,3,4 --top 5

# 3. Сравнение с PyTorch CPU
python3 poc_v3/compare_aced.py \
  --checkpoint exp4_step1399.pt --gguf exp4_step1399.gguf \
  --tokens 1,2,3,4 --config modal --kda
```

CPU-reference намеренно без Vulkan: он нужен как оракул для будущих
шейдеров `KDA` и `Global KV`, а не для скорости. Длинные префиллы
(`>512` токенов) на нём будут медленными.
