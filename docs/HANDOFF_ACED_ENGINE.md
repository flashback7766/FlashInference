# Handoff — ACED (`FlashLM`, code-name `project-anzu`) + FlashInference engine prep

> Дополняет `/home/flashback/.gemini/antigravity/brain/d542faed-1811-46ae-ae7a-0c5855508afd/handoff_flashmoe_v3.md`.
> Этот файл актуализирован после полного ренейма `Anzu → ACED / FlashLM` и реализации инкрементального `AcedSession` + `aced-parity` + `aced-gen`.

---

## 1. Имена (зафиксированы через `/grill-me`)

- **ACED** (*Asymmetrical Causal Encoder-Decoder*) — имя архитектуры (`general.architecture = "aced"`, все ключи `aced.*`, модуль `crates/flashmoe-core/src/aced.rs`).
- **FlashLM** — линейка моделей поверх ACED: **FlashLM-19B-A2B** (боевая), **FlashLM-PoC-620M** (`poc_modal`), **FlashLM-PoC-tiny**.
- **project-anzu** — кодовое название проекта на этапе PoC.
- **FlashInference** — движок; **FlashAgent** — агент.

## 2. Что сделано в этой сессии

### 2a. Честный Exp 4 (`Muon3D + AdamW`)

**Найден и исправлен реальный баг — был ТОЛЬКО в Exp 4** (`poc_v3/modal_train.py`, `poc_v3/optim.py`, зеркально):
1. `Muon3D(wd=0.1)` при `lr=0.015` → `p *= 1 - lr*wd = 0.9985` **каждый шаг**. За 500 шагов `0.9985^500 ≈ 0.47` (53% весов «сгнило»). Exp 1–3 на AdamW этого не имеют (там `1-6e-4*0.1`). Исправлено `wd=0.0`, `lr=0.01`.
2. `make_muon_and_adamw` первоначально клал **все 2D** attention/KDA-проекции в Muon; докстринг утверждал KDA→AdamW. В плане `Muon3D + AdamW` = **Muon только на 3D `[E, in, out]`-экспертах, всё остальное AdamW**. Исправлено.
3. `poc_v3/optim.py` синхронизирован.

**Измерение (сломанный vs исправленный Exp 4):**

| step | Exp 3 AdamW | Exp 4 сломанный | Exp 4 исправленный |
|---:|---:|---:|---:|
| 250 val | 5.6542 | 7.3557 | 5.9638 |
| 500 val | **4.1966** | 7.8471 | **5.1771** |

**Честный вывод:** исправленный Exp 4 здоров (нет дивергенции после warmup, `tok/s ~72k`, VRAM 47.1GB), но **Muon-на-экспертах не бьёт Exp 3** на этом прокси/бюджете. **Exp 3 = лучшее качество** (`val 3.6471 @1399`, `passkey 13.1225` vs random≈10.8); **Exp 1 baseline `2.8543`**, но другая архитектура. **Exp 2 `3.7527`.**

**Оптимизатор больше не подозреваем**; локальный pre-flight `/tmp/opencode/exp4_check.py` проходит (покрытие параметров без дублей/пропусков, NS устойчив, `split 453.0M Muon-3D / 171.8M AdamW`, loss падает).

### 2b. Дообучение Exp 4 500→1400 — запущено и ОСТАНОВЛЕНО

- Реализован `--resume` + `--start-step` в `modal_train.py`; LR-schedule НЕ сбрасывается (глобальный шаг, `warmup=140 total=1400`).
- Команда: `python3 -m modal run poc_v3/modal_train.py --exp exp4 --steps 1400 --start-step 500 --resume /data/checkpoints/exp4_step500.pt`
- **Важно:** чекпоинты `exp4_step*.pt` = **только веса**, нет optimizer-state. Это «продолжить с весов», не бит-точный resume; Muon-momentum + Adam-моменты стартуют с нуля; на стыке возможен короткий провал.
- Остановлен на ~шаге 560 (app `ap-MU7wMRC71WUEh6SoZM6hwz` `stopped`, `running poc apps: []`). До шага 1000 не дошёл → **`exp4_step1000.pt`/`exp4_step1399.pt` НЕ созданы**. `exp4_step500.pt` не трогается. `exp4_step500`-эквивалент остаётся тестовым фикстурным чекпоинтом.

### 2c. Движок подготовлен к PoC (Anzu)

**Изолированный модуль, qwen35moe-путь НЕ тронут.**

- `crates/flashmoe-core/src/anzu.rs` (новый): `AnzuConfig` (парс `anzu.*`, валидация), `AnzuModel::open`, загрузчик тензоров (`F32/F16/Q8_0/Q4_0` через `gemv::dequant_row_into`), **полный CPU-f32 forward** `forward(tokens) -> [t, vocab]`. `pub mod anzu;` в `lib.rs`. `cargo test`/`build` чисто, `cargo check` без warnings.
- **KDA** точно как `KimiDeltaAttention` CPU-fallback: delta-rule state `[D_k,D_v]`, `g=-softplus(g_proj+dt_bias)*exp(a_log.clamp(-10,4))`, `g.clamp(-15,-1e-4)`, `decay=exp(clamp(g,-10,0))`, `beta=sigmoid`, L2 q/k, RoPE нет, seg-reset только train.
- **GatedSelfAttention**: q/k RMSNorm(head_dim), RoPE halves θ=1e7, sigmoid-gate, `1/sqrt(hd)`, SWA `W`, causal; GQA `rep=nh/nkv`.
- **GlobalCrossAttention**: `n1`-norm input, `cross_q_norm`, sigmoid `cross_g`, o_proj; RoPE на q+k если `!use_high` (KV_low Pre-RoPE), NoPE если high; **строго causal `j < i`, `mask[0,0]=true`**; `KV_low` из `kv_low_src` (выход `enc.kv_low_layer`), `KV_high` из `enc_out`; `kv_low_proj/kv_high_proj` chunk → k,v.
- **KV STE**: `fake_quant_sym` per-32, `qmax=127` K / `qmax=7` V, если `anzu.use_kv_ste`.
- **MoE**: sigmoid scores, `+ffn_exp_bias` ТОЛЬКО для top-k, веса нормализуются, `top_k`, shared SwiGLU, **packed 3D `[out,in,E]`** (см. ниже про layout!), `ffn_exp_bias`.
- **CLI** (`flashmoe-cli`): `anzu-inspect <model> [--tensors]`, `anzu-forward <model> --tokens a,b,c [--dump out.bin] [--top N]`. `cargo build --release -p flashmoe`.
- `docs/ANZU.md`: полная схема GGUF + pipeline.

### 2d. GGUF-схема Anzu + экспортёр + сверка

- `poc_v3/export_gguf.py`: `CEDModel` чекпоинт (`{"model": state_dict,...}`) → **GGUF v3 `anzu`, F32**, точные bf16 значения. `--config modal|tiny --kda --checkpoint --out`.
- `poc_v3/compare_anzu.py`: PyTorch CPU f32 vs Rust dump; `max_abs_diff`, `top-1 match`, `OK`. Авто-запускает `flashmoe anzu-forward`.
- **НУМЕРИЧЕСКИЙ ПАРИТЕТ (самое важное):**
  - `Anzu-PoC-tiny` (enc=4/dec=6, KDA, STE): `max_abs_diff ~1e-6`, top-1 100%.
  - `Anzu-PoC-620M` exp4_step500: **`max_abs_diff ~1.7e-5..1.9e-5`, `mean ~1.8e-6`, top-1 100%** (4-token и seq=32).
- Схема см. `docs/ANZU.md`; кратко:
  - `general.architecture="anzu"`, `anzu.*` metadata (`vocab_size`,`embedding_length`,`head_count`,`head_count_kv`,`key_length`,`encoder.block_count`,`encoder.feed_forward_length`,`kda_period`,`decoder.block_count`,`cross_high_start/end`,`expert_count`,`expert_used_count`,`expert_feed_forward_length`,`expert_shared_feed_forward_length`,`global_kv.{low_dim,high_dim,low_layer}`,`sliding_window`,`context_length`,`rope.freq_base`,`attention.layer_norm_rms_epsilon`,`aux_enc_weight`,`expert_bias_lr`,`use_kda`,`use_kv_ste`).
  - **GGUF dims order = `[fastest,...]`, dims[0]=n_in; memory `[out][in]` row-major.**
  - **LAYOUT-ФИКС, который нашли:** `poc_v3` хранит экспертов **`[E, in, out]`** (`x @ W[e]`, НЕ nn.Linear!). Для GGUF экспортёр **транспонирует** `.transpose(1,2)`. `ffn_gate_up_exps [d,2f,E]`, `ffn_down_exps [f,d,E]`. Остальное (`nn.Linear`, norms, KDA, cross, shared, router, embed/head) = torch `[out,in]`, dims reversed, **без транспонирования**.
  - `token_embd [d,vocab]`, `output [d,vocab]`, `enc.{i}.kda_{q,k,v,g,o} [d,d]`, `kda_beta [d,H]`, `kda_a_log/dt_bias [H*hd]`, `enc.{i}.attn_{q,k,v,o,g}`, `dec.{i}.cross_{q,g,o}`, `dec.{i}.ffn_gate_inp [d,E]`, `ffn_gate_up_shexp [d,2*shared]`, `ffn_down_shexp [shared,d]`, `ffn_exp_bias [E]`, `dec_norm`, `enc_norm`, `kv_{low,high}_proj [d,2*dim]`. `kda_{q,k}_norm`,`attn_{q,k}_norm`,`cross_q_norm [hd]`. `kda_*_norm` выгружаются, в PoC forward не участвуют.

## 3. Числа архитектуры

**Anzu-PoC `poc_modal`** (то, что в GGUF): vocab 49152, d 768, H 12 / KV 4, hd 64, enc 8 (KDA 6 + SWA1@512 + NoPE1 last; `use_kda`, `i%4!=3`, RoPE θ=1e7, last `i!=last-1`... last=`enc-1` NoPE, `use_rope=i!=last`, `swa=i!=last`), kv_low L3 d128, kv_high d192 (`kv_heads=2/3`), dec 12 (`i%2==1` cross; `use_high = dec/3<=i<dec-3` → cross_high {5,7}, cross_low {1,3,9,11}; self SWA@512 + cross RoPE-only-low), MoE 64 top-4 ffn256 + shared512, `use_kv_ste`, `aux_enc_weight=0.1`, `aux_bias_lr=1e-3`, RMSNorm eps1e-6, `swa=512`, ctx 4096, `~624.8M total`. dec-formula `kv_low_layer=3`.
**Боевая Anzu-19B-A2B** (из blueprint, НЕ PoC): enc16/dec24, d2048, vocab98304, KV_low d256, KV_high d384, 1040 B/tok. **PoC ≠ blueprint** (см. ниже mismatch).

## 4. Критические «подводные камни» (читать!)

1. **Exp 1–3 vs Exp 4 оптимизатор.** Баг был ТОЛЬКО в Exp4. Не переносить `wd=0.1`+`lr=0.015` Muon на AdamW-мышление.
2. **Exp 1/2/3 веса НЕ сохранялись.** Нет `exp3_step1399.pt`. Только `exp4_step500.pt`. Лучшее *качество* (Exp3) без checkpoint. Нужен хороший checkpoint → **перезапускать Exp 3 с сохранением весов** (см. §6).
3. **`expert_bias`** — обученный buffer, влияет на routing; в GGUF `ffn_exp_bias`. Только на выбор top-k.
4. **bf16→f32.** Чекпоинт bf16; GGUF F32 точно; CPU-f32 PyTorch == Rust.
5. **`use_kv_ste`** влияет на forward (K/V fake-quant). Не отключать для паритета. Будущий Vulkan Q8_0/Q4_0 KV должен матчить per-32 sym.
6. **KDA CPU vs GPU.** Тренинг на GPU `fla.ops.kda.chunk_kda`; CPU/Rust = chunkwise PyTorch-фоллбек. Паритет с CPU PyTorch доказан; с GPU `chunk_kda` небольшие расхождения возможны. `kda_*_norm` мёртвые.
7. **`dec_h = embed(input_ids)`** — декодер стартует с *сырого* эмбеддинга, не выхода энкодера. Каузальность — через SWA + cross `j<i`, не сдвиг входа. LM-head предсказывает `i+1`.
8. **Cross `j < i`**, `mask[0,0]=true`. Cross-слои видят префикс, не свою позицию.
9. **PoC vs blueprint mismatch.** `poc_v3/model.py` = исполняемая спека. Cross placement: `is_cross=i%2==1`, `use_high=dec//3<=i<dec-3`, `use_rope=not use_high`; `kv_low_layer=3`. Blueprint говорит иначе (`use_high`/cross формулы). **Движок должен матчить PoC.** `use_kda=i%4!=3`, last NoPE.
10. **Simulated Turn-Reset** (`seg_ids`, `same_seg`, KDA reset) = **train-time**; inference без сегментов.
11. **Aux losses** (`aux_enc_weight`, enc-LM `lm_head(enc_out)`, `aux_bias_lr` router sign-update) = train-time; для inference нужны только финальные веса + `ffn_exp_bias`.
12. **MoE `expert_bias` update** идёт в `.training`, не в `no_grad` стейт чекпоинта... он сохранён. Для inference статичен.
13. **RoPE** halves (`x1,x2`, не adjacent pairs), `inv_freq=theta^(-i/half)`, `half=hd/2`, f32.
14. **Scale** `1/sqrt(hd)`, softmax f32.
15. **KDA `softplus`** threshold 20; `g` клампы; `exp(a_log.clamp(-10,4))`; `F.normalize eps=1e-12`.
16. **SwiGLU** `g,u=chunk(2)`, `silu(g)*u`. Packed expert `gate_up [in=d,out=2f]`, `gate=gu[..f], u=gu[f..]`.
17. **CPU reference медленный** O(t×W), без KV-cache. Это оракул, не inference. seq≤32 для сверки.
18. **GGUF alignment** 32; type F32=0; dims reversed; rank≤4.

## 5. Состояние артефактов

- `checkpoints/exp4_step500.pt` (локально + на volume `flashmoe-poc-data`), bf16, 1.2GB, `val=5.1771`, `step=500`, исправленный рецепт.
- `checkpoints/anzu_poc.gguf` (2.5GB F32, 274 тензора, 624.8M) `Anzu-PoC-620M`, step500.
- `target/release/flashmoe` собран.
- `docs/ANZU.md`, этот `docs/HANDOFF_ANZU_ENGINE.md`.
- `poc_v3/export_gguf.py`, `poc_v3/compare_anzu.py`, `crates/flashmoe-core/src/anzu.rs`.
- `poc_v3/modal_train.py` исправлен + `--resume/--start-step`; `poc_v3/optim.py` исправлен.
- `/tmp/opencode/exp4_check.py`, логи `/tmp/opencode/exp4*.log`, `exp4_cont.log`.
- **FlashInference НЕ git-репозиторий**; изменения uncommitted/untracked.
- `git` no-op. Корень `/home/flashback/FlashInference`.

**Modal:** CLI `python3 -m modal` (НЕ `modal`, 1.6.4), `PYTHON` локально 3.14 + remote 3.11. Аккаунт `tam3ra-rafayel-2020`. Volume `flashmoe-poc-data`, mount `/data`, shards `/data/shards` (33 × ~50M = ~1.6B tok). Код берёт `shard_paths[:-2]` train + `[-2]` val → **31 train (`shard_000..030`) + `shard_031` val + `shard_032` unused**. `shard_031` val, `shard_032` untouched.
App name `flashmoe-v3-poc`. GPU H100 `$3.95/h`. timeout 10800. image CUDA 12.4.1 + torch≥2.6 + triton + `flash-linear-attention` + `liger-kernel`.
**Бюджет Modal = `$17.20`** (НЕ `$34`). H100 exp4 ≈ 1.45h ≈ `$5.7`. Текущая сессия + предыдущие exp1–4 → следить. Остановки сэкономили.

## 6. Точка перехода / Next Move

**Exp 4 остановлен, артефакты собраны.** Текущий *тестируемый* чекпоинт = `exp4_step500` (недоученный, val 5.18; годится для **численного паритета**, НЕ для качества текста).

Что дальше (по приоритету):
1. **Хороший checkpoint для движка:** перезапустить **Exp 3** (лучшее качество, чистый AdamW) на 1400 с сохранением `exp3_step1399.pt` (+`val`/`passkey`), экспортировать `anzu.gguf`, `compare_anzu`. Или доучить exp4 без `--stop` до 1399 (хотя качество хуже Exp3). **Exp 3 + checkpoint = рекомендовано.**
2. **Если доучивать exp4 continuation:** знать, что это не бит-resume; и что exp4@500 < exp3@500. Команда в §2b.
3. **GPU/Vulkan:** KDA decode+prefill шейдеры, Global-KV Q8_0/Q4_0 cross-attention, отдельный `anzu`-`Session`, НЕ ломать qwen. CPU-reference `anzu.rs` как оракул. См. `docs/ANZU.md`, `gguf.rs`, `gemv::dequant_row_into`, `forward.rs`.
4. **Генерация:** сейчас только forward на token-ID. Нужны `tokenizer_49k.json` (на volume), детокенизация, KV-cache/greedy, опционально токенайзер в GGUF. (На недоученном exp4_step500 вывод будет мусором.)
5. **`Anzu-19B-A2B`:** масштабировать PoC-схему на `enc16/dec24 d2048 vocab98304 KV 256/384`; **перепроверить PoC-vs-blueprint cross-placement**.

## 7. Полезные команды

```sh
cd /home/flashback/FlashInference
# тренинг (Modal)
python3 -m modal run poc_v3/modal_train.py --exp exp3 --steps 1400            # лучшее качество
python3 -m modal run poc_v3/modal_train.py --exp exp4 --steps 1400            # Muon3D+AdamW
python3 -m modal run poc_v3/modal_train.py --exp exp4 --steps 1400 \
  --start-step 500 --resume /data/checkpoints/exp4_step500.pt                 # продолжить с весов
python3 -m modal app stop <app-id> --yes
python3 -m modal volume ls flashmoe-poc-data checkpoints
python3 -m modal volume get flashmoe-poc-data checkpoints/exp4_step1399.pt checkpoints/

# движок
cargo build --release -p flashmoe && cargo test -p flashmoe-core
python3 poc_v3/export_gguf.py --config modal --kda \
  --checkpoint checkpoints/exp4_step500.pt --out checkpoints/anzu_poc.gguf
./target/release/flashmoe anzu-inspect checkpoints/anzu_poc.gguf
./target/release/flashmoe anzu-forward checkpoints/anzu_poc.gguf --tokens 1,2,3,4 --top 5
python3 poc_v3/compare_anzu.py --checkpoint checkpoints/exp4_step500.pt \
  --gguf checkpoints/anzu_poc.gguf --tokens 1,2,3,4 --config modal --kda
python3 poc_v3/test_local.py                                   # CPU sanity PoC
python3 /tmp/opencode/exp4_check.py                            # Exp4 optimizer pre-flight
```

## 8. Релевантные файлы

- `poc_v3/model.py` — **исполняемая спецификация Anzu** (`CEDModel`, KDA, GlobalCross, MoE, STE).
- `poc_v3/config.py` — `poc_modal` (PoC proxy), `poc_tiny`.
- `poc_v3/modal_train.py` — Modal; exp1–4; **Muon3D исправлен**; checkpoint; `--resume/--start-step`.
- `poc_v3/optim.py` — `Muon3D`, `make_muon_and_adamw`, `newton_schulz_5`.
- `poc_v3/export_gguf.py`, `poc_v3/compare_anzu.py`, `poc_v3/test_local.py`.
- `crates/flashmoe-core/src/anzu.rs`, `lib.rs`, `gguf.rs`, `gemv.rs`, `model.rs`, `forward.rs`, `backend.rs`.
- `crates/flashmoe-cli/src/main.rs`.
- `docs/ANZU.md`, `docs/HANDOFF_ANZU_ENGINE.md`.
- `checkpoints/`, `/tmp/opencode/exp4.log`, `/tmp/opencode/exp4b.log`, `/tmp/opencode/exp4_cont.log`.
- Original `/home/flashback/.gemini/antigravity/brain/d542faed-1811-46ae-ae7a-0c5855508afd/handoff_flashmoe_v3.md`.
- Original blueprint `/home/flashback/.gemini/antigravity/brain/d542faed-1811-46ae-ae7a-0c5855508afd/arch_20b_a2b_engram_blueprint.md`.
