# HANDOFF — FlashInference / FlashMoE

Документ для следующего агента. Состояние на 25 ноября 2026.
Рабочая директория: `/home/flashback/FlashInference` (НЕ git-репозиторий, всё uncommitted).

---

## 1. Что это и зачем

Vulkan-first движок инференса для **qwen35moe** (Ornith 1.5 35B A3B) с hybrids GDN +
полным attention + MoE top-8/256, своим HTTP/SSE-сервером и Tauri UI.

Запросы пользователя из интервью (полностью в `ENGINE_INTERVIEW.md`):
- Причины проекта: скорость + защита от бифлипов + свой UI/агент — «всё вместе».
- Готово = рабочий чат + prefill быстрее llama.cpp + decode >= 10 t/s +
  корректная **i1-Q3_K_M** + tools/thinking.
- Сценарий: всё (чат, код, агент).
- Основная модель в итоге: **i1-Q3_K_M** (та, что сначала была сломана).
- Бэкенды: сейчас только Vulkan RADV; в будущем CPU AVX2 (E5-2686v4) и CUDA
  (Tesla V100 32GB) — абстракция заложена.
- Переписать сервер и UI было желание пользователя; фактически они рабочие
  и улучшены, но не переписаны с нуля (отмечено в плане как `[~]`).
- Пользователь неоднократно требовал «максимальной оптимизации любой ценой».

## 2. Железо и ограничения

- Ryzen 7 7735U, Radeon 680M (RDNA2), 12 CU, subgroup 64, LDS 64 KiB.
- 29 GiB RAM, **нет отдельной VRAM** — Vulkan-буферы живут в системной памяти.
- Vulkan RADV 1.4, `dotPacked4x8EXT` доступен, Cooperative Matrix — нет.
- Только Vulkan; CUDA/ROCm запрещены на старте.
- GPU-часы не управляются движком.
- Peak FP32 ~2.9 TFLOPS, шина ~60 GB/s (практически GEMV даёт 14.6 GB/s).
- Важно: **никогда не держать oracle (llama.cpp) и модель одновременно** — OOM.

## 3. Текущее состояние — что работает

- Q3_K **исправлен** и совпадает с oracle: `Hello` (9419) → top `25`,
  жадная выдача `[25, 271, 40, 2688]` = `":\n\nI'm"`.
- IQ4_XS совпадает с oracle: `[11, 353, 2688, 4313]`.
- 40 слоёв, GDN (30), full attention (10), MTP-слой 40 не используется.
- Chunked prefill, grouped MoE, GPU flash-style attention.
- Integrity: XOR+sum на GPU, 0.34 с на 17.5 GiB, repair из mmap.
- Сервер: OpenAI-совместимый `/v1/chat/completions`, SSE, tools (Qwen XML →
  OpenAI `tool_calls`), thinking → `reasoning_content`, `/api/*` management.
- UI: Tauri 2 + Svelte 5, собраны deb/rpm/AppImage, стриминг и reasoning block.
- OOM-защита: systemd watchdog + cgroup 24G + sysctl — активна.

## 4. Важные файлы

| путь | что |
|---|---|
| `crates/flashmoe-core/src/forward.rs` | Session, слои, MoE, GDN, attention, prefill, `moe_k()` (пирамида) |
| `crates/flashmoe-core/src/runtime.rs` | Runtime::load, GEMV/GEMM dispatch, integrity, MMQ-конвертер, `Backend` impl |
| `crates/flashmoe-core/src/backend.rs` | trait `Backend` (новый слой абстракции) |
| `crates/flashmoe-core/src/gemv.rs` | CPU refs, dequant, selftests, `dispatch_type` |
| `crates/flashmoe-core/src/gguf.rs` | GGUF v3 parser, page-cache eviction |
| `crates/flashmoe-core/src/gdn.rs` | delta-net recurrence (CPU, rayon) |
| `crates/flashmoe-core/src/vk.rs` | Vulkan context, buffers, `submit_one` (spin fence) |
| `crates/flashmoe-core/src/mem.rs` | preflight `MemAvailable`, reserve |
| `crates/flashmoe-core/shaders/` | все compute-ядра (см. ниже) |
| `crates/flashmoe-server/src/chat.rs` | SSE, tools, reasoning |
| `crates/flashmoe-server/src/engine.rs` | отдельный поток модели |
| `apps/flashmoe-gui/src/App.svelte` | UI |
| `scripts/test_q3k.sh` | регрессионный тест oracle-совместимости |
| `scripts/flashmoe-oom-guard.sh` | watchdog (установлен в /usr/local/sbin) |
| `docs/PLAN.md`, `qwen35moe.md`, `ENGINE_INTERVIEW.md` | план, архитектура, интервью |

## 5. Ключевые исправления и как они найдены

### Q3_K hmask (главный баг)
В `dequant_q3k_row` (gemv.rs) и в `gemv_q3k.comp` / `gemm_q3k.comp`:
`hindex = chunk*16 + lane` вместо `half*16 + lane` (chunk=group/8, half=group%2).
497 из 2048 значений в блоке имели неверный старший бит. Найдено сравнением
с `dequantize_row_q3_K` из libggml через **ctypes** (вызов C-функции из Python).
До: max_abs_err 0.0401. После: 0.0. Также в `gemm_q3k.comp` была та же ошибка.

### RoPE / oracle dump — ложный след
Патч oracle для дампа hidden-состояний оказался **ненадёжным** (view-представления
`ggml_backend_tensor_get` давал одинаковые alpha/beta, а `attn_norm` не совпадал
даже на IQ4_XS, где выходы совпадают). Патч откатен из исходников oracle.
Не повторять этот подход без исправления.

### Локализация бага через гибридные GGUF
`scripts/make_hybrid.py` + env `FLASHMOE_OVERRIDE_FILE/PATTERN/INVERT` в
`Runtime::load` — рабочий инструмент подмены групп тензоров между двумя GGUF.
Гибрид с 34 ГБ временно повышал RAM; файлы удалены.

### MMQ (попытка смены формата)
- `iq4xs_to_mmq.comp`: IQ4_XS → 64 packed int8 + 8 float scale на 256 весов (288 B).
- `gemm_mmq.comp`: GEMM на `dotPacked4x8EXT`.
- Найденные баги: `scales_l` индекс `(k0/64)%4`; `pack_byte` маскировать `&0xFF`;
  обнулять shared перед каждым блоком; **uint-аргументы дают `OpUDot`,
  int-аргументы — `OpSDot`**.
- Результат: корректно (err 0.0017), но **183 мс против 160 мс** — медленнее.
- Оставлен opt-in `FLASHMOE_MMQ_CONV=1`, по умолчанию выключен.

## 6. Производительность — актуальные числа

| модель | prefill 512 | prefill 1024 | decode |
|---|---:|---:|---:|
| i1-Q3_K_M | 11.6 t/s | 12.41 t/s (с пирамидой) | 7.3 t/s |
| IQ4_XS | **24.1 t/s** | **22.6 t/s** | 9.5 t/s |

### Что дало прирост
1. **Пирамида top-k** (`moe_k()` в forward.rs): для вызовов >512 токенов
   K = 8→4→2→2 по глубине; decode и короткие промпты — полный Top-8.
   +36% на Q3_K 1024. `FLASHMOE_MOE_MIN_K=2`, `FLASHMOE_MOE_PYRAMID_OFF=1`,
   `FLASHMOE_MOE_PYRAMID_AGGR=1` (агрессивный 4/2/2 — меняет распределение
   сильнее, по умолчанию выключен).
2. **Tile 8×8 GEMM для IQ4_XS** (`gemm_iq4xs_8x8.comp`, по умолчанию):
   +12% полного prefill. `FLASHMOE_GEMM_4X4=1` — откат.
3. **Spin fence** в `vk.rs` (по умолчанию): `vkGetFenceStatus` вместо
   `wait_for_fences`; микро-бенч 0.80→0.27 мс, decode +5%.
   `FLASHMOE_NO_SPIN_FENCE=1` — откат.
4. Grouped GEMV, persistent command buffer, GPU flash attention, scale in shared.

### Что НЕ сработало (не повторять без новой идеи)
- GEMM-варианты IQ4_XS: K-chunk 64 (v2/v3), hoist метаданных (v4), K=32 (v5),
  транспонирование X — все хуже или ≈ базового 4×4.
- Tile 8×8 **для Q3_K**: 10.1 против 11.6 t/s — оставить 4×4.
- K-chunk 32/64 с 8×8: 32 ≈ 16, 64 хуже.
- MMQ int8 dot (см. выше).
- GEMV: 1 поток на строку (10.9 GB/s), subgroup reduction — хуже текущих 14.6 GB/s.
- HW int8 dot с int8-активациями (старый опыт): 12.25 мс против 4.85 мс f32.
- Q4_0-конверсии, skip FFN, ReLU в conv, убрать L2 в GDN, SSM conv F16 — мусор/медленнее.

### Почему упёрлись
- Decode: ~1.9 GiB весов/токен при 14.6 GB/s → ~8 t/s Q3_K.
- Prefill: скалярный GEMM ~100 GFLOP/s из 2.9 TFLOPS. int8 не выигрывает,
  пока весы не перекодированы на диске в MMQ (а это 2.15× памяти → 41 ГБ,
  не влезает в 29 ГБ).

## 7. Env-флаги (все)

| флаг | смысл |
|---|---|
| `FLASHMOE_NO_LAYERS`, `FLASHMOE_LAYERS_N=N` | отладка числа слоёв |
| `FLASHMOE_NO_MOE`, `FLASHMOE_NO_GDN`, `FLASHMOE_NO_ATTN`, `FLASHMOE_NO_SHEXP` | ablations |
| `FLASHMOE_DUMP_DIR=path` | дамп hidden-векторов по слоям |
| `FLASHMOE_SKIP_MEMCHECK=1` | обойти preflight (только для диагностики!) |
| `FLASHMOE_OVERRIDE_FILE`, `FLASHMOE_OVERRIDE_PATTERN`, `FLASHMOE_OVERRIDE_INVERT` | подмена тензоров из второго GGUF |
| `FLASHMOE_SAVE_LOGITS=path` | сохранить logits prefill'а |
| `FLASHMOE_MOE_PYRAMID_OFF`, `FLASHMOE_MOE_MIN_K`, `FLASHMOE_MOE_PYRAMID_AGGR` | пирамида |
| `FLASHMOE_GEMM_4X4`, `FLASHMOE_MMQ_CONV` | варианты GEMM |
| `FLASHMOE_NO_SPIN_FENCE` | откат fence |

## 8. Системная инфраструктура

- `flashmoe-oom-guard.service` (enabled, active): WARN 6 GiB, CRIT 4 GiB,
  EMERG 2.5 GiB, PSI 25%. На CRIT выгружает модель через API / останавливает
  сервис и убивает `llama-server-next`. Лог `/var/log/flashmoe-oom-guard.log`.
  **Внимание:** при RAM-давлении он регулярно выгружает модель — перед тестами
  проверять `free` и перезагружать модель.
- `flashmoe-server.service` (enabled): `MemoryMax=24G`, `MemoryHigh=22G`, порт 8045.
- `/etc/sysctl.d/99-flashmoe-oom.conf`: min_free_kbytes=1G, watermark_scale_factor=40, swappiness=10.
- Исходники сервисов в `scripts/`.
- oracle: `~/.local/bin/llama-server-next` → `FlashModel/artifacts/llama-next/build/bin/llama-server`.
  Порт 8099 занят flashmusic; использовать 8123+.

## 9. Команды

```sh
cargo build --release --offline
./scripts/test_q3k.sh
./target/release/flashmoe forward-test <MODEL> --tokens 9419 --max-new 4
./target/release/flashmoe prefill-run <MODEL> --token 9419 --total 512 --chunk 512 --serial
./target/release/flashmoe prefill-test <MODEL> <TENSOR> --tokens 512 --rows 8192
./target/release/flashmoe gemv-tensor <MODEL> <TENSOR> --rows 8192
./target/release/flashmoe integrity-check <MODEL>
cd apps/flashmoe-gui && pnpm build && pnpm tauri build
```

Загрузка модели:
```sh
ID=$(curl -s http://127.0.0.1:8045/api/models | python3 -c 'import json,sys;print(next(m["id"] for m in json.load(sys.stdin)["models"] if "i1-Q3_K_M" in m["path"]))')
curl -X POST http://127.0.0.1:8045/api/models/$ID/load
```

Модели:
- `/home/flashback/ai-models/Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf` (17.17 GiB, id `1d5d83f7b276e4d7`)
- `/home/flashback/ai-models/Ornith-1.5-35B-A3B/Ornith-1.5-35B-A3B-IQ4_XS.gguf` (19.28 GiB, id `09abcdd7028fc781`)

## 10. Подводные камни

1. `flock("/tmp/flashmoe-model.lock")` — только один процесс с моделью. CLI упадёт,
   если сервер загрузил модель. Сначала `/api/models/unload`.
2. Preflight требует ~18 GiB для Q3_K и ~19.9 GiB для IQ4_XS. Если другие
   процессы съели память — `drop_caches` (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`)
   или `FLASHMOE_SKIP_MEMCHECK=1` (только диагностика).
3. `pkill -f '...port XXXX'` убивает собственный shell (строка совпадает) —
   использовать PID из `pgrep`.
4. `git` нет — всё uncommitted, аккуратно с удалением файлов.
5. В SysV shared memory / tmpfs: `/tmp` — tmpfs на 15 GiB; не писать туда 34 ГБ гибриды.
6. `attention_prefill.comp` и `softmax_causal.comp` — gpu attention; ошибки 0.
7. `alpha-beta` view в oracle-дампе даёт идентичные значения — не доверять старым дампам.

## 11. Статус плана

- [x] Интервью и PLAN.md
- [x] P0 Q3_K correctness
- [~] P1 Backend trait + Session на `Box<dyn Backend>` (отдельный crate не сделан)
- [~] P2 сервер: SSE/tools/reasoning работают, полная переписка отложена
- [~] P3 UI: собран, reasoning отображается
- [~] P4 MTP: план дешёвой верификации в `qwen35moe.md`, не реализован
- [x] Пирамида top-k, tile 8×8, spin fence
- [x] GEMM/MMQ/GEMV-исследования (итоги в `qwen35moe.md`)

## 12. Рекомендации следующему агенту

1. **Не начинать с сервера/UI** — они рабочие. Сначала уточнить у пользователя,
  действительно ли нужна переписка с нуля.
2. Если цель — скорость: единственный неопробованный путь — офлайн MMQ-перекодировка
   весов с хранением в компактном виде (нужно решить проблему 2.15× памяти:
   например, хранить MMQ вместо оригинальных квантов, но только для Tensor с GEMM,
   оставив embedding/head в исходном виде).
3. Если цель — MTP: начать с шага 1 плана (один lm_head на блок через batch GEMM),
   затем scoring только top-8; на этих моделях MTP у конкурентов уходит в убыток.
4. Если цель — корректность на других моделях: сейчас поддерживаются только
   кванты из Ornith IQ4_XS и i1-Q3_K_M (0, 8, 11, 12, 13, 14, 23).
5. Всегда гонять `scripts/test_q3k.sh` после изменений в ядре.
