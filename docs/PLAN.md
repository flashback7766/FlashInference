# FlashInference — план работ

Итог интервью (см. `docs/ENGINE_INTERVIEW.md` и ответы в чате).

## Контекст

- Продукт: **FlashInference**, ядро **FlashMoE**.
- Цель: быстрый Vulkan-движок под qwen35moe (Ornith 1.5 35B A3B), со своим
  UI/агентом, дешёвой защитой от бифлипов и OOM. Затем — общий движок под
  любые GGUF-модели.
- Готово = рабочий чат + prefill быстрее llama.cpp + decode >= 10 t/s + корректная
  **i1-Q3_K_M** + GUI + tools + thinking.
- Железо: 7735U / 680M / 29 GiB, Vulkan RADV только на старте. В будущем CPU
  AVX2 (E5-2686v4) и CUDA (Tesla V100 32G) — сразу заложить абстракцию.
- RAM бюджет: до 24 GiB. Контекст настраиваемый. KV-квантизация нужна.
- Кванты на старте: только те, что в Ornith IQ4_XS (23, 14, 8, 0) и
  Ornith i1-Q3_K_M (11, 12, 13, 14, 0).
- Vision: нужна в продукте, но пока только qwen35moe.
- Tool-calls: и Qwen XML, и OpenAI JSON; выполнение инструментов — вне движка.
- Thinking: переключаемый через API.
- Битфлипы: дешёвле текущего; восстановление из mmap; телеметрия в UI.
- OOM: оставить watchdog + cgroup + sysctl как есть.
- Тесты: CLI selftests + unit/integration + oracle diff.
- Сервер и UI: переписать с нуля, старый код удалить.
- Приоритет пользователя: Q3_K — много усилий, копать до дна.

## Порядок (утверждён)

1. **Q3_K correctness** — P0.
2. **Backend abstraction + общий слой** (GGUF, tokenizer, config, forward
   orchestration, sampling) — P1.
3. **Новый сервер** с настраиваемыми слотами, `kv_unified=true`, очередью,
   OpenAI API + SSE + tools + management + auth (настраиваемо).
4. **Новый UI**: Chat / Models / Developer; настройки (базовые, расширенные,
   профили); метрики (t/s, RAM/GPU, per-layer); скачивание моделей; телеметрия
   bitflip-событий.
5. **MTP / дешёвая верификация** — если даст выигрыш.

## P0 — Q3_K correctness — ГОТОВО

**Корень:** в `dequant_q3k_row` (gemv.rs) и в `gemv_q3k.comp` / `gemm_q3k.comp`
индекс hmask считался как `chunk * 16 + lane` (chunk = group/8) вместо
`half * 16 + lane` (half = group%2). Из-за этого 497 из 2048 значений в каждом
Q3_K-блоке деквантовались с неверным старшим битом. Проверено через
`dequantize_row_q3_K` из libggml (ctypes): до исправления max_abs_err 0.04,
после — 0.0. Аналогичная ошибка была в GEMM-шейдере.

**Результат:** Q3_K token 9419 -> top `25`, жадная генерация
`[25, 271, 40, 2688]` = `":\n\nI'm"` — совпадает с oracle. Chunked vs serial
max_abs_err 0.00002. Integrity 733/0 damaged. prefill 256 tok: 10.77 t/s.

Факты:
- IQ4_XS совпадает с oracle жадной генерацией.
- Q3_K: oracle `"Hello"` -> token 25; движок -> 2734 (мусор).
- Primitive-тесты пройдены: embedding (Python ggml == engine, err 0),
  Q3_K/Q4_K/Q5_K/Q6_K деквант и GEMV, Q3_K GEMM hmask, chunked == serial
  (0.000069), integrity 733/0 damaged.
- Subagent: MoE/GDN/attention семантика совпадает с oracle.
- Осталось: RoPE sections [11,11,10,0] (IMRoPE vs plain NeoX), композиция,
  возможно скрытая ошибка в shared expert/norm path.

Метод (выбираю я): **layer-by-layer hidden-state dump**.
1. Добавить в наш `forward.rs` env-дамп hidden-вектора после каждого слоя.
2. Минимально patch oracle (`qwen35moe.cpp`): дамп `post_moe` после каждого
   слоя в бинарный файл, пересобрать `llama-server-next`.
3. Прогнать token 9419 на Q3_K в обоих, сравнить векторы:
   первый слой с расхождением > порога указывает на узел.
4. Дополнительно проверить IMRoPE на multi-token (accounting sections) —
   на одном токене pos=0 RoPE тождественен, поэтому前期 сравнения его не ловили.
5. После починки: зафиксировать oracle-тест в CI, замерить t/s Q3_K.

Риск: если Q3_K окажется бракованным квантом — оставить IQ4_XS рабочим и
зафиксировать это как ограничение, не блокируя остальной план.

## P1 — Backend abstraction + общий слой

- Готово: `crates/flashmoe-core/src/backend.rs` — trait `Backend` (linear,
  linear_batch, gemm_prefill, gemm_batch_prefill, gemm_f32_raw, softmax_causal,
  embedding, logits, read_f32/tensor/config, integrity_check). `Runtime`
  реализует трейт, `Session` работает с `Box<dyn Backend>`. Обе модели
  проходят регрессию после рефакторинга.
- Осталось: вынести GGUF/токенизатор/config/sampling в отдельный
  backend-независимый crate; CPU/CUDA реализации трейта.
- Изначальная формулировка: `load`, `linear`, `gemm`, `attention`, `gdn_step`, `state`.
- Общий слой (backend-независимый): GGUF parser, tokenizer, config, forward
  orchestration (слои/MoE/GDN/attention последовательности), sampling.
- Сохраняю из текущего кода: GGUF+tokenizer, GEMV/GEMM ядра и их CPU refs,
  GDN recurrence, forward orchestration, integrity — всё, что проверено и
  даёт корректность. Удаляю: текущий сервер, текущий UI, debug-флаги,
  диагностический host-pointer import.
- Vulkan бэкенд — первый. CPU AVX2 и CUDA — отдельные реализации трейта позже.
- KV-cache и GDN-state — настраиваемо (Vulkan buffers / host RAM), квантизация
  KV (q4_0) — в конфиге.

## P2 — Новый сервер

- Архитектура: actor/model-thread engine + HTTP API слой, раздельные crates.
- Настраиваемые слоты, `kv_unified=true`, очередь при Requests > слотов.
- API: `/v1/chat/completions` (SSE), tools/function calling, `/api/*`
  management, auth настраиваемо, host/port настраиваемо.
- Паники load/unload — не наследуются, новая модель владения потоком.
- Integrity перед запросом — настраиваемый флаг.
- Несколько моделей — по запросу, с flock/OOM-guard совместимостью.

## P3 — Новый UI

- Tauri 2 + Svelte 5, свои ассеты. Панели: Chat, Models, Developer (+ всё
  остальное по мере).
- Настройки генерации: базовые, расширенные, профили.
- Developer: t/s и тайминги, RAM/GPU, profiling слоёв, счётчик bitflip.
- Model manager: скан локальных + скачивание (HuggingFace URL).
- Старый UI удаляется после приёмки нового.

## P4 — MTP / дешёвая верификация

См. `docs/qwen35moe.md`, раздел «Очень дешёвая верификация»:
1. один lm_head на блок через batch GEMM;
2. scoring только draft + top-8 MTP;
3. cos(h_t, h_next) > порог без lm_head.
Порядок: замер после каждого шага, откат при падении acceptance > 2-3 п.п.
Включить только если суммарный выигрыш >= 1.1x.

## Что НЕ делать

- CUDA/ROCm на старте (только Vulkan).
- Q4_0-конверсии (качество в цифрах/датах).
- Skip FFN / ReLU conv / убрать L2 в GDN (мусор).
- SSM conv F16 (−36%).
- Держать oracle и модель в RAM одновременно (OOM).

## Статус

- [x] Интервью и план
- [x] P0 Q3_K correctness
- [~] P1 backend abstraction (trait + Session готовы)
- [~] P2 сервер: SSE + tools + reasoning работают, полная переписка отложена
- [~] P3 UI: собран (deb/rpm/AppImage), reasoning отображается
- [~] P4 MTP (план готов)
- [x] Пирамида top-k (8->4->2->2, +36% prefill)
- [x] GEMM: найден и включён тайл 8x8 для IQ4_XS (+12% prefill); MMQ int8 медленнее, остаётся opt-in
