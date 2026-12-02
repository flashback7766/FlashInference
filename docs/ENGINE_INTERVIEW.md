# Интервью по движку FlashInference / FlashMoE

Снимок на момент интервью. Статус Q3_K в этом документе устарел: баг найден
и исправлен в тот же день, см. `PLAN.md` и раздел «Исправление Q3_K» в
`qwen35moe.md`. Остальные ответы остаются актуальными.

Формат: вопрос -> короткий ответ. Цель — полный контекст и план без растянутых
рассуждений. Там, где факт не проверен, прямо помечено «проверить».

---

## 1. Железо, ограничения, цель

Q1. Какое железо? A: Ryzen 7 7735U, Radeon 680M (RDNA2), 29 GiB DDR5.
Q2. Какой бэкенд? A: только Vulkan RADV. CUDA/ROCm нет, Cooperative Matrix нет.
Q3. Ограничение частоты? A: GPU <= 1900 MHz (RAM-стабильность/тепло).
Q4. Главная модель? A: Ornith 1.5 35B A3B, изначально IQ4_XS, позже i1-Q3_K_M.
Q5. Что такое A3B? A: ~3B активных параметров на токен из 35B за счёт MoE top-8/256.
Q6. Целевая скорость decode? A: >= 10 t/s (сейчас ~9.4–9.6 на IQ4_XS).
Q7. Цель prefill? A: быстрее llama.cpp (~260 t/s на Ornith); сейчас ~17 t/s на 1024.
Q8. Почему нельзя просто llama.cpp? A: нужен свой движок с дешёвой защитой от бифлипов и кастомным UI.
Q9. llama.cpp используется? A: только как oracle корректности, никогда как рантайм.
Q10. Язык/стек ядра? A: Rust, `ash 0.38`, GLSL -> SPIR-V, compute-only.
Q11. UI? A: Tauri 2 + Svelte 5, LM Studio-подобный, без скопированных ассетов.
Q12. Транспорт UI<->движок? A: HTTP/SSE, default `http://127.0.0.1:8045`.
Q13. Сборка? A: `cargo build --release --offline`.
Q14. Сервер сейчас? A: `flashmoe-server.service` под systemd, порт 8045.
Q15. Git? A: репозитория нет, все изменения uncommitted.
Q16. Потолок 680M по FP16? A: ~4.5 TFLOPS MUL_MAT, ~2.2 TFLOPS MoE (MUL_MAT_ID).
Q17. Subgroup size? A: 32. LDS 64 KiB -> тайлы 64x64 максимум.
Q18. Быстрый int dot? A: `dotPacked4x8EXT`; hardware `OpSDot` пробовали, проиграл f32 GEMM.
Q19. Почему не BM=128? A: не лезет в LDS/занятность.
Q20. Что даёт +18% prefill в oracle? A: subgroup broadcast для `exp(g)` в GDN (у нас GDN на CPU).
Q21. Что не включать? A: SSM conv F16 — граф-касты дают −36%.
Q22. Пирамида top-k? A: Top8->4->2 по глубине для prefill >512; у нас не реализована.
Q23. MTP у конкурентов? A: на этих моделях уходит в ноль/убыток (llama.cpp, vLLM).
Q24. Потолок памяти? A: 29 GiB суммарно для CPU + iGPU + page cache.
Q25. Почему”? A: iGPU делит системную RAM, отдельной VRAM нет.

---

## 2. Модель и GGUF

Q26. Архитектура? A: `qwen35moe`, GGUF v3.
Q27. Сколько блоков? A: 41: 0..39 основные + 40 MTP.
Q28. basic layers? A: 40 основные, из них 10 full attention (3,7,...,39), 30 GDN.
Q29. MTP слой? A: `blk.40`, full attention + MoE + `nextn.*`.
Q30. `nextn_predict_layers`? A: 1.
Q31. `full_attention_interval`? A: 4.
Q32. `expert_count`? A: 256.
Q33. `expert_used_count`? A: 8.
Q34. `expert_feed_forward_length`? A: 512.
Q35. `expert_shared_feed_forward_length`? A: 512.
Q36. `embedding_length`? A: 2048.
Q37. `attention.head_count` / `head_count_kv`? A: 16 / 2 (GQA).
Q38. `key_length` / `value_length`? A: 256 / 256.
Q39. `rope.dimension_count`? A: 64.
Q40. `rope.freq_base`? A: 10_000_000.
Q41. `rope.dimension_sections`? A: [11, 11, 10, 0] (IMRoPE; у нас plain NeoX — проверить).
Q42. `ssm.state_size`? A: 128.
Q43. `ssm.inner_size`? A: 4096.
Q44. `ssm.group_count`? A: 16.
Q45. `ssm.time_step_rank`? A: 32.
Q46. `ssm.conv_kernel`? A: 4.
Q47. `layer_norm_rms_epsilon`? A: ~1e-6.
Q48. vocab? A: 248320.
Q49. Спец-токены? A: BOS/PAD 248044, EOS 248046.
Q50. Размер IQ4_XS? A: 19.28 GiB.
Q51. Размер Q3_K? A: 17.17 GiB.
Q52. Размер Q4_0? A: 20.41 GiB (по качеству — мусор, не брать).
Q53. `general.file_type` IQ4_XS? A: 30.
Q54. `general.file_type` Q3_K? A: 12.
Q55. Типы квантов в Q3_K? A: 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K, 23=IQ4_XS.
Q56. Enum совпадает с oracle? A: да, проверено в `ggml.h`.
Q57. Метаданные отличаются? A: только quantizer-info; hparams идентичны.
Q58. Есть ли `attention.recurrent_layers`? A: проверить; oracle fallback на interval.
Q59. МTP в gguf贸易有限公司? A: выбрасывается при `max_layers=40`.
Q60. Зачем 11 `attn_q.weight`? A: 10 основных + 1 MTP.

---

## 3. GGUF-парсер

Q61. Файл? A: `crates/flashmoe-core/src/gguf.rs`.
Q62. Версия magic? A: `GGUF`, u32 version=3.
Q63. Читает KV? A: да, все типы 0..12.
Q64. Читает tensor table? A: name, n_dims, dims[], type, offset.
Q65. `data_offset`? A: выравнивается на 32 байта после таблицы.
Q66. `tensor_bytes()`? A: mmap-срез по смещению.
Q67. `evict_page_cache()`? A: `posix_fadvise(DONTNEED)` после копирования каждого тензора.
Q68. Зачем? A: чтобы page cache не держал ещё 18 GiB.
Q69. `type_traits()`? A: таблица (id, block, bytes, name).
Q70. Блок Q3_K? A: 256 элементов / 110 байт.
Q71. Блок Q4_K? A: 256 / 144.
Q72. Блок Q5_K? A: 256 / 176.
Q73. Блок Q6_K? A: 256 / 210.
Q74. Блок IQ4_XS? A: 256 / 136.
Q75. Блок Q8_0? A: 32 / 34.
Q76. Блок Q4_0? A: 32 / 18.
Q77. F32/BF16? A: 1/4 и 1/2 байта.
Q78. Парсер падает на неизвестном типе? A: `bail!`.
Q79. Есть ли lazy mmap? A: да, `memmap2`.
Q80. Порядок dims? A: dims[0] = n_in, остальные = n_rows.
Q81. `row_bytes`? A: `n_bytes / n_rows`.
Q82. `find_tensor(name)`? A: linear search по таблице.
Q83. Проверка alignment? A: data offset выравнивается.
Q84. Поддержка big-endian? A: нет, только LE.
Q85. Изменения в парсере не нужны? A: пока нет.

---

## 4. Токенизатор и чат-шаблон

Q86. Файл? A: `crates/flashmoe-core/src/tokenizer.rs`.
Q87. Тип? A: byte-level BPE из GGUF.
Q88. Откуда словарь? A: `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`.
Q89. Regex? A: Qwen-совместимый `unicode_regex_split_custom_qwen35`.
Q90. Сколько тестов? A: 29/29 (пробелы, переводы строк, Unicode, emoji, special).
Q91. Special tokens? A: parsing из `tokenizer.ggml.added_tokens*`.
Q92. Чат-шаблон? A: Qwen с thinking, tools, XML tool-call.
Q93. Сверка с oracle? A: побайтово совпадает с `/apply-template`.
Q94. `enable_thinking`? A: `chat_template_kwargs`.
Q95. Tool-calls формат? A: `<tool_call><function=...>...`.
Q96. Агентский сценарий? A: проверен, модель отдаёт tool_call.
Q97. `encode_plain()`? A: обычный BPE без chat-обвязки.
Q98. Позиции/offsets? A: есть, но для inference не критично.
Q99. Декод токенов? A: byte-level, с处理和 invalid UTF-8.
Q100. Stop tokens? A: EOS + пользовательские stop strings.
Q101. BOS добавляется? A: по шаблону.
Q102. Проблема с Q3_K? A: нет, токенизатор не при чём (forward-test на ID).
Q103. Где.initialize? A: в `flashmoe-server` при загрузке модели.
Q104. Кэш токенизатора? A: нет, создаётся заново.
Q105. Скорость? A: не узкое место.

---

## 5. Vulkan runtime

Q106. Файл? A: `crates/flashmoe-core/src/runtime.rs`, `vk.rs`.
Q107. API version? A: Vulkan 1.4, RADV.
Q108. Device? A: AMD Radeon Graphics (RADV REMBRANDT), device 0x1681.
Q109. Features? A: float16, int8, dot4, subgroup-control, BDA, timeline, 16-bit storage.
Q110. Pipeline model? A: `Pipeline` с descriptor ranges, persistent command buffer, fence.
Q111. Buffers? A: `x_buf`, `y_buf`, `px_buf`, `py_buf`, `partial_buf`, attn buffers, f32 buffers.
Q112. Memory types? A: device-local (fast, 15 GiB лимит) + host-only fallback.
Q113. `Buffer::new` vs `new_host_only`? A: первый — VRAM-пул, второй — heap 0.
Q114. Host-pointer import? A: пробовали, 14x медленнее, оставлен только как диагностика.
Q115. `linear()`? A: GEMV one workgroup per row, push constants rows/cols.
Q116. `linear_batch()`? A: несколько GEMV в одном submit.
Q117. `gemm_prefill()`? A: tiled GEMM для типов 23/2/8/11/13/14, fallback на GEMV.
Q118. `gemm_batch_prefill()`? A: батч GEMM, `narrow` (tokens<=32) -> IQ4_XS n32.
Q119. `linear_prefill_iq4xs()`? A: старый путь, оставлен.
Q120. `prepare_ranges()`? A: dynamic offsets для весов/x/y.
Q121. Барьеры? A: `barrier()` на выходном буфере.
Q122. `submit_one()`? A: один cb + wait fence.
Q123. Сколько dispatch в кадре? A: grouped по операциям.
Q124. Descriptor ring? A: да, для batched GEMV.
Q125. `pipelines: HashMap<u32, Pipeline>`? A: по одному GEMV-пайплайну на тип.
Q126. GEMM-пайплайны? A: отдельные OnceCell для каждого типа.
Q127. Почему type 12 нет в GEMM? A: fallback на per-token GEMV.
Q128. Integrity pipeline? A: `integrity_check.comp`, 2 binding / 16 push.
Q129. Attention pipeline? A: `attention_prefill.comp`, 5/36.
Q130. Softmax pipeline? A: `softmax_causal.comp`, 2/16.
Q131. GEMM f32? A: `gemm_f32.comp`, 3/12.
Q132. Максимальный размер x_buf? A: max_in*4, min 65536.
Q133. y_buf? A: max_rows*4, min 32768.
Q134. px/py? A: 64 MiB каждый.
Q135. attn buffers? A: 32 MiB каждый (q,k,v,g,o).
Q136. f32 buffers? A: 16 MiB.
Q137. Что делает `dispatch_type()`? A: возвращает (label, SPV, CPU dot).
Q138. Где SPV? A: include_bytes из OUT_DIR.
Q139. Host-only при нехватке? A: да, `new_host_only`.
Q140. Проверка RAM при загрузке? A: `mem::check_available`.
Q141. Периодическая проверка? A: каждые 1 GiB -> `below_floor(2GiB)`.
Q142. `flock`? A: `/tmp/flashmoe-model.lock`, на всё время Runtime.
Q143. Две модели одновременно? A: запрещено.
Q144. Unload? A: drи stream join +.free buffers.
Q145. Почему не persistent mapped memory? A: 14x медленнее.
Q146. Queue family? A: family 0 (compute/unified).
Q147. Subgroup? A: 64 для device, но шейдеры считают 32-элементные-idiomы.
Q148. Push constants layout? A: `rows, cols` (u32,u32) или `rows,cols,tokens`.
Q149. Кто читает результат? A: `read()` / `read_at()` с staging buffer.
Q150. Есть ли async? A: fence wait в `submit_one`.
Q151. Когда FREE descriptor sets? A: переиспользуются.
Q152. Поддержка VK_KHR_cooperative_matrix? A: нет, железа нет.
Q153. Compute-only? A: да, графический queue не используется.
Q154. Зачем `full_usage`? A: TRANSFER_SRC/DST + BDA.
Q155. Выравнивание offset? A: dynamic offset alignment учитывается.
Q156. Debug-утилиты? A: `device`, `selftest`, `device-info`.
Q157. Где `vk::print_device`? A: CLI `device`.
Q158. Что проверяет `selftest`? A: базовые compute-operations.
Q159. Есть ли таймлайны? A: да, timeline semaphore доступна.
Q160. Что не работает? A: Cooperative Matrix, FP8.

---

## 6. GEMV-ядра

Q161. Файл? A: `gemv.rs` + `shaders/gemv_*.comp`.
Q162. Сколько типов? A: F32, IQ4_XS, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 (+IQ3_S diagnostic).
Q163. Q3_K block layout? A: hmask[32], qs[64], scales[12], d@108 (110 байт).
Q164. Q4_K layout? A: d,dmin,scales[12],qs[128] (144 байт).
Q165. Q5_K layout? A: d,dmin,scales[12],qh[32],qs[128] (176).
Q166. Q6_K layout? A: ql[128],qh[64],scales[16],d[2] (210).
Q167. IQ4_XS layout? A: d[2], scales_h[2], scales_l[4], qs[128] (136).
Q168. Q8_0 layout? A: d[2], qs[32] (34).
Q169. Q4_0 layout? A: d[2], qs[16] (18).
Q170. Один workgroup = строка? A: да, 256 threads.
Q171. Scale в shared? A: да, для Q6_K/Q3_K/IQ4_XS.
Q172. Редукция? A: shared sums[256], butterfly 128->1.
Q173. `dequant_row()`? A: CPU, только F32/IQ4_XS/Q3_K/IQ3_S.
Q174. Q6_K CPU dequant? A: не поддерживается (`dequant_row does not support type 14`).
Q175. Q3_K dequant bit-exact? A: да, сверено с ggml `dequantize_row_q3_K`.
Q176. Q4_K/Q5_K деquant? A: сверено с ggml `dequantize_row_q4_K/q5_K`.
Q177. Q6_K деquant? A: сверено с ggml `dequantize_row_q6_K` (на уровне шейдера).
Q178. `gemv-tensor` CLI? A: GPU vs CPU на реальном тензоре.
Q179. selftest Q4_K? A: OK, max_abs_err ~4.6e-5.
Q180. selftest Q5_K? A: OK, ~6.1e-5.
Q181. selftest IQ4_XS? A: OK.
Q182. selftest Q6_K? A: OK.
Q183. selftest Q8_0? A: OK.
Q184. selftest Q4_0? A: OK.
Q185. Реальные тензоры? A: проверены.
Q186. Почему GEMV медленный? A: 4–13 GB/s, один workgroup на строку.
Q187. batch GEMV? A: да, в одном submit.
Q188. F32 GEMV? A: `gemv_f32.comp`.
Q189. Где lexical ошибки?) A:нет.
Q190. `dot_cpu` generic? A: для Q4_K/Q8_0/Q4_0.
Q191. `scale_min_k4()`? A: правильная unpack 6-bit scales.
Q192. qh indexing Q5_K? A: `qh[l] >> j`, j=0..7.
Q193. hmask Q3_K? A: `m = 1 << (chunk*4+j)`.
Q194. Всё ли сходится? A: primitives — да.
Q195. CPU reference для embedding? A: Python vs engine — 0.0 error.
Q196. embedding type Q3_K? A: 2048 x 248320, 880 B/row.
Q197. output.weight type? A: Q6_K, 2048 x 248320.
Q198. Почему Q6_K не в dequant_row? A: не понадобилось.
Q199. Host-only GEMV? A: работает.
Q200. Future: int8 dot? A: пробовали, проиграл.

---

## 7. GEMM-ядра

Q201. Файлы? A: `shaders/gemm_*.comp`.
Q202. Tile? A: 64 строки x 64 токена, K-chunk 32 (IQ4_XS K=16).
Q203. Поток? A: 4x4 elements per thread.
Q204. Веса в shared? A: да, переиспользуются по токенам.
Q205. Типы? A: IQ4_XS, Q4_0, Q8_0, Q3_K, Q5_K, Q6_K, f32.
Q206. Q4_K GEMM? A: нет, fallback на GEMV.
Q207. Q3_K GEMM hmask? A: исправлен, ошибка 0.0 vs GEMV.
Q208. Скорость? A: ~270 GFLOP/s (потолок ~2.9 TFLOPS).
Q209. 64 токена IQ4_XS? A: 46.8 мс -> 9.1 мс (5.1x).
Q210. 128? A: 87.2 -> 16.1 мс (5.4x).
Q211. Q8_0 ssm_out? A: 5.85x.
Q212. Q5_K attn_output? A: 5.22x.
Q213. Q6_K attn_q? A: 4.67x.
Q214. IQ4_XS attn_qkv? A: 5.12x.
Q215. M=32 для IQ4_XS? A: на одиночном тензоре быстрее, в полном прогоне хуже — откатено.
Q216. K-chunk 8? A: хуже (313 мс vs 160 мс).
Q217. 16 аккумуляторов? A: откатено (register pressure не проблема).
Q218. Precompute sub-block scale в shared? A: откатено (barrier дороже).
Q219. Ошибка против GEMV? A: 0.000000.
Q220. `gemm_iq4xs_n32`? A: для tokens<=32.
Q221. `gemm_batch_prefill`? A: батч по операциям.
Q222. `narrow` optimization? A: да.
Q223. Push constants? A: rows, cols, tokens.
Q224. Dispatch? A: (rows/64, tokens/64).
Q225. Ошибки округления? A: f32 accumulate, order differs.
Q226. Почему не dot4? A: int8 activation path проигрывает.
Q227. Future: лучше GEMM? A: главный резерв prefill.
Q228. Тайлы 128x64? A: не помещается в LDS.
Q229. K-цикл? A: да.
Q230. Альтернатива — GEMV multi-row? A: не пробовали.

---

## 8. Attention

Q231. Какие слои? A: 3,7,11,...,39 (10 штук).
Q232. Проекции? A: attn_q 2048->8192 (q+gate), k/v 2048->512.
Q233. Где gate? A: вторая половина каждой 256-головы.
Q234. RMSNorm q/k? A: `attn_q_norm`, `attn_k_norm`.
Q235. RoPE? A: partial, 64 из 256, NeoX half-split.
Q236. IM RoPE? A: в oracle; у нас plain — проверить на multi-token.
Q237. Scale? A: 1/sqrt(256).
Q238. GQA group? A: 16/2 = 8.
Q239. Gate? A: `out *= sigmoid(gate)`.
Q240. Output projection? A: `attn_output` 4096->2048.
Q241. KV cache? A: свой на слой, переиспользуется.
Q242. Serial attention? A: `attention()` + `attention_prepare`.
Q243. Batched? A: `attention_batch()`, `attention_batch_gpu()`.
Q244. GPU flash? A: `attention_flash` + `attention_prefill.comp` + `softmax_causal.comp`.
Q245. Ошибка attention-gpu-test? A: 0.000000.
Q246. До оптимизации? A: 13.7 с на 1024 токенов.
Q247. После? A: 3.7 с.
Q248. Причина? A: QK^T/PV через f32 GEMM + каузальный softmax, K/V переиспользуются.
Q249. ABLATE_FA в oracle? A: zeroing `cur` перед attention.
Q250. Наш NO_ATTN? A: zeroing выхода без output projection — НЕ эквивалентно.
Q251. Почему это важно? A: ablation-сравнения были невалидны.
Q252. MTP attention? A: свой KV, слой 40.
Q253. Длина context? A: до 262144.
Q254. Кэш KV quantized? A: опционально q4_0 в llama.cpp, у нас f32 (проверить).
Q255. Где `is_full_attention()`? A: `(il+1) % interval == 0`.

---

## 9. GDN

Q256. Сколько слоёв? A: 30.
Q257. Размеры? A: S=128, H_k=16, H_v=32, inner=4096, conv=4, dt_rank=32.
Q258. qkv projection? A: `attn_qkv` 2048->8192.
Q259. z projection? A: `attn_gate` 2048->4096.
Q260. beta? A: sigmoid(`ssm_beta @ x`), 32.
Q261. alpha? A: `ssm_alpha @ x + ssm_dt.bias`.
Q262. gate g? A: `ssm_a * softplus(alpha)`, отрицательный.
Q263. conv? A: depthwise 4Tap по 8192 каналам + SiLU.
Q264. L2 norm? A: q/k по 128, eps/n + 1/sqrt(n).
Q265. head repeat? A: k-головы повторяются до 32 v-голов.
Q266. Recurrence? A: delta rule, state [H_v][128][128].
Q267. scale? A: 1/sqrt(128).
Q268. Gated norm? A: `rmsnorm(out, ssm_norm) * silu(z)`.
Q269. output projection? A: `ssm_out @ out` -> 2048.
Q270. State size? A: 2 MiB/слой, 60 MiB всего.
Q271. Трафик decode? A: ~60 MiB/токен, ~1 ms при 60 GB/s.
Q272. Где код? A: `gdn.rs` (CPU), `gdn_prepare()` в `forward.rs`.
Q273. Rayon? A: распараллелено по головам.
Q274. ABLATE_GDN oracle? A: zeroing recurrent output.
Q275. Наш NO_GDN? A: zeroing всего GDN-выхода.
Q276. Эквивалентно ли? A: практически да (ssm_out(0)=0).
Q277. ABLATE_SSM_OUT? A: zeroing после ssm_out.
Q278. skip_gdn_l2 oracle? A: убирает L2 norm -> мусор (не повторять).
Q279. SSM conv F16? A: −36%, не включать.
Q280. GDN broadcast exp(g)? A: +18% в oracle, у нас CPU.
Q281. GDN prefill? A: рекуррентность последовательна — главный риск.
Q282. Chunked WY? A: в плане.
Q283. Есть ли GPU recurrence? A: нет.
Q284. Проверка GDN? A: `gdn-test` selftest OK.
Q285. Где замыкание pos? A: conv хранит историю 3 шага.

---

## 10. MoE

Q286. Router? A: `ffn_gate_inp` F32 2048->256.
Q287. Softmax? A: по всем 256, затем top-8.
Q288. Renormalization? A: `w = probs[e] / sum(selected)`.
Q289. Clamp sum? A: oracle clamp 6.1e-5; у нас просто error if <=0.
Q290. expert_weights_scale? A: oracle не грузит, значит 0 — игнорируем.
Q291. Separate gate/up? A: Q3_K: `ffn_gate_exps` + `ffn_up_exps`; IQ4_XS: `ffn_gate_up_exps`.
Q292. Наш `split_gate_up`? A: детектится по наличию `ffn_gate_up_exps`.
Q293. gate/up rows? A: `expert*n_ff .. +n_ff`.
Q294. Act? A: `silu(gate) * up`.
Q295. Down? A: `ffn_down_exps` n_ff->n_embd.
Q296. Shared expert? A: gate/up 2048->512, down 512->2048.
Q297. Shared gate logit? A: `ffn_gate_inp_shexp` 2048->1, sigmoid.
Q298. Shared sum? A: `out += sigmoid(gate) * down_s`.
Q299. Expert input norm? A: только post-attention norm.
Q300. Post expert norm? A: нет.
Q301. С/xqrt factors? A: нет.
Q302. Top-k tie? A: sort_by vs ggml argsort — только на exact ties.
Q303. Pyramid top-k? A: oracle >512 токенов; у нас нет.
Q304. Мoe batch? A: `moe_batch()` grouped по экспертам.
Q305. Router batch? A: один `linear_batch` на 4 операции.
Q306. Наш NO_MOE? A: zeroing ВСЕГО FFN (including shared!).
Q307. Oracle ABLATE_MOE? A: zeroing только routed, shared остаётся.
Q308. Это важно? A: да, ранние сравнения ablation были невалидны.
Q309. Наш NO_SHEXP? A: добавлен для symmetric ablation.
Q310. Сколько экспертов активно в预fill? A: почти все 256 при large batch.
Q311. Группировка? A: chunks of 16 экспертов.
Q312. Tile N=32? A: для экспертов с малым числом токенов.
Q313. Время MoE на 1024? A: 28.4 с (до grouped) -> меньше после.
Q314. gemv per expert? A: 8 GEMV на токен.
Q315. Ordered by expert? A: да, для grouped GEMM.
Q316. Scatter-add? A: да.
Q317. Expert weight type IQ4_XS? A: 23.
Q318. Expert weight type Q3_K? A: gate/up=11, down=13 или 12.
Q319. Правильность split? A: проверена vs oracle semantics.
Q320. Что осталось? A: Q3_K full output divergence.

---

## 11. Forward / Session

Q321. Файл? A: `forward.rs`.
Q322. Session::new? A: Runtime + config + state buffers.
Q323. `main_layers`? A: 40.
Q324. `forward(token)`? A: embedding -> 40 layers -> rmsnorm -> logits.
Q325. `prefill(tokens)`? A: serial forward по каждому.
Q326. `prefill_batch(tokens, chunk)`? A: chunked path.
Q327. `pos`? A: счётчик, инкремент в forward.
Q328. `max_ctx`? A: из конфига (2048 в CLI).
Q329. `FLASHMOE_NO_LAYERS`? A: debug, 0 слоёв.
Q330. `FLASHMOE_LAYERS_N`? A: debug, N слоёв (добавлено мной).
Q331. `FLASHMOE_NO_MOE/GDN/ATTN/SHEXP`? A: debug ablations.
Q332. `rmsnorm()`? A: x/sqrt(mean(x²)+eps)*w.
Q333. `l2norm()`? A: x/sqrt(sum(x²)+eps).
Q334. `silu()`? A: x*sigmoid(x).
Q335. `softmax_inplace()`? A: stable.
Q336. `top_k()`? A: sort + truncate.
Q337. `argmax()`? A: linear scan.
Q338. `sample()`? A: temperature/top-k/top-p + rng.
Q339. Профилирование? A: `profile_times` по имени операции.
Q340. `layer(il, x)`? A: attn_norm -> attn/GDN -> residual -> post_norm -> FFN -> residual.
Q341. Residual order? A: сначала attn, потом FFN.
Q342. BK? A: нет.
Q343. Вызов logits? A: `rt.logits(hidden)`.
Q344. `selftest()`? A: forward-test CLI.
Q345. Greedy IQ4_XS? A: [11, 353, 2688, 4313] — совпало с oracle.
Q346. Greedy Q3_K? A: 2734 вместо 25 — НЕ совпало.
Q347. Проверка chunked vs serial? A: 0.000069 error, argmax один.
Q348. Зачем слои в MTP? A: `blk.40` не используется.
Q349. Есть ли MTP в forward? A: нет.
Q350. Есть ли KV в GDN? A: conv state + recurrent state.
Q351. Reset state? A: `session.reset()`.
Q352. Контекст 262144? A: поддерживается metadata.
Q353. Где хранится cfg? A: `model::QwenConfig`.
Q354. `apply_rope()`? A: half-split.
Q355. Может ли быть NaN? A: проверить на Q3_K.
Q356. `_batch` варианты? A: attention_batch, moe_batch, gdn в prefill.
Q357. Serial decode? A: по одному токену.
Q358. Где sampling params? A: CLI/server.
Q359. Stop conditions? A: EOS/stop strings.
Q360. Что показывать пользователю? A: SSE stream.

---

## 12. Chunked prefill

Q361. chunk size? A: min(len(prompt),1024), минимум 16.
Q362. Что батчится? A: QKV, GDN projections, attention output, ssm_out, MoE.
Q363. Что остаётся per-token? A: GDN recurrence, KV update.
Q364. correctness? A: max_abs_err 2.4e-5 (8 tokens), 0.24 на 1024.
Q365. 4 слоя batch vs serial? A: 90.7 vs 21.8 t/s (4.17x).
Q366. 8 слоёв? A: 58.3 vs 13.3 (4.38x).
Q367. 1024 токена 40 слоёв? A: 59.9 с (17.1 t/s).
Q368. Serial 1024? A: 121.4 с (8.44 t/s).
Q369. Chunk 512? A: 60.8 с.
Q370. Chunk 64? A: 81.4 с.
Q371. GPU attention? A: flash-style QK/PV.
Q372. attention profile? A: 13.7 -> 3.7 с.
Q373. GDN profile? A: 14.4 с.
Q374. MoE profile? A: 28.4 с.
Q375. В чём разница logits? A: order of operations в softmax/attention.
Q376. Есть ли AB? A: `prefill-layer-test`.
Q377. Есть ли serial comparison? A: `--serial` в `prefill-run`.
Q378. Q3_K chunked vs serial? A: совпадает (0.000069).
Q379. Почему chunk=1024? A: дальше нет выигрыша.
Q380. future? A: grouped MoE без потерь на тайлах, WY GDN.

---

## 13. Корректность и oracle

Q381. Oracle binary? A: `~/.local/bin/llama-server-next`.
Q382. Исходник? A: `FlashModel/artifacts/llama-next/src/models/qwen35moe.cpp`.
Q383. Можно ли держать oracle и нашу модель одновременно? A: НЕТ — OOM.
Q384. Порт oracle? A: 8123 использовался, 8099 занят flashmusic.
Q385. Как кормить token id? A: `{"prompt":[9419],"add_special":false}`.
Q386. token 9419? A: "Hello".
Q387. Oracle Q3_K top? A: 25 (":") logprob -0.146.
Q388. Engine Q3_K top? A: 2734 ("АGr").
Q389. Oracle IQ4_XS top? A: [11, 353, 2688, 4313].
Q390. Engine IQ4_XS top? A: совпадает.
Q391. Патч block_count? A: пробовали, сломал загрузку (MTP shapes).
Q392. Файл восстановлен? A: да, 41/1.
Q393. ABLATE_MOE oracle? A: top=25 (MoE почти не влияет).
Q394. ABLATE_GDN oracle? A: 104080.
Q395. ABLATE_SHEXP oracle? A: 11.
Q396. ABLATE_FA oracle? A: ERR (shape mismatch).
Q397. Engine NO_MOE? A: 61245.
Q398. Engine NO_GDN? A: 216228.
Q399. Engine NO_SHEXP? A: 7728.
Q400. Engine NO_MOE+NO_GDN? A: 136931.
Q401. Вывод из ablation? A: расхождение и в common path.
Q402. Subagent semantic diff? A: MoE/GDN/attention — совпадает.
Q403. RoPE sections? A: единственная отмеченная разница; но для pos=0 не влияет.
Q404. Где искать дальше? A: hidden-state dump, layer-by-layer.
Q405. Статус? A: Q3_K открыт.

---

## 14. Q3_K: что проверено

Q406. File? A: `ai-models/Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf`.
Q407. Размер? A: 17.17 GiB.
Q408. Integrity? A: 733 tensors, 0 damaged.
Q409. Частота? A: 1900 MHz cap.
Q410. Это бифлипы? A: нет.
Q411. Типы? A: 11/12/13/14 смесь.
Q412. Q3_K dequant? A: bit-exact vs ggml.
Q413. Embedding? A: Python ggml == engine, err 0.0.
Q414. Q3_K GEMM? A: hmask fixed, err 0.0 vs GEMV.
Q415. Q4_K/Q5_K GEMV? A: selftest OK.
Q416. Q6_K shader? A: совпадает с ggml.
Q417. Метаданные? A: identity hparams.
Q418. Чат output? A: gibberish.
Q419. t/s Q3_K? A: prefill 4.08, decode 6.91.
Q420. Гипотезы? A: compose, GDN, shared expert, RoPE sections.
Q421. Что исключено? A: chunked path, bitflips, embedding, dequant, primitives.
Q422. Сервер Q3_K? A: загружался, работал (garbage).
Q423. План? A: hidden-state dump layer-by-layer vs oracle.
Q424. Альтернатива? A: использовать IQ4_XS.
Q425. Риск? A: Q3_K может оказаться бракованным квантом.

---

## 15. Производительность

Q426. Decode сейчас? A: ~9.4-9.6 t/s.
Q427. Prefill сейчас? A: ~17 t/s на 1024.
Q428. Узкое место decode? A: веса/токен ~1.9 GiB.
Q429. Узкое место prefill? A: GEMM ~270 GFLOP/s.
Q430. Потолок GEMM? A: ~2.9 TFLOPS.
Q431. Что помогло decode? A: grouped GEMV, persistent cb, scale precompute in shared.
Q432. target-cpu=native? A: включён, AVX2/FMA.
Q433. Rayon? A: для GDN recurrence.
Q434. HW dot4? A: откатено.
Q435. K-chunk? A: 32 (IQ4_XS 16).
Q436. M tile? A: 64.
Q437. N tile? A: 64 (32 для экспертов).
Q438. Expert grouping? A: 16.
Q439. Дальше? A: лучший GEMM, grouped MoE без waste.
Q440. Pyramid? A: дешёвый выигрыш для long prefill.
Q441. MTP? A: см. отдельный раздел.
Q442. KV quantization? A: проверить.
Q443. FP16 storage? A: вдвое меньше трафика; у нас f32 — проверить.
Q444. Subgroup broadcast? A: для GDN exp(g).
Q445. FA Bc=64? A: oracle-оптимизация.
Q446. Br 8? A: −1%, не стоит.
Q447. WG 256? A: −5.8% на 32k.
Q448. BK_STEP=1? A: максимум для MoE ID.
Q449. BLOCK 128->64 в MoE ID? A: −9%.
Q450. Измерять только при GPU idle? A: да (Firefox шум ±50%).

---

## 16. OOM защита (системная)

Q451. Watchdog? A: `flashmoe-oom-guard.service`, активен, enabled.
Q452. Путь скрипта? A: `/usr/local/sbin/flashmoe-oom-guard.sh`.
Q453. Источник? A: `FlashInference/scripts/flashmoe-oom-guard.sh`.
Q454. Интервал? A: 1 с.
Q455. WARN? A: 6144 MiB.
Q456. CRIT? A: 4096 MiB.
Q457. EMERG? A: 2560 MiB.
Q458. PSI threshold? A: 25% avg10.
Q459. Действие CRIT? A: unload API / stop service / kill llama-server-next.
Q460. Действие EMERG? A: + kill largest RSS process.
Q461. Лог? A: `/var/log/flashmoe-oom-guard.log`.
Q462. Латч? A: есть, чтобы не повторять действия.
Q463. Server service? A: `flashmoe-server.service`, enabled.
Q464. MemoryMax? A: 24 GiB.
Q465. MemoryHigh? A: 22 GiB.
Q466. MemorySwapMax? A: 0.
Q467. sysctl? A: `99-flashmoe-oom.conf`.
Q468. min_free_kbytes? A: 1 GiB.
Q469. watermark_scale_factor? A: 40.
Q470. swappiness? A: 10.
Q471. Проверка guard? A: тест с CRIT=30000 сработал.
Q472. Защита в движке? A: preflight `need + reserve`.
Q473. reserve? A: total/12 = 2.4 GiB.
Q474. Проверка в loader? A: каждые 1 GiB, floor 2 GiB.
Q475. flock? A: `/tmp/flashmoe-model.lock`.
Q476. Две модели? A: запрещено.
Q477. page cache eviction? A: fadvise DONTNEED.
Q478. Unload? A: join + free.
Q479. ОOM от llama.cpp? A: guard убивает.
Q480. Что делать при ручном запуске? A:停止 systemd service.

---

## 17. Целостность весов

Q481. Файл? A: `integrity_check.comp` + runtime.
Q482. Control sums? A: XOR + sum u32.
Q483. Когда считается? A: при загрузке.
Q484. Когда проверяется? A: при загрузке и перед каждым запросом.
Q485. Время? A: 0.34 с на 17.5 GiB.
Q486. Что при расхождении? A: re-copy из mmap + re-check.
Q487. Диагностика? A: `integrity-test --tensor --byte`.
Q488. Медленнее ECC? A: нет, дешевле.
Q489. Поддержка частот? A: 1900 MHz cap.
Q490. Q3_K check? A: 733, 0 damaged.

---

## 18. Сервер

Q491. Файл? A: `crates/flashmoe-server/src/engine.rs`, main.rs.
Q492. Порт? A: 8045.
Q493. Endpoints? A: `/api/models`, `/api/status`, `/api/models/{id}/load`, `/api/models/unload`.
Q494. OpenAI API? A: `/v1/chat/completions`.
Q495. SSE? A: да, реальный stream.
Q496. Sampling? A: temperature/top-k/top-p.
Q497. Dedicated thread? A: да, model thread.
Q498. Integrity before request? A: да.
Q499. Load task panic? A: была Broken pipe/PoisonError при раннем unload.
Q500. Текущий статус? A: сервер под systemd, без модели.

---

## 19. UI

Q501. Стек? A: Tauri 2 + Svelte 5.
Q502. Файл? A: `apps/flashmoe-gui/src/App.svelte`.
Q503. Вкладки? A: Chat / My Models / Developer.
Q504. Скан моделей? A: реальный.
Q505. Телеметрия? A: RAM/GPU/uptime.
Q506. SSE client? A: да.
Q507. Default endpoint? A: `http://127.0.0.1:8045`.
Q508. Ассеты? A: свои, без копирования LM Studio.
Q509. Сборка? A: `npm run tauri build` (проверить).
Q510. Статус? A: собран.

---

## 20. MTP и дешёвая верификация

Q511. MTP block? A: `blk.40`.
Q512. nextn tensors? A: `eh_proj`, `enorm`, `hnorm`, `shared_head_norm`.
Q513. Формула? A: e=embed(next), h=hidden, x=eh_proj(concat(rmsnorm(e,enorm),rmsnorm(h,hnorm))).
Q514. MTP layer? A: attention+MoE, il=40.
Q515. logits? A: lm_head(rmsnorm(x,shared_head_norm)).
Q516. Для k токенов? A: повтор с h_next и семплированным токеном.
Q517. KV? A: свой, с позицией.
Q518. Verify? A: main batch -> logits -> longest match -> truncate.
Q519. Почему убыток? A: цена verifier: lm_head k+1 раз, GDN sequential, state copy.
Q520. Оценка трафика? A: 3.2 GiB на 4 токена vs 7.6 baseline.
Q521. Шаг 1 плана? A: один lm_head на блок через batch GEMM.
Q522. Шаг 2? A: scoring только draft + top-8, 55k вместо 508M mult.
Q523. Шаг 3? A: cos(h_t, h_next) > 0.995 без lm_head.
Q524. Порог? A: калибровать по oracle.
Q525. acceptance criterion? A: падение <= 2-3 п.п.
Q526. KV/state truncate? A: обязательно проверить.
Q527. Где записано? A: `docs/qwen35moe.md`, раздел «Очень дешёвая верификация».
Q528. MTP сам по себе? A: активны 8/256 экспертов — дешёвый.
Q529. vllm/llama.cpp? A: тоже убыток.
Q530. Решение? A: сначала измерить покрытие top-8 на oracle.

---

## 21. Открытые вопросы и план

Q531. Главный баг? A: Q3_K divergence.
Q532. Что делать? A: hidden-state dump layer-by-layer vs oracle.
Q533. Как дампить? A: добавить debug dump в наш forward + в oracle (пересборка).
Q534. Альтернатива? A: оставить IQ4_XS как рабочий.
Q535. Второй приоритет? A: prefill GEMM efficiency.
Q536. Третий? A: дешёвая MTP верификация.
Q537. Четвёртый? A: pyramid top-k.
Q538. Пятый? A: WY chunked GDN.
Q539. Проверить RoPE sections? A: да, на multi-tokenIQ4_XS.
Q540. Проверить KV quantization? A: да.
Q541. Проверить FP16 activations? A: да, осторожно.
Q542. Проверить NaN в Q3_K? A: да.
Q543. Проверить ABLATE tags более точно? A: да, с учётом NO_MOE semantics.
Q544. Документация? A: `docs/qwen35moe.md`, `ENGINE_INTERVIEW.md`.
Q545. Защита? A: готова.
Q546. UI? A: готов.
Q547. Tool calling? A: готов.
Q548. OOM тест? A: проведён.
Q549. Новый P0? A: Q3_K correctness.
Q550. P1? A: prefill > 100 t/s.
Q551. P2? A: decode > 10 t/s stable.
Q552. P3? A: MTP 1.1x+.
Q553. Не делать? A: CUDA/ROCm, Q4_0, SSM F16, skip FFN, ReLU conv.
Q554. oracle+OOM? A: не одновременно.
Q555. Порты? A: 8045 engine, 8123 oracle, 8099 занят.
Q556. build cmd? A: `cargo build --release --offline`.
Q557. rust flags? A: `target-cpu=native`.
Q558. uncommitted? A: да.
Q559. Финальная цель? A: быстрый, защищённый, свой inference с UI.
Q560. Готовность? A: IQ4_XS работает, Q3_K — нет.

---

## 22. Быстрые ответы на «что где»

Q561. `forward.rs`? A: session, layers, MoE, GDN, attention, prefill.
Q562. `runtime.rs`? A: load, buffers, pipelines, linear/gemm, integrity.
Q563. `gemv.rs`? A: dequant refs, selftests, CPU dot.
Q564. `gguf.rs`? A: parser.
Q565. `tokenizer.rs`? A: BPE + template.
Q566. `gdn.rs`? A: recurrence.
Q567. `vk.rs`? A: Vulkan context/buffers/pipelines.
Q568. `mem.rs`? A: RAM guard.
Q569. `shaders/`? A: GLSL compute.
Q570. `engine.rs`? A: server model thread.
Q571. `App.svelte`? A: UI.
Q572. `qwen35moe.md`? A: архитектура + план + MTP.
Q573. `AGENTS_680M.md`? A: oracle perf notes.
Q574. `scripts/`? A: OOM guard/services/sysctl.
Q575. `Cargo.toml`? A: workspace manifest.
Q576. `apps/flashmoe-gui/src-tauri`? A: Tauri backend.
Q577. `target/release/flashmoe`? A: CLI.
Q578. `target/release/flashmoe-server`? A: server.
Q579. `.spv`? A: в OUT_DIR при сборке.
Q580. `docs/ENGINE_INTERVIEW.md`? A: этот файл.
