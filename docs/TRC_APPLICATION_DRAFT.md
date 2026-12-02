# Google TPU Research Cloud (TRC) — Application Draft

> **Apply at:** `https://sites.research.google/trc/`  
> All links below are live and ready to submit.

---

## Project Title
**ACED (FlashLM): Asymmetric Context-Encoder Decoder with Effort-Conditioned Compute for Long-Context Edge & Local Inference**

---

## Project Overview (Short Description)
We are developing **ACED** (*Asymmetric Context-Encoder Decoder*), an open-weights hybrid language model architecture designed to eliminate the KV-cache and prefill bottlenecks of standard Transformers on consumer hardware (iGPUs, CPUs, edge devices).

Instead of maintaining per-layer KV caches across a deep decoder, ACED separates context reading from token generation:
1. A lightweight **`O(1)` Encoder** (linear delta-rule `KDA` + Sliding-Window Attention `SWA`) processes long sequences in linear time and writes into a **single shared `KV_global`** (`~32 MB` at `128K` context in `Q4`, vs. gigabytes in standard Transformers).
2. A **Sparse MoE Decoder** (`AuxLossFree`) performs **Suffix-Only Prefill** and attends over `KV_global` via `GlobalCrossAttention` (with NoPE heads + `Quest Top-M` block retrieval).
3. **Effort-Conditioned Looped Compute (`1× / 2× / 3×`):** controlled by native `<|effort_*|>` tokens, looping only the `Cross-Attention + MoE` blocks over the invariant `KV_global` so switching reasoning depth mid-conversation **never invalidates or recomputes the KV cache**.
4. **Decoupled Factual Memory (`CET / Engram`):** a large sparse `O(1)` lookup table trained with `CET Dropout` so the backbone remains coherent even when `CET` is disabled.

---

## Preliminary Results (Verified on Consumer Hardware)
We have built an end-to-end training & inference stack (`FlashInference`, Rust + Vulkan compute + PyTorch/TorchTPU) and trained an initial `1.5B-A0.3B` (`64K` BPE) prototype up to `5.24B` tokens:
- **AMD Radeon 680M (iGPU, Vulkan `Q8kQ4v`):** `2,231 tok/s` prefill (`512` tok) / `3,597 tok/s` (`2048` tok), **`118.27 tok/s` decode**.
- **CPU (Ryzen 7 7735U / Xeon E5-2686 v4):** **`52–60 tok/s` decode**.
- **Model footprint (`IQ4_XS`):** `882 MB`.

---

## Why We Need TPU Resources & What We Will Build
Our training pipeline is already adapted for **native `torch_tpu` / `torch_xla`** (BF16 MXU, static-shape MoE einsum dispatch, and chunked WY-KDA). With a TRC allocation, we will:
1. **Complete `15B+` token continuous pretraining & ablations** on `1.5B-A0.3B` (comparing `ACED` vs. standard `MoE` baselines at matched FLOPs/tokens on `val_loss`, `128K NIAH`, `GSM8K`, and coding benchmarks, plus `1× / 2× / 3×` looped-compute ablations).
2. **Run `1B+` token full-parameter SFT + `4B CET` integration** with `CET Dropout` for reliable tool calling and English-only `<|think|>` reasoning.
3. **Scale to `5B-A1B` + `12B CET` (`512K` context)** to demonstrate frontier-class local coding/agentic performance.

---

## Requested TPU Configuration
- **Primary:** `v5e-8` / `v6e-8` (or `v5e-16` / `v6e-16` if available) for `3` months.
- **Framework:** PyTorch (`torch_tpu` / `torch_xla`, BF16).

---

## Open-Source & Community Deliverables
All deliverables will be released publicly under open licenses:
- **Code & Inference Engine:** `https://github.com/flashback7766/FlashInference` (including architecture docs in `docs/ACED_OVERVIEW_EN.md`)
- **Open Weights & GGUF:** `https://huggingface.co/flashback2k/FlashLM-1.5B-A0.3B`
- **Upstream Contribution:** We plan to submit an upstream PR adding `aced` architecture support to `llama.cpp` so the community can run the models out of the box.
