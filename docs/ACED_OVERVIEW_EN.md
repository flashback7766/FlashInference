# ACED (Asymmetric Context-Encoder Decoder) — Architecture & Advantages

**ACED** (*Asymmetric Context-Encoder Decoder*) is a hybrid language model architecture powering the **FlashLM / FlashInference** project, engineered specifically for fast local and server inference with long context, controllable reasoning depth, and large factual capacity under tight memory budgets.

---

## 1. Why ACED Exists

Standard Decoder-Only Transformers (including conventional MoE models) hit three fundamental bottlenecks on consumer and edge hardware (laptops, iGPUs, CPUs, memory-constrained GPUs):

1. **Exploding KV-Cache Footprint:** Every decoder layer stores its own KV cache, consuming gigabytes at `32K–128K` context and bottlenecking decode speed on memory bandwidth.
2. **Wasted Compute During Long-Context Prefill:** Every prompt token is forced through every heavy decoder and MoE routing layer, even though generation relies primarily on local context and a compact global memory.
3. **Rigid Coupling of Knowledge, Depth, and Speed:** Adding factual knowledge or reasoning depth normally requires scaling active parameters per token, directly hurting `tok/s` on CPU and integrated GPUs.

**ACED breaks all three bottlenecks structurally** by decoupling context encoding, factual lookup, and token generation.

---

## 2. How the Architecture Works

```mermaid
flowchart LR
    X["Input Tokens (64K BPE)"] --> E["Token Embedding"]
    X -.->|"O(1) lookup (+ CET Dropout)"| CET["CET / Engram (~4B facts, ~2.2 GB IQ4_XS)"]
    CET -->|"Zero-Init Gate"| BR
    E --> ENC["1x O(1) Encoder (KDA + SWA)"]
    ENC --> KVG["Unified KV_global (NoPE, Q4/Q8, Null-Sink)"]
    ENC --> BR["Causal Residual Bridge"]
    BR --> SWA["1x Decoder Self-SWA"]
    SWA --> LOOP["Looped Cross-Attn + Sparse MoE (1x / 2x / 3x by effort)"]
    KVG -->|"Cross-Attn j <= i"| LOOP
    LOOP --> HEAD["RMSNorm + LM Head"]
```

### Core Components

- **Asymmetric `O(1)` Encoder (`KDA + SWA`):**
  A lightweight encoder combining linear delta-rule attention (**KDA** with causal depthwise `conv4`, L2-normalized `Q/K`, and an output gate) with Sliding-Window Attention (**SWA**, `W=512`). It processes long sequences in linear time and compresses the full context into a **single shared `KV_global`** (`d=256`, `2` NoPE heads, natively trained for `Q8kQ4v` quantization with `Null-Sink`).
- **Causal Residual Bridge & Suffix-Only Prefill:**
  A direct lexical bypass `bridge(enc_out) + α · norm(emb)` feeds encoder representations into the decoder, allowing the heavy MoE decoder to prefill only the active suffix while attending over the entire past context through `KV_global` (accelerated by **Quest Top-M** block selection without RoPE decay).
- **Effort-Conditioned Looped Compute (`1 / 1 / 1 / 2 / 3`) Without Cache Invalidation:**
  Instead of a fixed decoder depth, the loop count (`Cross-Attention + MoE`) is governed directly by the `<|effort_*|>` token at the start of the assistant turn:
  - `minimal / low / medium` → **1×** (full speed for everyday turns and fast agentic steps);
  - `high` → **2×** (doubled depth for complex coding and multi-step reasoning);
  - `xhigh / max` → **3×** (maximum reasoning depth without deep-iteration norm drift).
  Because the Encoder, `KV_global`, and decoder `Self-SWA` always run **once (`1×`)**, switching effort mid-conversation **never invalidates or recomputes the KV cache**: the decoder simply re-reads the invariant `KV_global` `1–3` times with `loop_emb[k]` and boundary `RMSNorm`.
- **Decoupled Factual Memory (`CET` — Connectable Engram Table) with `CET Dropout`:**
  A large sparse embedding / n-gram table (~`4B` parameters, `~2.2 GB` in `IQ4_XS`) stores factual knowledge, rare APIs, and syntax patterns outside active compute layers. `O(1)` lookup by `input_ids` reads only a few kilobytes per token, while `CET Dropout` during training ensures the core model remains coherent even with `--no-cet` in low-memory environments.
- **Hardware-Aligned Sparse MoE (`AuxLossFree`):**
  Coarse experts aligned to multiples of `256`, a compact gated shared expert, and auxiliary-loss-free bias balancing maximize GEMM/GEMV efficiency on Vulkan iGPUs and CPUs.

---

## 3. Why ACED Outperforms Other Architectures

| Dimension | Standard Dense / MoE Transformer | Pure Linear RNN / SSM (Mamba, RWKV) | **ACED (FlashLM)** |
|---|---|---|---|
| **Long-Context KV Cache** | Linearly scales × every layer (GBs at `128K`) | Constant state, no explicit KV | **Single unified `KV_global`** (`~32 MB` at `128K` in `Q4`) |
| **Exact Long-Context Recall** | Strong, but expensive in VRAM & prefill | Weak on exact needle-in-a-haystack recall | **Strong**: NoPE `KV_global` + `Quest Top-M` block retrieval |
| **Prefill Cost** | Full decoder stack on every prompt token | Cheap | **Suffix-Only Prefill** — heavy decoder runs only on the tail |
| **Reasoning Depth** | Fixed compute per token | Fixed compute per token | **Adaptive (`1× / 2× / 3×`) via `<|effort_*|>` with zero cache reset** |
| **Factual Capacity vs. Speed** | Requires larger active FFN/layers | Requires larger state/layers | **Offloaded to `CET` (`O(1)` lookup)** — near-zero `tok/s` impact |
| **Multilingual & Code Efficiency** | Often high token fertility on non-EN | Tokenizer-dependent | **64K BPE** optimized for code & Cyrillic (`~3.84` chars/tok RU) |

---

## 4. Verified Speed on Consumer Hardware

Measured on the `1.5B-A0.3B` model (`IQ4_XS`, `KV_global Q8kQ4v`):

| Hardware | Backend | Prefill | Decode |
|---|---|---:|---:|
| **AMD Radeon 680M** (iGPU) | Vulkan (`Q8kQ4v`) | `2,231.58 tok/s` (`512` tok) / `3,596.95 tok/s` (`2048` tok) | **`118.27 tok/s`** (`ctx=544`) |
| **AMD Ryzen 7 7735U** | CPU | `230.00 tok/s` (`64` tok) | **`59.98 tok/s`** |
| **Intel Xeon E5-2686 v4** | CPU (`20 HT` / `10 PHYS`) | `136.62 tok/s` | **`52.41 tok/s`** |
