# Google TPU Research Cloud (TRC) — Application

Form: https://sites.research.google/trc/

## Project title

ACED (FlashLM): Asymmetric Context-Encoder Decoder for fast long-context inference on consumer hardware

## Project description

I am working on an open-weights language model architecture called ACED (Asymmetric Context-Encoder Decoder) and a custom Rust/Vulkan inference engine for it (FlashInference).

Standard decoder-only transformers hit a wall on laptops, iGPUs, and CPUs at long context: every layer stores its own KV cache, and prefill runs the entire heavy model on every prompt token. ACED splits reading from generating:

- A small `O(1)` encoder (linear delta-rule KDA + 512-token sliding window) reads the prompt and writes into one shared `KV_global` cache (~32 MB at 128K context in Q4).
- A sparse MoE decoder attends to `KV_global` via cross-attention and only prefills the local suffix.
- On harder turns, only the cross-attention + MoE blocks loop 1x, 2x, or 3x depending on the `<|effort_*|>` token. Because the encoder and `KV_global` run once, changing effort mid-chat never invalidates or recomputes the cache.
- Static factual knowledge can be offloaded to a large sparse embedding lookup table (CET / Engram) trained with dropout so the model still works fine when the table is turned off in low-RAM setups.

## What is already built and measured

I have the full PyTorch + TorchTPU training pipeline and a working Rust/Vulkan engine. So far I trained a 1.5B-A0.3B prototype (64K tokenizer) to 5.24B tokens and quantized it to `IQ4_XS` (882 MB):

- AMD Radeon 680M iGPU (Vulkan, Q8kQ4v): 2,231 tok/s prefill (512 tok), 3,597 tok/s (2048 tok), 118.27 tok/s decode
- AMD Ryzen 7 7735U CPU: 59.98 tok/s decode
- Intel Xeon E5-2686 v4 CPU: 52.41 tok/s decode

## What I need TPUs for

The trainer already runs on `torch_tpu` / `torch_xla` in BF16 with static-shape MoE einsum and chunked KDA. With a TRC slice I want to:

1. Continue pretraining the 1.5B-A0.3B model to 200B tokens and run clean iso-FLOP ablations against a standard MoE baseline (val_loss, 128K NIAH, GSM8K, coding, and 1x/2x/3x looped-compute sweeps).
2. Run a 1B+ token full-parameter SFT with CET dropout for tool calling and reasoning control.
3. Scale the architecture to 5B-A1B with 512K context.

## Requested resources

`v5e-8` or `v6e-8` (or `v5e-16` / `v6e-16` if available) for 3 months, using PyTorch (`torch_tpu` / `torch_xla`).

## Open-source commitment

Everything is public:

- Code & inference engine: https://github.com/flashback7766/FlashInference
- Weights, dataset & GGUF: https://huggingface.co/flashback2k/FlashLM-1.5B-A0.3B
- Next step after finishing the checkpoints: submitting a PR to `llama.cpp` with native `aced` support.
