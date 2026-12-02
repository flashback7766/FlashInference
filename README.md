# FlashInference

Vulkan-first inference engine for qwen35moe (Ornith 1.5 35B A3B) with a Tauri UI.

## Current state (ready)

- Working model: `Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf` (also IQ4_XS).
- Q3_K correctness matches llama.cpp oracle: `Hello` -> `":\n\nI'm"`.
- Engine: 40 layers, GDN, full attention, MoE top-8/256, chunked prefill.
- Server: OpenAI-compatible `/v1/chat/completions` with SSE, tools
  (Qwen XML -> OpenAI `tool_calls`), thinking (`reasoning_content`),
  management API `/api/*`.
- UI: Tauri 2 + Svelte 5, Chat / Models / Developer, SSE streaming,
  reasoning block, model manager.
- OOM protection: systemd watchdog, cgroup limit, tuned VM watermarks.
- Bitflip protection: per-tensor XOR+sum checksums on GPU, repair from mmap.

## Run

```sh
# engine server (already enabled as systemd service)
sudo systemctl start flashmoe-server.service
# or manually:
./target/release/flashmoe-server --port 8045

# load a model
ID=$(curl -s http://127.0.0.1:8045/api/models | \
  python3 -c 'import json,sys; print(next(m["id"] for m in json.load(sys.stdin)["models"] if "i1-Q3_K_M" in m["path"]))')
curl -X POST http://127.0.0.1:8045/api/models/$ID/load

# chat
curl http://127.0.0.1:8045/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Привет"}],"stream":false,"max_tokens":32}'
```

## Build

```sh
cargo build --release --offline
cd apps/flashmoe-gui && pnpm install && pnpm tauri build
```

Bundles: `apps/flashmoe-gui/src-tauri/target/release/bundle/{deb,rpm,appimage}`.

## Test

```sh
./scripts/test_q3k.sh                  # oracle regression
./target/release/flashmoe gemv-q3k     # kernel selftests
./target/release/flashmoe integrity-check <model>
```

## Speed notes

Release build, Ryzen 7 7735U / Radeon 680M, Vulkan RADV:

| model | prefill 512 | decode |
|---|---:|---:|
| i1-Q3_K_M | ~11.6 t/s (512) | 7.3 t/s |
| IQ4_XS | ~24.1 t/s (512), 22.6 t/s (1024) | 9.5 t/s |

Pyramid top-k (enabled for prompts >512 tokens, `8 -> 4 -> 2 -> 2`):
Q3_K prefill 1024 tokens 9.14 -> 12.41 t/s (+36%); opt-in aggressive
`FLASHMOE_MOE_PYRAMID_AGGR=1` gives 13.42 t/s (+47%) but changes the output
distribution more. Decode and short prompts keep full Top-8.

## OOM guard

- `flashmoe-oom-guard.service` (enabled): WARN 6 GiB, CRIT 4 GiB, EMERG 2.5 GiB,
  PSI 25%. On CRIT it unloads the model / stops the server and kills
  `llama-server-next`.
- `flashmoe-server.service`: `MemoryMax=24G`, `MemoryHigh=22G`.
- `/etc/sysctl.d/99-flashmoe-oom.conf`: `min_free_kbytes=1G`,
  `watermark_scale_factor=40`, `swappiness=10`.
- Log: `/var/log/flashmoe-oom-guard.log`.

Never run the llama.cpp oracle and a loaded model at the same time (29 GiB RAM).

## Docs

- `docs/PLAN.md` — phased plan and status.
- `docs/qwen35moe.md` — architecture, GDN/MoE details, Q3_K fix.
- `docs/ENGINE_INTERVIEW.md` — full requirements interview.
