#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

cargo build --release -p flashmoe-server -p flashmoe

if curl -sf --max-time 1 http://127.0.0.1:8045/health >/dev/null 2>&1; then
    echo "flashmoe-server: already running on :8045"
else
    nohup ./target/release/flashmoe-server \
        --port 8045 \
        --models-dir "${FLASHMOE_MODELS_DIR:-$HOME/ai-models}" \
        >/tmp/flashmoe-server.log 2>&1 &
    echo $! >/tmp/flashmoe-server.pid
    echo "flashmoe-server: started on :8045 (log: /tmp/flashmoe-server.log)"
fi

cd "$ROOT/apps/flashmoe-gui"
if [ ! -d node_modules ]; then
    pnpm install
fi

exec pnpm tauri dev
