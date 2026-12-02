#!/usr/bin/env bash
# Regression test: Q3_K greedy generation must match llama.cpp oracle.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-/home/flashback/ai-models/Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf}
OUT=$(./target/release/flashmoe forward-test "$MODEL" --tokens 9419 --max-new 4 2>/dev/null)
echo "$OUT" | grep -q 'prefill top: \[(25, 0.0)' || {
    echo "FAIL: first token is not 25"; echo "$OUT"; exit 1;
}
echo "$OUT" | grep -q 'generated: \[25, 271, 40, 2688\]' || {
    echo "FAIL: greedy sequence mismatch"; echo "$OUT"; exit 1;
}
echo "Q3_K oracle regression: OK"
