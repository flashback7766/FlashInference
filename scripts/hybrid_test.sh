#!/usr/bin/env bash
# Build a hybrid GGUF (default A=IQ4_XS, override patterns from B=Q3_K) and test.
set -e
cd /home/flashback/FlashInference
NAME=$1; shift
A=/home/flashback/ai-models/Ornith-1.5-35B-A3B/Ornith-1.5-35B-A3B-IQ4_XS.gguf
B=/home/flashback/ai-models/Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf
OUT=.tmp/hybrid-$NAME.gguf
python3 scripts/make_hybrid.py "$OUT" "$A" "$B" "$@"
printf '%-12s ' "$NAME"
FLASHMOE_DUMP_DIR=/tmp/opencode/dump-$NAME ./target/release/flashmoe forward-test "$OUT" --tokens 9419 --max-new 1 2>/dev/null | grep 'prefill top' | head -c 55
echo
