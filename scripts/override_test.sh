#!/usr/bin/env bash
set -u
cd /home/flashback/FlashInference
A=/home/flashback/ai-models/Ornith-1.5-35B-A3B/Ornith-1.5-35B-A3B-IQ4_XS.gguf
B=/home/flashback/ai-models/Ornith-1.5-35B-A3B.i1-Q3_K_M.gguf
for SPEC in "$@"; do
  NAME=${SPEC%%:*}; PAT=${SPEC#*:}
  printf '%-14s ' "$NAME"
  if [ "$PAT" = ALL ]; then
    env FLASHMOE_OVERRIDE_FILE="$B" FLASHMOE_OVERRIDE_PATTERN='blk.' \
      ./target/release/flashmoe forward-test "$A" --tokens 9419 --max-new 1 2>/dev/null | grep 'prefill top' | head -c 55
  else
    env FLASHMOE_OVERRIDE_FILE="$B" FLASHMOE_OVERRIDE_PATTERN="$PAT" \
      ./target/release/flashmoe forward-test "$A" --tokens 9419 --max-new 1 2>/dev/null | grep 'prefill top' | head -c 55
  fi
  echo
done
