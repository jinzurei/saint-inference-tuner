#!/bin/bash
# Item 24 follow-up probe: force the adaptive policy into the drafting regime
# (k-set 0,7) so the session switch sees sustained drafting windows. Greedy,
# seed 1, --ignore-eos, 512 tokens, prompts prose (drafting loses) and code
# (drafting wins). Writes only new files into $OUT. Deletes nothing.
set -eu
BIN=/home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-live-20261216-1515/spec-review/build-20261216-1554/saint-spec
OUT=$1
mkdir "$OUT"
export LD_LIBRARY_PATH=/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin:${LD_LIBRARY_PATH:-}
PY=/home/jin/saint-update2-20261210-1905/venv/bin/python
for P in prose code; do
  TEXT=$($PY -c "
import json,sys
ps=json.load(open('bench/graph_protocol/prompts.json'))
sys.stdout.write([p['prompt'] for p in ps if p['id']=='$P'][0])")
  "$BIN" -m /home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf -c 8192 -ngl 99 \
    --n-cpu-moe 22 -fa on -md /home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
    --spec-type draft-mtp --spec-draft-n-max 7 --temp 0 --top-k 1 --seed 1 \
    -n 512 -b 4096 --ignore-eos -p "$TEXT" \
    --saint-mode adaptive --saint-k-set 0,7 \
    --saint-out "$OUT/saint-adaptive-kset07-$P.json" \
    > "$OUT/saint-adaptive-kset07-$P.log" 2>&1
  echo "done $P"
done
