#!/bin/bash
# Spec sweep driver (build step 14/15). Sweeps the candidate llama-server speculative decoding configs from
# src/saint_observer/spec_candidates.py on the b12977 build: none, draft-mtp n_max 1/2/3, draft-dflash2
# n_max 3/7, ngram-mod, and both stacked combos. Starts its OWN llama-server per candidate on port 18190
# and stops only that server. Creates a new results dir; deletes nothing. Refuses when GPU memory is held
# or a game runs. Draft files are only read; nothing modifies a model.
set -u
if [ $# -lt 1 ]; then echo "usage: $0 TS   (results go to bench/spec-sweep-TS)"; exit 2; fi
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TS=$1
OUT=$REPO/bench/spec-sweep-$TS
SERVER=/home/jin/llama.cpp/opt/llama-b12977/llama-server
export LD_LIBRARY_PATH=/home/jin/llama.cpp/opt/llama-b12977:/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64
MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf
DF2=/home/jin/models/qwen4/saint-addons-2026-12-05/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
PORT=18190
used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$used" -gt 512 ]; then echo "GPU busy ($used MiB); nothing started."; exit 3; fi
if pgrep -f -i 'steam|minecraft|gamescope|proton|java' >/dev/null; then echo "game running; not starting GPU work"; exit 4; fi
mkdir "$OUT" || exit 5
for f in "$SERVER" "$MODEL" "$MTP" "$DF2"; do
  [ -e "$f" ] || { echo "missing $f; nothing started."; exit 6; }
done
COMMON="-m $MODEL -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics"
wait_health() { for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 2; done; return 1; }
run_cfg() {
  label=$1; shift
  mkdir "$OUT/$label-server" || return 1
  cmd="$SERVER $COMMON $*"
  $SERVER $COMMON "$@" > "$OUT/$label-server/server.log" 2>&1 &
  pid=$!
  echo "$label pid $pid: $cmd" | tee -a "$OUT/launch.log"
  wait_health $pid || { echo "$label server exited during load" | tee -a "$OUT/launch.log"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return 1; }
  python3 "$REPO/bench/graph_protocol/run_bench.py" --url http://127.0.0.1:$PORT --label "$label" --out "$OUT/$label" \
    --server-cmd "$cmd" --reps 1 2>&1 | tee "$OUT/$label-bench.log"
  kill "$pid"; wait "$pid" 2>/dev/null
  echo "$label done $(date)" | tee -a "$OUT/launch.log"
  sleep 10
}
run_cfg none --spec-type none
for N in 1 2 3; do
  run_cfg draft-mtp-n$N -md "$MTP" --spec-type draft-mtp --spec-draft-n-max $N
done
for N in 3 7; do
  run_cfg draft-dflash2-n$N -md "$DF2" --spec-type draft-dflash2 --spec-draft-n-max $N
done
run_cfg ngram-mod --spec-type ngram-mod
run_cfg draft-mtp-ngram-mod -md "$MTP" --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3
run_cfg draft-dflash2-ngram-mod -md "$DF2" --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 7
echo "ALL DONE $OUT"
