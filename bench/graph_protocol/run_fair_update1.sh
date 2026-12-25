#!/bin/bash
# Fair update1 bar (graph-v1, Phase 3). Same flags as base (--n-cpu-moe 22 etc.) on the crossover build, plus the
# MoE cache that LLAMA_MOE_CACHE_DIRECT_IO acts on (the env var does nothing without --moe-cache-mib). Cache size is
# the largest of 3072/2048/1024 MiB that loads. Starts its OWN servers on port 18190, stops only those.
# Creates a new results dir; deletes nothing.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TS=$1
OUT=$REPO/bench/graph-fair-update1-$TS
MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
B_U1=/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server
PORT=18190
used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$used" -gt 512 ]; then echo "GPU busy ($used MiB); nothing started."; exit 3; fi
if pgrep -f -i 'steam|minecraft|gamescope|proton|java' >/dev/null; then echo "game running; not starting GPU work"; exit 4; fi
mkdir "$OUT" || exit 5
COMMON="-m $MODEL -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics"
wait_health() { for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 2; done; return 1; }
CACHE=0
for C in 3072 2048 1024; do
  env LLAMA_MOE_CACHE_DIRECT_IO=1 $B_U1 $COMMON --moe-cache-mib $C --moe-cache-cpu-share 0 > "$OUT/fitprobe-$C.log" 2>&1 &
  pid=$!
  if wait_health $pid; then CACHE=$C; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/fitprobe-$C.vram"; kill $pid; wait $pid 2>/dev/null; sleep 5; break; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5
done
echo "cache_mib=$CACHE" | tee "$OUT/cache.txt"
run_cfg() {
  label=$1; envs=$2; shift 2
  mkdir "$OUT/$label-server" || return 1
  cmd="$*"
  env $envs "$@" > "$OUT/$label-server/server.log" 2>&1 &
  pid=$!
  echo "$label pid $pid: $envs $cmd" | tee -a "$OUT/launch.log"
  wait_health $pid || { echo "$label server exited during load" | tee -a "$OUT/launch.log"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return 1; }
  python3 "$REPO/bench/graph_protocol/run_bench.py" --url http://127.0.0.1:$PORT --label "$label" --out "$OUT/$label" \
    --server-cmd "$cmd" --server-env "$envs" 2>&1 | tee "$OUT/$label-bench.log"
  kill "$pid"; wait "$pid" 2>/dev/null
  echo "$label done $(date)" | tee -a "$OUT/launch.log"
  sleep 10
}
run_cfg update1-fair-buildonly "LLAMA_MOE_CACHE_DIRECT_IO=0" "$B_U1" $COMMON
if [ "$CACHE" -gt 0 ]; then
  run_cfg update1-fair-control "LLAMA_MOE_CACHE_DIRECT_IO=0" "$B_U1" $COMMON --moe-cache-mib $CACHE --moe-cache-cpu-share 0
  run_cfg update1-fair "LLAMA_MOE_CACHE_DIRECT_IO=1" "$B_U1" $COMMON --moe-cache-mib $CACHE --moe-cache-cpu-share 0
fi
echo "ALL DONE $OUT"
