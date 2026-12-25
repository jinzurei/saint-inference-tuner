#!/bin/bash
# Graph baseline runner (protocol graph-v1). Starts its OWN llama-server per config on port 18190, benchmarks it,
# then stops only the server it started. Refuses to run while any other process holds GPU memory
# (Jin's qwen4.service must be stopped by Jin first). Creates a new results dir; deletes nothing.
set -u
SKIP_BASE=${SKIP_BASE:-0}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TS=$(date +%Y%m%d-%H%M)
[ $# -ge 1 ] && TS=$1
OUT=$REPO/bench/graph-baseline-$TS
MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
B_BASE=/home/jin/llama.cpp/opt/llama-b12977/llama-server
B_U1=/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server
PORT=18190
used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$used" -gt 512 ]; then echo "GPU busy ($used MiB held by other processes); stop your own server first. Nothing started."; exit 3; fi
if pgrep -f -i 'steam|minecraft|gamescope|proton' >/dev/null; then echo "game running; not starting GPU work"; exit 4; fi
mkdir -p "$OUT"
run_cfg() {
  label=$1; envs=$2; shift 2
  mkdir "$OUT/$label-server" || return 1
  cmd="$*"
  env $envs "$@" > "$OUT/$label-server/server.log" 2>&1 &
  pid=$!
  echo "$label pid $pid: $envs $cmd" | tee -a "$OUT/launch.log"
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $pid 2>/dev/null || { echo "$label server exited during load" | tee -a "$OUT/launch.log"; return 1; }; sleep 5; done
  python3 "$REPO/bench/graph_protocol/run_bench.py" --url http://127.0.0.1:$PORT --label "$label" --out "$OUT/$label" \
    --server-cmd "$cmd" --server-env "$envs" 2>&1 | tee "$OUT/$label-bench.log"
  kill "$pid"; wait "$pid" 2>/dev/null
  echo "$label done $(date)" | tee -a "$OUT/launch.log"
  sleep 10
}
COMMON="-m $MODEL -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics"
[ "$SKIP_BASE" = 1 ] || run_cfg base "LD_LIBRARY_PATH=/home/jin/llama.cpp/opt/llama-b12977:/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64" "$B_BASE" $COMMON
U1="-m $MODEL -c 8192 -np 1 -ngl 99 -cmoe -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics --moe-cache-mib 8192 --moe-cache-cpu-share 0"
run_cfg update1-control "LLAMA_MOE_CACHE_DIRECT_IO=0" "$B_U1" $U1
run_cfg update1 "LLAMA_MOE_CACHE_DIRECT_IO=1" "$B_U1" $U1
echo "ALL DONE $OUT"
