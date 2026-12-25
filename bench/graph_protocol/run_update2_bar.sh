#!/bin/bash
# Update 2 graph bar (graph-v1). Crossover build + 3 GiB MoE cache, direct I/O off, plus ngram-mod drafting.
# Also reruns the same config without drafting in the same session as a control. Stops qwen4 + proxy behind a
# restore trap. Creates a new results dir; deletes nothing.
set -u
REPO=/home/jin/saint-update2-20261210-1905/repo
TS=$1
OUT=$REPO/bench/graph-update2-$TS
MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
B=/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server
PORT=18190
restore() {
  systemctl --user start qwen4.service; sleep 3; systemctl --user start llm-swap-proxy.service; sleep 3
  echo "qwen4=$(systemctl --user is-active qwen4.service) proxy=$(systemctl --user is-active llm-swap-proxy.service)"
  echo "GPU WINDOW DONE $(date)"
}
if pgrep -f -i 'steam|minecraft|gamescope|proton|java' >/dev/null; then echo "game running; not starting GPU work"; exit 4; fi
if pgrep -f -i 'kimi' >/dev/null; then echo "kimi process running; not starting (clean CPU needed)"; exit 6; fi
mkdir "$OUT" || exit 5
trap restore EXIT
systemctl --user stop llm-swap-proxy.service; systemctl --user stop qwen4.service; sleep 8
used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$used" -gt 512 ]; then echo "GPU busy ($used MiB) after stopping services; nothing started."; exit 3; fi
COMMON="-m $MODEL -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics --moe-cache-mib 3072 --moe-cache-cpu-share 0"
wait_health() { for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 2; done; return 1; }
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
run_cfg update2 "LLAMA_MOE_CACHE_DIRECT_IO=0" "$B" $COMMON --spec-type ngram-mod
run_cfg update2-control-nodraft "LLAMA_MOE_CACHE_DIRECT_IO=0" "$B" $COMMON
echo "ALL DONE $OUT"
