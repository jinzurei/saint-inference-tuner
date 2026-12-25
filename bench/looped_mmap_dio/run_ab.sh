#!/bin/bash
# mmap vs direct I/O paired A/B on a looped model (build step 33): the Inkling-2-Mini file on the b12977 build.
# Arms are -lm mmap (A) and -lm dio (B); both flags are in both reference help files in bench/kimi-prompts/ref/.
# Reason to test on looped models: each physical expert is read once per pass, so page-cache-resident experts get
# reused 2-3x per token, which may favor mmap under memory pressure. Paired and interleaved like dio_check: odd
# pairs run A then B, even pairs B then A, so slow drift cancels. Prompt speed and decode speed are recorded
# separately in every pair file; analyze with saint_observer.dio_check.keep_or_revert.
# Starts its OWN llama-server per arm on port 18191 and stops only that server. Creates a new results dir; deletes
# nothing. Refuses when GPU memory is held or a game runs. The model file is only read; nothing modifies it.
# Pressure-ratio arms (unique bytes / MemAvailable = 0.8, 1.0, 1.2, 1.5) are out of scope here: Saint does not
# control available memory. This script runs the A/B at the machine's own pressure at run time.
set -u
if [ $# -lt 1 ]; then echo "usage: $0 TS   (results go to bench/looped-mmap-dio-TS)"; exit 2; fi
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TS=$1
OUT=$REPO/bench/looped-mmap-dio-$TS
SERVER=/home/jin/llama.cpp/opt/llama-b12977/llama-server
export LD_LIBRARY_PATH=/home/jin/llama.cpp/opt/llama-b12977:/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64
MODEL=/home/jin/models/inkling2-mini-20261210-1905/Inkling-2-Mini-IQ4_NL.gguf
PORT=18191
PAIRS=12
used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
if [ "$used" -gt 512 ]; then echo "GPU busy ($used MiB); nothing started."; exit 3; fi
if pgrep -f -i 'steam|minecraft|gamescope|proton|java' >/dev/null; then echo "game running; not starting GPU work"; exit 4; fi
mkdir "$OUT" || exit 5
for f in "$SERVER" "$MODEL" "$REPO/bench/graph_protocol/run_bench.py"; do
  [ -e "$f" ] || { echo "missing $f; nothing started."; exit 6; }
done
COMMON="-m $MODEL -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port $PORT --metrics"
wait_health() { for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 2; done; return 1; }
run_arm() {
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
for i in $(seq 1 "$PAIRS"); do
  if [ $((i % 2)) -eq 1 ]; then
    run_arm pair-$i-A-mmap -lm mmap
    run_arm pair-$i-B-dio -lm dio
  else
    run_arm pair-$i-B-dio -lm dio
    run_arm pair-$i-A-mmap -lm mmap
  fi
done
echo "ALL DONE $OUT"
