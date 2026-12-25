#!/bin/bash
# P5: graph-v1 3-rep sweep of lossless speculative candidates on stock b12977 + Q4_K_M,
# plus the Update 2 no-draft crossover control in the same window. Deletes nothing.
set -u
export TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-kimi-gpu-20261215-2249
mkdir -p "$TMPDIR"
REPO=/home/jin/saint-update2-20261210-1905/kimi-gpu-p5-20261215-2249
OUT=$REPO/bench/gpu-p5-20261215-2249
mkdir "$OUT/results" || { echo "results dir already exists; pick a new dir" >&2; exit 5; }

MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf
DF2=/home/jin/models/qwen4/saint-addons-2026-12-05/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
B12977=/home/jin/llama.cpp/opt/llama-b12977/llama-server
CROSS=/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server
B12977_LIBS=/home/jin/llama.cpp/opt/llama-b12977:/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64
PORT=18195

for f in "$MODEL" "$MTP" "$DF2" "$B12977" "$CROSS"; do
  [ -r "$f" ] || { echo "missing $f" >&2; exit 6; }
done

python3 "$OUT/check_gpu.py" --port "$PORT" || { echo "initial GPU guard failed; nothing started" >&2; exit 3; }

COMMON=(-m "$MODEL" -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --host 127.0.0.1 --port "$PORT" --metrics)

wait_health() {
  for i in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || return 1
    sleep 2
  done
  return 1
}

run_cfg() {
  label=$1; envs=$2; bin=$3; libs=$4; shift 4
  python3 "$OUT/check_gpu.py" --port "$PORT" >> "$OUT/guard.log" 2>&1 || {
    echo "$(date) GUARD FAILED before $label" | tee -a "$OUT/ABORTED.txt"
    return 1
  }
  mkdir "$OUT/$label-server" || return 1
  cmd="$bin ${COMMON[*]} $*"
  env LD_LIBRARY_PATH="$libs" "$bin" "${COMMON[@]}" "$@" > "$OUT/$label-server/server.log" 2>&1 &
  pid=$!
  echo "$pid" > "$OUT/$label.pid"
  echo "$label pid $pid: env LD_LIBRARY_PATH=$libs $envs $cmd" | tee -a "$OUT/launch.log"
  if ! wait_health "$pid"; then
    echo "$label server exited during load" | tee -a "$OUT/ABORTED.txt"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    return 1
  fi
  python3 "$OUT/run_graph_tokens.py" --url "http://127.0.0.1:$PORT" --label "$label" --out "$OUT/results/$label" \
    --server-cmd "$cmd" --server-env "LD_LIBRARY_PATH=$libs $envs" --reps 3 2>&1 | tee "$OUT/$label-bench.log"
  rc=${PIPESTATUS[0]}
  kill "$pid"; wait "$pid" 2>/dev/null
  echo "$label done $(date) rc=$rc" | tee -a "$OUT/launch.log"
  [ "$rc" -eq 0 ] || return 1
  sleep 5
  python3 "$OUT/check_gpu.py" --port "$PORT" >> "$OUT/guard.log" 2>&1 || {
    echo "$(date) POST-RUN GUARD FAILED after $label" | tee -a "$OUT/ABORTED.txt"
    return 1
  }
}

run_cfg b12977-none "" "$B12977" "$B12977_LIBS" --spec-type none || exit 10
run_cfg b12977-ngram-mod "" "$B12977" "$B12977_LIBS" --spec-type ngram-mod || exit 11
run_cfg u2-control-nodraft "LLAMA_MOE_CACHE_DIRECT_IO=0" "$CROSS" "" --moe-cache-mib 3072 --moe-cache-cpu-share 0 || exit 12
for n in 1 2 3; do
  run_cfg "b12977-draft-mtp-n$n" "" "$B12977" "$B12977_LIBS" -md "$MTP" --spec-type draft-mtp --spec-draft-n-max "$n" || exit 13
done
for n in 3 7; do
  run_cfg "b12977-draft-dflash2-n$n" "" "$B12977" "$B12977_LIBS" -md "$DF2" --spec-type draft-dflash2 --spec-draft-n-max "$n" || exit 14
done
run_cfg b12977-draft-mtp-ngram-mod "" "$B12977" "$B12977_LIBS" -md "$MTP" --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 || exit 15
run_cfg b12977-draft-dflash2-ngram-mod "" "$B12977" "$B12977_LIBS" -md "$DF2" --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 7 || exit 16

echo "ALL DONE $OUT $(date)" | tee -a "$OUT/launch.log"
