#!/bin/bash
# saint-race: reproduce Saint Update 2's Laplace runs with one command.
#
#   bash bench/saint-race/run_race.sh
#
# Point it at your own binaries and stock model files with the variables below
# (all optional; a config whose binary or file is missing is skipped and logged).
# Each server runs in its own systemd user scope capped at MemoryMax=10G with
# managed OOM kill, one config at a time, on a GPU you have freed yourself.
# Writes only into a NEW folder it creates. Deletes nothing. Never uses sudo.
# Never stops, starts or enables any of your services.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/opt/llama-b12977/llama-server}
LLAMA_LIB=${LLAMA_LIB:-}
IK_SERVER=${IK_SERVER:-}
Q4KM=${Q4KM:-$HOME/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf}
NVFP4=${NVFP4:-}
NGRAM=${NGRAM:-}
DFLASH2=${DFLASH2:-}
REPS=${REPS:-2}
CONFIGS=${CONFIGS:-base,ik-q4km-ncm14,nvfp4-ncm12,nvfp4-ik-deferple-ncm14,nvfp4-dflash2-ncm18}
PORT=${PORT:-18400}
PY=${PYTHON:-python3}
OUT=${OUT_ROOT:-$ROOT/bench}/saint-race-$(date +%Y%m%d-%H%M%S)
if [ "$(id -u)" -eq 0 ]; then echo "refusing to run as root"; exit 2; fi
mkdir "$OUT" || { echo "output folder exists: $OUT"; exit 2; }
export TMPDIR=${TMPDIR_DISK:-$OUT/tmp}; mkdir -p "$TMPDIR"
LOG=$OUT/race.log
SCOPE="-p MemoryMax=10G -p ManagedOOMMemoryPressure=kill -p ManagedOOMSwap=kill"
echo "saint-race begin $(date) reps=$REPS configs=$CONFIGS" | tee -a "$LOG"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader >> "$LOG" 2>&1
wait_health() { for i in $(seq 1 200); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
run_cfg() {
  label=$1; bin=$2; shift 2
  case ",$CONFIGS," in *",$label,"*) ;; *) return 0;; esac
  if [ -z "$bin" ] || [ ! -x "$bin" ]; then echo "$label skipped: server binary not found ($bin)" | tee -a "$LOG"; return 0; fi
  PORT=$((PORT+1))
  envs=""
  if [ -n "$LLAMA_LIB" ] && [ "$bin" = "$LLAMA_SERVER" ]; then envs="LD_LIBRARY_PATH=$LLAMA_LIB"; fi
  if [ "$bin" = "$IK_SERVER" ]; then envs="GGML_CUDA_NO_PINNED=1"; fi
  systemd-run --user --scope --quiet $SCOPE env $envs "$bin" "$@" -c 8192 -np 1 -ngl 99 -fa on --host 127.0.0.1 --port $PORT --metrics > "$OUT/$label.server.log" 2>&1 &
  pid=$!
  if ! wait_health $pid; then echo "$label FAILED to load (see $label.server.log)" | tee -a "$LOG"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5; return 0; fi
  $PY "$ROOT/bench/graph_protocol/run_bench.py" --url http://127.0.0.1:$PORT --label other --out "$OUT/$label" --reps "$REPS" --server-cmd "$bin $*" --server-env "$envs" > "$OUT/$label-bench.log" 2>&1
  $PY "$HERE/svg_js_bench.py" --url http://127.0.0.1:$PORT --out "$OUT/$label-svgjs" --reps "$REPS" > "$OUT/$label-svgjs.log" 2>&1
  echo "$label done $(tail -1 "$OUT/$label-bench.log")" | tee -a "$LOG"
  kill $pid; wait $pid 2>/dev/null; sleep 8
}
need() { for f in "$@"; do if [ -z "$f" ] || [ ! -f "$f" ]; then echo "skipped a config: file not set or not found ($f)" | tee -a "$LOG"; return 1; fi; done; return 0; }
need "$Q4KM" && run_cfg base "$LLAMA_SERVER" -m "$Q4KM" --cache-ram 0 --n-cpu-moe 22
need "$Q4KM" && run_cfg ik-q4km-ncm14 "$IK_SERVER" -m "$Q4KM" -ncmoe 14 -ctk q8_0 -ctv q8_0
need "$NVFP4" "$NGRAM" && run_cfg nvfp4-ncm12 "$LLAMA_SERVER" -m "$NVFP4" --ple "$NGRAM" -ot per_layer_token_embd=CPU --cache-ram 0 -ctk q8_0 -ctv q8_0 --n-cpu-moe 12
need "$NVFP4" "$NGRAM" && run_cfg nvfp4-ik-deferple-ncm14 "$IK_SERVER" -m "$NVFP4" --ngram-file "$NGRAM" --defer-ple -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -ncmoe 14
need "$NVFP4" "$NGRAM" "$DFLASH2" && run_cfg nvfp4-dflash2-ncm18 "$LLAMA_SERVER" -m "$NVFP4" --ple "$NGRAM" -ot per_layer_token_embd=CPU --cache-ram 0 -ctk q8_0 -ctv q8_0 --n-cpu-moe 18 -md "$DFLASH2" --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-ngl 99
$PY "$HERE/summarize.py" "$OUT" | tee "$OUT/race-summary.md"
echo "saint-race end $(date)" | tee -a "$LOG"
