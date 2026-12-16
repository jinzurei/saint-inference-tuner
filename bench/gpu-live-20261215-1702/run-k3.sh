#!/bin/bash
set -eu
set -o noclobber

ROOT=/home/jin/saint-update2-20261210-1905/gpu-live-20261215-1702
BASE="$ROOT/bench/gpu-live-20261215-1702"
BUILD="$ROOT/engine/saint-spec/build-k3-identity-gpu-live-20261215-165732"
CHECK_OUT="$ROOT/bench/saint-spec-k3-adaptive-followup-20261215-1702"
LOGIT_OUT="$ROOT/bench/saint-spec-p19-k3-logits-followup-20261215-1702"
LOG="$BASE/k3-command.log"
SAINT="$BUILD/saint-spec"
MODEL=/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf
PROMPT_DIR="$ROOT/bench/saint-spec-p18-k0-20261211"
export LD_LIBRARY_PATH=/home/jin/saint-update2-20261210-1905/llama-loop-src/bld/bin:/opt/cuda/targets/x86_64-linux/lib

preflight() {
  label=$1
  record="$BASE/preflight-$label.txt"
  games=$(ps -eo pid=,comm=,args= | awk 'tolower($2) ~ /^(java|steam|minecraft|wine|wine64|proton|gamescope|pressure-vessel)/ {print}')
  apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  gpu=$(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
  util=$(printf '%s\n' "$gpu" | awk -F, '{gsub(/[[:space:]]/, "", $4); print $4}')
  {
    printf 'Preflight %s at ' "$label"
    date --iso-8601=seconds
    printf 'Game-related processes:\n%s\n' "$games"
    printf 'GPU status:\n%s\n' "$gpu"
    printf 'GPU compute processes:\n%s\n' "$apps"
  } > "$record"
  if [ -n "$games" ] || [ -n "$apps" ] || [ "$util" -gt 10 ]; then
    printf 'Preflight blocked: game, compute process, or GPU utilization above 10 percent. See %s\n' "$record" >> "$LOG"
    return 1
  fi
}

printf 'Run check command: PYTHONPATH=%s/src TMPDIR=%s/engine/saint-spec/build-k3-identity-gpu-live-20261215-165732/tmp /home/jin/saint-update2-20261210-1905/venv/bin/python %s/bench/saint_spec_check/run_check.py --saint-spec %s --out %s --modes fixed-k0,fixed-k3,adaptive --ignore-eos\n' \
  "$ROOT" "$ROOT" "$ROOT" "$SAINT" "$CHECK_OUT" > "$LOG"
if ! preflight run-check; then
  exit 4
fi
set +e
PYTHONPATH="$ROOT/src" \
TMPDIR="$BUILD/tmp" \
/home/jin/saint-update2-20261210-1905/venv/bin/python \
"$ROOT/bench/saint_spec_check/run_check.py" \
--saint-spec "$SAINT" \
--out "$CHECK_OUT" \
--modes fixed-k0,fixed-k3,adaptive --ignore-eos > "$BASE/k3-run-check.stdout.log" 2>&1
check_rc=$?
set -e
printf 'run_check exit status=%s\n' "$check_rc" >> "$LOG"

mkdir "$LOGIT_OUT"
mkdir "$LOGIT_OUT/tmp"
export TMPDIR="$LOGIT_OUT/tmp"
printf 'Logits commands use model=%s mtp=%s and prompts=%s\n' "$MODEL" "$MTP" "$PROMPT_DIR" >> "$LOG"

run_probe() {
  label=$1
  shift
  if ! preflight "$label"; then
    exit 4
  fi
  printf 'Starting %s at ' "$label" >> "$LOG"
  date --iso-8601=seconds >> "$LOG"
  set +e
  "$@" > "$LOGIT_OUT/$label.log" 2>&1
  rc=$?
  set -e
  printf '%s exit status=%s\n' "$label" "$rc" >> "$LOG"
}

run_probe prose-k3 "$SAINT" -m "$MODEL" -c 8192 -ngl 99 --n-cpu-moe 22 -fa on -md "$MTP" --spec-type draft-mtp --spec-draft-n-max 7 --temp 0 --top-k 1 --seed 1 -n 120 -b 4096 --ignore-eos -p "$(cat "$PROMPT_DIR/prompt-prose.txt")" --saint-mode fixed --saint-k 3 --saint-dump-logits 42
run_probe prose-k0 "$SAINT" -m "$MODEL" -c 8192 -ngl 99 --n-cpu-moe 22 -fa on -md "$MTP" --spec-type draft-mtp --spec-draft-n-max 7 --temp 0 --top-k 1 --seed 1 -n 120 -b 4096 --ignore-eos -p "$(cat "$PROMPT_DIR/prompt-prose.txt")" --saint-mode fixed --saint-k 0 --saint-dump-logits 42
run_probe long-k3 "$SAINT" -m "$MODEL" -c 8192 -ngl 99 --n-cpu-moe 22 -fa on -md "$MTP" --spec-type draft-mtp --spec-draft-n-max 7 --temp 0 --top-k 1 --seed 1 -n 120 -b 4096 --ignore-eos -p "$(cat "$PROMPT_DIR/prompt-long.txt")" --saint-mode fixed --saint-k 3 --saint-dump-logits 105
run_probe long-k0 "$SAINT" -m "$MODEL" -c 8192 -ngl 99 --n-cpu-moe 22 -fa on -md "$MTP" --spec-type draft-mtp --spec-draft-n-max 7 --temp 0 --top-k 1 --seed 1 -n 120 -b 4096 --ignore-eos -p "$(cat "$PROMPT_DIR/prompt-long.txt")" --saint-mode fixed --saint-k 0 --saint-dump-logits 105
