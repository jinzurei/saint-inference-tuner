#!/bin/bash
# GPU window 10 (Phase 11): saint-spec K=0 identity with a FRESH reference llama-server per prompt (fresh slot 0 for code, prose, long), plus fixed-K3 and adaptive (steps 23-24) in the same run.
# Jin approved stopping qwen4.service and llm-swap-proxy.service; both restarted on any exit (trap). Unit files and boot settings untouched. Deletes nothing.
W=/home/jin/saint-update2-20261210-1905; R=$W/repo; L=$W/logs/gpu-window10.log
B=$W/saint-spec-bin-p11-012738
export TMPDIR=$W/tmpdir-gw10-$(date +%H%M%S); mkdir "$TMPDIR"
echo "begin $(date)" >> $L
echo "binary $B/saint-spec" >> $L
if pgrep -f -i 'java|minecraft|steam|gamescope|proton|wine|lutris' >/dev/null; then echo "GAME RUNNING, window skipped" >> $L; echo "GPU WINDOW SKIPPED" >> $L; exit 0; fi
others=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v -E 'llama-server|llm-swap|python' | wc -l)
if [ "$others" -gt 0 ]; then echo "other GPU process present; window skipped" >> $L; echo "GPU WINDOW SKIPPED" >> $L; exit 0; fi
for u in llm-swap-proxy.service qwen4.service; do echo "before $u: $(systemctl --user is-active $u) enabled=$(systemctl --user is-enabled $u 2>&1)" >> $L; done
restore() {
  systemctl --user start qwen4.service >> $L 2>&1
  systemctl --user start llm-swap-proxy.service >> $L 2>&1
  sleep 10
  for u in llm-swap-proxy.service qwen4.service; do echo "after $u: $(systemctl --user is-active $u) enabled=$(systemctl --user is-enabled $u 2>&1)" >> $L; done
  echo "GPU WINDOW DONE $(date)" >> $L
}
trap restore EXIT
systemctl --user stop llm-swap-proxy.service >> $L 2>&1
systemctl --user stop qwen4.service >> $L 2>&1
echo "stopped proxy+qwen4 $(date)" >> $L
for i in $(seq 1 30); do u=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}'); [ "$u" -le 512 ] && break; sleep 5; done
python3 $R/bench/saint_spec_check/run_check.py --saint-spec $B/saint-spec --out $R/bench/saint-spec-check-20261211-p11 > $W/logs/saint-spec-check-p11.log 2>&1
echo "saint-spec check exit $? $(date)" >> $L
