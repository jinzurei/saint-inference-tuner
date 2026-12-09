#!/usr/bin/env bash
# Saint: keep-never-delete rotation for the llama-server --log-file.
# llama.cpp opens --log-file with fopen("w") (truncates) and never rotates, so every
# server start would erase the previous run's log. Run as ExecStartPre (non-fatal, via "-"):
# if the live log is non-empty, rename it (mv -n, same directory) to <log>.<timestamp>.prev.
# Nothing is deleted or overwritten. Files are kept uncompressed; compress/archive by hand later.
# The log path is set with QWEN4_LOG_FILE; the default is $HOME/models/qwen4/logs/qwen4.llama.log.
LOG="${QWEN4_LOG_FILE:-$HOME/models/qwen4/logs/qwen4.llama.log}"
mkdir -p "$(dirname "$LOG")"
if [[ -s "$LOG" ]]; then
  ts=$(date +%Y%m%dT%H%M%S%z)
  dest="$LOG.$ts.prev"
  n=0; while [[ -e "$dest" ]]; do n=$((n+1)); dest="$LOG.$ts.$n.prev"; done
  mv -n -- "$LOG" "$dest" && echo "archived $LOG -> $dest"
fi
exit 0
