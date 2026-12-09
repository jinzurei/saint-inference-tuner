#!/bin/bash
# Phase C2 (conditional Q3 arm): download unsloth Qwen3-30B-A3B Q3_K_S, verify sha256 against the HF LFS oid, then run the GGUF metadata
# check against the official Q4_K_M (tool/check_gguf_meta.py --sha --write-marker). Only a .verified marker lets the driver run it.
# Idle-priority I/O, resumable (curl -C -). Never touches production or any other model file.
set -u
cd "$(dirname "$0")/../models"
F=Qwen3-30B-A3B-Q3_K_S.gguf
REPO=unsloth/Qwen3-30B-A3B-GGUF
SHA=e0019fd897448d818cb2a5f64356ee6317f6c0718ecf124e48af6c8ff9f2ef5a
SIZE=13292468800
if [ -e "$F" ]; then
  echo "ALREADY PRESENT $F $(stat -c %s "$F")"
else
  for i in 1 2 3 4 5; do
    nice -n 19 ionice -c3 curl -sS -L --fail -C - -o "$F.part" "https://huggingface.co/$REPO/resolve/main/$F" && break
    echo "curl attempt $i failed rc=$?"; sleep 20
  done
  [ -e "$F.part" ] || { echo "NO PART FILE"; exit 2; }
  [ "$(stat -c %s "$F.part")" = "$SIZE" ] || { echo "SIZE MISMATCH $(stat -c %s "$F.part")"; exit 2; }
  mv -n "$F.part" "$F" || exit 2
fi
echo "file in place: $(stat -c %s "$F") B; verifying sha256 + metadata"
nice -n 19 ionice -c3 python3 ../tool/check_gguf_meta.py "$F" --sha --write-marker > ../logs/check_q3ks.json 2>&1
rc=$?
echo "check rc=$rc (0 = verified, marker written)"; tail -2 ../logs/check_q3ks.json
python3 -c "import os;fd=os.open('$F',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
exit $rc
