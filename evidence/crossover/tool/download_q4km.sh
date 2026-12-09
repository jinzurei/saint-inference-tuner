#!/bin/bash
# Downloads the official Qwen3-30B-A3B Q4_K_M GGUF and verifies sha256 against the HF LFS oid.
# Phase C of the direct-I/O crossover. Does not touch production Qwen4 Q4_K_M.
set -u
cd "$(dirname "$0")/../models"
F=Qwen3-30B-A3B-Q4_K_M.gguf
SHA=0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5
SIZE=18556685824
if [ -e "$F" ]; then
  echo "ALREADY PRESENT $F $(stat -c %s "$F")"
  got=$(nice -n 19 ionice -c3 sha256sum "$F" | cut -d' ' -f1)
  echo "sha256 $got"
  [ "$got" = "$SHA" ] || { echo "SHA MISMATCH on existing file"; exit 3; }
  python3 -c "import os;fd=os.open('$F',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
  echo "VERIFIED existing $F $SHA"
  exit 0
fi
for i in 1 2 3 4 5; do
  nice -n 19 ionice -c3 curl -sS -L --fail -C - -o "$F.part" "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/$F" && break
  echo "curl attempt $i failed rc=$?"; sleep 20
done
[ -e "$F.part" ] || { echo "NO PART FILE"; exit 2; }
[ "$(stat -c %s "$F.part")" = "$SIZE" ] || { echo "SIZE MISMATCH $(stat -c %s "$F.part")"; exit 2; }
got=$(nice -n 19 ionice -c3 sha256sum "$F.part" | cut -d' ' -f1)
echo "sha256 $got"
[ "$got" = "$SHA" ] || { echo "SHA MISMATCH"; exit 3; }
mv -n "$F.part" "$F" && echo "VERIFIED $F $SHA"
python3 -c "import os;fd=os.open('$F',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
