#!/bin/bash
# Downloads the official Qwen3-30B-A3B Q6_K GGUF and verifies sha256 against the HF LFS oid.
set -u
cd "$(dirname "$0")/../models"
F=Qwen3-30B-A3B-Q6_K.gguf
SHA=0c1754eaf4514d9cb6aaf1a6a2c15cd496d56b8413843b2ea9328f215a5eb8ff
SIZE=25092531712
for i in 1 2 3 4 5; do
  nice -n 19 ionice -c3 curl -sS -L --fail -C - -o "$F.part" "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/$F" && break
  echo "curl attempt $i failed rc=$?"; sleep 20
done
[ "$(stat -c %s "$F.part")" = "$SIZE" ] || { echo "SIZE MISMATCH $(stat -c %s "$F.part")"; exit 2; }
got=$(nice -n 19 ionice -c3 sha256sum "$F.part" | cut -d' ' -f1)
echo "sha256 $got"
[ "$got" = "$SHA" ] || { echo "SHA MISMATCH"; exit 3; }
mv -n "$F.part" "$F" && echo "VERIFIED $F $SHA"
python3 -c "import os;fd=os.open('$F',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
