#!/bin/bash
# Build saint-spec against a llama.cpp tree that is already built (default: the looped runtime tree).
# Usage: build.sh OUTDIR [LLAMA_SRC]. OUTDIR must be new. Deletes nothing.
set -eu
OUT=$1
S=${2:-/home/jin/saint-update2-20261210-1905/llama-loop-src}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir "$OUT"
mkdir "$OUT/tmp"
export TMPDIR="$OUT/tmp"
c++ -std=c++17 -O3 -DNDEBUG -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_CUDA -DLLAMA_SHARED \
  -I"$S/common" -I"$S/vendor" -I"$S/include" -I"$S/ggml/include" -I"$HERE" \
  -o "$OUT/saint-spec" "$HERE/saint-spec.cpp" -Wl,-rpath,"$S/bld/bin" \
  "$S/bld/bin/libllama-common.so.1.1.0" "$S/bld/bin/libllama.so.1.1.0" "$S/bld/bin/libggml.so.1.1.1" \
  "$S/bld/bin/libggml-cpu.so.1.1.1" "$S/bld/bin/libggml-cuda.so.1.1.1" "$S/bld/bin/libggml-base.so.1.1.1" \
  /opt/cuda/targets/x86_64-linux/lib/stubs/libcuda.so "$S/bld/common/libllama-common-base.a"
c++ -std=c++17 -O2 -o "$OUT/policy_test" "$HERE/policy_test.cpp"
"$OUT/policy_test"
echo "built $OUT/saint-spec"
