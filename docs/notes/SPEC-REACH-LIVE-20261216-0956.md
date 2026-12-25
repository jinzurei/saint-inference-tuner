# Live `spec-run` CPU check (2026-12-16)

## Result

On branch `copilot-spec-reach-live-20261216-0956`, reviewed commit
`25bbcc874c55e74ea9db8232ffe6ebc59e5b6c68`, the default K=0 preview and
explicitly approved CPU run both worked. The preview did not start the engine
and created no result. The live engine log says `--saint-no-draft: no draft
model loaded, K forced to 0` and reports `drafted 0 accepted 0`.

This is evidence from this one run only; it makes no general output-identity
claim. No runner defect was found, so no code change or commit was made.

## Commands and exit codes

Built the reviewed worktree's engine source, rather than running the unrelated
`saint-spec` executable from the prior build. The linked llama.cpp build's
CMake cache has `GGML_CUDA=OFF`, `GGML_VULKAN=OFF`, `GGML_METAL=OFF`,
`GGML_OPENCL=OFF`, and `GGML_SYCL=OFF`. The compile command used CPU-only flags
and CPU library files:

```sh
c++ -std=c++17 -O3 -DNDEBUG -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED \
  -I/home/jin/saint-update2-20261210-1905/llama-loop-src/common \
  -I/home/jin/saint-update2-20261210-1905/llama-loop-src/vendor \
  -I/home/jin/saint-update2-20261210-1905/llama-loop-src/include \
  -I/home/jin/saint-update2-20261210-1905/llama-loop-src/ggml/include \
  -I/home/jin/saint-update2-20261210-1905/copilot-spec-reach-live-20261216-0956/engine/saint-spec \
  -o /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/worktree-engine-build-20261216-0956-r1/saint-spec \
  /home/jin/saint-update2-20261210-1905/copilot-spec-reach-live-20261216-0956/engine/saint-spec/saint-spec.cpp \
  -Wl,-rpath,/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin/libllama-common.so.1.1.0 \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin/libllama.so.1.1.0 \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin/libggml.so.1.1.1 \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin/libggml-cpu.so.1.1.1 \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/bin/libggml-base.so.1.1.1 \
  /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-live-20261216-0940/cpu-build-20261216-0940-a/llama-cpu/common/libllama-common-base.a
```

Exit code: **0**. Build log:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/worktree-engine-build-20261216-0956-r1/build.log`.

Preview command, with the specified model and no `--yes`:

```sh
env TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956 PYTHONPATH=src \
  /home/jin/saint-update2-20261210-1905/venv/bin/python -m saint_observer.cli spec-run \
  --engine /home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/worktree-engine-build-20261216-0956-r1/saint-spec \
  --model /home/jin/models/qwen3-0.6b-gguf-p30-20261211-232349/Qwen3-0.6B-Q8_0.gguf \
  --prompt 'Complete this short sentence: The sky is' --n-predict 8 --threads 2 --n-gpu-layers 0
```

Exit code: **0**. Output included `--saint-k 0 --saint-no-draft` and
`Preview only: nothing was run`. No result file was created; this invocation
did not execute the engine. Log:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/live-cpu-run-20261216-0956-r1/preview.log`.

The same command with `--yes` appended exited **0**. Its log shows the
specified model, `--n-gpu-layers 0`, and two threads; the engine printed
`--saint-no-draft: no draft model loaded, K forced to 0`, generated 8 tokens,
and ended with `drafted 0 accepted 0`. The CPU-only build emitted a warning
that no usable GPU was found and `--gpu-layers` was ignored. No GPU backend or
GPU was used. Live log:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/live-cpu-run-20261216-0956-r1/live.log`.

Focused validation command:

```sh
env TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956 PYTHONPATH=src \
  /home/jin/saint-update2-20261210-1905/venv/bin/python -m pytest -q \
  --basetemp=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/test-run-20261216-0956-r1/basetemp \
  tests/test_spec_run_cli.py
```

Exit code: **0**; **11 passed**. Pytest log is outside its basetemp:
`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-live-20261216-0956/test-run-20261216-0956-r1/pytest.log`.
Build, test, and run directories are retained.

No 35B model, Inkling, production service, or unrelated `saint-spec`
executable was used. No service was started or stopped, no README was changed,
and no push or merge was performed.
