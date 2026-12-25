# Saint graph benchmark protocol (graph-v1)

One fixed protocol for Jin's three-bar graph: **base model speed**, **update 1** (Saint v0.1.0), **update 2**. Every future measurement for the graph reuses this protocol unchanged; if it ever has to change, it gets a new version name (graph-v2) and all three bars are re-measured.

## Fixed
- Model: Qwen4-35B-A3B Q4_K_M, official ggml-org GGUF, 36,007,915,136 bytes, sha256 recorded in the run dir.
- One request at a time (`-np 1`, the harness never overlaps requests).
- Context `-c 8192` for every config.
- Greedy: temperature 0, top_k 1, top_p 1, min_p 0, repeat_penalty 1, seed 1, `ignore_eos` true, n_predict 256, `cache_prompt` false (prompt speed is real prefill every time).
- Prompts: `prompts.json` (6 prompts: code, math, json, prose, agentic, long prefill of about 3k tokens). Endpoint `/completion`, raw prompt text, no chat template.
- Order: 1 discarded warm-up, then 3 repetitions of the full prompt set in fixed order.
- Reported separately: prompt tok/s (llama-server `timings.prompt_per_second`, headline uses the long-prefill prompt) and decode tok/s (`timings.predicted_per_second`, headline is the median over all prompts and reps).
- Output identity: md5 of the returned token ids per prompt. Within a config all reps must match; across configs, identity vs base is reported per prompt (an output-changing config is labeled, never called "unchanged").
- Recorded with every run: exact server command and env, llama.cpp build info from `/props`, nvidia-smi before and after (clock, temp, power, VRAM), host name, timestamps.
- Laplace state: no game or other GPU process besides the server under test; Jin's own qwen4.service must be stopped by Jin (the bot never stops it).

## Configs (revised 2026-12-10 7:30 PM MST, before any graph bar was measured)
Every config uses the same layout: all layers on GPU, routed experts of 22 layers on CPU (`-ngl 99 --n-cpu-moe 22`), flash attention on, context 8192, `-np 1`, `--cache-ram 0`. Only the build and Saint's changes differ.

| Label | What it is | Command |
|---|---|---|
| base | Fair, common manual GPU setup on Jin's stock release build b12977, no Saint changes | `llama-b12977/llama-server -m Q4_K_M -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0 --metrics` |
| update1-control | Saint v0.1.0's setup (crossover build 0c602eb6 with PR 33698's MoE expert cache), direct I/O off. The expert cache is a VRAM buffer, so this layout keeps all routed experts on the host (-cmoe) and caches hot ones in 8 GiB of VRAM, as in the Dec 9 live verification; with --n-cpu-moe 22 the 8 GiB cache does not fit (cudaMalloc out of memory, logged in graph-baseline-20261210-gpu3) | `-m Q4_K_M -c 8192 -np 1 -ngl 99 -cmoe -fa on --cache-ram 0 --metrics` + `--moe-cache-mib 8192 --moe-cache-cpu-share 0`, env `LLAMA_MOE_CACHE_DIRECT_IO=0` |
| update1 | The one setting Saint v0.1.0 applies | same as update1-control with `LLAMA_MOE_CACHE_DIRECT_IO=1` |
| update2 | What Saint update 2 proposes and Jin approves | this harness, unchanged |
| jin-daily (reference only) | Jin's qwen4.service (MTP draft n-max 1, n-cpu-moe 22, 64K ctx) | not a graph bar |

update1-control is there so the graph credits the update 1 gain to Saint's one change rather than to the different build and flags.

The b12977 release binary is started with the same LD_LIBRARY_PATH as Jin's qwen4.service (its bundled CUDA runtime); without it the CUDA backend does not load.

Raw data kept, not a graph bar (invalid: launcher missing the CUDA runtime path, see the NOTE in that dir): "stock defaults, did not fit, CPU fallback". Plain `llama-server -m Q4_K_M -c 8192 -np 1` on b12977 logged "failed to fit params to free device memory" and ran on CPU at about 1.75-2.0 tok/s decode. That partial run (stopped after 4 prompts to keep the GPU window short) is in `bench/graph-baseline-20261210-gpu1/base/`.

## Run
```sh
python3 bench/graph_protocol/run_bench.py --url http://127.0.0.1:18190 --label base   --out bench/graph-baseline-<timestamp>/base --server-cmd "<exact command>"
```
The harness creates a new directory and refuses an existing one. It never deletes anything.
