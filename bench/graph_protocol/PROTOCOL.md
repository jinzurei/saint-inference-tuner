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

## Configs
| Label | What it is | Command |
|---|---|---|
| base | Stock llama-server defaults, Jin's release build b12977 | `llama-b12977/llama-server -m Q4_K_M -c 8192 -np 1 --host 127.0.0.1 --port 18190 --metrics` |
| update1-control | Saint v0.1.0's regime setup, direct I/O off | crossover build 0c602eb6 (PR 33698): `-m Q4_K_M -c 8192 -np 1 -ngl 99 -cmoe -fa on --moe-cache-mib 8192 --moe-cache-cpu-share 0 --cache-ram 0 --metrics` with `LLAMA_MOE_CACHE_DIRECT_IO=0` |
| update1 | The one setting Saint v0.1.0 applies, on that setup | same as update1-control with `LLAMA_MOE_CACHE_DIRECT_IO=1` |
| update2 | Whatever Saint update 2 proposes and Jin approves | measured later with this harness, unchanged |
| jin-daily (reference only) | Jin's running qwen4.service (MTP draft n-max 1, n-cpu-moe 22, 64K ctx) | not a graph bar; recorded for context |

update1-control is there so the graph can honestly attribute the update 1 gain to Saint's one change rather than to the different build and flags.

## Run
```sh
python3 bench/graph_protocol/run_bench.py --url http://127.0.0.1:18190 --label base   --out bench/graph-baseline-<timestamp>/base --server-cmd "<exact command>"
```
The harness creates a new directory and refuses an existing one. It never deletes anything.
