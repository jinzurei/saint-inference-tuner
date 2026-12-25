# saint-race: reproduce Saint Update 2 with one command

This package reruns the exact Update 2 configurations Saint measured on Laplace
(RTX 5060 Ti 16 GB, 14 GiB RAM, Qwen4-35B-A3B) so anyone on a 12 to 16 GB
Blackwell card can compare. Stock weights only; nothing is edited, converted or
re-saved.

## Run it

1. Free the GPU yourself (close games and stop any server that holds VRAM).
2. Point the script at your files, then run it:

    LLAMA_SERVER=/path/to/llama-b12977/llama-server \
    LLAMA_LIB=/path/to/llama-b12977:/path/to/cudart \
    IK_SERVER=/path/to/ik_llama.cpp/build/bin/llama-server \
    Q4KM=/path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
    NVFP4=/path/to/Qwen4-35B-A3B-NVFP4-Q8.gguf \
    NGRAM=/path/to/Qwen4-35B-A3B-ngram-table-Q8_0.gguf \
    DFLASH2=/path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
    bash bench/saint-race/run_race.sh

Any config whose binary or file is missing is skipped and logged. Pick a subset
with CONFIGS=base,ik-q4km-ncm14. REPS defaults to 2 (the Laplace runs used 2,
except base, which used 3 under graph-v1).

## What it does

- One server at a time, each inside a systemd user scope with MemoryMax=10G and
  managed OOM kill, so a runaway load cannot take the desktop down.
- The graph-v1 prompts (bench/graph_protocol/prompts.json, greedy, 256 tokens,
  ctx 8192) and the 1024-token SVG+JS prompt (svg_js_bench.py).
- Results go into a NEW folder bench/saint-race-<timestamp>/ and summarize.py
  prints your numbers next to the Laplace numbers.
- It never deletes anything, never uses sudo and never stops, starts or enables
  your services.

## Configurations

| config | engine | flags (besides -ngl 99 -fa on -c 8192) | Laplace decode / long prefill / SVG+JS |
|---|---|---|---|
| base | llama.cpp b12977, Q4_K_M | --n-cpu-moe 22 --cache-ram 0 | 33.7 / 331.0 / not run |
| ik-q4km-ncm14 | ik_llama.cpp 40d4ad0, Q4_K_M | -ncmoe 14 -ctk q8_0 -ctv q8_0 | 63.47 / 1014.2 / 63.46 |
| nvfp4-ncm12 | llama.cpp b12977, stock NVFP4 | --ple NGRAM -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --n-cpu-moe 12 | 55.99 / 1233.5 / 57.39 |
| nvfp4-ik-deferple-ncm14 | ik_llama.cpp, stock NVFP4 | --ngram-file NGRAM --defer-ple -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -ncmoe 14 | 59.03 / 1008.7 / 59.10 |
| nvfp4-dflash2-ncm18 | llama.cpp b12977, stock NVFP4 + DFlash2 | as nvfp4 plus --n-cpu-moe 18 -md DFLASH2 --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0.5 | 49.36 / 472.6 / 69.43 |

Every row except base changes output compared with stock llama.cpp on Q4_K_M
(a different engine, KV q8_0, the NVFP4 file or drafting), so each one is
opt-in and labeled "changes output". On a 12 GB card, raise the -ncmoe or
--n-cpu-moe count until the model loads; the numbers will then differ from
Laplace.
