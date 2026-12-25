# Update 2 graph bar, graph-v1, GPU window p14 (2026-12-11 01:50 to 01:57 MST)

Clean window: no game, no Kimi, qwen4 + llm-swap-proxy stopped behind a restore trap, restored after (both active).
Build: direct-io-crossover llama-server, --n-cpu-moe 22 --moe-cache-mib 3072 --moe-cache-cpu-share 0, LLAMA_MOE_CACHE_DIRECT_IO=0, -fa on --cache-ram 0.

| config | decode median (all) | prompt (long) | identical across reps |
|---|---|---|---|
| base (b12977, earlier) | 33.7 | 331.0 | yes |
| update1 best (cache, DIO off, p3) | 39.1 | 481.9 | yes |
| update2-control-nodraft (this window) | 39.74 | 469.6 | yes, md5 identical to p3 update1 control on all 6 prompts |
| update2 + --spec-type ngram-mod | 34.2 | 450.0 | NO: code 2, math/prose/agentic/long 3 distinct md5s over 3 reps |

Verdict: ngram-mod on the crossover expert-cache build is not deterministic and is slower overall (only json gained, 65.7 vs 37.2).
It fails the identity check and is not counted. The Phase 4 ngram-mod "identical" result was 1 rep on b12977 and does not carry over.
Update 2 bar candidate stays the no-draft crossover cache config until a deterministic speedup is found.
