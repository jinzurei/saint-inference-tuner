# CLIFF-MISSES-RULES-20261217-0106: closing the remaining cliff misses before the request runs

Branch cliff-misses-20261217-010601, off update-2-dev 04278ae. CPU only, archived data only; no live run, the GPU stayed with the Inkling server.

## Causes of the 15 episodes the archived score did not warn early

The archived score (CLIFF-MISSES-20261216-0801 plus CACHE-MISS-WARNING-20261216-2206) left 15 of 80 episodes without an early warning: 12 missed and 3 late.

| Cause | Episodes | Count |
|---|---|---:|
| Misleading baseline: the previous request (P1_immediate, 31 new tokens, 13204 from the cache) took 0.24 to 0.27 s, so the next new 500 token prompt (0.75 to 1.97 s) counts as a 2x jump | prefix_1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12 at @2 | 11 |
| Prompt cache too small: --cache-ram 1024 dropped the 13235 token prompt (about 689 MiB) after three short prompts (about 213 MiB each), so P2_after3 was read again from scratch (18.4 s) | prefix_5_cr1024 @5 | 1 |
| Memory pressure (zram and server swap rising, prompt speed falling); the memory trigger fired on the same request, not before | heavy_5_cr8192 @10, @12, @19 | 3 |

## New rules (in cache_miss_warning, used by saint-tuner cache-miss-warning)

- ram-cache-evicted: --cache-ram above 0, a long prompt seen earlier is sent again, and the estimated saved entries since then (194.5 MiB + 0.03736 MiB per token each, measured from the crexp server logs) exceed --cache-ram.
- cache-hit-baseline: the previous request read at most 64 new tokens and took at least 1024 from the cache, and this request's new tokens divided by the latest measured uncached prompt tok/s is at least 2x the previous time to first token.

Both use only this request's prompt length and requests that already finished. Prompt length stands in for prompt identity because the logs store no prompt text.

## Replay on the same data (all four sets, 1616 requests)

| Data set | Requests | Episodes | Caught by the three rules | False alarms |
|---|---:|---:|---:|---:|
| crexp prefix | 324 | 32 | 26 (cache-miss 6, evicted 7, baseline 13) | 1 (baseline) |
| crexp heavy | 500 | 48 | 37 (cache-miss 16, evicted 21) | 0 |
| tonight cache-ram 0 | 500 | 61 | 51 (cache-miss 50, baseline 1) | 0 |
| tonight cache-ram 8192 | 292 | 20 | 0 | 0 |

- All 34 archived misses now get a warning before the request. Combined with the 43 early memory warnings: 77 of 80 early, 3 late (heavy_5_cr8192 @10, @12, @19), 0 missed.
- The one false alarm: prefix_8_cr2048 @6, a 497 token prompt after a cache restore; it took 0.87 s against 0.48 s before, 1.81x, just under the 2x episode line.
- Signals tried for the 3 late memory episodes, all rejected for false alarms on the same data: server swap-in during the previous request (128, 256, 512 MiB: 25 to 73 false alarms per set), server major faults per second (5000, 20000, 50000: up to 261 false alarms), prompt speed collapse (55 false alarms in crexp heavy). The tonight cache-ram 8192 episodes (20) are memory pressure and stay with the memory warning.

## Pros and cons

Pros: closes every archived miss before the request, with one near-threshold false alarm; report-only; reads logs only.
Cons: prompt length is a proxy for prompt identity; the cache entry size is measured for one model; the baseline rule warns about a request that is slow only relative to a very fast previous one; memory-pressure cliffs still need the memory warning.

<details>
<summary>Technical detail</summary>

- Verification script and output: /home/jin/saint-update2-20261210-1905/cliff-misses-analysis-20261217-0112/verify_rules.py and verify_rules.txt.
- Full suite: 3136 passed, 5 skipped, 3064 subtests; log /home/jin/saint-update2-20261210-1905/cliff-misses-full-tmpdir-cliff-misses-full-010848.log, temp /home/jin/saint-update2-20261210-1905/tmpdir-cliff-misses-full-010848.
- A live rerun that would check the memory cases: the heavy cache-ram 8192 protocol with the cliff sampler at 0.25 s, recording PSI memory some/full and server VmSwap per sample, to look for a lead before the U request after each P_probe. Not run; the GPU is in use.

</details>
