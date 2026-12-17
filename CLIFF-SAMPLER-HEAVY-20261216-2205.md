# CLIFF-SAMPLER-HEAVY-20261216-2205: heavy runs with the fine-grained cliff sampler

Branch qwen-cliff32-20261216-1830 (sampler commit 503eefd). cliff_warning.py and its defaults are unchanged. Not merged.

## Why (plain)

The cliff warning misses slowdowns, including 34 of 80 in the earlier replay, when the once-per-request memory readings do not move first. The new sampler records zram, swap, memory and I/O pressure and available memory every 0.2 s. These runs check whether those finer readings move before the slowdowns.

## What ran

1. cache-ram 0 pattern (the loaded qwen4 on 127.0.0.1:18080, whose flags match the crexp cr0 runs): 5 prefix + 5 heavy sessions, 20:17 to 21:01 MT, 500 requests, 0 errors. Data: /home/jin/saint-update2-20261210-1905/cliff-heavy-20261216-201605/
2. cache-ram 8192 pattern (separate server on 127.0.0.1:18181 with the crexp heavy_1_cr8192 arguments, fresh server per session): 4 heavy sessions, 21:06 to 22:03 MT, 292 requests, 0 errors. qwen4 via llm-swap was stopped for this and restored at 22:03 MT. Data: /home/jin/saint-update2-20261210-1905/cliff-heavy-cr8192-20261216-2107/

The memory guard (stop below 1.5 GiB MemAvailable) never tripped. Lowest guard reading: 8783996 kB in run 1; lowest per-request MemAvailable in run 2 was 5777 MiB.

## Episodes (ttft at least 2x the previous request, cliff_warning.ttft_episodes)

- Run 1 (cr0): 61 episodes. 50 are the long prefix re-prefills (P2_after3, P3_after20, P_probe, about 31-35 s, cache_n 0), the same kind as the 34 missed. 11 are short requests right after a cached prefix hit.
- Run 2 (cr8192): 20 episodes. zram used ranged about 0.27 to 2.91 GiB per session, lower than the 1.6 to 9 GB climb in the original heavy_1_cr8192, so this run reproduced the slowdowns but not the full original zram climb.

## Current detector on the same episodes

- Run 1: built replay 0 early, 0 late, 61 missed, 0 false alarms. Latched replay the same.
- Run 2: built replay 0 early, 20 missed, 0 false alarms. Latched replay 4 early (1 per session), 16 missed, 0 false alarms.

## Sampler signals before the episodes

The sampler's default analysis (min_abs 1) says 61/61 (run 1) and 19/20 (run 2) episodes had "movement", with 7 and 8 false alarms. That result is not meaningful: a minimum change of 1 (kB or microsecond) is exceeded by ordinary noise at every step.

Comparing the change over the 5 s and 30 s before each request start, episodes against non-episode requests:

- Run 1, 30 s before, median: MemAvailable -378 MiB before the 50 big episodes vs -382 MiB before quiet non-episode requests; PSI memory stall 3.89 vs 4.26 s; PSI io stall 5.51 vs 5.77 s. No separation.
- Run 2, 30 s before, median: MemAvailable -257 MiB before episodes vs -2 MiB before non-episode requests, but the ranges overlap widely (episode IQR -386 to -80, non-episode IQR -318 to +208). PSI memory 6.28 vs 6.05 s, PSI io 11.31 vs 11.20 s. Swap and zram moved the other way (swap +427 MiB median before non-episode requests).
- A candidate rule, zram used rising more than 50, 100 or 200 MiB in the prior 30 s, caught 3, 1 and 1 of 20 episodes in run 2 and flagged 104, 84 and 64 of 272 non-episode requests.

Conclusion: in these runs the fine-grained signals did not separate the slowdowns from ordinary requests beforehand. No new rule with zero false alarms is supported, so none was added.

## Pros and cons

Pros: the sampler recorded real data at 0.2 s with no missing fields across both runs; the missed kind of episode was reproduced (50 of them in run 1).
Cons: run 2 did not reach the original zram climb; the default analysis thresholds are too sensitive to use as-is; no lead-time gain was found.

## Commands

    bash /home/jin/saint-update2-20261210-1905/cliff-heavy-20261216-201605/driver.sh
    bash /home/jin/saint-update2-20261210-1905/cliff-heavy-cr8192-20261216-2107/driver.sh

Analysis: analyze.py, analyze_windows2.py in the run 1 directory; analyze.py in the run 2 directory (output analysis.txt).

<details>
<summary>Technical detail</summary>

- Per-request logs use the crexp client format (host_before with zram_memused_B and Cached_kB), flattened as in p32-cliff-acceptance flatten_crexp.py.
- Sampler analysis windows use sample timestamps (time.time()), the same clock as request start t.
- Units in the window comparison: MiB for memory, stall seconds for PSI totals.

</details>
