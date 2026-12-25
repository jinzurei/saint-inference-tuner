# CACHE-MISS-WARNING-20261216-2206: report-only warning before a long prompt is re-processed (item 32)

Branch qwen-cliff32-20261216-1830, on top of 3a285b1. CPU only. cliff_warning.py and its defaults are unchanged. Not merged.

## Why (plain)

The heavy runs showed that most missed slowdowns are not memory trouble. They are a long saved prompt that the server has to read again from scratch, about 31 to 35 seconds, because the previous request replaced the cached prompt and the server prompt cache was off. That can be seen before the request runs: the prompt is long, the previous prompt was a different shorter one, and --cache-ram is 0. This warning reports that before the request, and estimates the delay as prompt tokens divided by a measured prompt tok/s from earlier long uncached requests.

## What was added

- src/saint_observer/cache_miss_warning.py: predict(), replay_session(), and a command line: python -m saint_observer.cache_miss_warning LOG.jsonl [--cache-ram MIB]. Report-only, experimental, opt-in. It is not added to the saint-tuner subcommand list, because tests/test_cli.py checks that list exactly.
- tests/test_cache_miss_warning.py: 9 tests, all passing.
- OS wording: prints oslayer.detected_os_phrase; when the OS is unknown that is exactly "Saint could not confirm support on this machine, so it will not recommend this."

## Leakage

cache_n is only known after a request finishes. The prediction for request i uses request i's prompt length (prompt_n + cache_n, which is the tokenized prompt length) and request i-1's prompt length, plus the recorded --cache-ram arm. It does not use request i's own cache_n alone, ttft, or kind. Using the sum prompt_n + cache_n uses cache_n only as part of the prompt length, which the client knows before prefill. The logs store no prompt text, so "previous prompt shorter" stands in for "prefix does not match".

## Replay results

Episode = ttft at least 2x the previous request (cliff_warning.ttft_episodes). Caught = warning issued for that same request before it ran. False alarm = warning on a request that was not an episode.

| Data set | Requests | Episodes | Caught | Missed | False alarms |
|---|---:|---:|---:|---:|---:|
| crexp prefix (12 sessions) | 324 | 32 | 6 | 26 | 0 |
| crexp heavy (8 sessions) | 500 | 48 | 16 | 32 | 0 |
| tonight cache-ram 0 | 500 | 61 | 50 | 11 | 0 |
| tonight cache-ram 8192 | 292 | 20 | 0 | 20 | 0 |

- crexp total: 80 episodes, 22 caught, 58 missed, 0 false alarms.
- Of the 34 listed misses (CLIFF-MISSES-20261216-0801), all 34 are episodes under this definition, and the warning fired for 22 of them: 6 of the 18 prefix misses and all 16 heavy cr0 misses.
- Tonight cache-ram 0: all 50 long re-prefill episodes caught; the 11 missed are short requests (U, U_short).
- Tonight cache-ram 8192: no warnings, because the rule withholds when --cache-ram > 0. Those 20 episodes are slow for other reasons (memory pressure), which the memory detector partly covers (latched: 4 early).

## Combined with the existing detector on the 80

CLIFF-MISSES-20261216-0801 reports the 300 s latch default at 43 of 80 early, 3 late, 34 missed. The 34 misses are defined as episodes with no preceding trigger. The cache-miss warning fires on 22 of those 34, so the union covers 43 + 22 = 65 of 80 early, with 0 cache-miss false alarms. This is a combination of the archived score and this replay, not a single re-run.

## Pros and cons

Pros: catches 22 of the 34 misses before the request, with 0 false alarms on every set; needs only information available before the request; report-only.
Cons: only applies when --cache-ram is 0; misses the short-request jumps; the prefix-match proxy is "previous prompt shorter", since prompt text is not logged; not wired into saint-tuner.

<details>
<summary>Technical detail</summary>

- LONG_PROMPT_TOKENS = 4096.
- Delay estimate uses the pp_tps of the latest earlier long uncached request in the session; none is shown before such a request exists.
- Replay script and output: /home/jin/saint-update2-20261210-1905/tmpdir-cache-miss-20261216-220640/replay.py and replay.txt.
- Full suite log: /home/jin/saint-update2-20261210-1905/tmpdir-cache-miss-20261216-220640/full.log.
- Data: /home/jin/models/qwen4/saint-stage-2026-12-05/crexp/runs_prefix.jsonl, runs_heavy.jsonl; /home/jin/saint-update2-20261210-1905/cliff-heavy-20261216-201605/runs_live.jsonl; /home/jin/saint-update2-20261210-1905/cliff-heavy-cr8192-20261216-2107/runs_live_cr8192.jsonl.

</details>
