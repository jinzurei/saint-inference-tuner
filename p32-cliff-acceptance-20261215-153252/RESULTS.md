# Phase 32 cliff early warning: acceptance replay on the real crexp logs (item 32)

- Date: 2026-12-15. Worktree: /home/jin/saint-update2-20261210-1905/opencode-cliff-20261215-1528
  (branch opencode-cliff-20261215-1528, base commit 22ef88d).
- Python: /home/jin/saint-update2-20261210-1905/venv/bin/python with PYTHONPATH set to this
  worktree's src, TMPDIR on disk at /home/jin/saint-update2-20261210-1905/cliff-accept-p6_0xszf.
- Source logs, opened read-only and never written: /home/jin/models/qwen4/saint-stage-2026-12-05/crexp/runs_prefix.jsonl
  (324 records, 12 sessions) and runs_heavy.jsonl (500 records, 8 sessions).
- Command under test: the built report-only `cliff-replay` subcommand of this worktree
  (src/saint_observer/cliff_warning.py). No engine setting was changed, no GPU, server or
  model process was started, and nothing was deleted. Changes no engine setting without your
  explicit approval each time; every change is logged and reversible.

## 1. Field check on the real logs (raw replay cannot warn)

The raw logs run through `cliff-replay`, but no warning can ever fire on them. What
cliff_warning.normalize() looks for at the top level of each record, and what is actually
there (detail in field_check.txt):

| signal | top-level keys tried | found at top level |
| --- | --- | --- |
| timestamp | ts, t, time | t |
| ttft | ttft_s, ttft, ttft_ms, prompt_ms, ttft_s_baseline | ttft_s, prompt_ms |
| zram used | zram_used_bytes, zram_used_b, zram_used, zram, zram_orig_b, zram_compr_b | none |
| page cache | page_cache_bytes, page_cache_b, cached_bytes, cached, page_cache, cached_kb | none |

Missing top-level fields: a zram used bytes key and a page cache bytes key. The values are
present in every record, one level down inside host_before and host_after, under the
driver's own names zram_orig_B, zram_compr_B, zram_memused_B (bytes) and Cached_kB (KiB).

Raw replay output as shipped (raw_runs_prefix.txt, raw_runs_heavy.txt):

- runs_prefix.jsonl: 35 slowdown episodes, 0 warned earlier, 35 missed, 0 false alarms,
  verdict "do not keep it".
- runs_heavy.jsonl: 50 slowdown episodes, 0 warned earlier, 50 missed, 0 false alarms,
  verdict "do not keep it".

normalize() on a raw record returns (t, None, None, ttft_s), so the rates are None and the
warning never fires. That is a log format gap, not a measurement of the approach rate.

## 2. Acceptance run on derived per-session sample logs

flatten_crexp.py copies the recorded snapshots verbatim into the key shape the module
documents (one sample per request: ts = t, zram_used_bytes = host_before.zram_memused_B,
page_cache_bytes = host_before.Cached_kB * 1024, ttft_s = ttft_s). No value is estimated,
interpolated or invented; the source logs are untouched. zram_memused_B is the same
quantity observer.zram_used_b reads (mm_stat mem_used_total), which is what
observer.zram_level() applies the green/amber/red thresholds to.

Session split: 12 prefix sessions (cr0 x3, cr1024 x3, cr2048 x3, cr8192 x3) and 8 heavy
sessions (cr0 x2, cr2048 x3, cr8192 x3). 824 samples in total.

Built replay, per session (session_replay.txt, analysis.txt):

| arm | sessions | episodes | early | late | missed | false alarms | sessions where the rate warned | amber (3 GiB) trips | red (6 GiB) trips | sessions kept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cr0 | 5 | 25 | 0 | 0 | 25 | 0 | 0 | 0 | 0 | 0 |
| cr1024 | 3 | 9 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| cr2048 | 6 | 32 | 0 | 0 | 32 | 0 | 5 | 5 | 0 | 0 |
| cr8192 | 6 | 14 | 2 | 0 | 12 | 0 | 6 | 6 | 6 | 2 |
| total | 20 | 80 | 2 | 0 | 78 | 0 | 11 | 11 | 8 | 2 |

- Sessions kept by the built rule: prefix_4_cr8192 and prefix_11_cr8192 only.
- Whole-file derived runs: runs_prefix derived, 35 episodes, 2 early, verdict "keep the
  approach-rate warning"; runs_heavy derived, 50 episodes, 0 early, verdict "do not keep it".

## 3. Lead against the current zram level thresholds

Level thresholds are observer.zram_level(): green below 3 GiB, amber from 3 GiB, red from
6 GiB of zram used. Episode-level leads (episodes.txt, lead = episode time minus signal
time, negative means the signal fired after the slowdown):

- Comparable episodes where both the rate warning and amber had fired: 44. The approach
  rate had more lead in 20, the same lead in 24, less lead in 0.
- Comparable episodes where both the rate warning and red had fired: 14. The approach rate
  had more lead in 14, the same in 0, less in 0.
- The rate warning and amber tripped in exactly the same 11 sessions. There is no session
  where one fired and the other did not (0 and 0 in both directions).
- Warning still active at the episode: 2 of 80. In the other 78 the 5-sample rate window
  had already fallen back below the threshold by the time the slowdown arrived, so the
  built rule counts them as missed rather than early.
- First episode of each session: the warning preceded it in 6 heavy sessions by 7.4 to
  13.8 s (amber by the same amount, red 96 to 104 s after it). In the 5 warned prefix
  sessions the first episode is an early probe and arrives 1.9 to 9.6 s before the warning.

Cliff episodes, where the rate warning did give more lead than the level thresholds:

- prefix_4_cr8192, episode at request 13 (ttft 3.48 s, ratio 3.05): warning lead 8.1 s,
  amber lead 0.0 s, red lead -39.9 s.
- prefix_11_cr8192, episode at request 16 (ttft 2.51 s, ratio 2.17): warning lead 13.6 s,
  amber lead 5.0 s, red lead -46.9 s.
- heavy_3_cr2048, first episode: warning lead 10.6 s, amber lead 7.3 s (1 request earlier
  than amber).

Where the rate gave no more lead than the level: in heavy_1, heavy_2, heavy_4, heavy_5 and
heavy_6 the warning and amber tripped on the same request, so the lead is identical.

Pairing sensitivity (pairing_sensitivity.txt): repeating every measurement with the
host_after snapshot instead of host_before moves the indices by up to 1 request in the
heavy sessions and by up to 7 requests in the prefix sessions, but not the conclusions:
cr0 sessions never warn under either pairing, the rate and amber stay within 1 request of
each other in the heavy sessions, and false alarms stay at 0.

## 4. False alarms

- 0 false alarms in all 20 sessions, 0.00 per 24 h everywhere.
- cache-ram 0 sessions exist (prefix_1, prefix_7, prefix_10, heavy_7, heavy_8): 5
  sessions, 25 episodes, 0 warnings and 0 false alarms. Zram never reached 3 GiB there, so
  neither signal tripped.
- cache-ram 2048 sessions exist (prefix_3, prefix_8, prefix_9, heavy_2, heavy_3, heavy_6):
  6 sessions, 32 episodes, 5 warnings and 0 false alarms. Every warning was followed by a
  slowdown episode, so the module counted none as false.
- The false-alarm bar of at most 1 per 24 h is met on these logs.

## 5. Measured result against the acceptance rule

- False alarms: 0 across every session, including cache-ram 0 and cache-ram 2048. That
  part of the bar is met.
- Lead over the level thresholds: the approach rate never fires later than amber and never
  later than red. It fires strictly earlier in 20 of 44 comparable episodes against amber
  and in 14 of 14 against red, and fires at the same time as amber in 24 of 44 (5 of the 6
  heavy sessions). So the kill criterion, "no more lead than the existing zram level
  thresholds", is not met by these numbers: there is more lead in a part of the episodes and
  never less.
- The built rule's own verdict is mixed: kept on the prefix log, not kept on the heavy log,
  2 of 20 sessions kept, because it requires the warning to still be active at the episode
  and that held for only 2 of 80 episodes.
- An earlier note in PROGRESS.md says the real-log replay did not warn earlier than the
  current zram thresholds. That matches the raw-log run in section 1, which cannot warn at
  all because the zram and page-cache keys are not at the top level. With the recorded
  values replayed per session, the warning does fire earlier than the level thresholds in
  part of the episodes and never later.

Reported for a decision. The item is not dropped here, no checklist entry was changed, and
no engine setting was touched.

## 6. OS note for this feature

- Detected on this machine: Linux (kernel 7.3.6-15-omarchy, x86_64), so the offline replay
  and the live sampler path are both available here.
- Linux: the live cliff warning reads /sys/block/zram0/mm_stat, which only exists on
  Linux, so on Linux it can watch the zram fill rate and warn, report only.
- Windows: that file does not exist, so the live zram cliff warning is not supported there;
  nothing is watched and no setting is changed. Only the offline replay, which just reads a
  log file, works on Windows.
- macOS: same as Windows, no /sys/block/zram0/mm_stat, so the live warning is not
  supported; only the offline replay works.
- Unknown detection: Saint could not confirm which operating system it is, so support for
  the live zram cliff warning could not be confirmed; Saint does not recommend the feature
  in that case. The offline replay still works because it only reads a file.
- Windows and macOS were not tested on real machines in this run. The test suite exercises
  them as simulated platforms only.

## 7. Files here

- field_check.py, field_check.txt: which keys the raw logs carry at the top level.
- flatten_crexp.py, sessions_prefix/, sessions_heavy/: read-only flattening into the
  documented key shape, one sample per request. The session dumps are measurement
  by-products and are not committed.
- session_replay.txt, session_replay_cli.json: the built cliff-replay output per session.
- analyze_replay.py, analysis.txt, analysis.json: per-session signals and totals.
- analyze_episodes.py, episodes.txt: lead of each signal to each episode.
- pairing_sensitivity.py, pairing_sensitivity.txt: host_before versus host_after check.
- raw_runs_prefix.txt, raw_runs_heavy.txt: replay of the raw logs as shipped.
