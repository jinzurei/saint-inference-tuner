# Saint direct-I/O crossover: status (2026-12-07 06:47:53 MST)

- phase: **DONE**   build 0c602eb62   driver pid: 998531
- runs: 112 valid / 116 total   L_top=9.0   expected mapped experts 22.1484375 GiB
- HALT file: no

## Notes
- 2026-12-06 23:00:00 MemAvailable 7.62 GiB with production stopped -> L_top 8.0
- 2026-12-06 23:09:15 night stopped: 3 consecutive invalid runs
- 2026-12-07 01:3x parser fix (-lv 4 added to server argv; no experimental variable changed). The 3 invalid runs F-pair-enc-L8-r1-{A-a1,B-a1,A-a2} kept as records flagged invalid_parser; counters reset; reruns use -g2 run ids.
- 2026-12-07 01:2x L_top raised 8.0 -> 9.0: MemAvailable with production stopped was 8.74 GiB at 01:21 (7.62 at 23:00). Points above ~9 GiB would be host-limited (logged avail = host MemAvailable), so the sweep tops out near 9 GiB (ratio ~2.5) unless desktop memory is freed.
- 2026-12-07 01:45:07 fail-fast at 8 GiB: 4/4 pairs direct faster (D1), median +350.5%
- 2026-12-07 02:30:59 night stopped: GAME [process list removed]
- 2026-12-07 02:57 resumed after GAME abort (game closed). A-pair-enc-L9-r4-A-a1-g2 kept as invalid_game; valid runs not redone; consec_invalid left at 0.
- 2026-12-07 03:34:41 coarse sweep: no sign change; direct wins decode at every reachable point -> report a bound; phase C needed

## Encrypted (LUKS/btrfs) by limit: positive % = direct I/O faster
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 3.86 | 11 | +372.9 [+370.9, +411.3] | 11/11 | +291.1 [+288.4, +331.3] | +67.0 | 1.08/5.09 | 15.7/9.4 | 11/11 of 11 |
| 8 | 2.86 | 11 | +318.8 [+313.9, +348.1] | 11/11 | +223.4 [+223.0, +252.5] | +66.4 | 1.22/5.09 | 15.6/9.3 | 11/11 of 11 |
| 9 | 2.53 | 6 | +315.4 [+262.2, +326.9] | 6/6 | +213.1 [+163.9, +234.0] | +65.7 | 1.34/5.65 | 15.5/9.4 | 6/6 of 6 |
| 10 | 2.27 | 5 | +255.4 [+251.0, +257.2] | 5/5 | +155.1 [+152.7, +158.6] | +65.2 | 1.43/5.08 | 15.4/9.3 | 5/5 of 5 |
- crossover_d1: r* = None, CI95 None
- crossover_d2: r* = None, CI95 None

## Plain (cold-storage ext4) by limit
| limit | ratio | n | D1 % [CI] | D2 % | prompt % |
|---|---|---|---|---|---|
| 6 | 3.85 | 5 | +122.8 [+122.3, +125.5] | +63.0 | +206.2 |
| 8 | 2.86 | 5 | +95.3 [+93.6, +98.3] | +43.6 | +203.5 |
| 10 | 2.27 | 5 | +73.9 [+72.0, +75.2] | +26.6 | +197.7 |
- A/A noise floor at 8 GiB: D1 -0.1% [-0.3, +0.7] n=6

## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail
- 8.0 GiB: 2.858x->on, 2.862x->on, 2.865x->on
- 9.0 GiB: 2.534x->on, 2.543x->on
- 6.0 GiB: 3.852x->on, 3.859x->on
- 10.0 GiB: 2.272x->on, 2.274x->on
- auto-arm run L=8.0: logged on, computed on, ratio 2.8617571059431524, R1 5.677392703360828 t/s
- auto-arm run L=9.0: logged on, computed on, ratio 2.534324942791762, R1 5.697947463658175 t/s
- auto-arm run L=6.0: logged on, computed on, ratio 3.8521739130434782, R1 5.714566648083742 t/s

## Production restores
- 2026-12-06 23:00:00 -> 2026-12-06 23:09:15: runs 3, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 3 consecutive invalid runs
- 2026-12-07 01:23:00 -> 2026-12-07 02:30:59: runs 27, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 GAME [process list removed]
- 2026-12-07 02:57:17 -> 2026-12-07 04:21:29: runs 25, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 phase B needs the cold-storage copy (done outside blocks)
- 2026-12-07 04:25:46 -> 2026-12-07 05:51:22: runs 36, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 block time
- 2026-12-07 05:54:22 -> 2026-12-07 06:44:53: runs 24, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 DONE

## Last invalid runs
- F-pair-enc-L8-r1-A-a1: ['no direct-I/O decision line']
- F-pair-enc-L8-r1-B-a1: ['no direct-I/O decision line']
- F-pair-enc-L8-r1-A-a2: ['no direct-I/O decision line']
- A-pair-enc-L9-r4-A-a1-g2: ['ABORT GAME [process list removed]']

Driver log: $HOME/models/qwen4/direct-io-crossover/logs/driver.log   Raw runs: $HOME/models/qwen4/direct-io-crossover/runs.jsonl   Per-run dirs: $HOME/models/qwen4/direct-io-crossover/runs/
