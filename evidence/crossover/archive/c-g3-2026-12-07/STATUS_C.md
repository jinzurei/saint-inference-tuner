# Saint direct-I/O crossover: status (2026-12-07 16:33:52 MST)

- phase: **C**   build 0c602eb62   driver pid: 1641358
- runs: 5 valid / 5 total   L_top=7.5   expected mapped experts 16.34765625 GiB
- HALT file: no

## Notes
- fresh restart: daytime Phase C session (13:29-16:03) archived in archive/c-daytime-2026-12-07/; its 9060.4 s (2.517 h) of block time is carried forward below so the Phase C 3.0 h cap and the 9 h total are not reset. Run ids suffixed -g3 to avoid colliding with daytime runs/ dirs.
- 2026-12-07 16:07:35 MemAvailable 9.33 GiB with production stopped -> largest allowed L 7.5 (rule L <= MemAvailable - 1.5)
- 2026-12-07 16:13:35 DROPPED C-pair-enc-L8.5-r1: memfloor: MemAvailable 9.32 GiB < L 8.5 + 1.5
- 2026-12-07 16:19:35 DROPPED C-auto-L8.5: memfloor: MemAvailable 9.29 GiB < L 8.5 + 1.5
- 2026-12-07 16:33:29 DROPPED C-pair-enc-L9-r1: memfloor: MemAvailable 9.44 GiB < L 9 + 1.5
- 2026-12-07 16:33:52 night stopped: GPU cap reached (phase C: used 2.95 h of 3.00 h; whole-experiment cap 9 h)

## Q4_K_M (official Qwen) by limit, encrypted LUKS/btrfs: positive % = direct I/O faster
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 2.84 | 1 | +387.8 [+387.8, +387.8] | 1/1 | +214.6 [+214.6, +214.6] | +62.6 | 1.66/8.12 | 11.5/7.0 | 1/1 of 1 |
| 7.5 | 2.27 | 1 | +328.3 [+328.3, +328.3] | 1/1 | +152.7 [+152.7, +152.7] | +65.3 | 1.90/8.12 | 11.6/7.0 | 1/1 of 1 |
- crossover_d1: r* = None, CI95 None
- crossover_d2: r* = None, CI95 None

## Combined benefit-vs-ratio (decode D1, direct vs mmap; + = direct faster), sorted by logged ratio
| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.27 | 7.5 | 1 | +328.3 [+328.3, +328.3] | +152.7 | +65.3 | 1.90/8.12 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.27 | 10 | 5 | +255.4 [+251.0, +257.2] | +155.1 | +65.2 | 1.43/5.08 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.53 | 9 | 6 | +315.4 [+262.2, +326.9] | +213.1 | +65.7 | 1.34/5.65 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.84 | 6 | 1 | +387.8 [+387.8, +387.8] | +214.6 | +62.6 | 1.66/8.12 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.86 | 8 | 11 | +318.8 [+313.9, +348.1] | +223.4 | +66.4 | 1.22/5.09 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 3.86 | 6 | 11 | +372.9 [+370.9, +411.3] | +291.1 | +67.0 | 1.08/5.09 |
- fit Q6_K: D1 = +0.925 + 0.477 ln(ratio), R2 0.861, n_points 4, zero at 0.14x (extrapolation only)
- fit Q4_K_M: n/a
- fit Q3_K_S: n/a
- fit pooled (all quants run): D1 = +1.071 + 0.381 ln(ratio), R2 0.453, n_points 6, zero at 0.06x (extrapolation only)
- same-ratio overlap: Q4_K_M 2.27x D1 +328.3% [+328.3,+328.3] vs Q6_K 2.27x +255.4% [+251.0,+257.2]
- same-ratio overlap: Q4_K_M 2.84x D1 +387.8% [+387.8,+387.8] vs Q6_K 2.86x +318.8% [+313.9,+348.1]

## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail
- Q4_K_M 7.5 GiB: 2.255x->on, 2.258x->on, 2.277x->on
- Q4_K_M 6.0 GiB: 2.843x->on
- auto-arm run L=7.5: logged on, computed on, ratio 2.2551724137931037, R1 8.090444491588762 t/s

## Production restores
- 2026-12-07 13:29:04 -> 2026-12-07 16:03:51: runs 26, restore ok=None md5=None mean_len=None CARRIED FORWARD: daytime Phase C session, 2 blocks 13:29:04-14:56:08 and 14:59:08-16:03:51, stopped by STOP file; archived in archive/c-daytime-2026-12-07/
- 2026-12-07 16:07:34 -> 2026-12-07 16:33:52: runs 5, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 GPU cap reached (phase C: used 2.95 h of 3.00 h; whole-experiment cap 9 h)

## Last invalid runs

Driver log: $HOME/models/qwen4/direct-io-crossover/logs/driver.log   Raw runs: $HOME/models/qwen4/direct-io-crossover/runs_c.jsonl   Per-run dirs: $HOME/models/qwen4/direct-io-crossover/runs/
