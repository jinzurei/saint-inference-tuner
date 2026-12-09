# Saint direct-I/O crossover: status (2026-12-07 16:03:52 MST)

- phase: **AA**   build 0c602eb62   driver pid: 1511235
- runs: 26 valid / 26 total   L_top=6.5   expected mapped experts 16.34765625 GiB
- HALT file: no

## Notes
- 2026-12-07 13:29:05 MemAvailable 8.01 GiB with production stopped -> largest allowed L 6.5 (rule L <= MemAvailable - 1.5)
- 2026-12-07 13:35:05 DROPPED C-pair-enc-L8.5-r1: memfloor: MemAvailable 8.10 GiB < L 8.5 + 1.5
- 2026-12-07 13:41:05 DROPPED C-auto-L8.5: memfloor: MemAvailable 8.07 GiB < L 8.5 + 1.5
- 2026-12-07 13:47:05 DROPPED C-pair-enc-L7.5-r1: memfloor: MemAvailable 8.09 GiB < L 7.5 + 1.5
- 2026-12-07 13:53:05 DROPPED C-auto-L7.5: memfloor: MemAvailable 8.16 GiB < L 7.5 + 1.5
- 2026-12-07 14:02:38 DROPPED C-pair-enc-L9-r1: memfloor: MemAvailable 9.49 GiB < L 9 + 1.5
- 2026-12-07 14:08:38 DROPPED C-pair-enc-L8-r1: memfloor: MemAvailable 9.31 GiB < L 8 + 1.5
- 2026-12-07 14:14:38 DROPPED C-pair-enc-L9-r2: memfloor: MemAvailable 9.29 GiB < L 9 + 1.5
- 2026-12-07 14:20:38 DROPPED C-pair-enc-L8.5-r2: memfloor: MemAvailable 9.29 GiB < L 8.5 + 1.5
- 2026-12-07 14:46:26 DROPPED C-pair-enc-L9-r3: memfloor: MemAvailable 9.58 GiB < L 9 + 1.5
- 2026-12-07 14:52:27 DROPPED C-pair-enc-L8.5-r3: memfloor: MemAvailable 9.56 GiB < L 8.5 + 1.5
- 2026-12-07 15:08:18 DROPPED C-pair-enc-L9-r4: memfloor: MemAvailable 9.39 GiB < L 9 + 1.5
- 2026-12-07 15:17:49 DROPPED C-pair-enc-L8.5-r4: memfloor: MemAvailable 9.58 GiB < L 8.5 + 1.5
- 2026-12-07 15:26:58 DROPPED C-pair-enc-L9-r5: memfloor: MemAvailable 9.57 GiB < L 9 + 1.5
- 2026-12-07 15:36:14 DROPPED C-pair-enc-L8.5-r5: memfloor: MemAvailable 9.39 GiB < L 8.5 + 1.5
- 2026-12-07 15:42:14 DROPPED C-pair-enc-L9-r6: memfloor: MemAvailable 9.39 GiB < L 9 + 1.5
- 2026-12-07 15:48:14 DROPPED C-pair-enc-L8.5-r6: memfloor: MemAvailable 9.39 GiB < L 8.5 + 1.5
- 2026-12-07 15:54:14 DROPPED C-pair-enc-L8-r6: memfloor: MemAvailable 9.33 GiB < L 8 + 1.5
- 2026-12-07 15:57:29 phase C coarse done: points [6.0, 7.5, 8.0]; crossover_d1 r*=None; dropped=['C-pair-enc-L8.5-r1', 'C-auto-L8.5', 'C-pair-enc-L7.5-r1', 'C-auto-L7.5', 'C-pair-enc-L9-r1', 'C-pair-enc-L8-r1', 'C-pair-enc-L9-r2', 'C-pair-enc-L8.5-r2', 'C-pair-enc-L9-r3', 'C-pair-enc-L8.5-r3', 'C-pair-enc-L9-r4', 'C-pair-enc-L8.5-r4', 'C-pair-enc-L9-r5', 'C-pair-enc-L8.5-r5', 'C-pair-enc-L9-r6', 'C-pair-enc-L8.5-r6', 'C-pair-enc-L8-r6']
- 2026-12-07 16:03:29 DROPPED AA-aa-enc-L8-r1: memfloor: MemAvailable 9.21 GiB < L 8 + 1.5
- 2026-12-07 16:03:52 night stopped: STOP file

## Q4_K_M (official Qwen) by limit, encrypted LUKS/btrfs: positive % = direct I/O faster
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 2.84 | 4 | +388.1 [+384.0, +393.9] | 4/4 | +213.5 [+212.2, +215.5] | +65.6 | 1.67/8.13 | 11.6/7.0 | 4/4 of 4 |
| 7.5 | 2.26 | 5 | +321.5 [+315.8, +324.7] | 5/5 | +149.6 [+148.2, +157.9] | +64.3 | 1.93/8.12 | 11.5/7.0 | 5/5 of 5 |
| 8 | 2.11 | 4 | +290.0 [+284.9, +292.7] | 4/4 | +123.3 [+118.9, +126.4] | +59.0 | 2.09/8.13 | 11.2/7.0 | 4/4 of 4 |
- crossover_d1: r* = None, CI95 None
- crossover_d2: r* = None, CI95 None

## Combined benefit-vs-ratio (decode D1, direct vs mmap; + = direct faster), sorted by logged ratio
| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.11 | 8 | 4 | +290.0 [+284.9, +292.7] | +123.3 | +59.0 | 2.09/8.13 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.26 | 7.5 | 5 | +321.5 [+315.8, +324.7] | +149.6 | +64.3 | 1.93/8.12 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.27 | 10 | 5 | +255.4 [+251.0, +257.2] | +155.1 | +65.2 | 1.43/5.08 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.53 | 9 | 6 | +315.4 [+262.2, +326.9] | +213.1 | +65.7 | 1.34/5.65 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.84 | 6 | 4 | +388.1 [+384.0, +393.9] | +213.5 | +65.6 | 1.67/8.13 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.86 | 8 | 11 | +318.8 [+313.9, +348.1] | +223.4 | +66.4 | 1.22/5.09 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 3.86 | 6 | 11 | +372.9 [+370.9, +411.3] | +291.1 | +67.0 | 1.08/5.09 |
- fit Q6_K: D1 = +0.925 + 0.477 ln(ratio), R2 0.861, n_points 4, zero at 0.14x (extrapolation only)
- fit Q4_K_M: D1 = +0.834 + 0.723 ln(ratio), R2 0.982, n_points 3, zero at 0.32x (extrapolation only)
- fit Q3_K_S: n/a
- fit pooled (all quants run): D1 = +1.068 + 0.383 ln(ratio), R2 0.531, n_points 7, zero at 0.06x (extrapolation only)
- same-ratio overlap: Q4_K_M 2.26x D1 +321.5% [+315.8,+324.7] vs Q6_K 2.27x +255.4% [+251.0,+257.2]
- same-ratio overlap: Q4_K_M 2.84x D1 +388.1% [+384.0,+393.9] vs Q6_K 2.86x +318.8% [+313.9,+348.1]

## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail
- Q4_K_M 6.0 GiB: 2.839x->on, 2.843x->on
- Q4_K_M 8.0 GiB: 2.107x->on, 2.11x->on
- Q4_K_M 7.5 GiB: 2.255x->on

## Production restores
- 2026-12-07 13:29:04 -> 2026-12-07 14:56:08: runs 16, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 block time
- 2026-12-07 14:59:08 -> 2026-12-07 16:03:51: runs 10, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 STOP file

## Last invalid runs

Driver log: $HOME/models/qwen4/direct-io-crossover/logs/driver.log   Raw runs: $HOME/models/qwen4/direct-io-crossover/runs_c.jsonl   Per-run dirs: $HOME/models/qwen4/direct-io-crossover/runs/
