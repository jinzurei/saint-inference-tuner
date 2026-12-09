# Saint direct-I/O crossover: status (2026-12-08 01:05:03 MST)

- phase: **DONE**   build 0c602eb62   driver pid: 259027
- runs: 31 valid / 31 total   L_top=9.0   expected mapped experts 16.34765625 GiB
- HALT file: no

## Notes
- Q3 session (gen 5, post-reboot boot, same boot as gen 4): the operator approved Q3 (2026-12-08 00:07 MST) and raised the whole-experiment cap 9 -> 10.5 GPU-h. Seeded in phase AA with no tasks so the driver re-runs the bracket decision on the archived Q4_K_M sessions (daytime, g3, g4 via decision_prior_runs) and, if 'q3', arms the designed Q3_K_S task list (L7.5/8/8.5 x 6 rounds + L8.5 auto). XOVER_Q3_HOLD unset. THIRD QUANT: unsloth Q3_K_S (not official Qwen). Carried-forward Phase C time 13583.3 s = pre-reboot 10615.1 s + g4 2968.2 s; Phase A/B 17717.5 s; total used 31300.8 s = 8.695 h; left under 10.5 h: 6499.2 s. Run ids suffixed -g5. g4 live files moved to archive/c-g4-2026-12-07/ (*.live-moved-, copies kept).
- 2026-12-08 00:12:43 MemAvailable 10.93 GiB with production stopped -> largest allowed L 9.0 (rule L <= MemAvailable - 1.5)
- 2026-12-08 00:12:43 Q3 decision: OPEN: direct wins at every Q4_K_M point down to 1.87x. L=9 ratio 1.87x n=6 D1 +304.6% [+292.2,+309.9] win; L=8.5 ratio 1.98x n=6 D1 +342.5% [+335.2,+346.8] win; L=8 ratio 2.11x n=4 D1 +290.0% [+284.9,+292.7] win; L=7.5 ratio 2.26x n=6 D1 +323.1% [+318.3,+326.5] win; L=6 ratio 2.84x n=5 D1 +387.8% [+384.0,+393.9] win
- 2026-12-08 00:12:43 Q3_K_S (THIRD QUANT, unsloth) phase armed: expected mapped experts 11.602 GiB (Q3 is sacrificed first if pauses/window/cap get tight)
- 2026-12-08 00:47:40 DROPPED Q3-pair-q3ks-L8.5-r5: memfloor: MemAvailable 9.39 GiB < L 8.5 + 1.5
- 2026-12-08 00:53:41 DROPPED Q3-pair-q3ks-L8-r6: memfloor: MemAvailable 9.09 GiB < L 8 + 1.5
- 2026-12-08 01:01:39 DROPPED Q3-pair-q3ks-L8.5-r6: memfloor: MemAvailable 8.88 GiB < L 8.5 + 1.5

## Q4_K_M (official Qwen) by limit, encrypted LUKS/btrfs: positive % = direct I/O faster
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |
|---|---|---|---|---|---|---|---|---|---|
- crossover_d1: r* = None, CI95 None
- crossover_d2: r* = None, CI95 None

## Q3 decision (2026-12-08 00:12:43): OPEN: direct wins at every Q4_K_M point down to 1.87x. L=9 ratio 1.87x n=6 D1 +304.6% [+292.2,+309.9] win; L=8.5 ratio 1.98x n=6 D1 +342.5% [+335.2,+346.8] win; L=8 ratio 2.11x n=4 D1 +290.0% [+284.9,+292.7] win; L=7.5 ratio 2.26x n=6 D1 +323.1% [+318.3,+326.5] win; L=6 ratio 2.84x n=5 D1 +387.8% [+384.0,+393.9] win

## Q3_K_S arm: THIRD QUANT, unsloth/Qwen3-30B-A3B-GGUF (not the official Qwen file; imatrix quant), by limit
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|
| 7.5 | 1.60 | 6 | +295.5 [+279.9, +317.4] | 6/6 | +54.5 | +41.9 | 3.43/13.52 |
| 8 | 1.49 | 5 | +253.4 [+220.6, +700.0] | 5/5 | +50.8 | +38.9 | 3.83/13.66 |
| 8.5 | 1.40 | 4 | +216.3 [+200.7, +226.7] | 4/4 | +35.7 | +23.7 | 4.30/13.65 |

## Combined benefit-vs-ratio (decode D1, direct vs mmap; + = direct faster), sorted by logged ratio
| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|---|
| Q3_K_S | unsloth THIRD-PARTY | 1.40 | 8.5 | 4 | +216.3 [+200.7, +226.7] | +35.7 | +23.7 | 4.30/13.65 |
| Q3_K_S | unsloth THIRD-PARTY | 1.49 | 8 | 5 | +253.4 [+220.6, +700.0] | +50.8 | +38.9 | 3.83/13.66 |
| Q3_K_S | unsloth THIRD-PARTY | 1.60 | 7.5 | 6 | +295.5 [+279.9, +317.4] | +54.5 | +41.9 | 3.43/13.52 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.27 | 10 | 5 | +255.4 [+251.0, +257.2] | +155.1 | +65.2 | 1.43/5.08 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.53 | 9 | 6 | +315.4 [+262.2, +326.9] | +213.1 | +65.7 | 1.34/5.65 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.86 | 8 | 11 | +318.8 [+313.9, +348.1] | +223.4 | +66.4 | 1.22/5.09 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 3.86 | 6 | 11 | +372.9 [+370.9, +411.3] | +291.1 | +67.0 | 1.08/5.09 |
- fit Q6_K: D1 = +0.925 + 0.477 ln(ratio), R2 0.861, n_points 4, zero at 0.14x (extrapolation only)
- fit Q4_K_M: n/a
- fit Q3_K_S: D1 = +0.564 + 1.737 ln(ratio), R2 1.000, n_points 3, zero at 0.72x (extrapolation only)
- fit pooled (all quants run): D1 = +1.121 + 0.302 ln(ratio), R2 0.725, n_points 7, zero at 0.02x (extrapolation only)

## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail
- Q3_K_S 8.5 GiB: 1.403x->on, 1.404x->on, 1.416x->on
- Q3_K_S 7.5 GiB: 1.596x->on, 1.602x->on
- Q3_K_S 8.0 GiB: 1.493x->on, 1.495x->on
- auto-arm run L=8.5: logged on, computed on, ratio 1.4026602176541718, R1 14.067379622306488 t/s

## Production restores
- 2026-12-07 13:29:04 -> 2026-12-07 19:38:59: runs 0, restore ok=None md5=None mean_len=None CARRIED FORWARD: all earlier Phase C block time = pre-reboot daytime+g3 10615.1 s (archive/c-daytime-2026-12-07/, archive/c-g3-2026-12-07/) + post-reboot g4 2968.2 s (archive/c-g4-2026-12-07/)
- 2026-12-08 00:12:43 -> 2026-12-08 01:02:03: runs 31, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 DONE

## Last invalid runs

Driver log: $HOME/models/qwen4/direct-io-crossover/logs/driver.log   Raw runs: $HOME/models/qwen4/direct-io-crossover/runs_c.jsonl   Per-run dirs: $HOME/models/qwen4/direct-io-crossover/runs/
