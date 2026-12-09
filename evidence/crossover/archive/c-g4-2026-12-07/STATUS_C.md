# Saint direct-I/O crossover: status (2026-12-07 19:41:59 MST)

- phase: **DONE**   build 0c602eb62   driver pid: 5677
- runs: 33 valid / 33 total   L_top=9.5   expected mapped experts 16.34765625 GiB
- HALT file: no

## Notes
- post-reboot session (gen 4): only L8.5 and L9 pair rounds (+ L8.5 auto), then the A/A noise check at L8 (added by the driver after phase C), then the bracket/Q3 decision. Prior Phase C GPU time carried forward: 10615.1 s (2.949 h) = daytime 13:29-16:03 + g3 16:07-16:33. Phase A/B 4.922 h read from state.json. Phase C cap 4.1 h; 9 h total. Decision uses archived daytime + g3 runs (decision_prior_runs). Q3 held if XOVER_Q3_HOLD=1. The sweep is assembled from two sessions separated by a reboot: pre-reboot = daytime + g3 (same boot), post-reboot = gen 4. Run ids suffixed -g4.
- 2026-12-07 18:49:11 MemAvailable 11.34 GiB with production stopped -> largest allowed L 9.5 (rule L <= MemAvailable - 1.5)
- 2026-12-07 19:23:21 phase C coarse done: points [6.0, 7.5, 8.0, 8.5, 9.0]; crossover_d1 r*=None; dropped=[]
- 2026-12-07 19:38:39 Q3 decision: OPEN: direct wins at every Q4_K_M point down to 1.87x. L=9 ratio 1.87x n=6 D1 +304.6% [+292.2,+309.9] win; L=8.5 ratio 1.98x n=6 D1 +342.5% [+335.2,+346.8] win; L=8 ratio 2.11x n=4 D1 +290.0% [+284.9,+292.7] win; L=7.5 ratio 2.26x n=6 D1 +323.1% [+318.3,+326.5] win; L=6 ratio 2.84x n=5 D1 +387.8% [+384.0,+393.9] win
- 2026-12-07 19:38:39 Q3 held for the operator's total-cap decision (cond. 4): decision was 'q3', Q3 not armed, ending with DONE + restore

## Q4_K_M (official Qwen) by limit, encrypted LUKS/btrfs: positive % = direct I/O faster
| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |
|---|---|---|---|---|---|---|---|---|---|
| 8.5 | 1.98 | 6 | +342.5 [+335.2, +346.8] | 6/6 | +161.3 [+154.8, +164.6] | +42.2 | 2.28/10.10 | 9.7/6.8 | 6/6 of 6 |
| 9 | 1.87 | 6 | +304.6 [+292.2, +309.9] | 6/6 | +130.5 [+125.8, +133.5] | +47.1 | 2.50/10.09 | 10.1/6.9 | 6/6 of 6 |
- crossover_d1: r* = None, CI95 None
- crossover_d2: r* = None, CI95 None

## Q3 decision (2026-12-07 19:38:39): OPEN: direct wins at every Q4_K_M point down to 1.87x. L=9 ratio 1.87x n=6 D1 +304.6% [+292.2,+309.9] win; L=8.5 ratio 1.98x n=6 D1 +342.5% [+335.2,+346.8] win; L=8 ratio 2.11x n=4 D1 +290.0% [+284.9,+292.7] win; L=7.5 ratio 2.26x n=6 D1 +323.1% [+318.3,+326.5] win; L=6 ratio 2.84x n=5 D1 +387.8% [+384.0,+393.9] win

## Combined benefit-vs-ratio (decode D1, direct vs mmap; + = direct faster), sorted by logged ratio
| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 1.87 | 9 | 6 | +304.6 [+292.2, +309.9] | +130.5 | +47.1 | 2.50/10.09 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 1.98 | 8.5 | 6 | +342.5 [+335.2, +346.8] | +161.3 | +42.2 | 2.28/10.10 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.27 | 10 | 5 | +255.4 [+251.0, +257.2] | +155.1 | +65.2 | 1.43/5.08 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.53 | 9 | 6 | +315.4 [+262.2, +326.9] | +213.1 | +65.7 | 1.34/5.65 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.86 | 8 | 11 | +318.8 [+313.9, +348.1] | +223.4 | +66.4 | 1.22/5.09 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 3.86 | 6 | 11 | +372.9 [+370.9, +411.3] | +291.1 | +67.0 | 1.08/5.09 |
- fit Q6_K: D1 = +0.925 + 0.477 ln(ratio), R2 0.861, n_points 4, zero at 0.14x (extrapolation only)
- fit Q4_K_M: n/a
- fit Q3_K_S: n/a
- fit pooled (all quants run): D1 = +1.260 + 0.183 ln(ratio), R2 0.261, n_points 6, zero at 0.00x (extrapolation only)
- A/A noise floor at 8 GiB: D1 +0.3% [-2.9, +3.0] n=4

## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail
- Q4_K_M 8.5 GiB: 1.979x->on, 1.991x->on
- Q4_K_M 9.0 GiB: 1.866x->on
- Q4_K_M 8.0 GiB: 2.107x->on
- auto-arm run L=8.5: logged on, computed on, ratio 1.9794188861985473, R1 10.110564641333337 t/s

## Production restores
- 2026-12-07 13:29:04 -> 2026-12-07 16:33:52: runs 31, restore ok=None md5=None mean_len=None CARRIED FORWARD: all pre-reboot Phase C block time = daytime session (archive/c-daytime-2026-12-07/, 9060.4 s) + g3 session (archive/c-g3-2026-12-07/, 1554.7 s)
- 2026-12-07 18:49:11 -> 2026-12-07 19:38:59: runs 33, restore ok=True md5=662be2093aeb956e354c9e656b74fe87 mean_len=1.92 DONE

## Last invalid runs

Driver log: $HOME/models/qwen4/direct-io-crossover/logs/driver.log   Raw runs: $HOME/models/qwen4/direct-io-crossover/runs_c.jsonl   Per-run dirs: $HOME/models/qwen4/direct-io-crossover/runs/
