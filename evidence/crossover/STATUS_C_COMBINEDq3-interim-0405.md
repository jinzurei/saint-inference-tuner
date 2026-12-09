# Saint Phase C: combined sessions (2026-12-08 04:05:38 MST)

**The Q4_K_M sweep is assembled from two sessions separated by a reboot: the pre-reboot session of 2026-12-07 (daytime 13:29-16:03 plus the g3 continuation 16:07-16:33, same boot; daytime points from archive/c-daytime-2026-12-07/, g3 points from archive/c-g3-2026-12-07/) and the post-reboot gen-4 session (archive/c-g4-2026-12-07/). The Q3_K_S arm (unsloth, third quant) is a later session on the post-reboot boot (runs_c.jsonl).**

Required: the two ends of the bound come from different environments (ngxson's libvirt VM with RAM limits: mmap wins at 1.42x; this bare-metal rig with cgroup limits).

Session confound: post-reboot direct-I/O decode (D1) is ~10.1 t/s vs ~8.1 t/s pre-reboot at similar limits, so differences in % gain between pre- and post-reboot points are partly a session effect; no curve is drawn across sessions.

## Sessions
- daytime (pre-reboot): pre-reboot daytime session, 2026-12-07 13:29-16:03 MST - 26 valid / 26 runs, 0 aborted (archive/c-daytime-2026-12-07/runs_c.jsonl)
- g3 (pre-reboot): pre-reboot g3 session, 2026-12-07 16:07-16:33 MST (same boot as daytime) - 5 valid / 5 runs, 0 aborted (archive/c-g3-2026-12-07/runs_c.jsonl)
- g4 (post-reboot): post-reboot gen-4 session, 2026-12-07 18:49-19:41 MST (only L8.5 and L9 plus A/A) - 33 valid / 33 runs, 0 aborted (archive/c-g4-2026-12-07/runs_c.jsonl)
- q3 (post-reboot): post-reboot gen-5 Q3_K_S session (unsloth THIRD-PARTY quant), 2026-12-08 from 00:12 MST, same boot as g4 - 31 valid / 31 runs, 0 aborted (runs_c.jsonl)
- valid pairs by session and limit: {"daytime": {"Q4_K_M": {"6": 4, "8": 4, "7.5": 5}, "Q3_K_S": {}}, "g3": {"Q4_K_M": {"7.5": 1, "6": 1}, "Q3_K_S": {}}, "g4": {"Q4_K_M": {"8.5": 6, "9": 6}, "Q3_K_S": {}}, "q3": {"Q4_K_M": {}, "Q3_K_S": {"8.5": 4, "7.5": 6, "8": 5}}}

## Q4_K_M (official Qwen/Qwen3-30B-A3B-GGUF) by limit: positive % = direct I/O faster
| session | limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % [95% CI] | prompt % | mmap/direct D1 t/s | call |
|---|---|---|---|---|---|---|---|---|---|
| daytime (pre-reboot) + g3 (pre-reboot) | 6 | 2.84 | 5 | +387.8 [+384.0, +393.9] | 5/5 | +213.7 [+212.2, +215.5] | +65.4 | 1.66/8.13 | win |
| daytime (pre-reboot) + g3 (pre-reboot) | 7.5 | 2.26 | 6 | +323.1 [+318.3, +326.5] | 6/6 | +151.2 [+148.5, +155.8] | +64.3 | 1.92/8.12 | win |
| daytime (pre-reboot) | 8 | 2.11 | 4 | +290.0 [+284.9, +292.7] | 4/4 | +123.3 [+118.9, +126.4] | +59.0 | 2.09/8.13 | win |
| g4 (post-reboot) | 8.5 | 1.98 | 6 | +342.5 [+335.2, +346.8] | 6/6 | +161.3 [+154.8, +164.6] | +42.2 | 2.28/10.10 | win |
| g4 (post-reboot) | 9 | 1.87 | 6 | +304.6 [+292.2, +309.9] | 6/6 | +130.5 [+125.8, +133.5] | +47.1 | 2.50/10.09 | win |
- A/A noise floor at 8 GiB (g4 (post-reboot)): D1 +0.3% [-2.9, +3.0] n=4

## Q3_K_S (THIRD QUANT: unsloth/Qwen3-30B-A3B-GGUF, imatrix; not the official Qwen file) by limit
| session | limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % [95% CI] | prompt % | mmap/direct D1 t/s | call |
|---|---|---|---|---|---|---|---|---|---|
| q3 (post-reboot) | 7.5 | 1.60 | 6 | +295.5 [+279.9, +317.4] | 6/6 | +54.5 [+48.1, +60.3] | +41.9 | 3.43/13.52 | win |
| q3 (post-reboot) | 8 | 1.49 | 5 | +253.4 [+220.6, +700.0] | 5/5 | +50.8 [+43.8, +301.3] | +38.9 | 3.83/13.66 | win |
| q3 (post-reboot) | 8.5 | 1.40 | 4 | +216.3 [+200.7, +226.7] | 4/4 | +35.7 [+26.3, +41.8] | +23.7 | 4.30/13.65 | win |
- Q3 auto-heuristic run Q3-auto-L8.5-X-a1-g5: valid True, ratio 1.4026602176541718, why []

## Bracket
- Q4_K_M decision (rules): **q3** - OPEN: direct wins at every Q4_K_M point down to 1.87x. L=9 ratio 1.87x n=6 D1 +304.6% [+292.2,+309.9] win; L=8.5 ratio 1.98x n=6 D1 +342.5% [+335.2,+346.8] win; L=8 ratio 2.11x n=4 D1 +290.0% [+284.9,+292.7] win; L=7.5 ratio 2.26x n=6 D1 +323.1% [+318.3,+326.5] win; L=6 ratio 2.84x n=5 D1 +387.8% [+384.0,+393.9] win
- per-point calls: {"Q3_K_S@8.5": "win", "Q3_K_S@8": "win", "Q3_K_S@7.5": "win", "Q4_K_M@9": "win", "Q4_K_M@8.5": "win", "Q4_K_M@8": "win", "Q4_K_M@7.5": "win", "Q4_K_M@6": "win"}
- **OPEN: direct wins at every point (both quants) down to 1.40x (Q3_K_S L=8.5); crossover on this rig is below that (ngxson's VM: mmap wins at 1.42x)**
- Q3_K_S points: L=7.5 1.60x n=6, L=8 1.49x n=5, L=8.5 1.40x n=4

## Combined benefit-vs-ratio (decode D1, direct vs mmap), sorted by logged ratio (internal only; fits are NOT for the post: points come from different sessions)
| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |
|---|---|---|---|---|---|---|---|---|
| Q3_K_S | unsloth THIRD-PARTY | 1.40 | 8.5 | 4 | +216.3 [+200.7, +226.7] | +35.7 | +23.7 | 4.30/13.65 |
| Q3_K_S | unsloth THIRD-PARTY | 1.49 | 8 | 5 | +253.4 [+220.6, +700.0] | +50.8 | +38.9 | 3.83/13.66 |
| Q3_K_S | unsloth THIRD-PARTY | 1.60 | 7.5 | 6 | +295.5 [+279.9, +317.4] | +54.5 | +41.9 | 3.43/13.52 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 1.87 | 9 | 6 | +304.6 [+292.2, +309.9] | +130.5 | +47.1 | 2.50/10.09 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 1.98 | 8.5 | 6 | +342.5 [+335.2, +346.8] | +161.3 | +42.2 | 2.28/10.10 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.11 | 8 | 4 | +290.0 [+284.9, +292.7] | +123.3 | +59.0 | 2.09/8.13 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.26 | 7.5 | 6 | +323.1 [+318.3, +326.5] | +151.2 | +64.3 | 1.92/8.12 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.27 | 10 | 5 | +255.4 [+251.0, +257.2] | +155.1 | +65.2 | 1.43/5.08 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.53 | 9 | 6 | +315.4 [+262.2, +326.9] | +213.1 | +65.7 | 1.34/5.65 |
| Q4_K_M | Qwen/Qwen3-30B-A3B-GGUF (official) | 2.84 | 6 | 5 | +387.8 [+384.0, +393.9] | +213.7 | +65.4 | 1.66/8.13 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 2.86 | 8 | 11 | +318.8 [+313.9, +348.1] | +223.4 | +66.4 | 1.22/5.09 |
| Q6_K | official Qwen, Phase A/B (ngxson's quant) | 3.86 | 6 | 11 | +372.9 [+370.9, +411.3] | +291.1 | +67.0 | 1.08/5.09 |
- fit Q6_K (internal): D1 = +0.925 + 0.477 ln(ratio), R2 0.861, n_points 4
- fit Q4_K_M (internal): D1 = +1.139 + 0.404 ln(ratio), R2 0.575, n_points 5
- fit Q3_K_S (internal): D1 = +0.564 + 1.737 ln(ratio), R2 1.000, n_points 3
- fit pooled (all quants run) (internal): D1 = +1.149 + 0.318 ln(ratio), R2 0.580, n_points 12
- same-ratio overlap: Q4_K_M 2.26x D1 +323.1% [+318.3,+326.5] vs Q6_K 2.27x +255.4% [+251.0,+257.2]
- same-ratio overlap: Q4_K_M 2.84x D1 +387.8% [+384.0,+393.9] vs Q6_K 2.86x +318.8% [+313.9,+348.1]
