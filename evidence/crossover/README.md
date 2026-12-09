# Crossover evidence bundle

This folder holds the measurement records, the analysis code and the status documents behind
`figures/data/crossover.csv` (the points in the "Measured numbers" chart of the top-level README, which are the
numbers published in the linked llama.cpp pull request 33698 comment). It lets a reader recompute every number in
that CSV from the raw run records with the standard library only, without running any inference.

Measured on the project's machine (bare metal, cgroup memory limits). Not a claim about other hardware.

## Quick check

    python3 evidence/crossover/reproduce_csv.py            # recompute all 12 rows, compare, exit 1 on any mismatch
    python3 evidence/crossover/reproduce_csv.py --rows     # also list the pair ids each row was computed from
    python3 -m unittest tests.test_evidence_bundle         # the same comparison as a test

Expected last line: `OK: 12 rows, 15 columns each, all equal to figures/data/crossover.csv`. The script only reads;
it changes nothing inside the bundle (`--write FILE` writes the recomputed table to a file you choose).

## Layout

| Path | What it is |
|---|---|
| `reproduce_csv.py` | Read-only recomputation of the whole CSV (added for this bundle, standard library only). |
| `docs/crossover_detail.png`, `docs/make_detail_chart.py` | The detailed chart (per-point labels with limit, session and pair count, a data table, the A/A noise-floor band, an outlier annotation) and the script that draws it. The README chart in the top-level README is a separate, simpler figure and is unchanged. |
| `tool/xover.py` | Driver and analysis for the first campaign (Qwen3-30B-A3B Q6_K, phases F, A, R, B). `pairs_by_limit`, `boot_median`, `summarize` and `analyze` are the analysis. |
| `tool/xover_c.py` | Driver and analysis for the second and third campaigns (Q4_K_M phases C and TR, an A/A noise check, Q3_K_S phase Q3). Same analysis functions. |
| `tool/merge_c_sessions.py` | Combines the four session files into one table and writes `analysis/summary_c_combined<TAG>.json` and `STATUS_C_COMBINED<TAG>.md`. |
| `tool/check_gguf_meta.py`, `tool/download_*.sh` | Model file checks and download helpers, for reference. |
| `tool/prompt_r1.txt`, `prompt_r2.txt` (+ `.final`) | The two fixed prompts (excerpts of the public llama.cpp docs) and, in `.final`, the token counts and SHA-256 of the reference outputs. |
| `runs.jsonl` | Q6_K run records, 116 lines (phases F, A, R, B, A/A, smoke). |
| `runs_c.jsonl` | Q3_K_S run records, 31 lines (the post-reboot session of 2026-12-08). |
| `archive/c-daytime-2026-12-07/`, `c-g3-2026-12-07/`, `c-g4-2026-12-07/` | Q4_K_M run records (`runs_c.jsonl`) and the status document of each session: 26, 5 and 33 lines. |
| `analysis/summary.json` | Output of `xover.py` over `runs.jsonl` (Q6_K). |
| `analysis/summary_c_combinedq3-interim-0405.json` | Output of `merge_c_sessions.py` over the four session files (Q4_K_M, A/A, Q3_K_S). |
| `STATUS.md`, `STATUS_C.md`, `STATUS_C_COMBINEDq3-interim-0405.md` | The status documents the drivers wrote (Q6_K campaign, Q3_K_S session, combined table and bracket call). |
| `runs/<run id>/server.log` | The raw llama-server log of each of the 212 runs, path-rewritten (see below). |

## Method

Each cgroup limit is tested as a set of **pairs**. A pair is two server runs on the same model file, back to back:
slot A runs with the environment variable LLAMA_MOE_CACHE_DIRECT_IO=0 (mmap read path; the server logs
`direct I/O off (LLAMA_MOE_CACHE_DIRECT_IO)`) and slot B with LLAMA_MOE_CACHE_DIRECT_IO=1 (direct I/O; the log says
`direct I/O on (LLAMA_MOE_CACHE_DIRECT_IO)`). The run order of the two slots alternates between rounds, and the order of the limits within a round is shuffled with a fixed seed. Before
each run the model file is evicted from the page cache (`posix_fadvise` DONTNEED) and the server is started inside a
systemd scope with `MemoryMax` set to the limit in GiB and `MemorySwapMax=0`. Server flags are fixed
(`tool/xover_c.py`, `server_argv`): context 4096, one slot, 8 threads, flash attention, `-ngl 99 -cmoe`, 8192 MiB
expert cache, `--cache-ram 0`. Each run sends the two fixed prompts: request r1 generates 64 greedy tokens (n1), r2
generates 256 (n2). Only runs flagged `valid` with both arms present enter the analysis (`pairs_by_limit`). Phase B of the Q6_K campaign also ran a copy of the model on a plain ext4 disk; those pairs form a separate table ("plain") in `analysis/summary.json` and are not in the CSV.

For each pair, with t1/t2 the decode tokens per second of r1/r2 and p the r1 prompt time in ms:

- **D1** = ln(t1 direct / t1 mmap). **D2** = ln(t2 direct / t2 mmap). **prompt** = ln(p mmap / p direct).
- Per limit, the reported value is the median of the pair values, with a 95 percent bootstrap interval of that median
  (`boot_median`: `random.Random(1)`, 10000 resamples with replacement, the 2.5th and 97.5th percentile of the sorted
  resampled medians, `bs[int(0.025*n)]` and `bs[int(0.975*n)-1]`). The code is seeded and pure Python, so a rerun gives the same digits.
- Percentages are 100*(exp(x)-1), so +387.8 means direct I/O decode was 4.878 times mmap.
- `logged_ratio` is the server's own logged ratio, mapped expert GiB divided by available GiB (the line `N GiB of mmap'd host
  experts, M GiB of memory available`), averaged over the two arms of a pair, then the median over pairs.
- `direct_faster_pairs` is the number of pairs with D1 > 0. `mmap_d1_tps` and `direct_d1_tps` are the median r1 decode rates of
  the two arms.

## How each CSV column is produced

| CSV column | Field of `summarize()` (`e`) | Rounding |
|---|---|---|
| `quant` | which table: Q6_K from `xover.py`, Q4_K_M and Q3_K_S from `xover_c.py` | none |
| `session` | set of session files the pairs came from (S1 = `daytime` + `g3`, S2 = `g4`, S3 = `q3`; Q6_K overnight = `runs.jsonl`) | none |
| `cgroup_limit_gib` | the key `limit` of `pairs_by_limit` | `%g` |
| `logged_ratio` | `e["ratio"]` | 2 decimals |
| `pairs` | `e["n"]` | integer |
| `d1_decode_pct`, `d1_ci_low`, `d1_ci_high` | `e["d1_pct"]` = [point, low, high] | 1 decimal |
| `direct_faster_pairs` | `e["d1_pos"]` | integer |
| `d2_decode_pct`, `d2_ci_low`, `d2_ci_high` | `e["d2_pct"]` | 1 decimal |
| `prompt_pct` | `e["dp_pct"][0]` | 1 decimal |
| `mmap_d1_tps`, `direct_d1_tps` | `e["mmap_r1"]`, `e["dio_r1"]` | 2 decimals |

Two equivalent routes produce the numbers. `reproduce_csv.py` is the short one (it imports the shipped `xover.py` and
`xover_c.py` and runs their `pairs_by_limit` and `summarize` on the shipped run records). The long one is the original
pipeline: `analysis/summary.json` (written by `xover.py` `analyze()` over `runs.jsonl`) and
`analysis/summary_c_combinedq3-interim-0405.json` (written by `tool/merge_c_sessions.py`) hold the same values; a row is the
entry `enc_by_limit["<limit>"]`, `q4km_by_limit["<limit>"]` or `q3ks_by_limit["<limit>"]` of those files.

To rerun the long route without touching the bundle, work in a copy (the merge script refuses to overwrite and writes
under its root):

    cp -r evidence/crossover /tmp/xover-check
    cd /tmp/xover-check && XOVER_ROOT=/tmp/xover-check python3 tool/merge_c_sessions.py --tag _check
    # compare analysis/summary_c_combined_check.json with analysis/summary_c_combinedq3-interim-0405.json
    # (the numeric sections q4km_by_limit, q3ks_by_limit, aa, combined_benefit_vs_ratio are identical)

## Provenance of the 12 rows

Every row is one cgroup limit of one quant. Inputs are valid complete pairs of the listed file (`kind` = pair; the
phases are the filter passed to `pairs_by_limit`). Script for all rows: `reproduce_csv.py`, run as
`python3 evidence/crossover/reproduce_csv.py --rows`, which prints the pair ids behind each row; the long route is
the summary JSON entry in the last column.

| # | quant | session | limit GiB | script that computes it | input file(s), phases | pairs | summary entry |
|---|---|---|---|---|---|---|---|
| 1 | Q4_K_M | S1 pre-reboot | 6 | `xover_c.py` | `archive/c-daytime-2026-12-07/runs_c.jsonl` (4) + `archive/c-g3-2026-12-07/runs_c.jsonl` (1), phases C, TR | 5 | `q4km_by_limit["6.0"]` |
| 2 | Q4_K_M | S1 pre-reboot | 7.5 | `xover_c.py` | daytime (5) + g3 (1), phases C, TR | 6 | `q4km_by_limit["7.5"]` |
| 3 | Q4_K_M | S1 pre-reboot | 8 | `xover_c.py` | daytime (4), phases C, TR | 4 | `q4km_by_limit["8.0"]` |
| 4 | Q4_K_M | S2 post-reboot | 8.5 | `xover_c.py` | `archive/c-g4-2026-12-07/runs_c.jsonl` (6), phases C, TR | 6 | `q4km_by_limit["8.5"]` |
| 5 | Q4_K_M | S2 post-reboot | 9 | `xover_c.py` | g4 (6), phases C, TR | 6 | `q4km_by_limit["9.0"]` |
| 6 | Q6_K | Q6_K overnight | 6 | `xover.py` | `runs.jsonl`, phases F, A, R, B | 11 | `enc_by_limit["6.0"]` |
| 7 | Q6_K | Q6_K overnight | 8 | `xover.py` | `runs.jsonl`, phases F, A, R, B | 11 | `enc_by_limit["8.0"]` |
| 8 | Q6_K | Q6_K overnight | 9 | `xover.py` | `runs.jsonl`, phases F, A, R, B | 6 | `enc_by_limit["9.0"]` |
| 9 | Q6_K | Q6_K overnight | 10 | `xover.py` | `runs.jsonl`, phases F, A, R, B | 5 | `enc_by_limit["10.0"]` |
| 10 | Q3_K_S | S3 post-reboot | 7.5 | `xover_c.py` | `runs_c.jsonl`, phase Q3 (model q3ks) | 6 | `q3ks_by_limit["7.5"]` |
| 11 | Q3_K_S | S3 post-reboot | 8 | `xover_c.py` | `runs_c.jsonl`, phase Q3 | 5 | `q3ks_by_limit["8.0"]` |
| 12 | Q3_K_S | S3 post-reboot | 8.5 | `xover_c.py` | `runs_c.jsonl`, phase Q3 | 4 | `q3ks_by_limit["8.5"]` |

In each row, ratio, D1 percent with CI low and high, direct-faster pairs, D2 percent with CI low and high, prompt percent
and the two t/s columns all come from the same `summarize()` entry, with the column mapping and rounding above. Pair
ids repeat between the daytime and g3 files (for example `C-pair-enc-L6-r1`); the scripts prefix them with the session
label so they count as separate pairs. The chart marks one point per row and draws no curve across sessions or quants,
because the sessions differ (the post-reboot decode rate with direct I/O is about 10.1 t/s against about 8.1 t/s before
the reboot, so percentage gains differ partly by session).

Sessions: the Q6_K points come from the overnight campaign of 2026-12-06 to 2026-12-07 (`runs.jsonl`, `STATUS.md`). S1 is
the pre-reboot Q4_K_M session of 2026-12-07 (daytime 13:29 to 16:03 and the g3 continuation 16:07 to 16:33 MST). S2 is
the post-reboot session of 2026-12-07 (g4, 18:49 to 19:41 MST). S3 is the Q3_K_S session of 2026-12-08 from 00:12 MST, on
the same boot as S2. Q4_K_M and Q6_K are the official Qwen files; Q3_K_S is a third-party imatrix quant.

## Detailed chart

`docs/crossover_detail.png` plots the same 12 points as `figures/data/crossover.csv` (it reads that file) with more detail than the README chart: each point is labelled with its cgroup limit, session and pair count, the bars are the published bootstrap 95 percent CIs, the grey band is the A/A noise floor (the same arm run against itself: Q4_K_M at 8 GiB, n=4, +0.3 percent, interval -2.9 to +3.0, read from `analysis/summary_c_combinedq3-interim-0405.json`), and one note marks the outlier (Q3_K_S at 8 GiB: one pair at +700.0 percent, the other four between +220.6 and +266.7 percent; the median is +253.4 and the CI upper end is that single pair; the pair values come from `runs_c.jsonl` through the bundled analysis code). A table under the chart lists every column of the CSV that matters (D1 with CI, pairs faster, D2, prompt, t/s). No line joins the points. Regenerate it, from the root of the tree that holds this folder, with:

    uvx --offline --python 3.12 --with matplotlib python evidence/crossover/docs/make_detail_chart.py

The script needs matplotlib only for drawing; the numbers on it come from the CSV and the bundle files.

## Result of the reproduction

Recomputing from the shipped run records gives all 12 rows and all 15 columns equal to `figures/data/crossover.csv` as
printed. The shipped `analysis/*.json` summaries also equal the CSV, and a fresh run of `merge_c_sessions.py` in a
temporary copy reproduces the numeric sections of the combined summary exactly. Checked on Python 3.9, 3.12 and 3.14.

## What was changed from the original files

The files are copies of the project machine's own tooling and records. Nothing was recomputed or edited by hand; only
the text rewrites below were applied to the copies, and the bundle manifest in the review package lists origin and bundle
checksums for every file.

| Rewrite | Where | Why |
|---|---|---|
| absolute home-directory paths (the Linux home prefix plus the account name) become `$HOME` | scripts, run records, logs, status documents | no account names or home directories |
| `/run/media/<user>/` becomes `/run/media/$USER/` | run records, logs, status documents | same |
| drive label of the second disk becomes `cold-storage` | scripts, run records, logs, status documents | generic name |
| the hard-coded default project directory under the home directory becomes `P = os.environ.get("XOVER_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` | `tool/xover.py`, `xover_c.py`, `merge_c_sessions.py` | the scripts run from wherever the bundle sits; set `XOVER_ROOT` to override |
| the hard-coded numeric user id in the cgroup path becomes `user-{os.getuid()}.slice/user@{os.getuid()}.service` | `tool/xover.py`, `xover_c.py` | user id of whoever runs it |
| the default project directory named in the script docstrings becomes `$XOVER_ROOT` | scripts | matches the default above |
| one nested-quote f-string in `merge_c_sessions.py` becomes an equivalent `%` format | `tool/merge_c_sessions.py` | the original needs Python 3.12 syntax; the rewrite runs on 3.9 and later with identical output |
| internal approval and ticket references removed, and the references to internal plan and backup file names | scripts, status documents, run records | no internal identifiers |
| wording: the names of the desktop session clients that pause the driver become "client session" / "a client" | `tool/xover.py`, `xover_c.py` | generic |
| the owner's name becomes "the operator" | scripts, status documents | generic |
| the list of running processes recorded when a game was detected becomes `GAME [process list removed]`; the name of the game becomes "a game" | `STATUS.md`, `analysis/summary.json`, `runs.jsonl` | the process list names unrelated software and paths |
| PCI bus address in parentheses after the GPU name becomes `(PCI address removed)` | the 208 `server.log` files that print it (the other 4 logs have no GPU line: the CPU-only smoke test and the 3 runs flagged invalid_parser) | hardware identifier beyond the model names |

The detection pattern `GAME_RE` in the scripts is unchanged. The scripts are the project machine's own tooling: they
expect its llama.cpp build, models and systemd user session, so only the analysis functions and `reproduce_csv.py` are meant to run
elsewhere. The raw logs are rewritten copies, not byte-identical files. text_head removed before publication; analysis uses token hashes only.
(Before removal, `text_head` held the first 120 characters of each generated answer. It appeared 421 times, in the `r1` and `r2`
answer objects of the 211 run records in the 5 jsonl files, with 5 distinct values, all continuations of the public docs excerpts
in the prompts.) The run records (`runs*.jsonl`) also keep the generic kernel device names of the disks (nvme0n1, nvme1n1, dm-0) and the temperature sensor labels (cpu, nvme0 to nvme4) as recorded; no drive model names or unique drive identifiers appear.

## What is not in the bundle

Per-run telemetry sampler files (about 27 MB), the watcher and start scripts that orchestrate the machine's sessions,
backup copies of the scripts, intermediate combined summaries from earlier in the session, drafts and the driver log are
not included. They are available on request.

## License

Same as the repository (Apache-2.0). The two prompt files are excerpts of the llama.cpp documentation (MIT).
