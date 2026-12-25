# CLIFF-LATE-LIVE-20261217 and WORDING-PASS-20261217

## Live run for the 3 late memory-pressure episodes

The 3 late episodes on the archived 80 are heavy_5_cr8192 @10, @12 and @19 (crexp). @10 and @19 are the U request right after a P_probe that was answered from the cache; @12 is a U request whose prompt grew (412 to 683 tokens) while memory pressure was rising.

GPU plan: no game was running. The Inkling Strata engine (PID 1369246) was stopped with SIGTERM. Its parent server (PID 1369216) stayed up and kept port 18081, answering /v1/models with an empty list.

Attempt 1, non-Qwen test subject: Inkling-2-Mini IQ4_NL GGUF on llama-server b12977, same heavy cr8192 protocol, sampler 0.25 s, one scope with MemoryMax=10G. Folder cliff-live-late-20261217-011416. The model loaded, but the 18 GB model file is counted in the 10G scope, so it ran slowly while pages were read back in: first prompt 400 s at 39 tok/s, U requests 40 to 150 s. The client hit its 1000 s timeout after 6 requests. The server ignored SIGINT while in disk wait, so reps 2 and 3 met the old server on port 18181 and got HTTP 503. Data unusable. The server was then stopped with SIGINT.

Attempt 2, qwen4 as the measured test subject only (not a coder): folder cliff-live-late-qwen4-20261217-013249, sampler 0.25 s, MemoryMax=10G. Two full sessions, 146 records, 0 errors, finished 02:03. 10 episodes: in each session @10 (U after the first probe) and P_probe @36, @54, @63, @72. The memory detector warned early on @10 in both sessions and missed the 4 probe episodes in each. @12 and @19 were not episodes here (ratios 1.48 and 1.28 in session 1, 1.80 and 1.02 in session 2).

## Leading signal search

Sampler at 0.25 s (archived cr8192 run and this live run): memory PSI, IO PSI, zram, swap and MemAvailable changes over 2 to 60 s before each request overlap between episode and non-episode requests (for example archived PSI memory some over 5 s: episodes median 1.12, non-episodes median 0.94).

Candidates and their counts:
- Repeat-probe rule (a repeated long prompt whose previous run was slow relative to the previous request): catches probe episodes, but on archived cr8192 at threshold 1.5 it has 11 hits and 5 false alarms, and on the live run 8 hits and 2 false alarms. On the 80 it adds nothing new. Rejected for false alarms.
- Prompt growth with prompt-speed recovery (targets @12): at growth 1.5 and recovery 1.2, 18 false alarms in crexp heavy, 13 in tonight cr0, 12 in archived cr8192, 6 in the live run. Rejected.
- Earlier rejects still stand: server swap-in, major faults, prompt speed collapse.

Result: no signal that leads these episodes with low false alarms was found. No detector change was built. Coverage stays 77 of 80 early, 3 late, 1 false alarm (1dcf89b).

## Wording pass

Branch wording-pass-20261217-020445. 31 commands had no shared why/pros/cons block: run, once, check, report, rotate-logs, apply, rollback, gguf-audit, weight-audit, weight-tune, snapshot, bench-engines, export-results, ab33-replay, start, ui, tune, basalt, os, memtruth, identity, profile-store, specdecode, spec-run, restart-manager, metrics-source, buckwell, engine-recommender, launch-snippets, cli-ui, describe. They now append "Why it helps", "Pros", "Cons", the detected OS, Linux/Windows/macOS differences, and "Add --technical for the technical detail."; --technical prints the technical detail. Each of them now accepts --technical. JSON output and describe stdout stay unchanged. Unavailable or refused runs (for example tune basalt) get the explanation too. The expert menu shows the same block for those entries and their menu aliases. cache-miss-warning and cliff-sampler already print their own block and are unchanged. Existing commands keep their existing explanation.

Inkling drafted one-line explanations for these commands, but they were generic and partly wrong (for example apply "can change the engine setting" as a pro), so the texts were written by hand. Draft saved in inkling-wording-020507/.

Test expectations changed: three tests pin exact flag lists (test_apply no-flag prompt, test_cli identity flags, test_cli metrics-source flags, test_launch_snippets flags) and now allow --technical.
