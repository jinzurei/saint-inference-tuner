# Saint Update 2 campaign and acceptance review

Reviewed on branch `campaign-plan-20261215-2239`, starting at `aa2911a`. This is a documentation-only review. No GPU work was run, no service was touched, and no checklist markers were changed.

## 37 Laplace campaign P1-P6

The phrase is not defined as six named configurations or measurements in the readable material searched: this worktree, `bench/kimi-prompts`, `SPLIT.md`, `UPDATE-2-NOTES.md`, the documentation and benchmark notes, and matching material under `/home/jin/saint-update2-20261210-1905`. The only campaign instruction in the phase prompt is: “37. Laplace proxy campaign P1-P6, only with Jin's go-ahead, daytime. L. (item 30)”. `SPLIT.md` only schedules “37 Laplace campaign P1-P6 + update 2 graph bar”. Neither defines P1, P2, P3, P4, P5, or P6. No retained run is identified by those P labels.

Related, separately named evidence does exist:

- The graph-v1 base and Update 1 configurations have retained results under `bench/graph-baseline-*` and `bench/graph-fair-update1-20261210-p3/`.
- `bench/graph-update2-20261211-p14/RESULT.md` has the Update 2 no-draft result, 39.74 decode and 469.6 long-prefill tokens per second. Its `ngram-mod` candidate measured 34.2 and 450.0, with differing outputs across repetitions, so it was disqualified.
- Phase 4 in `UPDATE-2-NOTES.md` records one repetition of `ngram-mod` on b12977, 35.8 decode and 388.6 long-prefill tokens per second, with identity on the six prompts in that run. One repetition is not enough to establish a graph bar.
- P21, P25-P27, the looped-model A/B, and the KIDENT/EQWIDTH checks are separate historical runs. They are not P1-P6 results.

### Proposed six-measurement completion plan

This is a proposal, not a recovered definition or an approved schedule. Use the existing graph-v1 six prompts, greedy settings, 256 output tokens, and three repetitions. Use only the stock Qwen4 Q4_K_M target and existing llama.cpp builds. A candidate qualifies for the Update 2 graph only if it is repeatable, matches the required reference token IDs, and provides the required measured improvement. Do not infer success from the previous single-repetition run.

| Proposed run | Measurement | Evidence status |
|---|---|---|
| P1 | Base reference: stock b12977, Q4_K_M, `--n-cpu-moe 22`, `-ngl 99`, flash attention on, cache RAM zero. | Existing graph-v1 reference; rerun only if a fresh same-window anchor is needed. |
| P2 | Update 1 control: existing crossover build, expert cache, direct I/O off. | Existing same-family control evidence. |
| P3 | Update 1 treatment: same crossover setup with direct I/O on. | Existing fair-layout evidence; direct I/O did not show a clear paired win in its separate A/B. |
| P4 | Update 2 no-draft control: crossover build, 3072 MiB expert cache, direct I/O off. | Existing P14 result, 39.74 decode and 469.6 prompt; identity matched the recorded Update 1 control. It does not establish a K>0 or stacked gain. |
| P5 | Repeat `ngram-mod` on the stock b12977 build and Q4_K_M target under graph-v1, three repetitions, with token IDs recorded per prompt. | Needed. The single-repetition Phase 4 result is exploratory; the P14 crossover-build result failed repeatability and was slower. |
| P6 | Re-measure the best P5 candidate in a clean same-window comparison against the applicable base and Update 1 reference, using the same graph-v1 protocol. | Needed only if P5 passes identity and repeatability. If no candidate passes, the honest result is that this campaign produced no qualifying Update 2 bar. |

This six-step proposal only closes the evidence gap if P5 and P6 actually pass. It does not predict or promise a result. The campaign requires Jin's approval and a daytime GPU window, as the existing prompt states.

## Remaining acceptance evidence

“More work without Jin” below distinguishes CPU/document work from a new GPU run, a real Windows/macOS check, or an acceptance decision. No checklist status is changed by this report.

### 22. saint-spec identity

**Evidence:** P18 matched K=0 to stock no-draft for 256 tokens on code, prose, and long with `--ignore-eos`. EQWIDTH later found fixed K=3 and K=7 parity against stock speculative decoding at the matching widths for all 256 tokens. The earlier P26 K=3 prose comparison stopped at EOS after token 214, so that earlier run alone was not a full-length match. KIDENT shows stock n-max 7 itself diverges from no-draft on all three prompts.

**Without Jin:** Existing evidence can be reviewed and described on Linux. New live identity or speed evidence needs a permitted GPU run; whether the bounded criterion is accepted needs Jin.

**Quality:** Good evidence for the narrow tested parity claims, insufficient for general K>0 or adaptive no-draft identity. No speedup is established.

### 23. Per-step K choice

**Evidence:** Fixed-width K=3 and K=7 matched stock speculative output for the tested prompts under equal widths. No-draft identity at K>0 is not established, and no speedup is claimed. The feature remains off by default.

**Without Jin:** CPU-side evidence review is possible. Any additional live comparison needs a GPU window, and acceptance needs Jin to choose the bounded or stronger criterion.

**Quality:** Technically useful parity evidence, but not proof of no-draft identity or a performance win.

### 24. Live early stop

**Evidence:** The equal-width checks establish parity against stock speculative output for the tested K=3 and K=7 cases, not against no-draft. KIDENT independently shows stock n-max 7 can differ from no-draft.

**Without Jin:** Documentation and code review are possible. Further live validation requires a GPU run; the acceptance boundary remains Jin's decision.

**Quality:** Narrow parity evidence only. It does not establish general identity, safe adaptive behavior, or a speed benefit.

### 25. Per-step drafter mixing

**Evidence:** The notes explicitly defer this to Update 3 because the tested drafting was only beneficial on one workload and changed output.

**Without Jin:** No Update 2 implementation work is appropriate. This is explicitly out of current scope.

**Quality:** Correctly deferred, not an Update 2 acceptance result. Do not claim completion.

### 26. Upstream per-request patch

**Evidence:** The patch was kept local and not built or published. The notes explicitly defer it to Update 3.

**Without Jin:** No Update 2 work should be done; do not build, publish, or start Update 3.

**Quality:** Correctly deferred, not built or validated as a product change.

### 31. Self-drafting from fewer passes

**Evidence:** The notes say the runtime reads the loop-pass count once per process, so per-request switching needs a runtime change. The design is not live-testable in the current runtime and is deferred to Update 3.

**Without Jin:** Further prose/design review is possible, but implementation and GPU validation are outside this Update 2 review and explicitly deferred.

**Quality:** The limitation is accurately documented. There is no runtime result or measured benefit.

### 32. Cliff early warning

**Evidence:** The report-only replay on real logs found 2 early warnings, 0 late, 78 missed, and 0 false alarms across 80 episodes. Against amber, the rule led in 20 of 44 comparable episodes, tied in 24, and never led less. Raw logs lacked fields expected by the normalizer, so the derived replay is the meaningful but mixed evidence.

**Without Jin:** Offline replay and CPU analysis can be done on Linux. The keep/revise/drop decision needs Jin. Live sampling relies on Linux zram data; Windows and macOS results were simulated only.

**Quality:** Mixed and weak as an early-warning acceptance result: 78 of 80 episodes were missed. The report-only implementation is tested, but the measured utility does not support a strong effectiveness claim.

### 33. Looped-model storage A/B

**Evidence:** The clean four-pair run used stock Inkling-2-Mini and matched token IDs on all six prompts. Median paired changes were +0.3% decode and +0.8% prompt, with broad 95% intervals spanning both directions. The verdict is inconclusive. An earlier 22 CPU-expert attempt stopped below its RAM guard and is not valid paired evidence.

**Without Jin:** The result can be reviewed on Linux. Another controlled GPU comparison requires Jin's go-ahead and a resource-safe window; it is not justified as an unapproved rerun.

**Quality:** Careful protocol and output-identity evidence, but no performance difference has been established.

### Speed ladder

**Evidence:** The ladder implementation, text/JSON output, estimates, support gates, and regression tests are present. `bench/ladder_live/FIXES-P12.md` records the seven previously reported defects and their fixes. Measurements remain machine/model-specific; the Update 2 lossless K>0 or stacked graph result is still missing. Windows and macOS behavior is simulated, not validated on those systems.

**Without Jin:** CPU review and Linux-only unit checks are possible. New live measurements need GPU availability and the required approval; real Windows/macOS validation needs those machines.

**Quality:** Good implementation and regression evidence. The measured coverage is partial, and there is no verified general speedup or completed cross-platform validation.

### 40. Multi-engine adapters

**Evidence:** Adapter specs and command builders exist for llama.cpp, Basalt, vLLM, SGLang, and qwengine. Tests cover support gates, output labels, and simulated OS behavior. This does not prove each engine builds, loads a target model, or performs as estimated on this hardware.

**Without Jin:** CPU-level advice and existing tests can be examined on Linux without installs. Live engine validation requires an already available compatible engine and a GPU window; real Windows/macOS checks need those machines.

**Quality:** Adapter and advice behavior is covered in code, but hardware claims and some platform claims remain unverified. No engine speed claim is warranted from the adapter tests.

### 41. Engine recommender

**Evidence:** The estimate table includes prompt/decode estimates, ranges, basis, memory fit, output-change labeling, restart information, and timing plans. The retained live run records unavailable or unsupported candidate engines; simulated OS tests do not count as real-platform evidence.

**Without Jin:** CPU review of estimates and report rendering is possible. Fresh measured estimates need installed compatible engines and a GPU run; cross-platform confirmation needs Windows/macOS machines.

**Quality:** The recommendation and estimate mechanics are implemented, but estimates must not be presented as measurements. Coverage of additional live engines and real platform validation is incomplete.

### Engine catalog

**Evidence:** The advice-only catalog has text/JSON rendering, a CLI `engine-catalog` command, and a read-only web route at `/api/engine-catalog`. Tests cover catalog content and labels. Entries are not evidence that an engine ran or won on this machine; OS behavior was simulated.

**Without Jin:** The existing CLI/web behavior can be checked with CPU-only tests. Real-platform checks need Windows/macOS machines; live engine-performance checks need compatible installs and GPU runs.

**Quality:** Good catalog presentation and advice-only boundaries. Not a benchmark, and cross-platform or engine-performance claims remain unproven.

### Graph bar: Update 2

**Evidence:** The retained no-draft result is 39.74 decode and 469.6 long-prefill tokens per second, and matches the recorded control output. It does not meet the stated criterion for a qualifying K>0 or stacked Update 2 speedup. The P14 `ngram-mod` candidate was slower and non-repeatable. Faster cross-engine and NVFP4 results are output-changing and cannot be substituted for a lossless bar.

**Without Jin:** The existing evidence can be analyzed on Linux. A new qualifying measurement requires an approved GPU window; no result should be inferred from estimates or output-changing rows.

**Quality:** Graph protocol and historical measurements are substantial, but the Update 2 acceptance bar remains unmet.

### 35. Adapter for fawn's engine

**Evidence:** `BUCKWELL-LIVE-20261215-2024.md` records the adapter-produced argv running against the stock-base NVFP4 pack and returning token IDs `4 5 6` from `1 2 3`. The appended `--max-new 3` is labeled as changing output. This proves a bounded adapter-path smoke, not speed or output identity.

**Without Jin:** The existing evidence can be reviewed without a GPU. The checklist acceptance decision belongs to Jin; any broader engine claim would need additional validation.

**Quality:** Useful bounded execution evidence, honestly scoped. It does not establish performance or identity.

### 37. Laplace campaign P1-P6

**Evidence:** No six-part definition or P1-P6 result set was found. The related graph, spec, race, and identity runs listed above are separately named historical work, not campaign labels.

**Without Jin:** The proposal and evidence inventory can be prepared on Linux. The campaign itself is explicitly approval-gated and requires a daytime GPU window.

**Quality:** Undefined acceptance scope and no campaign completion evidence. The six-run matrix above is a proposed definition only, not a result or approval.

### 39. DM draft to fawn

**Evidence:** The notes make this post-release work and say Jin drafts/sends it.

**Without Jin:** No. Wait for release and Jin's action.

**Quality:** Correctly gated and not due before release.

### Roadmap not built

**Evidence:** The notes describe a future opt-in GPU optimization layer, audited weight-level tuning, disk prefix snapshots, bandwidth pooling, and ternary kernels as planned, not built. They are not Update 2 acceptance evidence.

**Without Jin:** A documentation-level discussion is possible, but implementation is out of this task and would require separate scope and decisions. No weight-editing proposal is included here.

**Quality:** Honest future roadmap status. These items must not be represented as delivered Update 2 functionality.

### P21 GPU window 21

**Evidence:** The historical window recorded a same-window Update 1 control at 37.22 decode and 472.0 prompt tokens per second. DFlash2 n-max 8 was slower and changed output. The q8_0 KV plus 4096 cache configuration crashed during the run. The window is complete, but produced no qualifying lossless Update 2 bar.

**Without Jin:** The retained logs can be reviewed offline. No rerun is necessary to describe this completed historical window; a new GPU experiment would need approval.

**Quality:** Useful, bounded negative evidence. It does not satisfy the graph bar and should remain historical rather than be treated as unfinished P21 work.

### 44. Update 1 commands on Windows and macOS

**Evidence:** Platform-specific command paths and simulated tests cover Linux, Windows, macOS, and unknown OS cases. The tests explicitly simulate platforms; no real Windows or macOS run is recorded.

**Without Jin:** More simulated/Linux-side review is possible. Real-machine validation requires Windows and macOS systems.

**Quality:** Good simulated coverage, no basis for claiming the commands were tested on real Windows or macOS.

### 44b. Apply and rollback persistence on Windows and macOS

**Evidence:** Portable apply/rollback state, approval, logging, and restore paths have simulated test coverage. Actual Windows/macOS persistence and rollback have not been tested on those systems.

**Without Jin:** Linux-side code/test review is possible. Acceptance of platform behavior requires real Windows and macOS machines.

**Quality:** The code path is tested in simulation only. Cross-platform persistence remains unverified.

## Concrete GPU runs available on this machine

No GPU was queried or used for this review, so current GPU availability is unknown. The following are concrete candidates for a separately approved, daytime window when the GPU is genuinely free. Do not stop or interfere with production services to create a window. The runners that check for a busy GPU should be allowed to refuse rather than bypassed.

1. **Repeat the lossless candidate sweep:** stock target `/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf`, stock MTP draft `/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, existing b12977 engine `/home/jin/llama.cpp/opt/llama-b12977/llama-server`, and its runtime libraries under `/home/jin/llama.cpp/opt/`. `bench/spec_sweep/run_spec_sweep.sh` is the existing exploratory runner and uses one repetition. A candidate must then be measured with the full graph-v1 protocol before any graph claim. In particular, repeat `ngram-mod`; the historical single-repetition identity result is not sufficient.
2. **Qualify a passing graph candidate:** use the same Q4_K_M file and b12977 executable above, plus the existing crossover executable `/home/jin/models/qwen4/direct-io-crossover/llama.cpp-src/bld/bin/llama-server` only for the Update 1 comparison where its flags apply. Collect all six prompt token IDs and three repetitions for base, Update 1, and the candidate. Keep the Update 2 bar open if no candidate passes identity, repeatability, and the required performance comparison.
3. **Optional item 33 follow-up:** stock looped model `/home/jin/models/inkling2-mini-20261210-1905/Inkling-2-Mini-IQ4_NL.gguf`, existing b12977 executable, and `bench/ab_step33/run_ab.py`. The runner uses a guarded paired comparison and does not stop services. A repeat is only justified if Jin approves it; the existing four-pair evidence remains inconclusive.
4. **Optional characterization, not a graph-bar candidate:** stock NVFP4 GGUF `/home/jin/models/qwen4-nvfp4-stock/Qwen4-35B-A3B-NVFP4-Q8.gguf`, its stock table `/home/jin/models/qwen4-nvfp4-stock/Qwen4-35B-A3B-ngram-table-Q8_0.gguf`, existing b12977 executable, and the `nvfp4-ncm12` or `nvfp4-dflash2-ncm18` configurations in `bench/saint-race/run_race.sh`. These configurations change output relative to the Q4_K_M reference; any result must be labeled **changes output** and cannot fill the lossless graph bar. The stock DFlash2 file, if needed, is `/home/jin/models/qwen4/saint-addons-2026-12-05/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`.

All paths above are existing stock model files or existing engine binaries observed during this review. These are run candidates only. No GPU work, speedup, or new measurement is claimed here.
