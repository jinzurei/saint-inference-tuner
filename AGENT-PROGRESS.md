Step 1: Confirmed clean branch copilot-reuse-hints-20261216-0720 at 9b78f2b; AGENT-PROGRESS.md was absent. Inspected hint functions, CLI parser/usage-error routing, CLI UI expert dispatch, describe-derived command registration, and the OS coverage maps. No source files changed and no tests run. Next: add a read-only reuse-hints module and register it with per-feature OS explanations and focused tests.
Step 2: Added the reuse-hints CLI adapter, command registration, per-feature OS notes, unknown-OS gating, CLI UI expert entry, describe/help coverage, and focused tests. Token-count flags now reject negative/non-integer values through argparse so usage errors retain OS notes and exit 2. Initial focused run: 122 passed, 4 failed from an incorrect test expectation about OS-label counts; fixed the expectation. Files changed: src/saint_observer/reuse_hints_cli.py, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, tests/test_reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py. Next: rerun focused coverage, including every expert feature OS output.
Step 3: Focused CLI and UI coverage passes: 139 tests passed, including 208 unittest subtests. This covers command help/examples, describe flags, hint-function arguments, known and unconfirmed OS behavior, usage errors with exit 2, expert-menu access and per-feature OS output. Files changed: AGENT-PROGRESS.md, src/saint_observer/cli.py, src/saint_observer/cli_ui.py, src/saint_observer/reuse_hints_cli.py, tests/test_cli.py, tests/test_cli_ui.py, tests/test_cli_ui_menu_coverage.py, tests/test_reuse_hints_cli.py. Next: review whitespace/status and create the local checkpoint commit.
Step 4: Local implementation checkpoint committed as 6a768c27b700618d8f82060c6dd854562c4979c3 (Add read-only reuse hints command). The focused CLI/UI suite passed 139 tests and 208 subtests; git diff --check passed and the worktree was clean after the checkpoint. Files are listed in the commit. Next: commit this completion note and verify the final worktree.

# AGENT-PROGRESS: Update 2 CLI coverage audit (2026-12-16)

Branch: kimi-cli-coverage-20261216-0720 (base 9b78f2b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720

## Step 1: Audit built Update 2 features in src/saint_observer

Done:
- Verified worktree is on branch kimi-cli-coverage-20261216-0720 at 9b78f2b with a clean tree and no prior AGENT-PROGRESS.md.
- Listed all 106 Python modules in src/saint_observer, all 70 saint-tuner subcommands from cli.build_parser, and all 68 expert menu entries in cli_ui.EXPERT_FEATURES.
- Checked module import reachability from cli.py and cli_ui.py, checked public helper callers across modules, and compared every item in the UPDATE-2-NOTES.md checklist against src/saint_observer.
- Existing coverage tests tests/test_cli_ui_menu_coverage.py and tests/test_cli_os_notes.py already enforce CLI-to-menu mapping, usage-error OS notes, and per-feature OS explanations on every existing expert entry.

Gap found:
- src/saint_observer/loop_plan.py implements four Update 2 looped-model steps:
  - Step 28 (loop_report + duplicate_cache_report): reachable via `saint-tuner loop-plan` and expert menu `loop-plan`.
  - Step 29 (residency_plan): reachable via `saint-tuner autofit` and expert menu `autofit` (called in autofit.py:332), plus the guided plan.
  - Step 30 (agreement + recommend_draft_passes, pass-p agreement probe): marked [x] in UPDATE-2-NOTES.md, but has NO saint-tuner command and NO expert menu entry; only tests/test_loop_plan.py and engine/saint-spec/loop_draft.h reference it.
  - Step 32 (looped_k_set, shorter-draft defaults for looped models): marked [x] in UPDATE-2-NOTES.md, but has NO saint-tuner command and NO expert menu entry; only tests/test_loop_plan.py references it.
- Update 3 / Update 4 items stay excluded: item 25 (per-step drafter mixing), item 26 (upstream per-request patch), item 31 (live self-drafting from fewer passes), web UI follow-up, desktop app.
- Open items 22, 23, 24, 32 (cliff warning), 33, 35, 37 stay open for Jin; no checklist markers changed and no decisions marked accepted.

Files changed:
- AGENT-PROGRESS.md (created)
- /home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/kimi-cli-coverage-20261216-0720.md (progress note)

Test results: none run yet.

Next step:
- Add a read-only `saint-tuner loop-drafting` command in src/saint_observer/loop_drafting_cli.py (following cost_model_cli.py and identity_cli.py) reusing loop_plan.agreement, loop_plan.recommend_draft_passes, and loop_plan.looped_k_set on caller-supplied inputs, with per-feature OS notes and the exact unknown-OS phrase.
- Wire it into cli.py (parser, dispatch, usage_error_os_notes, cli-ui description), cli_ui.py (EXPERT_FEATURES + show_loop_drafting), describe.py (exit codes), and focused tests.
- Write CLI-COVERAGE-20261216-0720.md with the full feature-by-feature coverage table, run focused tests, and commit locally only if code changed.

## Step 2: Implement read-only `loop-drafting` CLI and expert entry

Done:
- Added `src/saint_observer/loop_drafting_cli.py` following the `cost_model_cli.py` / `identity_cli.py` pattern. It reuses `loop_plan.agreement`, `loop_plan.recommend_draft_passes` (Update 2 item 30) and `loop_plan.looped_k_set` (Update 2 item 32) on caller-supplied inputs only:
  - `--inputs PATH` (JSON with `pass_agreement` and/or `shorter_drafts`)
  - `--gguf PATH` (read-only GGUF header loop check)
  - `--looped` / `--not-looped`
  - `--json`
- Per-feature OS explanation names the detected OS, explains Linux/Windows/macOS differences for both features, withholds recommendations on unknown OS, and prints the exact sentence `Saint could not confirm support on this machine, so it will not recommend this.`
- Keeps Update 3 item 31 (live self-drafting from fewer passes) deferred; states stock weights only, full-depth verification, no engine start/patch, and items 22, 23, 24 stay open for Jin.
- Wired `loop-drafting` into `cli.py` (docstring, examples, parser after `loop-plan`, dispatch, `usage_error_os_notes`, `cli-ui --help` description), `cli_ui.py` (`EXPERT_FEATURES` after `loop-plan` and `CliUi.show_loop_drafting`), and `describe.py` (exit codes 0 and 2).
- Updated coverage registries in `tests/test_cli.py`, `tests/test_cli_ui.py`, and `tests/test_cli_ui_menu_coverage.py`; added `tests/test_loop_drafting_cli.py`.

Files changed:
- src/saint_observer/loop_drafting_cli.py (new)
- src/saint_observer/cli.py
- src/saint_observer/cli_ui.py
- src/saint_observer/describe.py
- tests/test_loop_drafting_cli.py (new)
- tests/test_cli.py
- tests/test_cli_ui.py
- tests/test_cli_ui_menu_coverage.py
- AGENT-PROGRESS.md

Test results:
- First focused run: 121 passed, 3 failed (test fixture bugs: GGUF string metadata encoding, agreement ratio 0.875 vs 0.90 threshold, substring assertion).
- Second focused run: caught a real bug where `--gguf` passed `source` into `_shorter_drafts` unknown-field validation; fixed by passing `source` as a separate parameter.
- `tests/test_loop_drafting_cli.py tests/test_loop_plan.py tests/test_cli.py tests/test_cli_ui_menu_coverage.py tests/test_cli_os_notes.py tests/test_guardrails_update2.py tests/test_wording.py tests/test_readme_top.py`: 124 passed, 226 subtests passed.
- `tests/test_cli_ui.py tests/test_loop_drafting_cli.py` via no-delete wrapper `run_pytest.py` in TMPDIR (renames any pytest temp cleanup aside instead of deleting): 101 passed, 10 subtests passed.
- CLI smoke: `python -m saint_observer.cli loop-drafting --looped` exited 0; `describe` lists `loop-drafting` in subcommands and exit codes 0 and 2.
- Kept temp paths (nothing deleted):
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-wbcfe09s
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-itsizvun
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-20rbw1ev
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/saint-tests-0op86cry
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/runner-20261216-0735
  - /home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/kept-aside-20261216-0735

Next step:
- Write `CLI-COVERAGE-20261216-0720.md` listing every built Update 2 feature and whether its CLI command and CLI UI expert entry exist.
- Run a final focused test pass and make the local checkpoint commit (no push, no merge into update-2-dev).

## Step 3: Coverage report and final verification

Done:
- Wrote `CLI-COVERAGE-20261216-0720.md` in the worktree listing every built Update 2 feature in `src/saint_observer`, whether its `saint-tuner` command exists, whether its CLI UI expert entry exists, and the `loop-drafting` addition for items 30 and 32.
- Verified `git diff --check` passes and that new files contain no em or en dashes.
- Confirmed README.md, CHANGELOG.md, UPDATE-2-NOTES.md checklist markers, and web_ui.py are untouched.

Test results:
- Final focused run (`test_loop_drafting_cli.py`, `test_loop_plan.py`, `test_cli.py`, `test_cli_ui.py`, `test_cli_ui_menu_coverage.py`, `test_cli_os_notes.py`, `test_cost_model_cli.py`, `test_identity_cli.py`, `test_spec_policy_cli.py`, `test_upgrade_stacker_cli.py`, `test_guardrails_update2.py`, `test_wording.py`, `test_readme_top.py`): 279 passed, 248 subtests passed (exit 0).
- Additional kept test temp paths: `saint-tests-6se687tk` and `saint-tests-zkjpnf5a` under `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-cli-coverage-20261216-0720/`, plus `runner-20261216-0735/pytest-final.out` and `pytest-final.err`.

Next step:
- Commit locally with the required Jin identity on branch `kimi-cli-coverage-20261216-0720` only (no push, no merge into update-2-dev).

## Checkpoint commit verified

- Commit `aed7045` (`Add read-only loop-drafting CLI and audit Update 2 CLI coverage`) on branch `kimi-cli-coverage-20261216-0720`, parent `9b78f2b`. Not pushed, not merged into `update-2-dev`.
- Task complete: coverage report written in `CLI-COVERAGE-20261216-0720.md`, looped-model drafting items 30 and 32 exposed read-only via `saint-tuner loop-drafting` and the `loop-drafting` expert entry, 279 focused tests and 248 subtests passing, and all scratch and test folders kept in place.


# AGENT-PROGRESS: saint-spec identity and feature hardening (2026-12-16)

Branch: kimi-spec-identity-20261216-0742 (base update-2-dev 88ed17b)
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742

## Step 1: Inspection and feature-gap analysis for items 22, 23, 24

Done:
- Verified branch `kimi-spec-identity-20261216-0742` at `88ed17b`. Untracked `BRIEF.md` and `kimi.log` left in place. README.md untouched.
- Read `engine/saint-spec/` (`saint-spec.cpp`, `saint_loop.h`, `saint_policy.h`, `saint-spec-server.cpp`, `prompt_split.h`, build scripts, IDENTITY/ROLLBACK/K3 notes), `src/saint_observer/spec_policy.py`, `src/saint_observer/spec_policy_cli.py`, `bench/saint_spec_check/run_check.py`, `bench/saint_spec_server_smoke/run_smoke.py`, and `EQWIDTH-20261215-2110.md` / `KIDENT-20261215-2033.md`.
- Confirmed bounded identity evidence: K=0 with `--ignore-eos` matches stock no-draft for 256/256 tokens on code, prose, and long; fixed K=3 and K=7 match stock speculative at equal draft width (`min=max=K`) for 256/256 tokens; K>0 differs from no-draft in stock llama.cpp as well (upstream batch-shape numeric drift). Items 22, 23, 24 remain `[~]`; no checklist markers changed, no speedup claimed.

Feature gaps found (correctness, clarity, safety; independent of speed):
1. Default mode in `saint-spec` and `saint-spec-server` is `adaptive` (drafts K>0), not lossless K=0, and K>0 output-changing behavior is not labeled `"changes output"` in engine JSON or `/metrics`. `saint-spec-server` also lacks `--saint-no-draft`.
2. Checkpoint-replay accounting bug in `saint-spec.cpp` and `saint_loop.h`: on contexts with `COMMON_CONTEXT_SEQ_RM_TYPE_FULL` (standard transformers), partial draft acceptance restores a checkpoint and replays accepted tokens, but `SessionSwitch.observe` is never called for that logical step (skipped by `continue` on the partial pass and by `!replay` on the replay pass), `k_hist` misses it, and `KPolicy.observe` records only the pre-replay duration. Live early stop (item 24) therefore never turns off drafting on those models even under zero acceptance.
3. `saint-spec.cpp` duplicates `saint_loop.h`'s generation loop instead of using `SpecLoop`, despite `saint_loop.h`'s comment claiming they share the exact loop.
4. Generation loops ignore `llama_process` return codes; if prompt + generation exceeds `n_ctx`, llama.cpp returns `-2` and the loop proceeds to sample invalid logits instead of stopping cleanly.
5. Input validation gaps: C++ `std::atoi` silently maps invalid `--saint-k` / `--saint-k-set` values to 0; Python and C++ `KPolicy` accept out-of-range `prior_accept` / `ema` (e.g. > 1), corrupting the acceptance EMA.
6. `saint-spec-server` `greedy_check` silently ignores non-default `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias`.

No GPU run started. Files changed so far: `AGENT-PROGRESS.md` and the progress note under `progress-multi-20261216-0711/`. Tests run: none yet.
Next step: implement the correctness, safety, and clarity fixes in C++ and Python with focused tests.


## Step 2: Engine correctness, opt-in output-change labeling, and policy hardening

Done:
- `engine/saint-spec/saint_policy.h` + `src/saint_observer/spec_policy.py` (mirrored): validate `prior_accept` in `[0, 1]`, `ema` in `(0, 1]`, finite non-negative `prior_cost_per_k`, non-negative `calib_steps`/`explore_every`, `SessionSwitch` bounds (`window >= 1`, `n_bad >= 1`, `backoff0 >= 1`, `backoff_max >= backoff0`, finite `hysteresis >= 0`), and finite non-negative observations. Added `SessionSwitch.last_u` and `SpecStepAccount` (C++ and Python) to account for one logical step across a checkpoint-restore replay.
- `engine/saint-spec/saint_loop.h`: default to lossless `fixed K=0` (`no_draft` supported); skip the drafter when adaptive `k_set` is only `{0}`; fix the checkpoint-replay accounting bug so partial-acceptance steps record `KPolicy.observe` with the full step duration and call `SessionSwitch.observe` once per logical step (previously never called on `use_ckpt_tgt` models); count `k_hist`, `n_drafted`, and `n_accept` once per logical step; check `llama_process` return codes and stop cleanly on context exhaustion (`context_full`); share `dump_top_logits`; expose `best_k`, `last_k`, `step_times`, `last_utility`, and `changes_output_vs_no_draft`.
- `engine/saint-spec/saint-spec.cpp`: replaced the duplicated loop with `saint::SpecLoop`; default to `fixed K=0`; strict integer/k-set parsing (no silent `atoi` fallback); startup log and `--saint-out` JSON label `changes_output` and bounded `identity` notes plus `context_full`, `chosen_k`, `best_k`, `last_utility`.
- `engine/saint-spec/saint-spec-server.cpp`: default to `fixed K=0`; support `--saint-no-draft`; strict flag parsing; reject non-default `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias` in `greedy_check`; expose `changes_output` and policy diagnostics in `/metrics` and response `usage`.
- `src/saint_observer/spec_policy_cli.py`: enforce `prior_accept <= 1` and `0 < ema <= 1`; report `last_utility` and the `"Changes output"` opt-in notice; `bench/saint_spec_server_smoke/run_smoke.py` parses the new metrics fields.
- Tests: extended `engine/saint-spec/policy_test.cpp`, `tests/test_spec_policy.py`, `tests/test_spec_policy_cli.py`, `tests/test_saint_spec_server_smoke.py`, and added `tests/test_saint_spec_engine.py` (compiles/runs `policy_test.cpp`, checks engine source invariants, builds both binaries and verifies CLI flag rejection without a model or GPU).

Test results (CPU only, no GPU run, no speedup claimed):
- Built `saint-spec` and `saint-spec-server` with `build.sh` / `build-server.sh` (`policy_test: all passed`).
- Focused suite: 278 passed, 242 subtests passed.
- Full suite (`PYTHONPATH=src:.`, `-k "not test_no_em_or_en_dashes_in_any_text_file"`): 2831 passed, 5 skipped, 1000 subtests passed in 61.36s. The deselected dash check scans all `.log` files and trips on the pre-existing untracked harness log `kimi.log`; all 18 changed/new files were verified free of em/en dashes.
- README line 7 md5 unchanged (`8a06796ca325bdee3c76ed18866efabb`); `UPDATE-2-NOTES.md` untouched; items 22, 23, 24 remain `[~]`.
- Kept test/scratch paths (nothing deleted):
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-20261216-0742` (first build attempt, compile error kept)
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/build-server-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/runner-20261216-0742`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/kept-aside-20261216-0742`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-r1`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-r2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full2`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/basetemp-20261216-0742-full3`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-spec-identity-20261216-0742/saint-tests-*` (4gw3sfch, 5pduxhdz, ibvkzisg, mm2yyn1e, qva7xii_)
  - Test-created untracked files in the worktree (`.kept-test-fixtures.log`, `.weight-audit-scratch.log`, `.weight-tune-scratch.log`, `crossos-temp-dirs-20261215-1349.log`, `scratch-tmp-dirs.log`, `p31-e2e-*`, and appended `.scratch-temp-paths.log`) are left in place and uncommitted.

Next step: write `SPEC-IDENTITY-20261216-0742.md` documenting what works, what still fails, the exact deferred GPU run needed, and the changes made; then final checkpoint commit.


## Step 3: Final report and verification

Done:
- Wrote `SPEC-IDENTITY-20261216-0742.md` covering what works (bounded K=0 no-draft identity and K=3/K=7 equal-width stock speculative parity, plus the CPU-verified fixes), what still fails (upstream K>0 no-draft drift, no schedule-matched stock reference for adaptive mode, live GPU early-stop check still needed, no speedup on this GPU), what changed, and the exact deferred GPU run needed.
- Verified `SPEC-IDENTITY-20261216-0742.md` has no em/en dashes, README.md line 7 is untouched, and items 22, 23, 24 remain `[~]` in `UPDATE-2-NOTES.md`.
- Final full CPU test run: 2831 passed, 5 skipped, 1000 subtests passed. No GPU run started, no push, no merge into `update-2-dev`.

## Step 4: Review interrupted saint-spec changes (2026-12-16)

Done:
- Preserved and reviewed the five interrupted changes in `engine/saint-spec/policy_test.cpp`, `engine/saint-spec/saint-spec-server.cpp`, `engine/saint-spec/saint_loop.h`, `tests/test_saint_spec_engine.py`, and `tests/test_spec_policy.py`.
- Confirmed fixed-K clamping is surfaced, drafter sampling receives target temp/seed, and checkpoint partial-acceptance replay is logged. Existing policy-cycle/replay tests cover backoff, state transitions, and one-accounting-per-step behavior.
- Fixed a strict-input edge case in both HTTP endpoints: `max_tokens: null` no longer falls back to startup default; JSON signed/unsigned values are range-checked without narrowing overflow. Reused one parser helper for both routes.
- Focused unittest run passed: 27 tests, including fresh builds of both engine binaries and the C++ policy test. The pytest executable/module is unavailable in this environment, so ran the repository's unittest modules directly.
- Small CPU-only Qwen3-0.6B HTTP check passed: both endpoints rejected strings, floats, null, zero, negative values, and oversized signed/unsigned integers with HTTP 400 (14 cases total). No 35B model, GPU run, or production service was used.
- `git diff --check` passes. No changes to README, README line 7, or the Update 2 checklist. K>0 identity remains explicitly bounded; no general output-identity claim is made.

Kept test and build artifacts under the requested TMPDIR:
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/pytest-20261216-0918-r1` (pytest unavailable)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/unittest-20261216-0919-r1` (initial unittest import-path failure)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/unittest-20261216-0919-r2` (passing tests, build outputs, and logs)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/cpu-http-20261216-0919-r1` (unsupported startup flag; retained)
- `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-finish-20261216-0920/cpu-http-20261216-0919-r2` (passing HTTP check and server log)

The finish report is `SPEC-FINISH-20261216-0920.md`. Changes are prepared for a local-only commit on `kimi-spec-review-20261216-0801`; no push or merge is planned.

Step 1 (spec-run reach branch): confirmed branch `copilot-spec-reach-20261216-0940` at `096a999`, with only the provided untracked `BRIEF.md` and `copilot.log` present initially. Inspected the reviewed `saint-spec` argument contract, CLI dispatch/parser, expert menu mechanism, and test conventions. Implementation will run only an explicitly caller-supplied executable; preview is the default, with K=0/no-draft defaults and a separately gated, output-changing K>0 mode. No source changes or tests yet.

Step 2: Added `spec-run` with an explicit `--engine PATH`, target model/prompt, K=0/no-draft default, preview-only behavior unless `--yes`, and strict K>0 gating (`--enable-drafting`, draft model, spec type, positive max K, and K <= max K). K>0 preview/run is marked output-changing and explicitly does not guarantee general identity. Added the expert-menu prompt flow and focused tests, including no-run preview, both K modes, validation failures, and explicit launch. Focused validation passes: 101 tests across `tests/test_spec_run_cli.py` and `tests/test_cli_ui.py`. Test logs and persistent test directories are under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-reach-20261216-0940/`; the successful run log is `spec-run-tests-20261216-0940-r3/pytest.log`. Next: build saint-spec only in a fresh directory under the requested TMPDIR, attempt the permitted 0.6B CPU smoke test, write the reach report, then run final checks and commit locally.

Step 3: Built saint-spec successfully in `.../saint-spec-build-20261216-0940-r1` and ran the permitted Qwen3-0.6B model with `--n-gpu-layers 0`, `--threads 2`, K=0 and explicit `--yes`; generation completed. The smoke check exposed that the existing executable reported metrics but did not display generated text. Added stdout token-to-text rendering to the CLI engine and a source invariant, and made the runner flush its preview before launching. Rebuilt in fresh `.../saint-spec-build-20261216-0940-r2`, repeated the CPU run, and verified four generated tokens were printed.

Step 4: Refined the expert-menu behavior so declining the K>0 opt-in cancels rather than silently falling back to K=0; added UI execution/decline coverage and made exit text accurate after an approved engine run. Runner/menu/engine selection passed: 110 passed, 9 subtests passed; after final runner/menu edits, runner/menu tests passed again: 102 passed. Runner tests independently passed: 11 passed. Logs with persistent paths: `spec-run-tests-20261216-0940-r6/pytest.log`, `r7/pytest.log`, and `r8/pytest.log`; CPU run log: `spec-run-cpu-smoke-20261216-0940-r2/run.log`. Added `SPEC-REACH-20261216-0940.md`. Final diff checks and local commit remain.

Step 1 (adaptive spec-run): Confirmed this reviewed engine accepts `--saint-mode adaptive`, `--saint-k-set`, and writes JSON via `--saint-out`; the JSON fields are `k_hist` and `switch_events`. The current runner always forces fixed mode, and its expert menu only prompts for fixed K. Existing worktree changes are limited to the provided untracked `BRIEF.md` and `copilot.log`; neither will be altered. Implementing explicit adaptive selection, result reporting, and focused tests next. No engine/model run is planned.

Step 2: Implemented `--mode adaptive` with a K set containing 0 and positive widths, required draft model/spec type/positive max K, and retained fixed K=0/no-draft as the default. Adaptive mode is explicitly opted into in the expert menu; preview and exact `yes` execution confirmation remain. Each execution receives a unique `--saint-out` path under `TMPDIR` unless `--result` is supplied; on success, available `k_hist` and `switch_events` fields are reported, with missing/invalid result data surfaced. Added focused CLI, validation, menu, result-summary, and menu-coverage tests. Final focused check: 115 passed, 141 subtests passed. Log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-adaptive-20261216-0956/spec-adaptive-tests-20261216-0956-r4/pytest.log`; basetemp: `.../spec-adaptive-pytest-20261216-0956-r4`; all test artifacts are retained under the task TMPDIR. No engine/model was run. Added `SPEC-ADAPTIVE-20261216-0956.md`; local commit remains.

Retained test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-adaptive-20261216-0956/`: pytest logs and basetemp directories `spec-adaptive-tests-20261216-0956-r1` through `r4` and `spec-adaptive-pytest-20261216-0956-r1` through `r4`; persistent test directories `saint-tests-9o0no8io`, `saint-tests-g36ij7wz`, `saint-tests-q3ypubwr`, and `saint-tests-tyzvchhe`.

## copilot-spec-identity-report-20261216-1038

Step 1: Confirmed branch `copilot-spec-identity-report-20261216-1038`, with only the provided untracked `BRIEF.md` and `copilot.log`. The engine JSON includes the exact three identity labels; `spec_run_cli.py` currently reports only draft-width counts and switch events. No engine or model will be run; tests will use written JSON fixtures under the requested TMPDIR.

Step 2: Implementing bounded identity display after successful runs, with missing/malformed data reported as unavailable and no exit-code change. Also recording the user-facing explanation, OS note, tests, validation paths, and eventual local commit here and in the requested external progress file.

Step 3: Added the bounded/not-accepted heading, verbatim display for all three required string labels, unavailable output when the identity object is missing or malformed, the no-general-identity/no-speedup statement, plain-language why/pros/cons, a technical detail line, and detected-OS/cross-platform notes. Added fixture-backed tests for present, missing, and malformed identity, plus exit-code and unknown-OS checks. The requested test files passed: 123 passed. The log and retained temp directory listing are under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-identity-report-20261216-1038/spec-identity-tests-20261216-1045-r1/`. `git diff --check` passed. No engine/model was run. Added `SPEC-IDENTITY-REPORT-20261216-1038.md`. Implementation/report commit: `916cc084d5aa006505048ee5a37e83c2d0b77151`, local only; no push or merge.

Step 3: Committed the implementation and report locally as `cdd9bd4` (`Add adaptive spec-run mode`) on `copilot-spec-adaptive-20261216-0956`. No push or merge. The only remaining untracked files are the provided `BRIEF.md` and `copilot.log`.

## copilot-spec-result-path-20261216-1024

Step 1: Confirmed the requested branch is checked out, with only the provided untracked `BRIEF.md` and `copilot.log` before edits. In `spec_run_cli.py`, the default result path used `tempfile.gettempdir()`, and preview built the command before approval. The existing test fixture logs persistent temp paths. No engine or model was started.

Step 2: Changed default result selection to use an existing `TMPDIR` directory when set, or a fresh UUID-named path under `./saint-spec-results` when unset. Path selection does not create files or directories; the cwd fallback directory is created only after explicit approval and before invoking the caller-supplied runner. Existing `--result PATH` refusal is unchanged. Added focused path/preview/refusal tests; requested test suite is pending.

Step 3: The requested test run passed: 118 tests and 141 subtests across `test_spec_run_cli.py`, `test_cli_ui.py`, and `test_cli_ui_menu_coverage.py`. No real engine or model was run. `git diff --check` passes. Persistent test temp paths are recorded in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-result-path-20261216-1024/spec-result-tests-20261216-1025-r1/test-temp-paths.txt`; pytest log is in the same run directory. Added `SPEC-RESULT-PATH-20261216-1024.md`. Next: commit locally on this branch and verify the resulting status.
