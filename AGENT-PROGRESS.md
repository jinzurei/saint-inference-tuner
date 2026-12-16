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

## Step 5: Add rationale to every LAY entry

Done:
- Added lay-speech `why` and `technical` explanations for all 95 entries in `src/saint_observer/hints.py`, retaining the existing `what`, `pros`, `cons`, and `who` text.
- Technical explanations label speed effects that are not measured on this machine. `lay_problems()` now validates the new fields, and `lay_lines()` renders them.
- Added tests that check every entry for rationale, technical explanation, pros, and cons, plus incomplete-field detection. Updated three existing schema assertions for the expanded LAY record.
- No CLI menu code or README content changed.

Validation:
- Focused run: 446 passed across the LAY, ladder, recommender, findings, bandwidth, web UI and related consumer tests.
- `git diff --check` passed; verified all 95 table keys have matching rationale data and no `lay_problems()`.
- Retained scratch paths recorded in `.scratch-temp-paths.log`:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-8w39lo5j`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-provider-_vwsjf2q`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-unknown-sbp2ux83`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-wwgkcxwt`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-provider-dielud_l`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-explanations-20261216-0755/saint-web-cliff-unknown-v8dcn3gh`

Next: commit these changes locally; do not push or merge.
## CLI technical-detail dropdown (2026-12-16)

- Added optional technical rendering to speed-ladder output while keeping the existing lay text, pros, and cons visible by default. Missing optional technical strings render as `technical detail is not written yet`.
- Added the numbered `Technical detail dropdown` to the engine-recommender CLI UI and a `saint-tuner cli-ui --technical` path that shows optional detail inline.
- Focused tests: `tests/test_speed_ladder.py` and `tests/test_cli_ui.py`; 140 passed. `git diff --check` passed.
- Kept test directory and output log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-technical-menu-20261216-0755/verification-technical-menu-20261216-0756-4c72/` and `pytest.log`. An earlier focused run also used `pytest-technical-menu-20261216-0754-a91c/`.
- No LAY table strings were changed. No scratch or test directories were deleted.
- Next: review status, commit locally on `copilot-technical-menu-20261216-0755`; do not merge or push.

## Web plan lay and technical detail (2026-12-16)

Done:
- Preserved optional `why` and `technical` LAY fields through guided-plan action construction, including engine, evidence, and auto-fit rows.
- The web plan displays available `why` text inline by default, keeps the existing "Why this step?" dropdown and its pros/cons, and adds a collapsed "Technical detail" disclosure. Missing technical text displays `technical detail is not written yet`.
- Added focused coverage for plan data and markup, optional LAY field propagation, and absent technical fields. No speed numbers were added; README was not changed.

Validation:
- `PYTHONPATH=src TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801 /home/jin/saint-update2-20261210-1905/venv/bin/python -m unittest discover -s tests -p 'test_web_ui.py'`: 30 tests passed.
- `git diff --check` passed.
- Kept scratch folders from both focused runs, logged in `.scratch-temp-paths.log`:
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-01lccz4x`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-60lw_gry`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-34z09dse`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-tufhsqd9`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-cqx5pjof`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-2lpru9zy`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-provider-8g3bhhw1`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-unknown-eozxpwae`
  - `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-web-technical-20261216-0801/saint-web-cliff-qs2kxk91`

Delivery: local-only commit on `copilot-web-technical-20261216-0801`; no push or merge.

## Engine adapters, recommender, catalog and speed ladder (2026-12-16)

JIN DELETE-NOTHING RULE, repeat word for word and obey: nothing under the project directories and nothing derived from measurements is ever deleted, and self-created scratch is not deleted either. Leave it in place and let /tmp reap itself on reboot. The rule stays absolute with zero cleanup actions. Also forbid rm, rm -rf, rmdir, unlink, os.remove, shutil.rmtree, git clean, git rm, and any remove-if-exists guard, even on empty self-created folders. Always create a fresh uniquely named directory instead. Never write to /tmp. Use the TMPDIR named in this brief. No sudo. Do not push. Do not stop llm-swap-proxy or any production service. Do not restart Hermes. Do not enable any model service on boot. Keep test temp folders and log their paths. Do not change README line 7. Stock weights only by default. Do not start Update 3 or Update 4. Do not use OpenCode. Do not use git commit --amend, and do not open an editor for a commit. Commit with -m. Do not merge. Do not push.

Done:
- `engine-catalog` existed and ran successfully on the detected Linux host. It prints its semi-trusted research catalog (20 general-purpose and 15 specialized/per-model entries), feature-by-feature Linux/Windows/macOS notes, and makes no engine changes. Catalog rows and author-reported performance claims are notes, not Saint measurements; no new speed numbers were created.
- The engine recommender and speed ladder were available only through the interactive `cli-ui` expert menu, not as direct commands. Added `saint-tuner engine-recommender GGUF [--json] [--technical]`: it reads the GGUF metadata, probes hardware and installed adapter availability read-only, applies support/OS gates, and prints the speed ladder. Default text includes plain-language why/pros/cons and omits optional technical detail; `--technical` reveals it. Added command help, OS usage-error notes, describe-manifest flags and exit codes, and CLI-to-expert-menu coverage.
- Corrected the current-ladder lay text so an absent timing input is not described as an actual measurement. An end-to-end CLI smoke run with a retained tiny GGUF completed successfully and reported no estimate rather than inventing speed data. The command only detects adapters; it does not start them, install software, or run the speed bar.
- Unknown-OS behavior was tested: the exact required sentence is printed, CUDA-only engines are withheld, and Linux/Windows/macOS differences remain explained. A compatible llama.cpp row remains available without GPU-specific support.

Validation:
- Focused engine, recommender, catalog, OS-note, speed-ladder, CLI, CLI UI, and menu coverage: 242 passed, 217 subtests passed.
- `git diff --check` passed.
- The actual `engine-catalog` output is in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/engine-catalog.log`.
- The actual `engine-recommender` output is in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/engine-recommender-post-fix.log`; the retained fixture is `smoke-model-1797434172219829987.gguf` in the same folder.
- Final test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/verify-20261216-0815/focused-tests-complete.log`.
- Retained test temp roots: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-c1fsl2vk`, `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-zo4xtend`, `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-evbxvszv`, and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-catalog-20261216-0810/saint-tests-zeqtpzp5`.
- README line 7 was not changed. No services were started, stopped, or restarted; no model service was enabled; no speed bar was run.

Next: commit these scoped changes locally with the requested identity and message. Do not push or merge.

## Engine gaps follow-up (2026-12-16)

Branch: `copilot-engine-gaps-20261216-0826` (base `2f860c8`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826`

### Step 1: Inspect existing behavior

Done:
- Confirmed the branch and base commit. Preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- Read the engine specs, adapters, recommender/catalog interfaces, speed ladder, and focused tests.
- Found per-engine format/hardware `supports()` checks and launch-config builders for Basalt, vLLM, SGLang, qwengine, and llama.cpp; Buckwell currently has a separate launch path but is not in the shared engine registry.
- Found that the catalog is static and only gates Buckwell by OS; it does not accept a local model or machine facts to produce a tailored choice.
- Found that `speed_ladder.build_ladder()` currently creates a numeric stacked-upgrades row by multiplying separate factors, contrary to this task's requirement.
- No source files changed and no tests run yet.

Next: implement the common Buckwell adapter path, a model/hardware-aware advice-only catalog choice with OS gating, and a ladder containing separate current/upgrade/engine rows only. Add focused tests and a completion report; do not run the speed bar or claim new speed numbers.

### Step 2: Complete adapter, catalog, recommender and ladder behavior

Done:
- Added Buckwell to the common engine registry with a configured executable-path check, Basalt-compatible support checks, explicit-token command data, and no server endpoints.
- Added a reusable catalog advice-choice function. It uses adapter-checked engine rows, withholds choice on unknown OS, avoids unmeasured speed rankings, and keeps output-changing engines opt-in by default.
- Added optional local GGUF input to `engine-catalog`, plus `--recorded-results JSON` to `engine-recommender` for read-only current, upgrade, and engine results.
- Removed the ladder's synthetic stacked row and factor multiplication; each current/upgrade/engine result is a separate row.
- Added tests for all six named engine families, Buckwell path/support behavior, unknown OS gating, output-changing opt-in, local-model/hardware catalog advice, recorded ladder rows, and no synthetic stack.

Validation:
- Final focused set: 333 tests passed (engine adapters, Buckwell, recommender/catalog APIs and CLIs, OS gates, speed ladder, CLI manifest/menu coverage, guardrails, engine runner, stacker, web UI).
- `git diff --check` passed. `tests.test_cli_ui` was not included because the environment has no `pytest`; menu coverage and web UI tests passed.
- No speed bar, live engine, or generation benchmark was run; no new speed measurements or numbers were created.
- Retained test roots: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/saint-tests-arcu9xet`, `saint-tests-6nbc_kgm`, `saint-tests-vqfipe3k`, `saint-tests-h89pl602`, `saint-tests-pu7o4q50`, and `saint-tests-ly4wdf_i`; detailed nested paths and final output are in `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/verify-engine-gaps-20261216-0826-Rdt5Jr/final-verification.log`. Recorded-results fixture remains at `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-engine-gaps-20261216-0826/saint-tests-ly4wdf_i/saint-engine-records-08p21mnk/recorded-results.json`.

### Step 3: Report and local checkpoint

Done:
- Wrote `ENGINE-GAPS-20261216-0826.md` with the adapter coverage matrix, feature boundaries, validation result, and retained test paths.
- Preserved unrelated untracked `BRIEF.md` and `copilot.log`; README and all services remain untouched.
- Final `git diff --check` passed; final focused verification passed 333 tests.
- Local commit `d9358aa` (`Complete engine adapter and ladder gaps`) created on this branch with Jin's identity and the Copilot co-author trailer.
- The final worktree contains only the pre-existing untracked `BRIEF.md` and `copilot.log`; no push or merge was performed.

Task complete.

## LADDER-STACK-20261216-1024: Record-only stacked ladder row

Branch: `copilot-ladder-stack-20261216-1024`
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-stack-20261216-1024`

### Step 1: Inspect existing behavior

- Confirmed the branch is correct and the only pre-existing untracked paths are `BRIEF.md` and `copilot.log`; neither will be changed.
- The engine recommender's recorded-results loader currently accepts `measured_current`, `upgrades`, and `priors`; the ladder has no stacked row.
- The existing default upgrade data contains a combined ngram+MTP factor-based row. This is not a standalone upgrade and must be removed so combined speeds only enter through an explicit recorded stacked result.
- No source files changed and no tests run yet.

Next: add an explicit stacked-record input and an always-visible no-estimate fallback, then verify recorded basis, output-change propagation, memory fit, technical/JSON output, and OS notes.

### Step 2: Add record-only stacked behavior

- Added a stacked-row input requiring at least two known upgrade IDs, absolute prompt/decode values, and a recorded-run basis; cost-model bases are rejected.
- The default stacked row explicitly says "no estimate possible" and explains why separate factors are never multiplied. Output-changing recorded stacks remain hidden until `--include-output-changing`.
- Added recorded basis labeling, component-based changes-output propagation, stack memory verdicts, and lay/technical detail. The JSON result carries the same row and its technical text.
- Removed the old ngram+MTP cost-model factor row and its stale hints so the defaults no longer imply a combined speed.
- Added focused API/CLI tests for recorded and absent stacks, basis, output-change propagation, JSON technical detail, and unknown OS wording. Tests have not run yet.

### Step 3: Verification and report

- Focused ladder, recommender, catalog, engine, OS, CLI, hints, and guardrail pass: 259 tests passed. The added cost-model-basis rejection test was then validated with the ladder and recommender CLI rerun: 51 tests passed.
- `git diff --check` passed. No benchmark or engine was started and no GPU computation or setting change was performed.
- Retained logs: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-stack-20261216-1024/test-run-20261216-1040/focused-tests.log`, `test-run-20261216-1045/recommender-cli.log`, `test-run-20261216-1048/final-stack-tests.log`; all generated fixture paths remain under this TMPDIR and are printed in those logs.
- Wrote `LADDER-STACK-20261216-1024.md`.

Checkpoint:
- Commit `6895218e6b56321bd6b2882273e2aed2932790b5` (`Add record-only stacked ladder results`) is on `copilot-ladder-stack-20261216-1024`.
- Verified after commit: branch is correct; only pre-existing untracked `BRIEF.md` and `copilot.log` remain. No push or merge was performed.

## LADDER-RESTORE-20261216-1040: Restore recorded ngram-MTP upgrade

Branch: `copilot-ladder-restore-20261216-1040` (base `86710c7`)
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-restore-20261216-1040`

### Step 1: Inspect and restore

- Confirmed the branch and preserved the pre-existing untracked `BRIEF.md` and `copilot.log`.
- Compared commits `66988af` and `86710c7` and restored the exact recorded `ngram-mod-mtp-stack` factor row, including its changes-output gate, and the original plain-language/technical hint strings.
- Updated strict ladder row counts and output-changing ID expectations, and added coverage for defaults membership, hidden-by-default behavior, opt-in ladder rendering, recorded factor and plain-language text.
- The record-only separate stacked ladder row remains in place and has a test requiring its no-estimate fallback when no complete stacked run is supplied.
- No benchmark, engine, GPU, or model was run.

### Step 2: Focused verification and report

- Focused speed-ladder, engine-recommender API/CLI, hints, speed-evidence wording, wording, P24 lay, and live-ladder tests pass: **160 tests**.
- `git diff --check` passes. The separate no-estimate stacked row assertion remains unchanged.
- The first focused run exposed an assertion looking for the measured ratio in `why`; the restored historical hint places that number in `pros`. Corrected the test to check the original section, then reran the full focused set successfully.
- Full suite not run: this task forbids benchmark, engine, GPU, and model execution; the 164-file suite contains runtime-oriented tests beyond this change. Relevant ladder/recommender/hint/wording consumers were covered.
- Test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-restore-20261216-1040/verify-ladder-restore-final-20261216-1040/focused-tests.log`
- All created test fixtures and logs remain under the requested TMPDIR; exact fixture paths are listed in `LADDER-RESTORE-20261216-1040.md`. No cleanup was performed.

Wrote `LADDER-RESTORE-20261216-1040.md`. Next: review the final diff and commit locally on this branch only.

### Step 3: Local checkpoint

- Commit `d5b5013` (`Restore recorded ngram-MTP ladder upgrade`) was created on `copilot-ladder-restore-20261216-1040` with the requested identity and co-author trailer.
- The commit contains the restored row and text, focused tests, report, and this progress log. No push or merge was performed.
- Pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched. The external progress file is `/home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/copilot-ladder-restore-20261216-1040.md`.
