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

## Hardware features audit and fixes (kimi-hardware-features-20261216-0801)

Done:
- Audited all nine hardware CLI features (`idle-hardware`, `igpu-check`, `npu-check`, `second-gpu`, `optane-snapshot`, `optane-experts`, `gpu-unlock`, `bandwidth-pool`, `cold-experts`, `ternary-kernel`). All are real read-only features; none is note-only.
- Ran every command before and after fixes and recorded exit codes (all 0 with valid inputs; `cold-experts` without `--model` exits 2).
- Ran `cold-experts` safely against the already configured `/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` (header-only parse, no GPU load, exit 0).
- Added lay (`what`) and `Technical:` explanations with `pros:`/`cons:` to `idle-hardware`, `igpu-check`, `npu-check`, `second-gpu`, `optane-snapshot`, `optane-experts`, and `ternary-kernel`, plus technical paragraphs to `bandwidth-pool` and `cold-experts`.
- Wired `gpu_unlock.render_lay_lines()` into the non-interactive flow and `cli_ui.show_gpu_unlock`, kept non-NVIDIA DRM GPUs visible when `nvidia-smi` fails, and made `plan()` refuse cleanly with zero NVIDIA GPUs. GPU unlock stays yes/no per GPU and per part (power limit, core clock, memory clock) with yes/no undo; no hardware was changed and no sudo was used.
- Passed the detected OS sensor into `bandwidth_pool.silicon_section()` from the CLI and CLI UI so Windows/macOS/unknown sensors never run the real Linux probe or recommend hardware tiers, while keeping the roofline planner working.
- Registered all nine hardware commands in `describe.py` exit codes 0 and 2, and `ternary-kernel` in exit code 1.
- Added `tests/test_hardware_features_cli.py` (11 tests, 63 subtests).
- Wrote `HARDWARE-FEATURES-20261216-0801.md`.

Test results:
- Baseline: 222 passed, 94 subtests passed.
- After fixes: 425 passed, 385 subtests passed; plus 69 passed, 151 subtests passed for web UI and measured bandwidth.
- Whole-tree wording checks flag only the live harness log `kimi.log`; excluding `kimi.log` they pass. `git diff --check` passes.

Kept temp paths (nothing deleted):
- `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/audit-20261216-0801-080159/` (runner, baseline/postfix outputs, `kept-aside/`)
- `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/saint-tests-{1x_v0m59,885go8h0,bo6zjhjw,ht71zvi8,j35ugii5,jknvgaxn,na15lk4h}`

Next step:
- Commit locally on branch `kimi-hardware-features-20261216-0801` (no push, no merge).

## Hardware feature behavior gaps (copilot-hardware-gaps-20261216-0826)

Completed:
- Worktree is on `copilot-hardware-gaps-20261216-0826` at `66788e0`; existing untracked `BRIEF.md` and `copilot.log` are preserved.
- Read `HARDWARE-FEATURES-20261216-0801.md` and inspected hardware CLI modules and tests.
- Found that GPU telemetry parsing discards an otherwise identified NVIDIA GPU if any queried field is unavailable, rather than retaining it with unknown per-part values.
- Found that injected Linux probe results can bypass OS confirmation in `bandwidth_pool.silicon_section`; idle-hardware and Optane reporting paths also need consistent support gates before probing or recommending.
- Next: make telemetry parsing tolerant but fail closed for recommendations, apply explicit feature gates to hardware probes/reports, add regression tests, then verify and commit locally.

## Step 2: Close telemetry, OS-gating, and rollback gaps

Done:
- `gpu_unlock.preflight()` retains NVIDIA GPUs when individual `nvidia-smi` values are unavailable, stores unknown readings as `None`, and computes headroom only from finite values.
- Power/core recommendations and plans fail closed on missing telemetry or non-finite requests. The interactive power update is withheld if the default required for undo is unknown.
- GPU-unlock apply and undo failures now surface actual returned diagnostic detail rather than assuming administrator permission was the cause. The interactive flow still asks yes/no per GPU and part and never changes memory clocks.
- Idle hardware, Optane snapshot/cold-expert detection, and bandwidth-pool silicon recommendations now require explicit Linux feature confirmation before probing or accepting injected probe results.
- Added focused regressions for partial telemetry, safe rollback availability, injected data on unknown/unsupported OS states, and actual apply/undo failure details.
- Wrote `HARDWARE-GAPS-20261216-0826.md`, covering all nine requested feature groups and separating behavior added here from behavior that already worked.

Verification:
- Final focused command covered the hardware modules and CLI/UI/OS/guardrail tests: 340 passed, 290 subtests passed.
- `git diff --check` passes. `README.md` has no diff; line 7 was not changed.
- No hardware settings or model files were changed; no privileged command or service operation was used.

Kept test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-hardware-gaps-20261216-0826/`:
- Parent test roots: `saint-tests-6ygpn4bf`, `saint-tests-ocahlyry`, `saint-tests-w94r8lpl`, `saint-tests-avtr5y_f`, `saint-tests-frqtiokb`.
- Logs: `hardware-tests-first.log`, `hardware-tests-second.log`, `hardware-tests-final.log`, `hardware-tests-final-2.log`, `hardware-tests-final-3.log`.

Completed: commit `beffe8a` (`Close hardware feature safety gaps`) is on `copilot-hardware-gaps-20261216-0826`, based on `66788e0`. The pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched; no push or merge was performed.

## Restart-manager approved draft-length restart path (2026-12-16)

In progress:
- Worktree is on `copilot-restart-feature-20261216-0835`, based on `103f7cd`. Preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- Confirmed `RestartManager` could restart only an in-memory handle that it had started, but `saint-tuner restart-manager` exposed only read-only rules; there was no CLI path to start and later approve a draft-length restart.
- Added opt-in `restart-manager --manage` mode. It requires `--approve-start`, a model, fresh run-directory path, non-8080 loopback port, and initial draft length; restarts are entered as `restart N` and confirmed interactively. Stopping is also confirmed. Default command stays report-only.
- Managed mode requires confirmed Linux ownership checks, binds only to `127.0.0.1`, rejects occupied ports before manager creation, and does not use systemd or llm-swap-proxy. It launches only the llama-server executable directly.
- Added tests for parser exposure, approved restart and stop flow, report-only default, missing approval, port 8080 and occupied port refusals, and unsupported OS. No model server was started for tests.

Verification:
- `tests/test_restart_manager.py`: 8 passed.
- `tests/test_restart_manager_cli.py`: 13 passed.
- `tests/test_cli.py`: 25 passed.
- `git diff --check` passes.
- `pytest` is unavailable in this Python environment, so targeted unittest modules were run directly. No production service or model was touched.

Kept test artifacts under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-feature-20261216-0835/`; each test-created directory and journal path was printed during execution. No scratch or test artifacts were deleted.

- Wrote `RESTART-FEATURE-20261216-0835.md` and `/home/jin/saint-update2-20261210-1905/progress-multi-20261216-0711/copilot-restart-feature-20261216-0835.md`.
- Final verification passed; the local commit is the final task action. No push or merge.

## CLI UI approved restart-menu path (2026-12-16)

In progress:
- Branch `copilot-restart-menu-20261216-0904`, based on `8414064`; preserved existing untracked `BRIEF.md` and `copilot.log`.
- The managed CLI path is implemented and previously live-checked; the expert-menu `restart-manager` entry is report-only and does not yet expose it.
- Add an explicit opt-in managed flow in the CLI UI with a final yes/no start approval and preserve report-only behavior when declined. Add focused UI tests and a completion report.
- No model server, production service, port 8080, GPU setting, or boot service has been touched.

Implementation update:
- Changed the expert-menu label to disclose the report-only default and approved managed option.
- `show_restart_manager` now reports first, requires an opt-in, gathers the model/loopback port/draft length/fresh run directory, and asks a final `[y/N]` before invoking the existing managed CLI. The managed CLI still performs approval for each draft-length restart and stop.
- Added UI tests for default report-only, fully approved start/restart/stop through a fake manager, and a final no that does not construct a manager.
- The default Python environment has no pytest module; continue with an isolated install under the specified TMPDIR or an equivalent focused test route. No server has been started.

Verification complete:
- Final focused suite: 27 passed, 139 subtests passed. The broader CLI UI/restart-manager/CLI regression suite: 143 passed, 211 subtests passed.
- `git diff --check` passes; README.md is unchanged.
- pytest and all test artifacts/logs remain under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-menu-20261216-0904/`; no server was started.
- Implementation and report are ready for a local commit on this branch only.

## CLI UI approved restart inputs (2026-12-16)

In progress:
- Branch `copilot-restart-inputs-20261216-0920`, based on `001054b`; preserved pre-existing untracked `BRIEF.md` and `copilot.log`.
- The existing menu allowed malformed port/draft inputs to appear in the final start-approval question. It also exposed neither a speculative type nor a draft model.
- Add pre-approval validation for port range, port 8080, occupied loopback ports, and non-negative integer draft lengths. Preserve report-only and final yes/no approvals.
- Add optional speculative type/draft model inputs, with `none` as the default. Draft-based speculative types require an explicit draft model.
- Add focused fake-manager tests, a completion report, local commit, and progress mirror. No server, production service, GPU/boot setting, or port 8080 will be touched.

Implementation and verification:
- The menu now refuses malformed/out-of-range/8080/occupied ports and invalid or negative draft lengths before the final start approval; port availability is rechecked by the managed CLI after approval.
- Added optional `--spec-type` and `--draft-model` prompts. Blank type means `none`; draft-based modes require an existing explicit draft model. Both are retained for approved draft-length restarts.
- Extended the managed CLI parser and process argv. The default CLI remains report-only and defaults speculative type to `none`.
- Final focused restart-menu/manager tests: 32 passed (`runner/final-focused-002.log`). CLI/UI/parser regression: 128 passed, 211 subtests passed (`runner/ui-cli-regression.log`). `git diff --check` passed.
- Retained pytest roots and logs under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/`; full paths are recorded in `RESTART-INPUTS-20261216-0920.md`. No server or service was started.
- Wrote `RESTART-INPUTS-20261216-0920.md`.
- Local commit: `5800717` (`Validate approved restart menu inputs`). No push or merge. Existing untracked `BRIEF.md` and `copilot.log` remain untouched.

## Managed restart acceptance metrics (2026-12-16)

Complete on branch `copilot-restart-metrics-20261216-0940`:
- Added managed `restart auto` acceptance resolution in priority order: live server Prometheus counters, that process's timing log, then the latest journaled rate. Newly observed rates are appended before restart approval and supersede older values.
- Used the existing K policy to choose the next draft length. A K change is labeled `changes output` and stays behind the existing yes/no approval; no available rate prints a manual `restart N` fallback without restarting.
- Preserved report-only default, speculative type `none` default, and process ownership checks.
- Wrote `RESTART-METRICS-20261216-0940.md`. Final checks: 27 restart-manager tests, 25 CLI parser/help tests, 3 menu-coverage tests, 10 restart-menu UI tests; `git diff --check` passed.
- All fake test data, logs, and temp directories remain under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-metrics-20261216-0940/`. No server, port 8080, production service, GPU setting, or boot service was touched.
- Implementation commit: `525e47d` (`Use managed metrics for automatic draft restarts`). No push or merge. Existing untracked `BRIEF.md` and `copilot.log` remain untouched.

## Live restart-auto CPU check (2026-12-16)

In progress on branch `copilot-restart-auto-live-20261216-0956`:
- The requested Qwen3-0.6B model and llama-server build 12977 are present. Port 8080 is owned by an existing local Python process; it was only inspected and will not be contacted or stopped. Candidate test ports 18192-18194 and 18200 were free when checked.
- Source review found that managed servers did not enable Prometheus metrics, and the managed CLI had no way to pass an explicit llama-server GPU-layer count. Added `--metrics` to initial and approved restart argv, and added optional `--gpu-layers N` forwarding (including restarts) so this CPU check can explicitly pass 0 without changing other users' defaults.
- Added focused assertions that metrics stay enabled and GPU layers 0 persist across a K restart; parser exposes the optional flag.
- Focused manager/CLI tests pass: 27 tests. The first live attempt started the requested server on 127.0.0.1:18192 with GPU layers 0, ran a 48-token CPU completion, but `ngram-simple` yielded no usable counters or timing acceptance line. The restart-auto fallback behaved as designed and did not ask for restart approval; the attempt was cleaned up only through the manager's approved quit flow. The managed journal shows PID 319272 stopped and no remaining 18192 listener.
- A second live attempt used the same stock Qwen3-0.6B GGUF as the `draft-simple` model with target/draft GPU layers 0. Real acceptance was 33/33 (1.000) from the managed timing log; `restart auto` proposed K=7 from K=6 and labeled it `changes output`. The harness initially waited for an incorrect decline-success string; the CLI instead reported `restart not approved; the running server was left as it is`. The journal confirms `restart_declined`, and the only managed process was stopped through the manager-approved quit flow. A final live pass is still needed to verify health/K after decline and inspect the metrics response.
- A third live run verified after declining that PID 327514 remained healthy at `--spec-draft-n-max 6`, then stopped it through manager-approved quit. The actual Prometheus exposition uses `_total` counter suffixes; this uncovered a counter-name mismatch in the reader, which had silently fallen back to the valid timing log. Added `_total` aliases to speculative counter recognition and extraction, and changed the focused auto test to use the actual llama-server names.
- Final live run on 127.0.0.1:18192 read the corrected 33/33 acceptance rate from Prometheus (1.000), proposed K=7 from K=6 with `changes output`, and on `n` recorded `restart_declined`. PID 328966 remained healthy at draft length 6; manager-approved quit then stopped only that owned process. Target and draft used the same stock Qwen3-0.6B file with `--gpu-layers 0` and `--gpu-layers-draft 0`.
- Final focused test results: 27 restart-manager tests and 17 speculative-decoding tests passed. Logs and all test-created temp directories are retained under the task TMPDIR. Wrote `RESTART-AUTO-LIVE-20261216-0956.md`; `git diff --check` passed.
- Local fix/report commit: `5794056` (`Fix live restart-auto metrics counters`). No push or merge; pre-existing untracked `BRIEF.md` and `copilot.log` remain untouched.
- Fresh retained run root: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-auto-live-20261216-0956/restart-auto-live-20261216-0956-sd3g_npr`. No test folders or files will be removed.
