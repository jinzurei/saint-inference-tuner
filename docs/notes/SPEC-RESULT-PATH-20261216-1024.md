# Spec-run result path fix

## Result

The default engine result path no longer uses Python's system-temp fallback, which can resolve to `/tmp`. If `TMPDIR` names an existing directory, spec-run uses it. If `TMPDIR` is unset, it points to a fresh unique JSON path under `saint-spec-results` in the current working directory. That folder is created only after approval, immediately before the caller-supplied engine is invoked. Preview remains side-effect-free.

An explicit `--result PATH` is unchanged: an existing file is refused and preserved. K=0/no-draft remains the default; positive fixed or adaptive K still requires opt-in and is labeled `changes output`; preview remains the default and `--yes` is still required to launch.

## Why this helps

Plainly: the result stays in a location the user selected through `TMPDIR`, or in a visible project-working folder, instead of silently falling back to `/tmp`. This helps avoid writing to a prohibited or unexpected temporary location.

Pros: result location is predictable, the fallback folder is easy to find, and existing caller-selected result files remain protected. Trade-off: when `TMPDIR` is unset, an approved run creates `saint-spec-results` in the current working directory; when `TMPDIR` is set but is not an existing directory, spec-run reports an error instead of silently choosing another location.

## Technical details

- Default names use `saint-spec-result-<uuid>.json`; candidate paths are checked so an existing destination is not selected.
- Building a preview command performs no filesystem creation. The cwd fallback directory is made only after approval.
- No engine or model was run during this change. The approval-path test uses an in-process mock runner.
- The host OS was detected as Linux. Linux, Windows, and macOS all follow the same explicit contract: use `TMPDIR` only when set to an existing directory; otherwise, if unset, use the working-directory fallback. The host's conventional temporary-directory environment may differ, but this implementation does not consult the OS temp-directory fallback.

## Validation and retained test artifacts

Requested test files passed: **118 tests and 141 subtests** (`tests/test_spec_run_cli.py`, `tests/test_cli_ui.py`, `tests/test_cli_ui_menu_coverage.py`). `git diff --check` passed.

- Pytest log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-result-path-20261216-1024/spec-result-tests-20261216-1025-r1/pytest.log`
- Test temporary path listing: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-result-path-20261216-1024/spec-result-tests-20261216-1025-r1/test-temp-paths.txt`
- Persistent test root: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-result-path-20261216-1024/saint-tests-_s_5j8gz/`
