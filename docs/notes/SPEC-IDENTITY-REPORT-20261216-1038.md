# Bounded identity evidence in spec-run

After a successful `spec-run`, the runner now prints the three identity labels from the `identity` object in the engine's `--saint-out` JSON. The heading marks the evidence as bounded and not accepted, and the output explicitly says that no general output identity or speedup is claimed. Missing or malformed identity data is reported as unavailable; it does not change the engine exit code.

This helps users see whether the run's settings are covered by the identity evidence recorded in the result. **Pros:** the existing evidence is visible beside the run results. **Cons:** even bounded evidence can be mistaken for a general guarantee.

**Technical detail:** all three expected fields must be non-empty strings; the runner prints each stored value verbatim. It does not infer a label or broaden the engine's claim. K=0 with `--saint-no-draft` remains the default; fixed/adaptive K>0 remains opt-in and labeled `changes output`; preview remains the default and execution still requires `--yes`. Result paths stay out of `/tmp`.

**OS:** detected Linux. Linux, Windows, and macOS use the same JSON label reader, but each requires a compatible engine build; this report does not verify engine or model support on the other systems. If the OS cannot be identified, spec-run prints exactly: "Saint could not confirm support on this machine, so it will not recommend this."

## Validation

- `tests/test_spec_run_cli.py`, `tests/test_cli_ui.py`, and `tests/test_cli_ui_menu_coverage.py`: **123 passed**.
- Added fixture-backed checks for identity present, missing, and malformed, as well as successful/nonzero exit-code preservation and the unknown-OS phrase.
- `git diff --check` passed.
- No engine was run and no model was loaded.
- Pytest log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-identity-report-20261216-1038/spec-identity-tests-20261216-1045-r1/pytest.log`
- Retained test directory paths: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-spec-identity-report-20261216-1038/spec-identity-tests-20261216-1045-r1/test-temp-paths.txt`
