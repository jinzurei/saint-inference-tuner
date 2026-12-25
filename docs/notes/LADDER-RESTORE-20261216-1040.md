# Speed ladder restore: recorded ngram-MTP row

Branch: `copilot-ladder-restore-20261216-1040`

Restored the Dec 10 `ngram-mod-mtp-stack` upgrade row and its original plain-language and technical text. It uses the recorded 36.3/29.4 decode ratio as an ordinary cost-model upgrade against the current row; it is labeled `changes output` and stays hidden unless output-changing rows are included. Its row is not a synthesized stacked result.

The separate `stacked` ladder row remains record-only: when no complete combination run is supplied, it still shows `no estimate possible`. No benchmark, engine, GPU, or model was run.

## Validation

- Focused ladder, recommender, hints, and wording suite: **160 tests passed**.
- `git diff --check`: passed.
- The full 164-file suite was not run because this task prohibits running benchmark, engine, GPU, or model workflows; the focused tests cover the changed ladder and its recommender/hint consumers.

Test log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-ladder-restore-20261216-1040/verify-ladder-restore-final-20261216-1040/focused-tests.log`

All test-created fixture directories and files were retained under the requested TMPDIR:

- `saint-engine-records-w40ewmyi/recorded-results.json`
- `saint-engine-stacked-basis-7y8x4ids/recorded-results.json`
- `saint-engine-stacked-qd3wkgv0/recorded-results.json`
- `saint-engine-records-7er_ziya/recorded-results.json`
- `saint-engine-stacked-basis-7_1ooyqc/recorded-results.json`
- `saint-engine-stacked-hno6gbdo/recorded-results.json`

Focused run logs, including the first run's corrected assertion failure, remain in:

- `verify-ladder-restore-attempt2-20261216-1040/focused-tests.log`
- `verify-ladder-restore-final-20261216-1040/focused-tests.log`

No files were deleted. No push or merge was performed.
