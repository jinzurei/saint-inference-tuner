# Unmerged commit review - 2026-12-15

## Verdicts

- `6d0043b` - Pass. Adds only `K3-FULL-20261215-1717.md` and one `UPDATE-2-NOTES.md` line, as expected.
- `2921622` - Pass with a local punctuation-only correction. Adds only `NOTES-AUDIT-20261215-1745.md`. Its Unicode dash characters were changed to ASCII in local commits `4db5ca3` and `470bcbc` to meet the review constraint.
- `98998c5` plus `44d25e5` - Pass. Adds the `saint-tuner engine-catalog` command, a read-only web UI route, tests, and the checklist citation. The catalog is advice only; it retains trust tiers and `changes output` labels. It does not launch, download, install, or switch an engine.

Across the reviewed changes: no files were deleted; `README.md`, `CHANGELOG.md`, and `pyproject.toml` were unchanged; there was no version bump, file-removal code, network download, or engine launch. The safety sentence remained verbatim. The audit punctuation correction is the only follow-up change to the review documents.

## Test evidence

Preserve-harness full suite:

`RESULT_COUNTS total=1927 pass=1922 skip=5 fail=0 expected_failure=0`

The CLI text and JSON label tests, web catalog provider and route tests, and `test_p31_end_to_end.TestEndToEndFlow.test_the_whole_flow` all passed in this run.

The previously recorded catalog-branch pytest result was 1 failed, 1944 passed, 5 skipped, with `test_p31_end_to_end.py::TestEndToEndFlow::test_the_whole_flow` raising a `TypeError` because `basalt_action["command"]` was `None`. The catalog diff does not modify that test or its guided-start flow; it changes only CLI and web UI catalog access. The reported isolated reruns passed on both the base and catalog revisions, and the reported catalog-branch unittest discover run passed with 5 skipped. The current preserve-harness run also passed that P31 test. The evidence indicates the pytest failure was unrelated to the catalog change; its precise trigger is not established.

No real-machine Windows or macOS testing is claimed. The suite uses a test-only loopback web server fixture, which is shut down by its test teardown; no GPU, model, or live inference engine was started.

## Integration

Merged locally into `review-unmerged-20261215-1810`. The final integration merge commit is `4e6a99a142f9712c435bc060720b9062b3d3eed1`. The `update-2-dev` reference remains at `4912fe341cf043b114d3758a3ef69922af43cb5f`.
