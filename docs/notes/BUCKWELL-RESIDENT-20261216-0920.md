# Buckwell one-shot and resident path comparison

Branch: `copilot-buckwell-resident-20261216-0920` (base `e4bafbf`)

## Finding

The adapter passes the same eight prompt IDs to both paths, but the recorded generation limits differ: the one-shot run requested 24 tokens, while the resident request sent `GEN 8`. The one-shot command and resident request omitted explicit sampling options. The available Basalt source says one-shot CLI defaults to greedy (`CommonOptions::greedy = true`); a resident `GEN` with omitted sampling keys defaults to temperature 0, also greedy. Other sampler defaults differ (one-shot top-k 20/top-p 0.95/seed 0 versus resident no top-k cap/top-p 1.0/clock seed), but those are not active sampling differences for greedy requests.

Neither recorded path enabled `--reproducible`. The engine documents that adaptive decisions otherwise use measured costs, and that `--reproducible` fixes those decisions so greedy requests replay text and expert placement. Therefore, the observed first-token mismatch does not show that the adapter sent different prompt or sampling requests, and it does not prove that adaptive expert placement caused this particular difference. The different token limits and the unpinned adaptive engine state mean these two outputs are not a controlled identity comparison.

Engine source checked (read-only): `include/basalt/program/options.hpp`, `src/program/cli/arguments.cpp`, `src/program/generate/adapter.cpp`, `src/program/cli/help.cpp`, and `src/program/serve/request_parse.cpp` in `/home/jin/saint-update2-20261210-1905/buckwell-basalt-src-20261215-163407-f06/`.

## Adapter changes

- Confirmed `launch_command` and `build_gen_request` correctly serialize the one-shot and resident requests; no generation request construction fix was needed.
- `BuckwellSession.generate` now preserves the submitted prompt IDs and requested generation/sampling fields in its result. Previously the resident parser returned an empty `prompt_tokens` field even though it sent those prompt IDs.
- One-shot plans/runs and resident results now include structured `path_identity` metadata with status `not-claimed-identical`; the CLI also displays this for advice-only plans and explicit runs. Default behavior remains advice-only; execution still requires `--run`.

## Kept outputs

Evidence remains untouched at `/home/jin/saint-update2-20261210-1905/buckwell-path-evidence-20261216-0826-01/`.

| Path | Requested | Generated IDs | MD5 |
|---|---:|---|---|
| One-shot | 24 | `348 10 4838 1665 15 16 17 18 19 20 21 22 23 24 25 26 7946 24 46000 31 32 26 4738 35` | `0391c152fd5cee280f9b7d44d526fc7b` |
| Resident `--serve` | 8 | `3636 10 4838 10 1665 15 16 17` | `65bfc828f515a0adfc0d3756d8df6acd` |

This task did not load the 34G pack, start Basalt, or make a speed/output-identity claim.

## Validation and retained test scratch

- `python -m unittest test_buckwell_engine_path test_buckwell_cli test_buckwell_adapter`: 43 tests passed.
- `python -m unittest test_cli`: 25 tests passed.
- `git diff --check`: passed.
- The test suite's persistent temp folders are retained under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-buckwell-resident-20261216-0920/`:

```text
saint-cli-test-0cfi5qzr
saint-cli-test-1hz3xe40
saint-cli-test-_6cavetl
saint-cli-test-6_d95fay
saint-cli-test-7y7v25l9
saint-cli-test-84cxwwmt
saint-cli-test-8jvxx364
saint-cli-test-937walb0
saint-cli-test-cflnend7
saint-cli-test-gf_lajfq
saint-cli-test-h55x3d15
saint-cli-test-iphe91k2
saint-cli-test-izh7zxne
saint-cli-test-jb3t8n0x
saint-cli-test-lc5c7rz_
saint-cli-test-ojr_fzig
saint-cli-test-p3d1l9h9
saint-cli-test-qxwut04f
saint-cli-test-srqed4ov
saint-cli-test-t9g7387c
saint-cli-test-_uum1g98
saint-cli-test-wjci_z68
saint-cli-test-wyz9kd10
saint-cli-test-xk_3ii3_
saint-cli-test-yvhqmb7a
```
