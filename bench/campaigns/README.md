# Campaign measurements

This folder holds retained campaign measurement folders that used to sit at the repository root. Scripts, text outputs, and result files were moved here together so each campaign stays intact.

Matching write-ups are in [`docs/notes/`](../../docs/notes/README.md).

| Folder | What it holds |
|---|---|
| [`cliff32-20261215-2249/`](cliff32-20261215-2249/) | Cliff32 detector exploration |
| [`cliff-default-20261216-0742/`](cliff-default-20261216-0742/) | Default cliff-warning grid search |
| [`cliff-kind-20261216-0843/`](cliff-kind-20261216-0843/) | Request-field causality checks |
| [`cliff-raw-20261216-0826/`](cliff-raw-20261216-0826/) | Fresh raw cliff replay |
| [`cliff-source-20261216-0834/`](cliff-source-20261216-0834/) | Precursor search over original records |
| [`open-items-cliff-verify-20261216-1420/`](open-items-cliff-verify-20261216-1420/) | Independent cliff verification |
| [`p32-cliff-acceptance-20261215-153252/`](p32-cliff-acceptance-20261215-153252/) | Phase 32 acceptance replay |

`tests/test_cliff_replay_fields.py` loads `p32-cliff-acceptance-20261215-153252/flatten_crexp.py` from this folder.
