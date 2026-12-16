# Buckwell token input update

Merged commit `576e660` into `buckwell-tokens-20261215-1945`. The merge conflict in `UPDATE-2-NOTES.md` is resolved with item 35 still `[~]`, preserving both the failed invocation history and direct Basalt smoke details. The adapter now requires an explicit model path and non-empty sequence of non-negative integer token IDs, rendered comma-separated. The smoke-test IDs are not product defaults. The adapter remains opt-in, advice-only, labeled `changes output`, gated by `SAINT_BUCKWELL_BIN` and the OS check, and Saint never starts Basalt.

Updated callers in `tests/test_buckwell_adapter.py` and `tests/test_engine_catalog.py`; negative-path tests intentionally omit an input to check refusal. There are no Buckwell adapter callers in product code beyond `launch_plan` forwarding to `launch_command`.

Focused run: 70 tests passed across Buckwell adapter, engine catalog, and both recommender suites.

Full-suite attempt: 1,931 tests ran, 5 skipped, and 2 test-module import errors. Both errors were caused by unavailable `pytest` in the available system Python interpreter. The requested `/home/jin/saint-update2-20261210-1905/venv/bin/python` could not be executed because the non-interactive permission gate denied it; no packages were installed. The full-suite process did not terminate with SIGHUP, so no PTY-test rerun was needed.
