# Approved restart-menu input validation

The expert-menu restart manager remains report-only by default and keeps both approval prompts. Before the final start approval, the managed path now requires a valid integer port in `1024..65535` other than `8080`, an available loopback port, and a non-negative integer initial draft length. Invalid values stop setup without displaying the start-approval question.

The menu collects an optional speculative type and draft-model path. A blank type selects `none`, so drafting stays off by default. Draft-based types require an existing draft model; the selected type and model are passed to both the initial managed start and later approved restarts. Managed mode still operates only on the process Saint started.

## Verification

- Focused restart-menu, restart-manager CLI, and restart-manager tests: **32 passed**.
- CLI/UI/parser regression tests: **128 passed, 211 subtests passed**.
- `git diff --check` passed.
- All managed-process tests used fake managers. No model server, 35B model, production service, or port 8080 was started or bound.

Retained test artifacts and logs (nothing was removed):

- Pytest environment: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/`
- Focused test roots: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/basetemp-focused-001`, `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/basetemp-final-001`, and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/basetemp-final-002`
- Regression test root: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/basetemp-regression-001`
- Test logs: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/runner/final-focused-002.log` and `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/runner/ui-cli-regression.log`
- Pytest installation log: `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-inputs-20261216-0920/pytest-runtime-20261216-0920/runner/pip-install.log` (the system Python has no pip; pytest was installed with uv under the task TMPDIR).
