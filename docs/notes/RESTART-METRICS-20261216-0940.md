# Managed draft-length restarts from acceptance metrics

`restart-manager` remains report-only by default. In explicitly managed mode, enter `restart auto` between request bursts to adapt the next draft length from the managed server's measured acceptance.

## Behavior

1. Read speculative draft and accepted-token counters from that managed process's own `127.0.0.1:<managed-port>/metrics` endpoint.
2. If the counters do not provide a usable rate, parse the latest valid `draft acceptance = ... (accepted / generated)` line from that process's server log.
3. If neither source has a current measurement, use the most recently journaled acceptance rate. A fresh counter or log rate is journaled with its source and counts and always supersedes the older journal value.
4. Choose K with the existing `KPolicy` default K set and its conservative draft-cost prior. If no rate exists, print the manual `restart N` fallback and do not attempt a restart. If the chosen K is already active, do not restart.

An actual K change is labeled **changes output** in the proposal/reason and still passes through the existing yes/no approval before stopping or starting Saint's owned process. Manual `restart N` changes are labeled the same way. The model and speculative type are unchanged; speculative decoding remains `none` by default.

## Verification

- Restart manager and CLI tests: **27 passed**.
- CLI parser/help regression: **25 passed**.
- CLI-to-menu coverage: **3 passed**.
- Managed restart-menu UI regression: **10 passed**.
- `git diff --check` passed.
- All managed-server interactions used fake managers and metrics. No server, production service, port 8080, GPU setting, or boot service was started or changed.

Test artifacts were retained under `/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-metrics-20261216-0940/`. Runner logs are outside test temp roots:

- `runner-20261216-0940-003/restart-manager-focused.log`
- `runner-20261216-0940-004/restart-menu-ui.log`
- `runner-20261216-0940-005/restart-regression.log`

The unittest logs list generated fixture paths; pytest used retained `tmp_path` directories and did not use `--basetemp`.
