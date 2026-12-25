# Live restart-auto CPU check

Branch: `copilot-restart-auto-live-20261216-0956`

## Result

The live check exposed and fixed a metrics-name compatibility defect. This llama-server build exports speculative counters with Prometheus `_total` suffixes, while restart-auto and the shared counter extractor recognized only unsuffixed names. The first run therefore fell back to the timing log despite live metrics being available. Added the suffixed aliases and updated the focused test to use the actual exporter names.

The managed start and approved restart argv now enable `--metrics`. Added optional `--gpu-layers` and `--gpu-layers-draft` flags so a CPU-only managed run can explicitly set both layers to 0; defaults remain unchanged.

## Final live evidence

- Model: `/home/jin/models/qwen3-0.6b-gguf-p30-20261211-232349/Qwen3-0.6B-Q8_0.gguf`, used as both target and draft (`draft-simple`).
- Server: `/home/jin/llama.cpp/opt/llama-b12977/llama-server`; bound only to `127.0.0.1:18192`.
- Effective argv included `--metrics`, `--gpu-layers 0`, and `--gpu-layers-draft 0`; initial `--spec-draft-n-max` was 6.
- A 40-token completion produced live counters: 33 draft tokens and 33 accepted tokens. The final `restart auto` read acceptance from **Prometheus metrics** (1.000), proposed K=7, and labeled the proposal **changes output**.
- Declining approval recorded `restart_declined`; PID 328966 remained healthy with `--spec-draft-n-max 6`. The server was then stopped only through that managed process's approved quit flow.
- Port 8080 was not contacted or bound. No production service, GPU setting, or boot setting was changed; no 35B model or Inkling was loaded.

Run directory and persistent journal/server log:

`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-auto-live-20261216-0956/restart-auto-live-20261216-0956-sd3g_npr/managed-run-18192-002/`

Live runner log:

`/home/jin/saint-update2-20261210-1905/tmpdir-copilot-restart-auto-live-20261216-0956/restart-auto-live-20261216-0956-sd3g_npr/runner-20261216-1020-002/live-check.log`

Focused tests passed: 27 restart-manager tests and 17 speculative-decoding tests. Their logs are retained at:

- `.../runner-20261216-1020-001/restart-tests.log`
- `.../runner-20261216-1020-001/specdecode-tests.log`

All test directories and logs remain under the requested TMPDIR; none were deleted.
