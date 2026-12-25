# OS Explanation Audit

## Gaps found

- OS-dependent observer readings, game detection, journal timing, and engine unit checks did not consistently explain the detected OS, the Linux, Windows, and macOS differences, and why a result could be unavailable or warn-only.
- CLI output and the web UI had feature-specific OS notes in some places, but apply and rollback prompts and failures, GPU unlock, idle hardware, silicon probing, cliff warnings, and weight audit did not consistently use the same explanation. Unknown-OS wording varied.
- The `os` JSON output omitted the plain-language feature report. CLI help and the `describe` manifest also described systemd units, journals, and state paths without enough Windows and macOS context.

## Fixes

- Added a shared per-feature OS explanation table and report, including detected OS, Linux, Windows, and macOS descriptions, availability or warn-only status, and the reason support may be missing.
- Routed observer and check output, apply and rollback prompts and errors, GPU unlock, hardware probes, cliff warnings, weight audit, and web UI explanations through the shared feature notes. The `os` JSON output now includes the same report as its text form.
- Standardized unknown detection on: "Saint could not confirm support on this machine, so it will not recommend this." Unknown detection remains fail-safe and does not recommend the feature.
- Updated CLI help and the `describe` manifest to explain Linux systemd and journal behavior, Windows services and macOS launchd limitations, platform-specific state paths, and when a log file or warning is needed.
- Cross-platform checks use simulated sensors only. No real Windows or macOS testing is claimed.

## Test counts

- Focused OS and cross-platform batch: 234 passed.
- Focused apply suite: 128 passed.
- OS report, web UI, and wording reruns: 71 passed.
- CLI, manifest, catalog, and wording checks: 58 passed.
- Full suite: 1,923 run, 1,918 passed, 5 skipped.

The focused runs include intentional overlap from rerunning affected surfaces after edits. The full suite used the venv Python in a `setsid` session with `PYTHONPATH` including this worktree's `src` and a retained `TMPDIR` under the requested parent directory. Platform cases were simulated; no GPU, inference server, or model process was started. HTTP server coverage used test fixtures in-process.
