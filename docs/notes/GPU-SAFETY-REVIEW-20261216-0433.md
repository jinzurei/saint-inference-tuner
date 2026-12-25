# GPU Safety Review 20261216 0433

Branch: opencode-gpu-safety-20261216-0433
Base: update-2-dev 305ad59
Worktree: /home/jin/saint-update2-20261210-1905/opencode-gpu-safety-20261216-0433
TMPDIR: /home/jin/saint-update2-20261210-1905/tmpdir-opencode-gpu-safety-20261216-0433

Scope and boundaries:

- Reviewed the user-facing GPU unlock yes/no flow, the plain gpu-unlock text, the interactive CLI UI text, and the local web UI GPU card.
- Did not change real GPU state, GPU power limit, clocks, voltage, or firmware.
- Did not use sudo, start saint-observer, start GPU work, stop production services, stop llm-swap-proxy, merge, push, mark items accepted, start Update 3 or Update 4, edit UPDATE-4-NOTES.md, edit CHANGELOG, edit README line 7, edit model weights, edit the CLI UI route choice code, edit reasoning-guard duplicate-note behavior, or edit ladder wording.
- Windows and macOS appear only as simulated OS notes. No real Windows or Mac was tested.

What was checked:

- Warning before the user proceeds: the plain gpu-unlock banner, CLI UI warning, and web UI warning all state crash, overheating, warranty, and hardware damage risks.
- User-facing path: yes/no prompts are per GPU and per updatable component: power limit, core clock, and memory clock. A yes tries the change without administrator privileges. If permission is missing, Saint says the GPU was not changed.
- Memory clock: the memory-clock question exists, but a yes leaves memory clock unchanged. Saint never changes memory clock, voltage, or firmware, and no memory-clock command is printed or invented.
- Fallback safety net: stop the GPU workload, answer yes in the CLI UI to undo, and reboot if the display or driver is unresponsive. The default power limit is not invented when unknown; core-clock undo resets automatic clocks.
- GPU listing: both detected GPUs and a non-NVIDIA card are listed in tests, with published speed and capability percentages labeled with sources.
- Headroom wording: power-limit headroom is labeled electrical headroom, not a measured speed gain. Saint still has no local unlock versus locked speed measurement.
- Liability wording: removed wording that said Saint and its authors are not liable, since that can read as an attempt to remove legal liability. Replaced it with explicit user responsibility language.
- Command guidance: the web UI no longer offers sudo command strings as the way to proceed. It points to `saint-tuner cli-ui` and shows the safety net and component-by-component yes/no path.
- Delete-nothing rule: no deletion command or removal guard was used. Test-created temp folders remain in place and are logged in .scratch-temp-paths.log.

Gaps found and changed:

- src/saint_observer/gpu_unlock.py: replaced the "not liable" sentence with "You accept full responsibility" in WARNING_BANNER. Added the unresponsive display or driver reboot step to fallback_lines so the advisory and web UI API carry the full safety net.
- src/saint_observer/cli_ui.py: replaced the "not liable" warning sentence with explicit user responsibility. Added explicit stop-workload and reboot steps to the CLI UI safety net.
- src/saint_observer/web_ui.py: removed generated sudo apply and rollback command strings from /api/gpu-unlock. The API now returns details-only flags, no command fields, the memory-clock-unchanged flag, and the full fallback safety net. The web card and revealed panel now say Saint never uses administrator privileges, never changes memory clock, voltage, or firmware, and directs the user to the yes/no CLI UI flow.
- tests/test_gpu_unlock.py: updated the accepted-report liability assertion and added fallback assertions for stop workload, yes to undo, and reboot.
- tests/test_cli_ui.py: added assertions for explicit responsibility, no "not liable" wording, stop workload, reboot, and the memory-clock yes path changing nothing.
- tests/test_web_ui.py: removed the fake command payload, added details-only and safety-net assertions, and checked that the page does not expose suggested sudo commands.

Focused tests:

Command run:
TMPDIR=/home/jin/saint-update2-20261210-1905/tmpdir-opencode-gpu-safety-20261216-0433 PYTHONPATH=src /home/jin/saint-update2-20261210-1905/venv/bin/python -m pytest tests/test_gpu_unlock.py tests/test_cli_ui.py tests/test_web_ui.py tests/test_usage_error_os_notes.py -q

Result: 153 passed, 64 subtests passed.

PYTHONPATH=src was used so pytest loaded the worktree source rather than any installed copy. Test temp folders are logged at /home/jin/saint-update2-20261210-1905/opencode-gpu-safety-20261216-0433/.scratch-temp-paths.log and were left in place.

Conclusion:

The user-facing GPU unlock safety wording and fallback net now match the requested flow. No checklist marker or acceptance state was changed. Stock weights and hardware state were untouched.
