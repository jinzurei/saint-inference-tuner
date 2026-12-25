# Hardware features audit and fixes (2026-12-16 08:01)

Branch: `kimi-hardware-features-20261216-0801`, from `88ed17b`.
Python: `/home/jin/saint-update2-20261210-1905/venv/bin/python` with `PYTHONPATH=src`.
TMPDIR: `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801`.

All nine hardware features are implemented as real CLI commands and interactive expert-menu entries, not placeholder notes. Every command is read-only with respect to hardware and model weights: none starts an engine, touches GPU power or clocks in the non-interactive command, or uses sudo.

## 1. Command audit: exit codes and real feature vs note

Exit codes recorded by running each command through `python -m saint_observer.cli` on this machine before and after the fixes:

| Feature | Command | Exit code | Real feature or note only | What it does on this machine |
| --- | --- | --- | --- | --- |
| Idle hardware | `idle-hardware` | 0 | Real feature | Probes GPUs, NPU accelerators and disks; detects AMD Radeon 610M iGPU, 3 Intel MEMPEK1J016GAD Optane drives; reports NPU and second discrete GPU not detected. |
| iGPU | `igpu-check` | 0 | Real feature | Confirms Linux idle-hardware probe support, detects the idle AMD Radeon 610M iGPU next to the RTX 5060 Ti; no drafter is run. |
| NPU | `npu-check` | 0 | Real feature | Reads `/sys/class/accel`; reports no NPU detected (confirmed absence, not unknown). |
| Second GPU | `second-gpu` | 0 | Real feature | Lists 1 discrete GPU (NVIDIA GeForce RTX 5060 Ti); reports no second discrete GPU. |
| Optane snapshot | `optane-snapshot [DIR]` | 0 | Real feature | Detects 3 Optane drives via `lsblk`; with `DIR`, maps the backing device via `findmnt` + `lsblk`. |
| Optane cold experts | `optane-experts [DIR]` | 0 | Real feature | Detects the same 3 Optane drives and checks whether a cold-expert/model directory exists and sits on an Optane device. |
| GPU unlock (warning) | `gpu-unlock` | 0 | Real feature | Prints risk warning, lay/technical explanation with pros/cons, OS notes, and points to the interactive per-GPU, per-part yes/no flow. |
| GPU unlock (report) | `gpu-unlock --i-accept-the-risk` | 0 | Real feature | Reports RTX 5060 Ti (180 W default, 216 W max, 3120 MHz SM max, 14001 MHz mem max) and AMD Radeon 610M (not tunable) with published results and sources; never changes hardware. |
| Bandwidth pooling | `bandwidth-pool` | 0 | Real feature | Computes PCIe vs DDR5 roofline ceilings, picks 26 GPU / 22 CPU expert layers, detects AVX-512 VNNI, and lists Optane/NVMe/iGPU silicon tiers. |
| Cold experts | `cold-experts` (no `--model`) | 2 | Real feature (required input) | Exits 2 with usage error plus the Direct I/O OS notes. |
| Cold experts | `cold-experts --model /home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` | 0 | Real feature | Parses only the GGUF header (no GPU load): 40 MoE layers, 120 expert tensors, 256 experts, 8 active, unaligned 4096-byte slices, cache sizing and pinning hints. |
| Ternary kernels | `ternary-kernel` | 0 | Real feature (self-check) | Packs 2-bit ternary weights and checks packed vs reference matvec on integer and float inputs (exit 1 if they differ). |

## 2. Gaps found and fixed

1. **Missing lay + technical explanations and pros/cons on seven features.**
   `idle-hardware`, `igpu-check`, `npu-check`, `second-gpu`, `optane-snapshot`, `optane-experts`, and `ternary-kernel` printed detection facts without explaining why the feature helps in both lay and technical speech or listing pros and cons. Each now prints `what:` (lay), `Technical:` (mechanism), `pros:`, and `cons:` on every status (detected, not detected, and unknown), and exposes `lay` and `technical` fields in JSON results.
2. **GPU unlock lay dictionary was never printed.**
   `GPU_UNLOCK_LAY` existed in `gpu_unlock.py` but `main_flow` and `cli_ui.show_gpu_unlock` never rendered it. Both now render `render_lay_lines()` (`what`, `Technical`, `pros`, `cons`, `who`), phrased without the word "sudo" in command output.
3. **GPU unlock hid non-NVIDIA GPUs when `nvidia-smi` failed.**
   Previously, if `nvidia-smi` was missing or returned unparseable output, `preflight()` returned `ok: False` even when an AMD or Intel DRM card was present, and `main_flow` stopped at "Cannot produce a plan". `preflight()` now keeps non-NVIDIA cards visible (`nvidia_count: 0`), `plan()` refuses cleanly instead of raising `KeyError`, and `main_flow` prints the per-GPU report explaining that non-NVIDIA cards cannot be tuned. Nothing about this rejects a feature merely because it does not help a particular GPU.
4. **Bandwidth pooling ignored the simulated or unknown OS sensor for silicon probes.**
   `_bandwidth_pool_main` and `cli_ui.show_bandwidth_pool` called `silicon_section()` without the detected OS sensor, so a simulated Windows, macOS or unknown sensor still probed the real Linux host and recommended hardware tiers. `silicon_section(sensor=...)` now runs the probe only when the detected OS is Linux (and the probe platform is Linux); otherwise it returns an unconfirmed section with OS notes and no tier recommendation, while the planner arithmetic still works from supplied or default bandwidths.
5. **Technical explanations added to bandwidth-pool and cold-experts.**
   Both already printed lay `what`/`pros`/`cons`/`who`; both now also include a `Technical:` paragraph in text and JSON.
6. **`describe` manifest omitted hardware commands from exit codes.**
   All nine hardware commands are now listed under exit code 0 and 2 (usage/input errors), and `ternary-kernel` is listed under exit code 1 (packed vs reference mismatch).

## 3. Output contract verification

- Every feature output names the detected OS (for example `Saint detected Linux.`) and explains how Linux, Windows and macOS differ and why the feature may not work or only warns there.
- Unknown OS detection prints exactly: `Saint could not confirm support on this machine, so it will not recommend this.` and withholds hardware-tier recommendations.
- GPU unlock stays strictly yes/no per GPU and per part (power limit, core clock, memory clock) in `saint-tuner cli-ui`, with yes/no undo for power limit and core clock, and no memory-clock change. No hardware was changed and no sudo was used during this audit.
- No speed bar was started, and no speedup is claimed by any of these features.

## 4. Cold-experts safety

`--model` is required. `/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf` is already configured as `REAL_MODEL` in `tests/test_cold_expert_tuner.py:19`. Running `cold-experts` against it only reads the GGUF header and tensor-info block; it starts no engine and causes no GPU load. The command exited 0 in about 0.2 seconds and left the file unchanged.

## 5. Tests

New focused test file: `tests/test_hardware_features_cli.py` (11 tests, 63 subtests), covering:
- Lay + technical speech with pros/cons on all nine features.
- Detected OS naming and Linux/Windows/macOS differences on all four simulated OS states.
- Exact unknown phrase without hardware tier recommendations on unknown OS.
- Bandwidth-pool sensor gating in both CLI and interactive UI.
- Non-NVIDIA GPU visibility and clean refusal in `gpu-unlock`.
- Interactive yes/no per GPU and per part plus yes/no undo.
- `describe` exit-code registration, `ternary-kernel` exit 1 on mismatch, and a read-only smoke test on the configured real GGUF model.

Test runs (using the no-delete pytest wrapper under TMPDIR):
- Baseline before fixes: 222 passed, 94 subtests passed.
- After fixes: 425 passed, 385 subtests passed across the hardware modules, CLI, CLI UI, cross-OS notes, guardrails, and wording suites.
- Additional web UI and measured-bandwidth tests: 69 passed, 151 subtests passed.
- Wording suite note: the 3 whole-tree `test_wording.py` checks flag only `kimi.log`, the live harness session log in the worktree (which contains the brief and conversation text). Re-running those exact 3 checks excluding `kimi.log` passes all three; `kimi.log` was left untouched per the delete-nothing rule. `git diff --check` passes.

## 6. Kept scratch and test paths (nothing deleted)

- Audit outputs and no-delete test runner: `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/audit-20261216-0801-080159/`
- Kept-aside pytest artifacts: `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/audit-20261216-0801-080159/kept-aside/`
- Test parent folders under `/home/jin/saint-update2-20261210-1905/tmpdir-kimi-hardware-features-20261216-0801/`:
  - `saint-tests-1x_v0m59`
  - `saint-tests-885go8h0` (also logged in `.scratch-temp-paths.log`)
  - `saint-tests-bo6zjhjw`
  - `saint-tests-ht71zvi8`
  - `saint-tests-j35ugii5`
  - `saint-tests-jknvgaxn`
  - `saint-tests-na15lk4h`
