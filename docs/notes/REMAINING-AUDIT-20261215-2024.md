# Saint Update 2 remaining-work audit

Audit scope: branch `remaining-audit-20261215-2024`, starting at `update-2-dev` commit `400b0892a651b758bc7d48a84d7a82308a7b235d`. Commit `9db55bff1e0142fb7ca52159228ffb34eddaedac` was reviewed and cherry-picked as `30fba28`. It adds only `INTEGRATE-REVIEWED-20261215-1823.md`; it deletes no files. Nothing was merged into `update-2-dev`.

No product code changed. No GPU work was started. No package was installed, and no Windows or macOS run is claimed. The separate live check of the Saint adapter path for item 35 remains with the other agent. Since this change is documentation-only, the preserve-harness suite was not run.

## Full remaining list

| Item | Remaining work and evidence category |
|---|---|
| 22 | [~] The K=0 identity check is closed by P18 with `--ignore-eos`. K>0 and adaptive behavior still differs from the no-draft reference in the P29 GPU run. P26 only establishes K=3 parity against stock llama.cpp using the same drafter at n-max 3; it does not establish no-draft identity generally. Remaining acceptance is evidence/criterion work, not an identified CPU code gap. A GPU run would be needed for new live evidence. |
| 23 | [~] Per-step K choice. P26 establishes same-drafter parity at n-max 3, but P29 shows no-draft differences at n-max 7. The no-draft identity/speed acceptance is still open; Saint makes no speedup claim and leaves this off by default. Missing GPU evidence for any new live claim, not an identified CPU code gap. |
| 24 | [~] Live early stop. Existing P26/P29 evidence does not establish no-draft identity for K>0. The no-draft identity/speed acceptance remains open. Missing GPU evidence for any new live claim, not an identified CPU code gap. |
| 25 | [ ] Per-step drafter mixing. Explicitly deferred to Update 3. Do not start it as Update 2 work. |
| 26 | [ ] Upstream per-request patch. Explicitly deferred to Update 3. Do not start it as Update 2 work. |
| 31 | [~] Self-drafting from fewer passes. Explicitly deferred to Update 3 because the pass count is read once per process and a live check needs runtime changes. Do not start it as Update 2 work. |
| 32 | [~] Cliff early warning, report-only. Code and tests pass, but replay results are mixed: 2 early, 0 late, 78 missed, 0 false alarms over 80 episodes; the rule led amber in 20/44 comparable episodes, tied in 24/44, and never led less. This is awaiting Jin's decision. This audit does not decide the item. |
| 33 | [~] Looped-model storage A/B. The earlier run was stopped during its first arm under high swap and RAM pressure, left partial output, and had no verdict. Later auto-fit smoke measurements are not the required controlled A/B. A clean live GPU comparison remains; the recorded rerun condition requires a reboot to clear the prior pressure, so this is both missing GPU evidence and waiting on Jin for that environment. No files or measurement data were removed. |
| 35 | [~] Buckwell/Basalt adapter. The live smoke exercised the Basalt binary directly, not Saint's adapter path. The adapter-path check is being done separately; do not mark complete based on the direct smoke. No additional GPU work was started here. |
| Speed ladder | [~] The seven defects listed in older checklist prose were fixed in P12; that part was stale text, now corrected in `UPDATE-2-NOTES.md`. The lossless Update 2 bar still lacks a qualifying K>0 or stacked speedup, which requires GPU evidence. The Windows/macOS OS-specific explanation checks were simulated only and still need real-machine validation. |
| 40 | [~] Multi-engine adapters, including qwengine, Basalt, vLLM and SGLang. The implementation and simulated OS checks are documented; real Windows/macOS validation is still missing, and live engine validation requires a compatible installed engine/hardware. No CPU-only missing-code gap was identified. |
| 41 | [~] Engine recommender with estimate table. Current implementation and simulated OS checks are documented; live estimates/advice for unavailable engines and real Windows/macOS validation remain. No CPU-only missing-code gap was identified. |
| Engine catalog | [~] Advice-only catalog. Text/JSON and the read-only web route are present; remaining platform support evidence is simulated, not a real Windows/macOS run. No CPU-only missing-code gap was identified. |
| Graph bar: update2 | [~] The recorded lossless bar remains 39.74 decode / 469.6 prompt tok/s. The figure's faster output-changing bars do not qualify. A new qualifying lossless K>0 or stacked result needs GPU evidence. |
| 37 | [ ] Laplace campaign P1-P6. Not run; this requires the live GPU campaign. |
| 39 | [ ] DM draft to fawn. Only after release, and Jin sends it. Waiting on release and Jin. |
| 44 | [~] Update 1 commands on Windows and macOS. Simulated tests exist; validation on real Windows and macOS machines is missing. |
| 44b | [~] Apply/rollback persistence on Windows and macOS. Simulated tests exist; validation on real Windows and macOS machines is missing. |

## Checklist accuracy and scope

- Corrected items 23 and 24 from `[x]` to `[~]`: the notes say their no-draft acceptance remains open even though the checklist had marked them complete.
- Corrected item 33 from `[x]` to `[~]`: its controlled A/B was stopped before a verdict, and the later smoke measurements do not substitute for it.
- Removed the obsolete seven-defect list from the speed-ladder checklist description; P12 already fixed those defects. Kept the actual remaining speed-bar and real-platform evidence gaps.
- Kept item 32 open and left its decision to Jin.
- Items 25, 26 and 31 remain deferred to Update 3. Item 39 remains after release.
- The Jackie credit draft is marked complete as a draft; only Jin's approval is pending. The unbuilt roadmap is future scope, not an Update 2 deliverable. The P21 line records a completed historical GPU window, not a separate remaining task.

No remaining item showed a concrete CPU-only code or test gap that could be safely fixed without GPU evidence, a package install, or a real Windows/macOS machine. No code change was made and no completion was inferred.
