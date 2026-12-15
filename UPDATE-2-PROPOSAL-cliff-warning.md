## Phase 32 (proposed, Dec 14, 2026): Cliff early warning (zram approach rate)

- Status: proposed. Jin approved adding this idea to the Update 2 plan (Dec 14, 2026). Nothing is built, and this note changes no code.
- Filing note: the repo was on update-2-dev but the working tree was dirty (uncommitted P31 work), so this phase is filed here, uncommitted, instead of being appended to UPDATE-2-NOTES.md. UPDATE-2-NOTES.md itself is unchanged and its last section is Phase 27. Phases 28 to 31 appear as work folders (p28 to p31d), so the next number is 32.
- Source: PhysLib assessment, section "Round 2: new paths" (box: /workspace/setun-saint/physlib-assessment.md, R2.2 S1, R2.3, R2.6). PhysLib was only the inspiration (early-warning signals before phase transitions). Saint does not depend on PhysLib.

### Idea
- A report-only "cliff approaching" warning for Saint v0.1 (observer). It flags a coming zram cliff (regime axis D) before the slowdown happens, instead of waiting for the zram level thresholds to trip.

### Inputs (per request, all already readable by Saint)
- prompt ms per token, compared with the measured profile at the same prompt length
- server major faults
- zram used
- page cache (Cached)
- MemAvailable
- swap-out (pswpout)

### Signals
- Primary: the zram fill rate plus the page-cache drain rate over the last N requests or W seconds.
- Secondary features only: rolling variance and lag-1 autocorrelation of the length-normalized slowdown.

### Offline evidence (existing cache-ram logs, box)
- Logs: crexp/runs_heavy.jsonl and crexp/runs_prefix.jsonl under /workspace/saint-research/saint-stage/.
- Variance and lag-1 autocorrelation did NOT lead the cliff. The slowdown jumps within one or two requests, and variance rises at the jump, not before it.
- The zram fill rate did lead: in prefix_4_cr8192, zram went 5.1 -> 6.1 GB while short-prompt TTFT was still 1.1 s, then the next request had TTFT 3.5 s (zram 7.7 GB).
- Limits: only 3 cliff sessions, thresholds chosen post hoc, and the lab driver is not production traffic. Treat as a hypothesis.

### Output
- A "cliff approaching" flag plus its lead time (in requests or seconds), next to the existing zram level, in the daily regime-vs-config mismatch report.
- Observe-only: no config changes, no restarts, never edits the model.

### Acceptance test
- Replay the crexp logs offline and compare against the current zram level thresholds.
- Keep the feature only if it warns earlier than the level thresholds, with acceptable false alarms (for example, no false alarms in the cache-ram 0 and 2048 sessions).
- Kill criterion: if the approach rate gives no more lead than the existing zram level thresholds, drop it.

### Considered, not new (data-movement ideas checked against prior art)
- Lossless compressed transport (DFloat11 weights, KV transform coding) and predictive expert prefetch (ProMoE, PowerInfer, KTransformers) are existing work, so they are not new paths for Saint.
