# Step 33 looped-model storage A/B plan

Status: protocol and guarded runner updated Dec 15 2026. Results are in
`AB33-20261215-2033.md`. Do not run it while another GPU measurement is active.

## What step 33 is

From docs/notes/UPDATE-2-NOTES.md, the checklist line under "Looped models":
"[~] 33 looped-model storage A/B". It is the measurement behind plan item 15
("Test storage behavior with warm reused experts"). An earlier shell draft lives at
bench/looped_mmap_dio/run_ab.sh; the runner here (bench/ab_step33/run_ab.py) is
the Python version with the same gates and pairing, plus the step-5
anytime-valid analysis built in.

Why the question is open: on a looped model each physical expert is read once
per pass and reused 2-3 times per token, so page-cache residency may favor
the default storage mode under memory pressure. Direct I/O was reverted by default on Qwen4 after
the step-8 live A/B showed no clear win, and the graph and A/B runs disagree
on the size of the direct I/O effect (the cause is not established). Step 33
asks the same keep-or-revert question on a looped model.

## Arms

- A (current default): llama-server with -lm mmap
- B (candidate): llama-server with -lm dio
Both flags are in both reference help files in bench/kimi-prompts/ref/.

Server and layout (shared between both arms, using the smaller CPU expert
profile after the original profile tripped the RAM guard):

- binary: /home/jin/llama.cpp/opt/llama-b12977/llama-server (Jin's stock b12977 build)
- model: /home/jin/models/inkling2-mini-20261210-1905/Inkling-2-Mini-IQ4_NL.gguf
  (stock ggml-org file, looped; smoke runs gave 41-43 tok/s decode)
- flags: -c 8192 -np 1 -ngl 99 --n-cpu-moe 6 -fa on --cache-ram 0
  --host 127.0.0.1 --port 18191 --metrics
- the model file is only read; no setting of the model itself is touched.

## Prompts

The 6 fixed graph-v1 prompts (code, math, json, prose, agentic, and the
~3.4k-token long prefill) via bench/graph_protocol/run_bench.py: one request
at a time, greedy (temperature 0, top_k 1, seed 1), 256 tokens, prompt cache
off. Prompt tok/s and decode tok/s are recorded separately for every prompt;
identity is the md5 of the returned token IDs.

## Reps and pairing

Paired and interleaved like the step-8 check: start with 2 pairs and extend
to 4 only when those first pairs finish without a resource abort. Alternate
order (pair 1 runs A then B, pair 2 runs B then A, and so on) so slow drift
cancels. Each measure call is one full run_bench pass (6 prompts x 1 rep)
against a fresh server started for that arm; run_bench's own warm-up request
is discarded. The analysis uses the same confidence sequences as
saint_observer.speedcheck with alpha 0.05, warmup 0 (each arm already gets
run_bench's warm-up), metric decode_tps, and min_pairs 3 before a verdict can
be taken; prompt tok/s and decode tok/s each get their own anytime-valid
interval and are reported separately.

Before every arm, record available RAM and used swap. During each arm, sample
those counters while loading and benchmarking. Abort the current arm and
record the reason if available RAM drops below 3 GiB or used swap grows by
more than 2 GiB from that arm's starting value. Launch the runner in a 12 GiB
user systemd scope with an outer timeout:

```
systemd-run --user --scope --property=MemoryMax=12G --property=RuntimeMaxSec=10800 python3 bench/ab_step33/run_ab.py
```

The launcher supplies the cgroup memory limit and overall timeout; the Python
runner separately enforces RAM and swap guards. Do not invoke the runner bare.

## Pass rule

The same keep-or-revert rule as step 8 (saint_observer.dio_check.keep_or_revert):

- KEEP direct I/O on this looped model only if decode is faster with the whole
  95% anytime-valid interval above zero, AND prompt speed is not clearly worse
  (its interval upper is not below zero), AND the token output is identical
  between A and B on all 6 prompts.
- Decode faster but prompt clearly worse: ASK Jin; no default change.
- Anything else (no clear decode win): stay on mmap.
- Any output difference between arms: stay on mmap. The runner reports
  this as decision "no change" (it is not an open inconclusive; the pass
  rule already decided).
- Direct I/O stays reverted by default; this A/B is the only way it comes back.

## Gates (the runner refuses to start when any of these trips)

- GPU busy: compute apps hold more than 512 MiB (nvidia-smi query), or the GPU
  state cannot be read at all (fail-safe).
- A game is running: /proc cmdlines matching steam, minecraft, gamescope,
  proton or java (the same list as the shell draft).
- Missing input: the server binary, the model file, or run_bench.py.
- The output directory already exists (it must be new).

## Output

Output identity is assessed only when every run has exactly one digest for
each of the six graph-v1 prompts; incomplete coverage is reported as
unassessed and cannot produce a keep decision.

The runner creates a NEW directory bench/ab_step33/out-YYYYMMDD-HHMMSS and
writes only into it: launch.log, one sub-directory per arm run (server.log,
bench output with runs.jsonl / meta.json / summary.json, bench.log),
ab_result.json (pairs, intervals, storage decision, speed measurement verdict,
identity, per-pair noise and a pairs-needed power estimate) and report.md with
prompt and decode shown separately, per-pair differences, and the power
context, including why it cannot be estimated when no complete pair exists.
It deletes nothing and changes no boot, service
or engine setting. Exit codes: 0 done, 2 usage, 3 GPU busy or unknown,
4 game running, 5 output dir collision, 6 missing input, 7 a server failed to
come up, 8 an arm was aborted by a safety/resource/benchmark condition.

To re-check a saved comparison without starting a server or checking GPU/game
gates, run:

```
python3 bench/ab_step33/run_ab.py --analyze-recorded path/to/ab_result.json
```

This prints a fresh report from the saved per-run records. The input file is
read-only; incomplete pairs remain partial analysis and cannot produce a
storage decision.
