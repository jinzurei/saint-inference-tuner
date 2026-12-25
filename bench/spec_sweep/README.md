# Spec sweep driver

`run_spec_sweep.sh TS` sweeps the candidate speculative decoding configs from
`src/saint_observer/spec_candidates.py` on the b12977 llama-server build and
writes one graph-protocol result per candidate to a NEW directory
`bench/spec-sweep-TS/`. The output feeds `src/saint_observer/draft_policy.py`
(build step 14), which picks a config per workload class only when output is
identical to the baseline and the median decode gain is at least 3 percent.

Run it only in a GPU window:

```sh
bash bench/spec_sweep/run_spec_sweep.sh 20261212-a
```

What it does, in order:

1. Refuses (exit 3) when GPU memory is held by any compute app, and (exit 4)
   when a game process is running. Exit 5 means the output directory already
   exists; pick a new TS. Exit 6 means a server binary, model, or draft file
   is missing.
2. Starts its OWN llama-server per candidate on port 18190 with the base
   flags (`-m ... -c 8192 -np 1 -ngl 99 --n-cpu-moe 22 -fa on --cache-ram 0
   --metrics`) plus the candidate's `-md FILE --spec-type T
   --spec-draft-n-max N`, waits for `/health`, runs
   `bench/graph_protocol/run_bench.py --reps 1`, then stops only that server.
3. Candidates: `none` (the baseline), `draft-mtp` with n_max 1/2/3,
   `draft-dflash2` with n_max 3/7, `ngram-mod`, and the stacked
   `draft-mtp,ngram-mod` and `draft-dflash2,ngram-mod`.

Draft files (read only, never modified):

- MTP: `/home/jin/models/qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf`
- DFlash2: `/home/jin/models/qwen4/saint-addons-2026-12-05/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`

Every candidate is output-neutral by construction (the target model verifies
every drafted token), and `run_bench.py` records `tokens_md5`, `draft_n`, and
`draft_accepted` per prompt so the policy step can confirm identity and
compute acceptance rates. The script deletes nothing; each run gets a fresh
directory.
