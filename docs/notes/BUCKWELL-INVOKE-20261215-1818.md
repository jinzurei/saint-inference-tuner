# Buckwell live generation smoke test

## Result

A live GPU generation completed on the stock-base NVFP4 pack. The binary's synopsis showed `basalt generate ...`, but the binary does not accept `generate` as a subcommand. `basalt generate --help` exited 2 with `basalt: error: unknown argument: generate`. Its generation driver parses flags directly, so the accepted form omits that word:

```text
basalt --model FILE.basalt --tokens "1,2,3" [options]
```

This is confirmed by `src/program/generate.cpp`, which passes `argc` and `argv` to the generation driver, and `src/program/cli/arguments.cpp`, which recognizes `--model`, `--tokens`, and `--max-new` as arguments and rejects unrecognized arguments. No model conversion or package installation was done.

## Run

Model: `/home/jin/models/qwen4-basalt-nvfp4/Qwen4-35B-A3B-NVFP4.basalt`, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`. This is the stock-base NVFP4 pack, not the Swift pack. NVFP4 changes output relative to stock Q4_K_M. This was a smoke test, not a speed claim.

Immediately before the run, the RTX 5060 Ti showed 551 MiB used and 7 percent utilization, with no compute-app rows. The game-process name check found no matching processes. The 24 compute-app samples span 18:19:23 to 18:19:35 MST: 22 recorded the Basalt process, PID 2925988, using up to 14996 MiB; the first and last samples showed no compute apps.

Exact command:

```text
systemd-run --user --scope -p MemoryMax=10G --setenv=TMPDIR=/home/jin/saint-update2-20261210-1905/buckwell-invoke-evidence-20261215-1818-a91c timeout --signal=INT --kill-after=5s 120s /home/jin/saint-update2-20261210-1905/engines/basalt-p29-20261211-213831/bin/basalt --model /home/jin/models/qwen4-basalt-nvfp4/Qwen4-35B-A3B-NVFP4.basalt --tokens "1,2,3" --max-new 3
```

Exit status: `0`. The 120-second timeout did not fire. `--max-new 3` changes output by limiting generation length.

```text
prompt  : 1 2 3
output  : 4 5 6
```

The output is token IDs, not decoded text.

Raw command, full engine output, exit status, top-level help, rejected-subcommand output, and compute-app samples are in `/home/jin/saint-update2-20261210-1905/buckwell-invoke-evidence-20261215-1818-a91c/`.

The live invocation smoke gate passed. This does not claim output identity with Q4_K_M or a benchmark result.

Changes no engine setting without your explicit approval each time; every change is logged and reversible.
