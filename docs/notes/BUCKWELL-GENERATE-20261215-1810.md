# Buckwell generate live smoke test

## Result

Item 35 remains open. The scoped generate command exited with status 2 before model load:

```text
basalt: error: unknown argument: generate
```

No token IDs were generated. `nvidia-smi` compute-app samples at 18:10:43 and 18:10:44 showed no compute apps; the final check also showed none. The GPU had 551 MiB in use by the desktop and 6 to 7 percent reported utilization, so the Basalt process did not use the GPU. The process-name listing showed no game process.

## Pack and attempted command

The selected pack was `/home/jin/models/qwen4-basalt-nvfp4/Qwen4-35B-A3B-NVFP4.basalt`; the Swift pack was not used. Its SHA-256, `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`, matches Saint's registry. The model card for `jesdga/Qwen4-35B-A3B-Basalt` identifies `Qwen/Qwen4-35B-A3B` as the base and describes a quantized conversion built from Qwen's official BF16 checkpoint, with other tensors unchanged except the updated MTP weights. This is a stock-base conversion, not the Swift fine-tune. NVFP4 is quantized and **changes output** relative to stock Q4_K_M; this was to be an engine smoke test only, not a speed or output-identity claim.

The attempted command ran inside a user systemd scope with `MemoryMax=10G`, a 120-second timeout, a fresh `TMPDIR`, the small prompt token list `1,2,3`, and a three-token generation limit:

```text
systemd-run --user --scope -p MemoryMax=10G --setenv=TMPDIR=<fresh directory> \
  timeout --signal=INT --kill-after=5s 120s <basalt> generate \
  --model <NVFP4 pack> --tokens 1,2,3 --max-new 3
```

The scope started, but the binary rejected `generate` immediately with exit status 2. No tuning options were supplied. The explicit `--max-new 3` length cap is labeled **changes output** because it would truncate a longer answer; the command failed before generation. The separate `basalt generate --help` probe also reported `unknown argument: generate`; it did not import jinja2. The earlier `basalt serve --help` failure remains `ModuleNotFoundError: No module named 'jinja2'`. No package was installed and no model conversion was attempted.

## Evidence

- Run status and full CLI output: `/home/jin/saint-update2-20261210-1905/buckwell-generate-20261215-1810-evidence-20261215-181034-b214/run-status.txt` and `generate.log`
- GPU compute-app samples during the attempt: `/home/jin/saint-update2-20261210-1905/buckwell-generate-20261215-1810-evidence-20261215-181034-b214/gpu-compute-apps-during.csv`
- Preflight GPU and process-name listing: `/home/jin/saint-update2-20261210-1905/buckwell-generate-20261215-1810-evidence-20261215-181034-b214/preflight.txt`
- The fresh temporary directory was `/home/jin/saint-update2-20261210-1905/buckwell-generate-20261215-1810-tmp-20261215-181034-d507`.
- Pack source and conversion details: https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt

The first scope setup attempt used the incompatible `--wait` option and failed with `--wait may not be combined with --scope`; it did not launch the model. The recorded status above is from the corrected scope invocation.

Changes no engine setting without your explicit approval each time; every change is logged and reversible.
