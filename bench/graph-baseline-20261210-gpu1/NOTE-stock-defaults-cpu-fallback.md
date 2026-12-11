# Partial run: stock defaults, did not fit, CPU fallback
Plain `llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -c 8192 -np 1 --metrics` on b12977 (Laplace, 16 GB VRAM, 14 GiB RAM) logged "common_fit_params: failed to fit params to free device memory" and ran on CPU at about 1.75-2.0 tok/s decode and 2.2-3.2 tok/s prompt.
Stopped on purpose after 4 prompts of rep 0 (Dec 10, ~7:30 PM MST) to keep the GPU window short. Kept as raw data, not a graph bar. The graph's base is redefined in PROTOCOL.md.


## Correction (Dec 10, 7:36 PM MST)
That CPU fallback was caused by Eros's launcher, not by stock llama.cpp. The launcher started the b12977 release binary without the LD_LIBRARY_PATH that Jin's qwen4.service sets (`/home/jin/llama.cpp/opt/llama-b12977:/home/jin/llama.cpp/opt/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64`). The CUDA backend never loaded, so the "failed to fit" message and the ~1.8 tok/s are invalid as a stock-defaults result. The same thing happened to the first try of the redefined base in `graph-baseline-20261210-gpu2/` (also ~1.8 tok/s, GPU at 645 MiB), which was stopped too. Both are kept as raw data only and are not graph data. The real graph runs are in `graph-baseline-20261210-gpu3/`.
