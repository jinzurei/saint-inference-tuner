| config | your decode | your long prefill | your SVG+JS | same tokens every rep | Laplace decode / prefill / SVG+JS |
|---|---|---|---|---|---|
| base | 27.85 | 253.7 | 35.78 | yes | 33.70 / 331.0 / not run |
| ik-q4km-ncm14 | not run | not run | not run | n/a | 63.47 / 1014.2 / 63.46 |
| nvfp4-ncm12 | not run | not run | not run | n/a | 55.99 / 1233.5 / 57.39 |
| nvfp4-ik-deferple-ncm14 | 59.85 | 985.4 | 56.95 | yes | 59.03 / 1008.7 / 59.10 |
| nvfp4-dflash2-ncm18 | not run | not run | not run | n/a | 49.36 / 472.6 / 69.43 |

Every config except base changes output relative to stock llama.cpp on Q4_K_M (different engine, KV q8_0, NVFP4 file or drafting), so each one is opt-in.
