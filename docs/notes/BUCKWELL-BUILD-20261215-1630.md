# Buckwell build record

## Source

- The Buckwell source was not present in the supplied Basalt checkout or the inspected Buckwell-named scratch directories.
- Cloned `https://github.com/fawnster/buckwell-v1` into `/home/jin/saint-update2-20261210-1905/buckwell-v1-source-20261215-163407-x91` at shallow HEAD `c43d3bb`.
- The clone's Linux build script pins Basalt commit `7611a96c5cda45d202ad3ce5ff9154935c47d96b` and checks the Buckwell patch SHA-256 `95ee3932faf48c230ba6ce1d61e7aef08d1120dbcd7756cca90f2982c844b620`.
- That pinned commit was available in the existing `/home/jin/saint-update2-20261210-1905/engines/basalt-p29-20261211-213831` repository. The existing checkout was not modified. A source snapshot was extracted to `/home/jin/saint-update2-20261210-1905/buckwell-basalt-src-20261215-163407-f06`, then the verified patch was applied.

## Build

- The build script requires GCC/G++ 13+, CUDA Toolkit 13+, and CMake 3.24+. These were available as GCC/G++ 16.2.1, CUDA 13.5.37, and CMake 4.5.1. Ninja 1.13.2 was also available.
- CMake configured the patched `qwen4exp` target for CUDA architecture 120 in `/home/jin/saint-update2-20261210-1905/buckwell-basalt-build-20261215-163407-f06`.
- `cmake --build /home/jin/saint-update2-20261210-1905/buckwell-basalt-build-20261215-163407-f06 --target basalt -j 4` succeeded without sudo. It produced `/home/jin/saint-update2-20261210-1905/buckwell-basalt-src-20261215-163407-f06/bin/basalt`, an executable of 274326888 bytes with SHA-256 `121d28b145aa85ffa3152da7a2f70aca38ecc2fc96478992d7ea61ffbd48da01`.
- Compilation emitted non-fatal compiler warnings. No Python environment or system package installation was needed for this manual CMake build.

## Adapter and validation status

- The adapter remains opt-in and advice-only. Its existing `SAINT_BUCKWELL_BIN` setting can point to the built executable; no adapter launch behavior was changed.
- A live GPU test is still owed. No live test happened. No server, model, or GPU workload was launched, and no model weights were used.
- Changes no engine setting without your explicit approval each time; every change is logged and reversible.
