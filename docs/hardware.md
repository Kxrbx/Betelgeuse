# Hardware compatibility

| Supported hardware | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | CUDA builds (SM86 prebuilt archive validated; other SMs via source build) |
| AMD / Intel GPUs, Apple silicon, CPU-only | Standard llama.cpp GGUF backends (generic GGUF path only) |

Betelgeuse-specific acceleration (Qwen4 BasinKV/NVFP4/DFlash2 tuning and the native
Inkling engine) is validated **only on NVIDIA GPUs** — specifically the prebuilt archive
targets SM86 (RTX 3060 12 GB reference system: i5-12400, 16 GB single-channel DDR4).
Other NVIDIA generations need a source build (`-DGGML_CUDA_ARCHITECTURES=<sm>`); performance
there is not claimed by the measurements in this repository.

Minimums for the validated profiles: 12 GiB VRAM, 16 GB system RAM, NVIDIA driver 580+
(CUDA 13.3 prebuilt). Less RAM still loads smaller contexts, but host-backed KV at
512K capacity needs ~3 GiB of history RAM at 512K (6 GiB at 1M) on top of pinned experts.

See [models](models.md) for per-model configurations and [installation](installation.md)
for platform notes.

## RTX 40 series (SM89), e.g. RTX 4080 16 GB

The prebuilt SM86 archive runs on SM89, but a native build lets nvcc target Ada directly.
Use the [build recipe](betelgeuse.md#configure-and-build) with the architecture set to 89:

```sh
cmake -S . -B build-sm89 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_NATIVE=ON -DGGML_CCACHE=ON \
  -DLLAMA_BUILD_INKLING2_ENGINE=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build-sm89 --target bel-server bel-cli llama-ink2 -j
```

Then point the launcher at it with `BETELGEUSE_BIN=$PWD/build-sm89/bin`.

On 16 GiB cards the launcher gives the Qwen4 expert cache the free VRAM (about 6656 MiB on a
16 GB card with UD-IQ4_XS, against 4096 MiB max on 12 GB cards). These sizes are not yet
measured on SM89; if a run hits OOM, pass a smaller `--moe-cache-mib` after the model args.
With 32 GB RAM there is headroom for host-backed KV (~3 GiB at 512K, ~6 GiB at 1M) on top of the pinned host experts.
