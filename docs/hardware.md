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

On 16 GiB cards the launcher sizes the Qwen4 expert cache from the free VRAM (`memory.total -
memory.used` from nvidia-smi, on the `CUDA_VISIBLE_DEVICES` GPU or the largest one): about 5120 MiB
on an idle 16 GB card with UD-IQ4_XS at 128K, against 4096 MiB max
on 12 GB cards. Qwen4 defaults on 16 GiB+ are `-c 131072` (65536 when less than 2 GiB of expert cache
would remain, for example with a busy desktop) with `-ctk q8_0 -ctv q8_0` (only 10 of 40 layers hold KV;
416 MiB per 32K is reserved) and `--prefill-ubatch 4096`; 12 GB cards keep `-c 4096` and q4_0 KV.
Set the same window in your client: with `--context N` the server refuses any request of N tokens or
more with `exceed_context_size_error`, and the generation stops when N is full (context shift is off by
default and is not validated with the QSA indexer). `--n-cpu-moe N` (default 25) moves expert layers between the CPU and the GPU; the expert
cache shrinks or grows by 416 MiB per layer to match. `--no-draft` turns off the DFlash2 draft. Inkling on 16 GiB+ uses the
server default KV (i8r) below 128K context and k8v4 above. `--context` and extra flags after the
model args still win. These sizes are not yet measured on SM89; if a run hits OOM, pass a smaller
`--moe-cache-mib` after the model args.
To find the best split on your card, run `scripts/qwen4/sweep-16gb.sh` (needs `betelgeuse` on PATH and the
model pulled). It prints decode tok/s, 16K prefill tok/s and VRAM for `--n-cpu-moe` 23/25/27, 128K
context, draft n-max 4/6/8, draft p-min 0.3 and no draft. Other variants: `nmax5`, `share05`, `ctxcp8`. Pass variant names to run a subset.
With 32 GB RAM there is headroom for host-backed KV (~3 GiB at 512K, ~6 GiB at 1M) on top of the pinned host experts.
