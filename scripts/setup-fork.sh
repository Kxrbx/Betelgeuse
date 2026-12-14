#!/usr/bin/env bash
# One-command setup for this fork: check deps, build for the local GPU, install `betelgeuse`, pull Qwen4.
# usage: scripts/setup-fork.sh [--no-model] [--no-draft]     env: PREFIX (default ~/.local), JOBS
set -euo pipefail

pull_args=()
for a in "$@"; do
  case "$a" in
    --no-model) no_model=1 ;;
    --no-draft) pull_args+=(--no-draft) ;;
    *) echo "usage: $0 [--no-model] [--no-draft]" >&2; exit 2 ;;
  esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
prefix=${PREFIX:-$HOME/.local}
die() { echo "setup: $*" >&2; exit 1; }

command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU/driver found (nvidia-smi)"
for t in cmake nvcc python3 git; do command -v "$t" >/dev/null || die "missing '$t' (nvcc comes with the CUDA toolkit)"; done
[ -f /usr/include/liburing.h ] || die "missing liburing headers (apt install liburing-dev)"

sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')
echo "== GPU SM$sm, building into $root/build"

cc=()
command -v ccache >/dev/null && cc=(-DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES="$sm" -DCMAKE_CUDA_ARCHITECTURES="$sm" -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_INKLING2_ENGINE=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF "${cc[@]}"
cmake --build "$root/build" --target bel-server bel-cli llama-ink2 -j "${JOBS:-$(nproc)}"

# the launcher finds <repo>/build/bin on its own; the wrapper only puts it on PATH
mkdir -p "$prefix/bin"
printf '#!/bin/sh\nexec python3 "%s/tools/ux/betelgeuse.py" "$@"\n' "$root" > "$prefix/bin/betelgeuse"
chmod +x "$prefix/bin/betelgeuse"
echo "== installed $prefix/bin/betelgeuse"

if [ -z "${no_model:-}" ]; then
  "$prefix/bin/betelgeuse" pull qwen4-35b-a3b "${pull_args[@]}"
fi

case ":$PATH:" in *":$prefix/bin:"*) ;; *) echo "Add to PATH: export PATH=\"$prefix/bin:\$PATH\"" ;; esac
echo "Done. Run: betelgeuse run qwen4-35b-a3b   (or: betelgeuse serve qwen4-35b-a3b)"
