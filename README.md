<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/betelgeuse-brand-dark.svg">
    <img src="assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · LOCAL INFERENCE ENGINE</sub></p>

<p align="center"><b>More context. Less hardware. Extra Performance.</b><br>
High-performance local inference on the hardware you already own.</p>

<p align="center">
  <a href="#this-fork-rtx-4080-16-gb--qwen4">This fork</a> · <a href="#models">Models</a> · <a href="#install">Install</a> · <a href="#performance">Performance</a> · <a href="#hardware">Hardware</a> · <a href="#api">API</a> · <a href="#documentation">Documentation</a> · <a href="#support-betelgeuse">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest"><img src="https://img.shields.io/github/v/release/Betelgeuse-AI/Betelgeuse?label=release&color=B91C2E" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-success" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/Linux%20x86--64-CUDA%20SM86%20%C2%B7%20SM89-981E32" alt="Linux x86-64 CUDA SM86 and SM89">
  <a href="https://huggingface.co/Betelgeuse-AI"><img src="https://img.shields.io/badge/Hugging%20Face-Betelgeuse--AI-EDAA43" alt="Betelgeuse-AI on Hugging Face"></a>
  <a href="https://buymeacoffee.com/zyxciss"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Betelgeuse on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

Betelgeuse is a C++ inference engine based on llama.cpp, tuned to squeeze real throughput and very long context out of consumer GPUs. It runs Qwen4 GGUF models with host-backed NVFP4 KV cache (BasinKV) at up to 512K context on a 12 GB card, and Inkling 2 Mini natively from its original safetensors checkpoint — no conversion, no extra quantisation of target weights.

> [!NOTE]
> **This is a personal fork** of [Betelgeuse-AI/Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse), tuned for an **RTX 4080 16 GB (SM89) + 32 GB DDR5** with a Qwen4 focus. Everything below the fork section is the upstream README; upstream install links and release archives (SM86) do not include these changes, so use `scripts/setup-fork.sh` (see below).

## This fork: RTX 4080 16 GB + Qwen4

Upstream validates on an RTX 3060 12 GB. This fork adds defaults and fixes for 16 GiB Ada cards, mainly for **Qwen4-35B-A3B**.

> [!WARNING]
> **Not benchmarked yet.** None of these changes has been measured on an RTX 4080. The performance table further down is upstream's RTX 3060 numbers, not this fork's. If a run hits OOM, pass a smaller `--moe-cache-mib` after the model args.

### What changes on a 16 GiB+ GPU

| | Upstream (12 GB) | This fork (16 GiB+) |
| --- | --- | --- |
| Qwen4 default context | 4K | **64K** (`-c 65536`) |
| Qwen4 KV cache | q4_0 | **q8_0** (`-ctk q8_0 -ctv q8_0`) |
| Prefill ubatch | 2048 | **4096** (`--prefill-ubatch 4096`) |
| Expert cache | fixed, max 4096 MiB | **sized from free VRAM** on the selected GPU (~5.6 GiB at 64K on an idle 4080) |
| Inkling KV | k8v4 | i8r below 128K, k8v4 above |
| Native Inkling prefill GEMM | sm_86 only | sm_86 **and sm_89** |

12 GB cards keep upstream defaults. `--context` and any flags after the model args still win.

### New launcher flags

- `--n-cpu-moe N` (default 25): how many expert layers stay on the CPU. The expert cache grows or shrinks by 416 MiB per layer to match.
- `--no-draft`: turns off the DFlash2 draft model.

### Setup (one command)

Linux:

```sh
git clone https://github.com/Kxrbx/Betelgeuse && cd Betelgeuse
scripts/setup-fork.sh        # checks deps, builds for your GPU into ./build, installs `betelgeuse`, pulls Qwen4
betelgeuse run qwen4-35b-a3b
```

Needs the NVIDIA driver, CUDA toolkit (`nvcc`), `cmake`, `python3`, `git` and `liburing-dev`.

Windows (PowerShell) - nothing to build, only the NVIDIA driver (551.61+) and Python 3 are needed:

```powershell
git clone https://github.com/Kxrbx/Betelgeuse; cd Betelgeuse
powershell -ExecutionPolicy Bypass -File scripts\setup-fork.ps1
betelgeuse run qwen4-35b-a3b
```

This downloads the sm_89 build that the `fork-windows-release` GitHub Action publishes (run it from the Actions tab, or it runs on its own when its file changes on `main`), installs `betelgeuse` and pulls Qwen4. Open a new terminal afterwards so `betelgeuse` is on PATH. Add `-Build` to compile from source instead (needs the CUDA toolkit, Visual Studio 2022 "Desktop development with C++", `cmake`, `git`). Windows builds are not validated upstream (io_uring is stubbed out on Windows), so expect rough edges and report what you see.

Options: `--no-model` / `-NoModel` (skip the download), `--no-draft` / `-NoDraft` (skip the draft model). Source builds detect your GPU's SM (89 on a 4080). Manual cmake recipe: [docs/hardware.md](docs/hardware.md#rtx-40-series-sm89-eg-rtx-4080-16-gb).

### Find the best settings on your card

```sh
scripts/qwen4/sweep-16gb.sh            # all variants (Windows: scripts\qwen4\sweep-16gb.ps1)
scripts/qwen4/sweep-16gb.sh ncmoe23 ncmoe27   # a subset
```

Needs `betelgeuse` on PATH and the model pulled. It prints decode tok/s, 16K prefill tok/s and VRAM for `--n-cpu-moe` 23/25/27, 128K context, `--moe-cache-cpu-share 0.5`, draft n-max 4 and no draft.

### Bug fixes

**Qwen4 / BasinKV**
- Race in the host KV store: history past ~250K tokens could be read from a reused pinned buffer.
- `--prefill-ubatch` above 8192 no longer crashes (`write_rows` splits big batches).
- O(1) LRU for hot blocks and RAM history (was a linear scan per block).
- Layer-stream buffers (~600 MiB at 512K) freed after prefill so the expert cache gets that VRAM back.
- Expert-cache restore after prefill retries smaller instead of throwing.
- Oracle prefetch ordering fixed; NULL passed to `%s` in a log.

**Inkling 2**
- Server stops the engine when the client disconnects.
- A malformed token line no longer leaks output into the next request.
- Use-after-free at shutdown in embedded mode fixed; no more `exit(1)` from `kv_fit` in batch verify.
- Large pinned image buffers freed after each request; extra checkpoint and header checks.

**Launcher (`betelgeuse`)**
- `run` uses the same load flags as `serve`; `bel-cli` draft flag fixed.
- Resumes complete `.part` downloads offline; one quant per HF repo (`org/repo:QUANT`); `pull --repo` no longer pulls Inkling.
- Numeric driver check, working `update`, health check on the served host, Windows binaries.
- HF token is no longer sent to other hosts on redirects.

## Models

<details open>
<summary><img src="assets/qwen.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Recommended: **UD-IQ4_XS** from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (20.5 GB + 11.5 GB shards), drafted by [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (our DFlash2 MXFP4 draft, 212 MB). Also runs GSQ-RCO IQ3_XXS builds. Validated on RTX 3060 12 GB + 16 GB RAM: fastest short-context profile (legacy, expert cache 4096 MiB) and 512K BasinKV profile (expert cache 2560 MiB, hot KV 64 MiB). GPU-resident KV at 512K+ does not fit 12 GB — use host-backed NVFP4 KV.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Sizes, configurations and launch commands](docs/models.md#qwen4-35b-a3b-gguf) · [512K manual](docs/betelgeuse-512k.md)

</details>

<details>
<summary><img src="assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (native safetensors)</summary>

The original mixed-precision checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) runs natively — original routing preserved, all routed experts evaluated. Optional acceleration sidecars: [routing oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [MLA latent projection](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (experimental), [low-bit DSpark drafter](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Linux CUDA SM86 only for the native engine.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Model catalogue](docs/models.md#inkling-2-mini-native-safetensors) · [Engine guide](docs/betelgeuse.md)

</details>

<details>
<summary><b>Any GGUF model</b></summary>

Local files and Hugging Face repositories work directly — Betelgeuse adds its acceleration only where the architecture matches, and never downloads Inkling-specific sidecars for other models:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # raw bel-server passthrough
```

Not every upstream llama.cpp model is validated. See [supported models](docs/models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, driver 580+). No sudo needed; models and config live outside the install directory and survive upgrades.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Pin a version instead: replace `latest` with a tag, e.g. `releases/download/v0.9.0/install.sh`, or pass `--version 0.9.0` to the installer. Then add the bin directory to your PATH (the installer prints the exact line for your shell):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish: `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: GGUF packages via `install.ps1` from the release page (native Inkling execution is Linux-only). Source builds: [Building from source](docs/build.md).

## Running and serving models

```sh
betelgeuse models        # supported models + installed status
betelgeuse pull <model>  # download model (+ draft/sidecars where applicable)
betelgeuse run <model>   # terminal chat
betelgeuse serve <model> # OpenAI-compatible server + dashboard on 127.0.0.1:8080
betelgeuse launch        # interactive picker (detects GPU/RAM, auto-allocates)
betelgeuse -dev <flags>  # raw bel-server passthrough
```

`betelgeuse launch` detects your GPU/VRAM/RAM, shows compatible configurations first (validated recommendations vs estimates), and asks Chat or Server. Direct commands stay scriptable. Raw engine access remains available as `bel-server` / `bel-cli`.

## Performance

Measured on the reference system — RTX 3060 12 GB, i5-12400, 16 GB single-channel DDR4 — greedy decoding unless stated. Prefill, ordinary decode and speculative throughput are different quantities; configurations are labelled, not mixed.

<p align="center"><img src="assets/perf-qwen4.svg" alt="Qwen4 performance highlights: prefill 2325 tok/s, batched coding up to 195 tok/s" width="760"></p>

| Workload | Result | Config |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 (cold/warm varies) |
| Qwen4 prefill @8K, 512K BasinKV | 2033 tok/s warm | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 ordinary decode | 69.1 tok/s | legacy cache 4096 |
| Qwen4 batched DFlash2 coding | 195.3 tok/s peak (~190 sustained) | legacy cache 4096 |
| Qwen4 BasinKV decode @8K populated | 128.9 tok/s | 512K capacity, cache 2560 MiB |
| Inkling 2 Mini (native, oracle) | 48.4 tok/s median | v0.8.0 validated suite |

512K is a validated *capacity* with BasinKV host-backed KV; populated generation is validated to 64K (UD target). Full tables with provenance: [Benchmarks](docs/benchmarks.md).

## Dashboard and terminal monitor

Start the server and open `/betelgeuse`; `bel-monitor` attaches to running servers for live telemetry without loading a second model.

### Interface preview

<p align="center"><img src="assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse web dashboard with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<p align="center"><img src="assets/betelgeuse-monitor-preview.png" alt="Betelgeuse terminal monitor with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<sub>These previews use illustrative demo telemetry from the supplied interface references. Their sample values are not benchmark results.</sub>

The monitor finds Betelgeuse servers started by the current user. Use `--url URL` only to select a remote or otherwise undiscovered endpoint.

See [GUI and TUI](docs/gui-tui.md) for remote connections, API keys and controls.

## Hardware

| Supported hardware | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | [Hardware compatibility](docs/hardware.md) |
| Other llama.cpp backends (Vulkan, Metal, SYCL, CPU) | Generic GGUF path; Betelgeuse Qwen4/Inkling speedups (BasinKV, NVFP4, native Inkling) are NVIDIA-validated, SM86 reference |

Validated minimums: 12 GiB VRAM, 16 GB RAM, driver 580+. See [hardware](docs/hardware.md).

## API

The server is OpenAI-compatible and binds to `127.0.0.1` by default.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a rust fibonacci function."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a rust fibonacci function."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Coding agents (OpenCode, Continue, etc.) point at the same base URL with any API key. Capabilities such as tool calling depend on the model/template — see [server docs](tools/server/README.md) and [speculative decoding](docs/speculative.md) notes. Remote binding (`--host 0.0.0.0`) and `--api-key` are documented in [GUI/TUI](docs/gui-tui.md); don't expose an unauthenticated server beyond localhost.

## Documentation

- [Installation and upgrades](docs/installation.md)
- [Supported models](docs/models.md)
- [Qwen4 and 512K BasinKV](docs/betelgeuse-512k.md)
- [Inkling 2 Mini engine guide](docs/betelgeuse.md)
- [NVFP4 KV and host store](tools/qsa-host/README.md)
- [Speculative decoding (DFlash2, DSpark, ngram-mod)](docs/speculative.md)
- [MLA](docs/mla.md) · [Routing oracle](docs/oracle.md) · [ngram-mod](docs/ngram-mod.md)
- [Hardware compatibility](docs/hardware.md)
- [Server and API](tools/server/README.md)
- [Dashboard and terminal monitor](docs/gui-tui.md)
- [Benchmarks](docs/benchmarks.md)
- [Building from source](docs/build.md) · [Troubleshooting](docs/troubleshooting.md)

## Support Betelgeuse

**Help keep Betelgeuse open to everyone.** A coffee helps fund development and testing on more hardware.

<a href="https://buymeacoffee.com/zyxciss"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Betelgeuse" height="48"></a>

## Contributing, credits and licence

Betelgeuse is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — see [AUTHORS](AUTHORS) and third-party notices in each release archive. Native Inkling components come from Strata lineage; provenance is kept in `tools/inkling2/LICENSE.Strata` and `tools/inkling2/CONTRIBUTING.md`. Target model weights remain under their own licences (Qwen, Thinking Machines Lab).

Contributions welcome: keep changes scoped, don't regress validated profiles, and add tests for CLI/config changes. AI-generated code is allowed; the submitting user owns every line (see [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md)).

Licence: MIT — see [LICENSE](LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
