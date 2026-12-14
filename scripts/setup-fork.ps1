# One-command setup for this fork on Windows: check deps, build for the local GPU, install `betelgeuse`, pull Qwen4.
# usage: powershell -ExecutionPolicy Bypass -File scripts\setup-fork.ps1 [-NoModel] [-NoDraft]
param([switch]$NoModel, [switch]$NoDraft)
$ErrorActionPreference = "Stop"
function Die($t) { Write-Error "setup: $t"; exit 1 }

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Die "no NVIDIA driver found (nvidia-smi)" }
foreach ($t in "cmake", "nvcc", "python", "git") {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Die "missing '$t' (nvcc comes with the CUDA toolkit; reopen the terminal after installing)" }
}
# the VS generator needs the C++ workload; vswhere ships with Visual Studio / Build Tools
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere) -or -not (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)) {
    Die "Visual Studio 2022 (or Build Tools) with the 'Desktop development with C++' workload is required"
}

$sm = ((& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()).Replace(".", "")
Write-Host "== GPU SM$sm, building into $root\build"
cmake -S $root -B "$root\build" -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON `
    -DGGML_CUDA_ARCHITECTURES=$sm -DCMAKE_CUDA_ARCHITECTURES=$sm -DGGML_NATIVE=ON `
    -DLLAMA_BUILD_INKLING2_ENGINE=ON -DLLAMA_BUILD_SERVER=ON `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
if ($LASTEXITCODE) { Die "cmake configure failed" }
cmake --build "$root\build" --config Release --target bel-server bel-cli llama-ink2 --parallel
if ($LASTEXITCODE) { Die "cmake build failed" }

# WindowsApps is already on PATH; MSVC puts binaries in build\bin\Release
$wrapper = Join-Path $env:LOCALAPPDATA "Microsoft\WindowsApps\betelgeuse.cmd"
@"
@echo off
set BETELGEUSE_BIN=$root\build\bin\Release
"$((Get-Command python).Source)" "$root\tools\ux\betelgeuse.py" %*
"@ | Set-Content -Path $wrapper
Write-Host "== installed $wrapper"

if (-not $NoModel) {
    $pullArgs = @("pull", "qwen4-35b-a3b"); if ($NoDraft) { $pullArgs += "--no-draft" }
    & $wrapper @pullArgs
    if ($LASTEXITCODE) { Die "model download failed" }
}
Write-Host "Done. Run: betelgeuse run qwen4-35b-a3b   (or: betelgeuse serve qwen4-35b-a3b)"
