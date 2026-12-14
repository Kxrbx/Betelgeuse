# One-command setup for this fork on Windows: install `betelgeuse` and pull Qwen4.
# Default: download the prebuilt sm_89 zip (only the NVIDIA driver 551.61+ and python are needed).
# -Build: compile from source instead (needs CUDA toolkit, Visual Studio C++ workload, cmake, git).
# usage: powershell -ExecutionPolicy Bypass -File scripts\setup-fork.ps1 [-Build] [-NoModel] [-NoDraft]
param([switch]$Build, [switch]$NoModel, [switch]$NoDraft)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
function Die($t) { Write-Error "setup: $t"; exit 1 }

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Die "no NVIDIA driver found (nvidia-smi)" }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Die "python 3 is needed for the launcher (python.org or winget install Python.Python.3.12)" }
$python = (Get-Command python).Source
$wrapper = Join-Path $env:LOCALAPPDATA "Microsoft\WindowsApps\betelgeuse.cmd"   # already on PATH

if ($Build) {
    $root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    foreach ($t in "cmake", "nvcc", "git") {
        if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Die "missing '$t' (nvcc comes with the CUDA toolkit; reopen the terminal after installing)" }
    }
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
    $bin = "$root\build\bin\Release"; $launcher = "$root\tools\ux\betelgeuse.py"   # MSVC puts binaries in bin\Release
} else {
    $driver = [version](& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1).Trim()
    if ($driver -lt [version]"551.61") { Die "NVIDIA driver $driver is too old for CUDA 12.4; update to 551.61 or newer" }
    $dir = Join-Path $env:LOCALAPPDATA "betelgeuse\fork"
    $zip = Join-Path $env:TEMP "betelgeuse-fork-windows.zip"
    Write-Host "== downloading the prebuilt sm_89 build"
    try { Invoke-WebRequest "https://github.com/Kxrbx/Betelgeuse/releases/download/fork-windows/betelgeuse-0.10.0-windows-x86_64-cuda12.zip" -OutFile $zip }
    catch { Die "download failed ($($_.Exception.Message)); the release may not exist yet, or use -Build" }
    if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
    Expand-Archive $zip -DestinationPath $dir
    Remove-Item $zip
    $bin = "$dir\bin"; $launcher = "$dir\bin\betelgeuse.py"
}

@"
@echo off
set BETELGEUSE_BIN=$bin
"$python" "$launcher" %*
"@ | Set-Content -Path $wrapper
Write-Host "== installed $wrapper"

if (-not $NoModel) {
    $pullArgs = @("pull", "qwen4-35b-a3b"); if ($NoDraft) { $pullArgs += "--no-draft" }
    & $wrapper @pullArgs
    if ($LASTEXITCODE) { Die "model download failed" }
}
Write-Host "Done. Open a new terminal, then: betelgeuse run qwen4-35b-a3b"
