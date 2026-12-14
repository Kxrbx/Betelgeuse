# Windows port of sweep-16gb.sh: decode/prefill/VRAM per launcher variant on a 16 GiB card.
# usage: powershell -ExecutionPolicy Bypass -File scripts\qwen4\sweep-16gb.ps1 [variant ...]   (default: all)
# env: BETELGEUSE (launcher, default betelgeuse), PORT (default 8089), PREFILL_TOKENS (default 16000)
param([string[]]$Variants)
$bel = if ($env:BETELGEUSE) { $env:BETELGEUSE } else { "betelgeuse" }
$port = if ($env:PORT) { $env:PORT } else { 8089 }
$prefill = if ($env:PREFILL_TOKENS) { [int]$env:PREFILL_TOKENS } else { 16000 }

$v = [ordered]@{
    ncmoe25 = "--n-cpu-moe 25"; ncmoe23 = "--n-cpu-moe 23"; ncmoe27 = "--n-cpu-moe 27"
    ctx128k = "--context 131072"; share05 = "--moe-cache-cpu-share 0.5"; nmax4 = "--spec-draft-n-max 4"; nodraft = "--no-draft"
}
if (-not $Variants) { $Variants = @($v.Keys) }

function Complete($items, $n) {
    $text = if ($items) { (0..($items - 1) | ForEach-Object { "item$($_ % 997) is listed in section $($_ % 31)." }) -join " " } else { "" }
    $body = @{ prompt = "$text`nWrite a Python function that merges two sorted lists, with tests.`n"; n_predict = $n; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    (Invoke-RestMethod "http://127.0.0.1:$port/completion" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900).timings
}

foreach ($name in $Variants) {
    $log = New-TemporaryFile
    $p = Start-Process $bel -ArgumentList (@("serve", "qwen4-35b-a3b", "--port", $port, "--no-webui") + $v[$name].Split(" ")) `
        -PassThru -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    try {
        $up = $false
        for ($i = 0; $i -lt 600 -and -not $p.HasExited; $i++) {
            try { Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2 | Out-Null; $up = $true; break } catch { Start-Sleep 1 }
        }
        if (-not $up) { "{0}: server exited, see {1}.err" -f $name, $log; continue }
        $dec = "{0:N1}" -f (Complete 0 256).predicted_per_second
        $pre = Complete ([int]($prefill / 10)) 1   # ~10 tokens per filler sentence
        $vram = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
        "{0,-10} decode {1,6} tok/s   prefill {2:N0} ({3} tok) tok/s   VRAM {4} MiB" -f $name, $dec, $pre.prompt_per_second, $pre.prompt_n, $vram
    } catch { "{0}: {1}" -f $name, $_.Exception.Message }
    finally { taskkill /T /F /PID $p.Id 2>&1 | Out-Null; Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue }
}
