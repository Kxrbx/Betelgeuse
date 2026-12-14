#!/usr/bin/env bash
# Qwen4 decode/prefill sweep for 16 GiB cards. Each variant starts bel-server through the launcher,
# runs a short decode and a long prefill on /completion, then prints tok/s.
# usage: scripts/qwen4/sweep-16gb.sh [variant ...]   (default: all)
# flags unknown to the launcher go to bel-server, last value wins
# env: BETELGEUSE (launcher, default betelgeuse), PORT (default 8089), PREFILL_TOKENS (default 16000)
set -euo pipefail

BEL=${BETELGEUSE:-betelgeuse}
PORT=${PORT:-8089}
PREFILL_TOKENS=${PREFILL_TOKENS:-16000}

declare -A V=(
  [ncmoe25]="--n-cpu-moe 25"
  [ncmoe23]="--n-cpu-moe 23"
  [ncmoe27]="--n-cpu-moe 27"
  [ctx128k]="--context 131072"
  [share05]="--moe-cache-cpu-share 0.5"
  [nmax4]="--spec-draft-n-max 4"
  [nmax5]="--spec-draft-n-max 5"
  [nmax6]="--spec-draft-n-max 6"
  [nmax8]="--spec-draft-n-max 8"
  [pmin03]="--spec-draft-p-min 0.3"
  [ctxcp8]="--ctx-checkpoints 8"
  [nodraft]="--no-draft"
)
ORDER=(ncmoe25 ncmoe23 ncmoe27 ctx128k nmax4 nmax6 nmax8 pmin03 nodraft)
[ $# -gt 0 ] && ORDER=("$@")

prompt_json() {
  python3 - "$1" "$2" <<'EOF'
import json, sys
n, items = int(sys.argv[1]), int(sys.argv[2])
text = " ".join(f"item{i % 997} is listed in section {i % 31}." for i in range(items)) if items else ""
print(json.dumps({"prompt": text + "\nWrite a Python function that merges two sorted lists, with tests.\n",
                  "n_predict": n, "temperature": 0, "cache_prompt": False}))
EOF
}

run_one() {
  local name=$1 flags=$2 log
  log=$(mktemp)
  # shellcheck disable=SC2086
  "$BEL" serve qwen4-35b-a3b --port "$PORT" --no-webui ${flags} >"$log" 2>&1 &
  local pid=$!
  for _ in $(seq 600); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$pid" 2>/dev/null || { echo "$name: server exited, see $log"; return; }
    sleep 1
  done
  local dec pre vram
  dec=$(prompt_json 256 0 | curl -s "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' -d @- \
        | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print("%.1f" % t["predicted_per_second"])') || dec=fail
  # ~10 tokens per filler sentence
  pre=$(prompt_json 1 $((PREFILL_TOKENS / 10)) | curl -s "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' -d @- \
        | python3 -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print("%.0f (%d tok)" % (t["prompt_per_second"], t["prompt_n"]))') || pre=fail
  vram=$(nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "${CUDA_VISIBLE_DEVICES%%,*}"} --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  printf '%-10s decode %6s tok/s   prefill %s tok/s   VRAM %s MiB\n' "$name" "$dec" "$pre" "$vram"
  # the launcher does not forward SIGTERM to bel-server
  pkill -TERM -P "$pid" 2>/dev/null || true; kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  rm -f "$log"
}

for name in "${ORDER[@]}"; do run_one "$name" "${V[$name]}"; done
