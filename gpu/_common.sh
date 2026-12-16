# Shared by every gpu/ script. Sourced, not executed.
set -uo pipefail
GPU_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$GPU_DIR/.." && pwd)"
# Exported, because the Python heredocs in bootstrap.sh read it from the
# environment. Without the export, one of them fell back to "." and wrote the
# model lock relative to the current directory, and the other raised
# KeyError: 'ROOT' and skipped the weight download entirely -- which the 16
# December bootstrap log shows, followed by "the weights are not local yet".
# The run continued and the first training fetched the weights itself, so the
# failure cost time rather than correctness, and nothing reported it.
export ROOT GPU_DIR
VENV="${BOUSSOLE_VENV:-$ROOT/.venv-gpu}"
PY="$VENV/bin/python"
RUNS="${BOUSSOLE_RUNS:-$ROOT/runs}"
LOGS="$RUNS/logs"
STATE="$RUNS/pipeline_state.json"
mkdir -p "$LOGS"

say()  { printf '\n=== %s\n' "$*"; }
info() { printf '  %s\n' "$*"; }
die()  { printf '  ERROR: %s\n' "$*" >&2; exit 1; }

need_venv() {
  [ -x "$PY" ] || die "no virtual environment at $VENV. Run gpu/bootstrap.sh first."
}

# Free VRAM on the least-busy card, in GB. 0 when there is no GPU.
free_vram_gb() {
  command -v nvidia-smi >/dev/null 2>&1 || { echo 0; return; }
  local mb
  mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
  echo $(( ${mb:-0} / 1024 ))
}

# Refuses to start a phase that cannot fit. A shared machine means the card
# may be busy, and an OOM twenty minutes in costs more than a check.
require_vram() {
  local need="$1" name="$2" have
  have=$(free_vram_gb)
  if [ "$have" -lt "$need" ]; then
    info "$name needs about ${need} GB of free VRAM; ${have} GB is free."
    info "Someone else may be on the card. Wait, or lower the batch, the number of"
    info "generations or the sequence length in the configuration."
    return 1
  fi
  info "VRAM: ${have} GB free, ${name} needs about ${need} GB"
  return 0
}

# Only one training job at a time: two on one card is how both of them OOM.
LOCK="$RUNS/.training.lock"
take_lock() {
  if [ -e "$LOCK" ]; then
    local pid; pid=$(cat "$LOCK" 2>/dev/null || echo "")
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      die "another training job is running (pid $pid). Wait, or remove $LOCK if it is stale."
    fi
    info "removing a stale lock from pid ${pid:-unknown}"
    rm -f "$LOCK"
  fi
  echo $$ > "$LOCK"
  trap 'rm -f "$LOCK"' EXIT
}

# The pipeline's memory, so a rerun skips what is already done.
state_get() { "$PY" - "$1" <<'PY' 2>/dev/null || echo ""
import json, os, sys
p = os.environ.get("STATE_PATH")
try:
    print(json.load(open(p)).get(sys.argv[1], {}).get("status", ""))
except Exception:
    print("")
PY
}
state_set() {
  STATE_PATH="$STATE" "$PY" - "$1" "$2" "${3:-}" <<'PY'
import json, os, sys, time
p = os.environ["STATE_PATH"]
try:
    d = json.load(open(p))
except Exception:
    d = {}
d[sys.argv[1]] = {"status": sys.argv[2], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "note": sys.argv[3]}
os.makedirs(os.path.dirname(p), exist_ok=True)
json.dump(d, open(p, "w"), indent=2)
PY
}
