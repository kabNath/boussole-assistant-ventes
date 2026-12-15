#!/usr/bin/env bash
# Checks the server before anything is downloaded, installed or trained.
#
# Everything here is read-only. It changes no driver, no CUDA installation and
# no system service, and it never uses sudo: this is a shared university
# machine and a training job has no business reconfiguring it.
#
# Exit 0 when training can start, 1 when it cannot, 2 when it can start with
# something reduced.
set -uo pipefail

PASS=0; WARN=0; FAIL=0
ok()   { printf '  [ OK ] %s\n' "$*"; PASS=$((PASS+1)); }
warn() { printf '  [WARN] %s\n' "$*"; WARN=$((WARN+1)); }
bad()  { printf '  [FAIL] %s\n' "$*"; FAIL=$((FAIL+1)); }

NEED_VRAM_GB="${NEED_VRAM_GB:-16}"
NEED_DISK_GB="${NEED_DISK_GB:-40}"
NEED_RAM_GB="${NEED_RAM_GB:-16}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Boussole GPU preflight -- $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Repository: $HERE"
echo

echo "System"
[ "$(uname -s)" = "Linux" ] && ok "Linux $(uname -r)" || bad "not Linux: $(uname -s)"
ok "host $(hostname), $(nproc) CPU(s)"
RAM_GB=$(awk '/MemTotal/{printf "%d", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)
[ "$RAM_GB" -ge "$NEED_RAM_GB" ] && ok "RAM ${RAM_GB} GB" || warn "RAM ${RAM_GB} GB, wanted ${NEED_RAM_GB}"
DISK_GB=$(df -BG --output=avail "$HERE" 2>/dev/null | tail -1 | tr -dc '0-9')
[ "${DISK_GB:-0}" -ge "$NEED_DISK_GB" ] && ok "disk ${DISK_GB} GB free" \
  || bad "disk ${DISK_GB:-0} GB free, need ${NEED_DISK_GB} (weights, checkpoints and logs)"

echo
echo "GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  bad "nvidia-smi is not on PATH: no NVIDIA driver visible"
else
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  [ -n "$DRIVER" ] && ok "driver $DRIVER" || bad "the driver did not answer"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu \
             --format=csv,noheader 2>/dev/null | while IFS=, read -r i name tot used free util; do
    printf '  [INFO] GPU%s %s total%s used%s free%s busy%s\n' "$i" "$name" "$tot" "$used" "$free" "$util"
  done
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
  FREE_GB=$(( ${FREE_MB:-0} / 1024 ))
  if [ "$FREE_GB" -ge "$NEED_VRAM_GB" ]; then
    ok "free VRAM ${FREE_GB} GB on the least busy card"
  else
    # A shared machine is the normal case, not an error: say what is possible.
    warn "free VRAM ${FREE_GB} GB, wanted ${NEED_VRAM_GB}. Someone else is using the card. \
Lower num_generations and max_completion_length, or wait."
  fi
  OTHERS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | wc -l)
  [ "$OTHERS" -gt 0 ] && warn "$OTHERS process(es) already on the GPU" || ok "no other process on the GPU"
fi

if command -v nvcc >/dev/null 2>&1; then
  ok "nvcc $(nvcc --version | grep -o 'release [0-9.]*' | head -1)"
else
  warn "nvcc is not on PATH. Not needed: the PyTorch wheels ship their own CUDA runtime."
fi
command -v sbatch >/dev/null 2>&1 && warn "Slurm is present: run through gpu/slurm_job.sh rather than directly" \
  || ok "no scheduler detected; running directly is fine"

echo
echo "Python"
PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  bad "$PY is not on PATH"
else
  V=$("$PY" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
  case "$V" in 3.1[0-9]|3.9) ok "python $V" ;; *) warn "python $V is untested here" ;; esac
fi
[ -d "$HERE/.venv-gpu" ] && ok "virtual environment .venv-gpu exists" \
  || warn "no .venv-gpu yet: run gpu/bootstrap.sh"

if [ -x "$HERE/.venv-gpu/bin/python" ]; then
  VPY="$HERE/.venv-gpu/bin/python"
  "$VPY" - <<'PY'
import importlib, sys
need = {"torch": None, "transformers": None, "peft": None, "trl": None,
        "datasets": None, "accelerate": None, "bitsandbytes": None}
missing = []
for m in need:
    try:
        mod = importlib.import_module(m)
        print(f"  [ OK ] {m} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        missing.append(m)
        print(f"  [FAIL] {m} is missing ({type(e).__name__})")
try:
    import torch
    print(f"  [{'OK  ' if torch.cuda.is_available() else 'FAIL'}] torch sees CUDA: "
          f"{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  [INFO] device {torch.cuda.get_device_name(0)}, "
              f"capability {torch.cuda.get_device_capability(0)}")
        print(f"  [{'OK  ' if torch.cuda.is_bf16_supported() else 'WARN'}] bf16 supported: "
              f"{torch.cuda.is_bf16_supported()}")
        free, total = torch.cuda.mem_get_info()
        print(f"  [INFO] torch reports {free/1e9:.1f} GB free of {total/1e9:.1f} GB")
        # An allocation is the only honest test that the memory is really there.
        try:
            x = torch.empty(int(2e9 // 2), dtype=torch.float16, device="cuda")
            del x
            torch.cuda.empty_cache()
            print("  [ OK ] a 2 GB allocation succeeded")
        except RuntimeError as e:
            print(f"  [FAIL] a 2 GB allocation failed: {str(e)[:80]}")
except ImportError:
    pass
sys.exit(1 if missing else 0)
PY
  [ $? -eq 0 ] && ok "the training stack is importable" || bad "the training stack is incomplete"
fi

echo
echo "Data"
for f in training/datasets/core_train.jsonl training/datasets/core_test.jsonl \
         training/datasets/manifest.json training/datasets/sft/train.jsonl; do
  [ -s "$HERE/$f" ] && ok "$f" || bad "$f is missing or empty"
done
if [ -d "$HERE/training/datasets/_schemas" ]; then
  n=$(ls "$HERE/training/datasets/_schemas"/*.db 2>/dev/null | wc -l)
  [ "$n" -ge 3 ] && ok "$n schema databases" || warn "$n schema databases; run training/data/build.py"
else
  warn "no schema databases; run: python training/data/build.py"
fi

echo
echo "Network"
for host in huggingface.co pypi.org; do
  if command -v curl >/dev/null 2>&1 && curl -sS -m 8 -o /dev/null -w '' "https://$host" 2>/dev/null; then
    ok "$host reachable"
  else
    warn "$host unreachable. Weights and packages must be staged by hand."
  fi
done

echo
echo "Summary: $PASS ok, $WARN warning(s), $FAIL failure(s)"
if [ "$FAIL" -gt 0 ]; then
  echo "Training cannot start. Fix the failures above."
  exit 1
fi
if [ "$WARN" -gt 0 ]; then
  echo "Training can start with something reduced. Read the warnings."
  exit 2
fi
echo "Ready."
exit 0
