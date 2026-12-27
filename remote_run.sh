# Runs ON user7. Never stored there: gdn.sh sends this script as an argument and the submission as a tar on stdin.
# The submission is unpacked into a private RAM folder (/dev/shm), every cache is pointed inside it,
# and the folder is deleted on exit (success, error, Ctrl-C or dropped SSH).
set -euo pipefail
umask 077
W=$(mktemp -d /dev/shm/.k.XXXXXXXXXX)
trap 'rm -rf "$W"' EXIT INT TERM HUP
mkdir -p "$W/sub" "$W/c"
tar -xzf - -C "$W/sub"

export TRITON_CACHE_DIR="$W/c/triton" TORCHINDUCTOR_CACHE_DIR="$W/c/inductor" CUDA_CACHE_PATH="$W/c/nv" \
       XDG_CACHE_HOME="$W/c" PYTHONPYCACHEPREFIX="$W/c/py" PYTHONDONTWRITEBYTECODE=1 \
       GDN_MODEL_PATH="$HOME/kalpit/models/Qwen3.5-0.8B" GDN_NVCC="${GDNK_NVCC:-$HOME/kalpit/nvcc13/nvidia/cu13/bin/nvcc}" \
       TMPDIR="$W/c"   # nvcc writes temporary files: keep them in RAM too

MIN_FREE_MIB=${MIN_FREE_MIB:-3500}
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "[user7] GPU free: ${FREE} MiB" >&2
if [ "$FREE" -lt "$MIN_FREE_MIB" ]; then echo "[user7] GPU busy (need ${MIN_FREE_MIB} MiB); not running" >&2; exit 3; fi

MODE=$1; shift
cd "$HOME/kalpit/gdn_kit/gdn_kernel_challenge"
PY="$HOME/kalpit/gdn_env/bin/python"
case "$MODE" in
  eval)     "$PY" evaluate.py "$W/sub" --out "$W/score.json" "$@" >&2 ;;
  baseline) "$PY" evaluate.py --baseline --out "$W/score.json" "$@" >&2 ;;
  py)       export PYTHONPATH="$PWD:$W/sub"; cd "$W/sub"; "$PY" "$@" >&2 ;;   # run a script that sits in submission/
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
if [ -f "$W/score.json" ]; then echo "===SCORE_JSON==="; cat "$W/score.json"; fi
