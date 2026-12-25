#!/usr/bin/env bash
# Run a command on a Kaggle T4 (private kernel), wait, and fetch the output into results/.
#   ./kaggle.sh 'python evaluate.py $SUB --share-weights'          (runs in the kit folder; $SUB = our submission)
#   ./kaggle.sh 'cd $SUB && python tools/t4_compile.py'
# The kit and submission travel inside the private kernel's script; the token is read from ~/.kaggle/access_token.
set -uo pipefail
cd "$(dirname "$0")"
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
CMD=${1:?command}
fetch() { mkdir -p "$1"; python3 -m kaggle kernels status kalpitphogat/iicpc-gdn-t4 2>&1 | tail -1; python3 -m kaggle kernels output kalpitphogat/iicpc-gdn-t4 -p "$1" >/dev/null 2>&1; ls "$1"; }
[ "$CMD" = fetch ] && { fetch results/kaggle-$(date +%Y%m%d-%H%M%S); exit 0; }
TS=$(date +%Y%m%d-%H%M%S)
K=$(mktemp -d "${TMPDIR:-/tmp}/kgl.XXXXXX")
trap 'rm -rf "$K"' EXIT
B64=$(COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='.build' --exclude='*.pdf' --exclude='score.json' \
      -czf - kit submission | base64 | tr -d '\n')
python3 - "$K" "$B64" "$CMD" <<'PY'
import json, sys
k, b64, cmd = sys.argv[1:4]
run = f'''import base64, io, os, subprocess, sys, tarfile, time
t0 = time.time()
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}"))).extractall("/tmp/w")
def sh(c):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, executable="/bin/bash")
    print(f"[exit {{r.returncode}}]", flush=True)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv; python -c 'import torch, triton; print(torch.__version__, triton.__version__)'")
sh("pip -q install safetensors huggingface_hub 2>&1 | tail -1")
sh("python -c \\"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B', local_dir='/tmp/qwen')\\" > /dev/null 2>&1; ls /tmp/qwen | head -3")
os.environ.update(GDN_MODEL_PATH="/tmp/qwen", SUB="/tmp/w/submission", PYTHONPATH="/tmp/w/kit:/tmp/w/submission")
os.chdir("/tmp/w/kit")
sh({json.dumps(cmd)} + " 2>&1")
sh("cp /tmp/w/submission/score.json /kaggle/working/ 2>/dev/null; true")
print(f"total {{time.time() - t0:.0f}} s", flush=True)
'''
open(f"{k}/run.py", "w").write(run)
json.dump({"id": "kalpitphogat/iicpc-gdn-t4", "title": "iicpc-gdn-t4", "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f"{k}/kernel-metadata.json", "w"))
PY
PUSH=$(python3 -m kaggle kernels push -p "$K" --accelerator NvidiaTeslaT4 2>&1); echo "$PUSH" | tail -3 | cut -c1-300
echo "$PUSH" | grep -q "successfully pushed" || { echo "PUSH FAILED: nothing was started"; exit 1; }
echo "waiting for the Kaggle run ..."
[ "${2:-}" = nowait ] && { echo "pushed; fetch later with ./kaggle.sh fetch"; exit 0; }
for i in $(seq 1 240); do
  sleep 30
  S=$(python3 -m kaggle kernels status kalpitphogat/iicpc-gdn-t4 2>&1 | tail -1)
  case "$S" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$S"; break;; esac
done
mkdir -p results/kaggle-$TS
python3 -m kaggle kernels output kalpitphogat/iicpc-gdn-t4 -p results/kaggle-$TS > /dev/null 2>&1
ls results/kaggle-$TS
LOG=$(ls results/kaggle-$TS/*.log 2>/dev/null | head -1)
[ -n "$LOG" ] && python3 -c "
import json, sys
t = open('$LOG').read()
try:
    t = ''.join(e.get('data', '') for e in json.loads(t))
except Exception:
    pass
open('results/kaggle-$TS/output.txt', 'w').write(t)
print(t[-6000:])
"
