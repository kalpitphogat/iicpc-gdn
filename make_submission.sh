#!/usr/bin/env bash
# Build the final submission directory (no dev tools): dist/submission/{solution.py, gdnk_*.py, docs/*.pdf}
set -euo pipefail
cd "$(dirname "$0")"
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
mkdir -p submission/docs presentation
B=$(mktemp -d); python3 docs_src/fill.py results/final_u7.json results/final_t4.json "$B"; cp "$B/README.md" README.md
render() {  # html -> pdf, each with its own Chrome profile so they can run at the same time
  local prof; prof=$(mktemp -d); rm -f "$2"
  "$CH" --headless=new --disable-gpu --no-first-run --user-data-dir="$prof" --no-pdf-header-footer \
        --print-to-pdf="$2" "file://$B/$1.html" 2>/dev/null &
  local pid=$!
  for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; rm -rf "$prof" || true
  [ -s "$2" ] || { echo "FAILED to render $1"; return 1; }
}
pids=()
for f in conv1d_prefill conv1d_decode gdn_prefill gdn_decode gated_rmsnorm backbone; do
  render $f "$PWD/submission/docs/$f.pdf" & pids+=($!)
done
render presentation "$PWD/presentation/presentation.pdf" & pids+=($!)
for p in "${pids[@]}"; do wait $p; done
rm -rf dist && mkdir -p dist/submission/docs
cp submission/solution.py submission/gdnk_kernels.py submission/gdnk_backbone.py submission/gdnk_quant.py submission/gdnk_prefill.py submission/gdnk_lazy.py submission/gdnk_mega.py submission/gdnk_mega.cu submission/gdnk_t4.py submission/gdnk_t4.cu submission/gdnk_t4.ptx submission/requirements.txt dist/submission/
cp submission/docs/*.pdf dist/submission/docs/
cp README.md dist/
python3 - <<'PY'
import re, glob
for f in sorted(glob.glob("dist/submission/docs/*.pdf")):
    n = len(re.findall(rb"/Type\s*/Page[^s]", open(f, "rb").read()))
    print(f"{f}: {n} page(s)", "" if n == 1 else "  <-- MUST BE ONE PAGE")
PY
(cd dist && zip -qr submission.zip submission README.md)
find dist -type f | sort
# Colab T4 test bundle: organizers' kit + our submission (incl. dev tools), for colab_t4.ipynb
(rm -f dist/colab_bundle.zip && zip -qr dist/colab_bundle.zip kit submission -x '*/__pycache__/*' '*/.build/*' 'submission/score.json')
ls -la dist/colab_bundle.zip
