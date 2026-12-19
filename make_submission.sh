#!/usr/bin/env bash
# Build the final submission directory (no dev tools): dist/submission/{solution.py, gdnk_*.py, docs/*.pdf}
set -euo pipefail
cd "$(dirname "$0")"
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
mkdir -p submission/docs presentation
for f in conv1d_prefill conv1d_decode gdn_prefill gdn_decode gated_rmsnorm backbone; do
  "$CH" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/submission/docs/$f.pdf" "file://$PWD/docs_src/$f.html" 2>/dev/null
done
"$CH" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/presentation/presentation.pdf" "file://$PWD/docs_src/presentation.html" 2>/dev/null
rm -rf dist && mkdir -p dist/submission/docs
cp submission/solution.py submission/gdnk_kernels.py submission/gdnk_backbone.py dist/submission/
cp submission/docs/*.pdf dist/submission/docs/
python3 - <<'PY'
import re, glob
for f in sorted(glob.glob("dist/submission/docs/*.pdf")):
    n = len(re.findall(rb"/Type\s*/Page[^s]", open(f, "rb").read()))
    print(f"{f}: {n} page(s)", "" if n == 1 else "  <-- MUST BE ONE PAGE")
PY
(cd dist && zip -qr submission.zip submission)
find dist -type f | sort
# Colab T4 test bundle: organizers' kit + our submission (incl. dev tools), for colab_t4.ipynb
(rm -f dist/colab_bundle.zip && zip -qr dist/colab_bundle.zip kit submission -x '*/__pycache__/*' '*/.build/*' 'submission/score.json')
ls -la dist/colab_bundle.zip
