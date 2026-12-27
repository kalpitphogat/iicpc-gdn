"""Fill the {{...}} fields of the documents from the official score files. usage: fill.py u7.json t4.json outdir"""
import json, re, sys, shutil, glob, os
U, T = (json.load(open(p)) for p in sys.argv[1:3]); out = sys.argv[3]; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
D = {"u": U, "t": T}; x = lambda v, n=2: f"{v:.{n}f}x"; HEAD = {"conv1d_decode": "B", "gdn_decode": "B", "gated_rmsnorm": "N (rows)"}
NAMES = {"prefill_b1_t4096": "prefill B=1, T=4096", "prefill_b8_t512": "prefill B=8, T=512", "decode_b1_ctx512": "decode B=1, ctx 512 (per step)", "decode_b32_ctx256": "decode B=32, ctx 256 (per step)"}
ms = lambda v: f"{v:.4f}" if v < 1 else f"{v:.3f}" if v < 100 else f"{v:.1f}"
def kernel(n):
    r = "".join(f"<tr><td>{a['shape'].replace('x', ' &times; ')}</td><td>{ms(a['baseline_ms'])}</td><td>{ms(a['submission_ms'])}</td><td>{x(a['speedup'])}</td><td>{x(b['speedup'])}</td></tr>" for a, b in zip(U["kernels"][n]["timing"], T["kernels"][n]["timing"]))
    return f"<table><tr><th>{HEAD.get(n, 'B &times; T')}</th><th>baseline ms</th><th>ours ms</th><th>speedup</th><th>Tesla T4 speedup</th></tr>{r}<tr><td><b>geometric mean</b></td><td></td><td></td><td><b>{x(U['kernels'][n]['speedup'])}</b></td><td><b>{x(T['kernels'][n]['speedup'])}</b></td></tr></table>"
def e2e():
    f = lambda v: f"{v:.2f}" if v < 100 else f"{v:.1f}"
    c = lambda t: f"<td>{f(t['baseline_ms'])} / {f(t['submission_ms'])}</td><td>{x(t['speedup'])}</td>"
    r = "".join(f"<tr><td>{NAMES[a['scenario']]}</td>{c(a)}{c(b)}</tr>" for a, b in zip(U["e2e"]["timing"], T["e2e"]["timing"]))
    return f"<table><tr><th>scenario</th><th>RTX 4060 Ti: baseline / ours ms</th><th>speedup</th><th>Tesla T4: baseline / ours ms</th><th>speedup</th></tr>{r}<tr><td><b>geometric mean</b></td><td></td><td><b>{x(U['e2e']['speedup'])}</b></td><td></td><td><b>{x(T['e2e']['speedup'])}</b></td></tr></table>"
def field(m):
    a = m.group(1).split(":")
    if a[0] == "table": return kernel(a[1])
    if a[0] == "e2e": return e2e()
    d = D[a[1]]
    if a[0] == "k": return x(d["kernels"][a[2]]["speedup"], 1)                                    # k:u:gdn_prefill
    if a[0] == "ms": return f"{d['kernels'][a[2]]['timing'][int(a[3])]['submission_ms']:.2f}"           # ms:u:gdn_prefill:2
    if a[0] == "e2ems": return f"{d['e2e']['timing'][int(a[2])]['submission_ms']:.2f}"
    if a[0] == "err": return f"{max(q['rel_l2'] for c in d['kernels'][a[2]]['correctness'] for q in c['metrics'] if q['index'] == int(a[3])):.1e}"
    if a[0] == "E": return x(d["e2e"]["speedup"])
    if a[0] == "s": return x(d["e2e"]["timing"][int(a[2])]["speedup"], 1)
    if a[0] == "top1": return f"{100 * d['e2e']['correctness']['top1']:.1f}%"
    if a[0] == "kl": return f"{d['e2e']['correctness']['kl_mean']:.1e}"
    raise KeyError(m.group(0))
for f in glob.glob(here + "/*.html") + [here + "/README.md"]:
    s = re.sub(r"\{\{(.*?)\}\}", field, open(f).read()); assert "{{" not in s; open(os.path.join(out, os.path.basename(f)), "w").write(s)
shutil.copy(here + "/style.css", out)
