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
def kchart():
    """Grouped horizontal bars: speedup of the five kernels on both GPUs."""
    ks = sorted(U["kernels"], key=lambda k: -U["kernels"][k]["speedup"]); top = max(max(d["kernels"][k]["speedup"] for k in ks) for d in (U, T))
    bar = lambda v, c: f'<div class="bl"><i style="width:{78 * v / top:.1f}%;background:{c}"></i><span>{x(v, 1)}</span></div>'
    rows = "".join(f'<div class="br"><div class="bn">{k}</div><div class="bs">{bar(U["kernels"][k]["speedup"], "#257de0")}{bar(T["kernels"][k]["speedup"], "#f47230")}</div></div>' for k in ks)
    return f'<div class="lg"><i style="background:#257de0"></i>RTX 4060 Ti<i style="background:#f47230;margin-left:8mm"></i>Tesla T4</div>{rows}'
def shares(path="results/profile_u7.txt"):
    """Two panels: share of GPU time per part, from the output of tools/profile_bb.py."""
    P = [("int8 matrix products", ("_gemm_w8", "_gemm_glu", "_gemv_w8")), ("attention", ("flash_fwd", "pytorch_flash", "_attn_")), ("GDN recurrence", ("_wy_", "_gdn_decode")), ("convolution", ("_conv_",)), ("norms and the rest", ("",))]
    out = ""
    for key, title in (("prefill B=1 T=4096", "Prefill, 1 &times; 4096"), ("decode B=32", "Decode step, batch 32")):
        part = open(path).read().split("==== " + key)[1].split("====")[0]; tot = float(re.search(r"per rep ([\d.]+) ms", part).group(1)); sh = {n: 0.0 for n, _ in P}
        for t, name in re.findall(r"^\s+([\d.]+) ms\s+[\d.]+%\s+x\d+\s+(.*)$", part, re.M):
            sh[next(n for n, pre in P if any(q in name for q in pre))] += float(t)
        sh["norms and the rest"] += tot - sum(sh.values())
        out += f'<div><p style="margin:0 0 3mm 0"><b>{title}</b></p>' + "".join(f'<div class="br"><div class="bn">{n}</div><div class="bs"><div class="bl"><i style="width:{1.1 * 100 * v / tot:.1f}%;background:#257de0"></i><span>{100 * v / tot:.0f}%</span></div></div></div>' for n, v in sh.items()) + "</div>"
    return f'<div class="cols">{out}</div>'
def field(m):
    a = m.group(1).split(":")
    if a[0] == "table": return kernel(a[1])
    if a[0] == "e2e": return e2e()
    if a[0] == "kchart": return kchart()
    if a[0] == "shares": return shares()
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
