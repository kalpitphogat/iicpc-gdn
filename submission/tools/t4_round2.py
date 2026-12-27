"""Dev tool for a Tesla T4: checks every candidate of gdnk_t4.py against the current version, then times them against each other (interleaved, cold L2).
Prints one short line per comparison, prefix R2; about 10 minutes. A candidate that does not compile, load or pass its check is skipped.

    python tools/t4_round2.py [--apply] [scan gemv gate backbone]      from submission/, with gdnbench importable and GDN_MODEL_PATH set (without a model: kernels only)
--apply  writes the winning switches into THIS copy of gdnk_t4.py (a candidate must be correct and at least 2% faster), so that evaluate.py then
         measures the result. The switches come from the timings; nothing is chosen while the submission runs.
--dry    no GPU: the same code on tiny shapes with the CPU emulator and made-up times, to test this script only."""
import copy, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.dirname(HERE)
sys.path[:0] = [SUB, os.path.join(SUB, "..", "kit")]
DRY = "--dry" in sys.argv
if DRY:
    sys.path.insert(0, os.path.join(SUB, "experiments", "t4_cand"))
    import cpu_check
import torch
import torch.nn.functional as F
import triton
import gdnk_backbone as G, gdnk_prefill as P, gdnk_quant as Q, gdnk_t4 as X
from gdnbench import reference as R
from gdnbench.settings import TOLERANCES
from gdnbench.timing import L2Flush, Spin, interleaved

T0, LIMIT, dev = time.time(), 600, "cpu" if DRY else "cuda"
BF, HF = torch.bfloat16, torch.float16
DEFAULT = copy.deepcopy(X.OPT)
rnd = lambda *s: torch.randn(*s, device=dev)
win = {}                                                                  # switches and settings that won


def say(*a):
    print("R2", *a, flush=True)


def attempt(name, f):
    try:
        return f()
    except Exception as ex:
        say(f"skip {name}: {type(ex).__name__} {' '.join(str(ex).split())[:160]}")


def switch(f, **opt):
    """f with these switches set during the call only."""
    def g(*a):
        old = dict(X.OPT)
        X.OPT.update(DEFAULT, **opt)
        try:
            return f()
        finally:
            X.OPT.update(old)
    return g


def err(x, y):
    x, y = x.double(), y.double()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item(), ((x - y).abs().max() / y.abs().max().clamp_min(1e-30)).item()


def finite(*t):
    return all(bool(torch.isfinite(x).all()) for x in t)


if DRY:
    def times(cands, reps=0):
        for f in cands.values():
            f()
        return {n: 1.0 / (1 + i) for i, n in enumerate(cands)}
else:
    flush, spin = L2Flush(), Spin(0.3)

    def times(cands, reps=15):
        r = interleaved(cands, flush=flush, spin=spin, min_reps=reps, max_reps=reps)
        return {n: v["median_ms"] for n, v in r.items()}


def show(tag, t, first="current"):
    """One line, fastest first, speedups against the current version."""
    say(f"time {tag}: " + ", ".join(f"{n} {v:.4f} ms ({t[first] / v:.2f}x)" for n, v in sorted(t.items(), key=lambda i: i[1])))


def late(what):
    if time.time() - T0 > LIMIT:
        say(f"skip {what}: more than {LIMIT} s used")
        return True


# ---------------------------------------------------------------------------------------------------------------- batch-1 products
def stage_gemv():
    shapes = [(8224, 1024, 18, "proj"), (7168, 1024, 24, "gate+up"), (1024, 3584, 24, "down"), (1024, 2048, 24, "out"), (5120, 1024, 6, "attention proj"),
              (248320, 1024, 1, "head")]
    words = [(8, 1, 1), (16, 1, 1), (16, 1, 2), (16, 2, 2), (32, 2, 1), (32, 4, 2)]          # few instructions per weight in the compiled code
    if DRY:
        shapes, words = [(64, 1024, 1, "small")], words[:1]
    total, best = {}, {False: {}, True: {}}
    for N, K, count, nm in shapes:
        if late(nm):
            return
        w = (rnd(N, K) * 0.02).to(BF)
        W, h, x = Q.QWeight(w), w.half(), rnd(1, K).half()
        exact = torch.cat([(W.w[i:i + 8192].float() * (W.s[i:i + 8192].float() / W.mul).repeat_interleave(64, 1)) @ x.float()[0] for i in range(0, N, 8192)])[None]
        c = {"current": switch(lambda: Q.matmul(x, W, True)), "fp16 cuBLAS": lambda r=0: F.linear(x, h)}
        cand = {"ptx": switch(lambda: Q.matmul(x, W, True), gemv="ptx")}
        for s in words:
            def f(r=0, s=s):
                y = torch.empty(1, N, device=dev, dtype=HF)
                X._gemv_words[(triton.cdiv(N, s[0]),)](x.view(torch.int64), W.w.view(torch.int32), W.s, y, N, 1.0 / W.mul, K=K, G=64, BN=s[0], DP=True,
                                                       num_warps=s[1], num_stages=s[2])
                return y
            cand[f"words {s[0]}/{s[1]}/{s[2]}"] = f
        for n, f in cand.items():
            if n == "ptx" and not X._kernels():
                continue
            y = attempt(f"gemv {n} {nm}", f)
            if y is None:
                continue
            e = err(y, exact)[0]
            if not (finite(y) and e < 1e-3):
                say(f"WRONG gemv {n} {nm}: relative error {e:.1e}")
                continue
            c[n] = f
        t = attempt(f"timing {nm}", lambda: times(c, 25))
        if not t:
            continue
        show(f"gemv {nm} {N}x{K}", t)
        for n, v in t.items():
            total.setdefault(n, []).append(v * count)
            if n.startswith("words"):
                best[N > 65536].setdefault(n, []).append(v * count)
    full = {n: sum(v) for n, v in total.items() if len(v) == len(shapes)}
    if "current" in full:
        show("gemv, sum over the products of one decode step", full)
    X.GEMV.update({k: tuple(int(i) for i in min(v, key=lambda n: sum(v[n]))[6:].split("/")) for k, v in best.items() if v})
    say(f"settings of 'words': GEMV = {X.GEMV}")


# ---------------------------------------------------------------------------------------------------------------- gdn_prefill
def stage_scan():
    def inputs(B, T, ty, tiny=False):
        q = F.silu(rnd(B, T, 6144) * 1.5)
        if tiny:
            q[..., 2048:4096] *= 1e-4
            q[..., 4096:] *= 200
        return q.to(ty), rnd(B, T, 16).to(ty), rnd(B, T, 16).to(ty), torch.rand(16, device=dev), torch.rand(16, device=dev)

    def call(x, sdt=torch.float32):
        S = torch.empty(x[0].shape[0], 16, 128, 128, device=dev, dtype=sdt)
        return lambda: (P.gdn_prefill_wy(x[0], x[1], x[2], 16, x[3], x[4], S), S)

    def split(s):
        def on(f):
            def g(r=0):
                old = dict(X.SPLIT)
                X.SPLIT.update(BV=s[0], sw=s[1], ss=s[2])
                try:
                    return switch(f, scan="split")()
                finally:
                    X.SPLIT.update(old)
            return g
        return on
    cand = {"current": lambda f: switch(f), "ptx": lambda f: switch(f, scan="ptx")}
    splits = [(16, 4, 1), (16, 4, 2), (32, 8, 1)]                         # those without spills in the compiled code
    cand.update({f"split {a}/{b}/{c}": split((a, b, c)) for a, b, c in splits[:1 if DRY else 3]})
    if not X._kernels():
        del cand["ptx"]
    good = dict(cand)
    checks = [(1, 1, BF, False), (2, 37, HF, False), (1, 40, HF, True)] + ([] if DRY else [(1, 64, BF, False), (3, 1000, HF, False), (1, 40, BF, True), (1, 4096, BF, False), (8, 512, HF, False)])
    worst = {}
    for B, T, ty, tiny in checks:
        x = inputs(B, T, ty, tiny)
        ro, rS = R.gdn_prefill(x[0].float(), x[1].float(), x[2].float(), x[3], x[4])
        for n, on in list(good.items()):
            r = attempt(f"gdn_prefill {n} {B}x{T}", on(call(x, HF if B > 1 else torch.float32)))
            if r is None:
                del good[n]
                continue
            e = err(r[0], ro) + err(r[1], rS)
            lim = [v for p in TOLERANCES["gdn_prefill"] for v in p]
            worst[n] = max(worst.get(n, 0.0), max(a / b for a, b in zip(e, lim)))
            if not (finite(*r) and all(a <= b for a, b in zip(e, lim))):
                say(f"WRONG gdn_prefill {n} {B}x{T} {str(ty)[6:]}: " + " ".join(f"{v:.1e}" for v in e))
                del good[n]
    say("gdn_prefill checks, worst error as a share of the kit's limit: " + ", ".join(f"{n} {worst[n]:.2f}" for n in good))
    if "current" not in good:
        return
    ratio = {n: 1.0 for n in good}
    shapes = [(1, 40, BF)] if DRY else [(1, 4096, BF), (4, 2048, BF), (1, 16384, BF), (1, 4096, HF), (8, 512, HF)]
    for B, T, ty in shapes:
        if late(f"gdn_prefill {B}x{T}"):
            return
        x = inputs(B, T, ty)
        c = {n: on(call(x)) for n, on in good.items()}
        if ty == BF:
            c["baseline"] = lambda r=0: R.gdn_prefill(*x)
        for n in list(c):
            if n != "current" and attempt(f"gdn_prefill {n} {B}x{T}", c[n]) is None:
                del c[n]
                good.pop(n, None)
        t = times(c, 11)
        show(f"gdn_prefill {B}x{T} {'slot' if ty == BF else 'backbone'}", t)
        if "baseline" in t:
            say(f"gdn_prefill {B}x{T} over the baseline: " + ", ".join(f"{n} {t['baseline'] / v:.2f}x" for n, v in t.items() if n != "baseline"))
        for n in good:
            ratio[n] *= t["current"] / t[n]
    ratio = {n: ratio[n] ** (1 / len(shapes)) for n in good}
    n = max(ratio, key=ratio.get)
    say(f"gdn_prefill best: {n} ({ratio[n]:.2f}x the current one, geometric mean)")
    if ratio[n] >= 1.02:
        win["scan"] = n.split()[0]
        if n.startswith("split"):
            X.SPLIT.update(zip(("BV", "sw", "ss"), (int(i) for i in n[6:].split("/"))))


# ---------------------------------------------------------------------------------------------------------------- attention output gate
def stage_gate():
    for B, T in ((1, 9),) if DRY else ((1, 4096), (8, 512)):
        q, k = rnd(B, 8, T, 256).half(), rnd(B, 8, T, 256).half()
        proj = rnd(B * T, 5120).half()
        out = F.scaled_dot_product_attention(q, k, k, is_causal=True, scale=1 / 16)

        def now(r=0):
            g = proj[:, :4096].unflatten(1, (8, 512))[:, :, 256:]
            return (out.transpose(1, 2).reshape(B * T, 8, 256) * torch.sigmoid(g)).reshape(B * T, 2048)
        y = attempt("fused gate", lambda: X.gate(out, proj, T))
        if y is None:
            return
        e = err(y, now())
        if not (e[0] < 1e-3 and e[1] < 2e-3):
            return say(f"WRONG fused gate {e}")
        show(f"attention gate {B}x{T}", times({"current": now, "fused": lambda r=0: X.gate(out, proj, T)}, 15))


# ---------------------------------------------------------------------------------------------------------------- the whole backbone
def stage_backbone():
    if DRY:
        W, dims, _ = cpu_check.small_model()

        class Graph:                                                      # stands in for torch.cuda.CUDAGraph: "recording" runs the step
            pool = replay = lambda self: None
        import contextlib
        torch.cuda.CUDAGraph, torch.cuda.graph = Graph, lambda g, pool=None: contextlib.nullcontext()
    else:
        from gdnbench.config import load_dims, model_path
        from gdnbench.weights import load_weights
        W, dims = load_weights(model_path(), "cuda", BF), load_dims()
    bb = G.Backbone(W, dims)
    if not bb.fp16:
        return say("skip the backbone: this GPU does not use the fp16 path")
    ids = lambda *s: torch.randint(0 if DRY else 1000, dims.vocab if DRY else 150000, s, device=dev)
    ONE = ((1024, 2048), (1024, 3584))
    ptx = bool(X._kernels())

    # prefill
    c = {"current": {}, "fused gate": dict(gate="fused")}
    if "scan" in win:
        c["best scan"] = dict(scan=win["scan"])
        c["best scan, fused gate"] = dict(scan=win["scan"], gate="fused")
    gain = {n: 1.0 for n in c}
    for B, T in ((1, 3),) if DRY else ((1, 4096), (8, 512)):
        if late(f"prefill {B}x{T}"):
            break
        x = ids(B, T)
        fs = {n: switch(lambda: bb.prefill(x, T), **o) for n, o in c.items()}
        ref = fs["current"]()
        for n in list(fs):
            y = attempt(f"prefill {n}", fs[n])
            same = 0 if y is None else (y.argmax(-1) == ref.argmax(-1)).float().mean().item()
            if y is None or not finite(y) or err(y, ref)[0] > 0.05:
                say(f"WRONG prefill {n} {B}x{T}")
                del fs[n], c[n], gain[n]
            elif n != "current":
                say(f"prefill {B}x{T} {n}: logits differ by {err(y, ref)[0]:.1e} from the current ones, same first token {same:.2f}")
        t = times(fs, 7)
        show(f"prefill {B}x{T}", t)
        for n in fs:
            gain[n] *= (t["current"] / t[n]) ** 0.5
    n = max(gain, key=gain.get)
    if gain[n] >= 1.005:
        win.update(c[n])
    bb.st = None

    # batch-1 decode: every variant has its own state and graphs, the weights are shared; single steps are timed in turn
    c = {"current": {}, "fp16 for 1024 rows": dict(b1_fp16=ONE), "words": dict(gemv="words"), "words, fp16 for 1024 rows": dict(gemv="words", b1_fp16=ONE)}
    if ptx:
        c["ptx"] = dict(gemv="ptx")
        c["ptx, fp16 for 1024 rows"] = dict(gemv="ptx", b1_fp16=ONE)
    T, steps, warm = (3, 1, 0) if DRY else (512, 64, 8)
    x, nxt = ids(1, T), ids(1, steps + warm + 1)
    run = {}
    for n, o in c.items():
        b = copy.copy(bb)
        def start(b=b):
            b.prefill(x, T + steps + warm + 1 + 2 * DRY)                  # dry: the two "recorded" steps really run
            y = b.decode(nxt[:, 0])
            return b, y
        r = attempt(f"decode {n}", switch(start, **o))
        if r is None:
            continue
        e = 0.0 if n == "current" else err(r[1], run["current"][1])[0]
        if not finite(r[1]) or e > 0.05:
            say(f"WRONG decode {n}: logits differ by {e:.1e}")
            continue
        run[n] = r
    if "current" not in run:
        return
    ms, last = {n: [] for n in run}, {}
    for i in range(steps + warm):
        for n in list(run)[::-1 if i % 2 else 1]:
            if DRY:
                ms[n].append(1.0)
                continue
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            a.record()
            last[n] = run[n][0].decode(nxt[:, i + 1])
            z.record()
            z.synchronize()
            ms[n].append(a.elapsed_time(z))
    t = {n: sum(v[warm:]) / len(v[warm:]) for n, v in ms.items()}         # the mean, as every 8th step also writes the state back
    show("decode step, batch 1", t)
    for n in last:
        e = err(last[n], last["current"])[0]
        if n != "current" and (not finite(last[n]) or e > 0.1):
            say(f"WRONG decode {n} after {steps + warm} steps: logits differ by {e:.1e}")
            t.pop(n)
    n = min(t, key=t.get)
    if t["current"] / t[n] >= 1.02:
        win.update(c[n])
    del run, last

    # the winner on the development set, against the base model
    say(f"winners: {win or 'none, the current version stays'}")
    if DRY or not win or late("the top-1 check"):
        return
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import check_top1, load_test_set
    from gdnbench.slots import baseline_slots
    base = SlotBackbone(W, dims, baseline_slots())
    bb.st = None
    torch.cuda.empty_cache()
    r = attempt("top-1 check", switch(lambda: check_top1(base, bb, load_test_set(), dims.vocab), **win))
    if r is None or not r["passed"] or r["top1"] < 0.985:
        say(f"the winners FAIL the accuracy check ({r and r['top1']}): they are dropped")
        win.clear()
    else:
        say(f"winners on the development set: top-1 {r['top1']:.4f} over {r['positions']} positions, KL {r['kl_mean']:.1e}, finite {r['finite']}")


def main():
    if DRY:
        cpu_check.use(cpu_check.build())
    else:
        say(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, triton {triton.__version__}")
        if torch.cuda.get_device_capability() >= (8, 0):
            return say("this GPU has bf16 tensor cores and does not use this path; nothing to do")
    say("kernels of gdnk_t4.ptx " + ("loaded" if X._kernels() else f"NOT available: {X.error}"))
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for f in (stage_scan, stage_gemv, stage_gate, stage_backbone):
        if only and f.__name__[6:] not in only:
            continue
        t = time.time()
        with torch.no_grad():
            attempt(f.__name__, f)
        if not DRY:
            torch.cuda.empty_cache()
        say(f"{f.__name__} took {time.time() - t:.0f} s")
    opt = dict(DEFAULT, **win)
    say(f"RESULT OPT = {opt}; GEMV = {X.GEMV}; SPLIT = {X.SPLIT}")
    if "--apply" in sys.argv:
        p = os.path.join(SUB, "gdnk_t4.py")
        s = open(p).read()
        for name, v in (("OPT", opt), ("GEMV", X.GEMV), ("SPLIT", X.SPLIT)):
            s, k = re.subn(rf"(?m)^{name} = .*$", f"{name} = {v!r}", s)
            assert k == 1, name
        if not DRY:
            open(p, "w").write(s)
        say("gdnk_t4.py of this copy now uses the winners" if not DRY else "dry run: gdnk_t4.py left as it is")
    say(f"done after {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
