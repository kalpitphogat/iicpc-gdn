"""Staged GPU tests of mega_b1.cu. UNTESTED ON GPU: run them in this order, and stop at the first FAIL.

    python experiments/mega/gpu_test.py 1      timeout path, then weight streaming with and without barriers
    python experiments/mega/gpu_test.py 2      single layers of each kind against the current kernels
    python experiments/mega/gpu_test.py 3      the whole step: 40 steps against the current logits, launched and in CUDA graphs
    python experiments/mega/gpu_test.py 4      time against the current decode, settings, where the time goes

Each prints one line per check, starting with MEGA. "--dry" runs a stage on the CPU emulator with a toy model instead (the
current Triton kernels are then replaced by the plain PyTorch stages, and times mean nothing); it only checks the script.
"""
import copy
import glob
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
DRY = "--dry" in sys.argv
os.makedirs(os.path.join(HERE, ".build"), exist_ok=True)
os.environ["TMPDIR"] = os.path.join(HERE, ".build")                          # nvcc's temporary files stay with the code
KW = dict(coop=os.environ.get("GDNK_COOP", "1") != "0")                      # GDNK_COOP=0: plain instead of cooperative launches
if not DRY and not (os.path.exists(os.environ.get("GDN_NVCC", "")) or shutil.which("nvcc") or os.path.exists("/usr/local/cuda/bin/nvcc")):
    here = [os.path.expanduser("~/kalpit/nvcc13")] + sys.path                # nvcc from PyPI, see STATUS.md
    found = [f for p in here for f in glob.glob(os.path.join(p or ".", "nvidia", "cu1*", "bin", "nvcc"))]
    if not found:
        sys.exit("MEGA setup: FAIL  no nvcc; see STATUS.md for the pip command")
    os.environ["GDN_NVCC"] = found[0]
import mega_b1  # noqa: E402

T, FAILED = 512, []


def say(name, ok, text=""):
    print(f"MEGA {name}: {'ok' if ok else 'FAIL'}  {text}", flush=True)
    if not ok:
        FAILED.append(name)


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def load():
    """(backbone, token ids [1, T + 60])"""
    global T
    if DRY:
        import cpu_check as cc
        T = 60
        d = cc.dims([cc.LIN, cc.ATT], 500)
        bb = cc.G.Backbone(cc.weights(d), d)

        def prefill(self, ids, ML):                                          # the emulator has no prefill: start from zero states
            self.st = cc.G._State(self, 1, ML)
            self.st.pos.fill_(ids.shape[1])
        type(bb).prefill = prefill
        type(bb)._decode_step = lambda self, st, flush: cc.Plain(self, st).step(flush)
        type(bb).decode = decode_eager
        return bb, torch.randint(0, 500, (1, T + 60))
    import json
    from gdnbench.config import load_dims, model_path
    from gdnbench.weights import load_weights
    import gdnk_backbone as G
    torch.cuda.set_per_process_memory_fraction(0.6)
    bb = G.Backbone(load_weights(model_path(), "cuda", torch.bfloat16), load_dims())
    bb.mega = None                                                         # "current" means the Triton decode
    toks = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "wiki_tokens.json")))
    return bb, torch.tensor([toks[:T + 60]], device="cuda")


def decode_eager(self, ids):
    st = self.st
    st.ids.copy_(ids)
    flush = st.pending == 7
    st.pending = 0 if flush else st.pending + 1
    return self._decode_step(st, flush)


def timed(f):
    """Milliseconds on the GPU, after other work has filled the L2 cache (as in the evaluation, where the baseline runs in between)."""
    if DRY:
        t = time.perf_counter()
        f()
        return (time.perf_counter() - t) * 1e3
    timed.junk.add_(1.0)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    f()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


med = lambda r: sorted(r)[len(r) // 2]


def fresh(bb, ids, extra=60):
    b = copy.copy(bb)
    b.st = None
    b.prefill(ids[:, :T], T + extra)
    return b


# ============================================================================ stage 1
def stage1():
    bb, ids = load()
    st = fresh(bb, ids).st
    st.ids.copy_(ids[:, T])
    m = mega_b1.prepare(bb, timeout_ms=100, **KW)
    print(f"MEGA setup: {m.blocks} blocks, prefetch window {m.window >> 10} KB per block", flush=True)
    y = torch.zeros(1, bb.head.N, device=m.dev, dtype=torch.bfloat16)
    c = m.params(st, False, layers=1, fault=True)                            # one word never arrives: must end by itself
    c.logits = y.data_ptr()
    t0 = time.time()
    m.launch(c)
    e, dt = m.error(), time.time() - t0
    say("timeout", e == 1 and bool(y.isnan().all()) and int(st.pos) == T, f"error flag {e} (expected 1) after {dt * 1e3:.0f} ms, all logits NaN")
    if FAILED:
        return
    m.reset()
    W = [L[k] for L in bb.layers for k in ("proj", "gu", "down", "out", "o") if k in L] + [bb.head]
    mb = sum(w.w.numel() + 2 * w.s.numel() for w in W) / 1e6
    n = 1 if DRY else 21

    def go(m, sync):
        r = []
        for _ in range(n):
            m.words["projl"].zero_()                                         # the barrier counter
            c = m.params(st, False)
            r.append(timed(lambda: m.launch(c, sync=sync)))
            m.step_no.add_(1)
        return med(r), m.error()

    names = ("no barrier", "atomic grid barrier per product", "flag barrier per product")
    for evict in (False, True):
        for pf in (0, 1, 2):
            m = mega_b1.prepare(bb, pf_mode=pf, evict_first=evict, **KW)
            for sync in range(3) if not evict else (2,):
                t, e = go(m, sync)
                say(f"stream prefetch={('off', 'prefetch.L2', 'cp.async')[pf]}{' evict_first' if evict else ''}, {names[sync]}", e == 0, f"{t:.3f} ms, {mb / t:.0f} GB/s of {mb:.0f} MB" + (f", error {e}" if e else ""))


# ============================================================================ stage 2
def current_layer(bb, i, st, h, flush):
    """Layer i with the current kernels (the calls of Backbone._gdn, _attn and _layers at batch 1), all stage outputs."""
    if DRY:
        import cpu_check as cc
        return cc.Plain(bb, st).step(flush, [i])
    import gdnk_backbone as G
    L, d, eps = bb.layers[i], bb.d, bb.d.eps
    x = G.add_rmsnorm(h, None, L["in_w"], eps)
    p = G.mm(x, L["proj"], True)
    PS = p.shape[1]
    if L["gdn"]:
        y = G.conv1d_decode_strided(p, PS, 1, st.conv[i], L["conv_w"])
        o = G.gdn_decode_lazy(y, p[:, bb.a_off:], p[:, bb.b_off:], PS, L["A_log"], L["dt_bias"], st.ssm[i], st.hist[i], st.n, flush)
        rec = dict(projl=torch.cat([y[0], p[0, 6144:]]), corel=o.flatten())
        o = G.gated_rmsnorm_strided(o.view(-1, 128), p[:, bb.z_off:], PS, L["norm_w"], eps).view(1, -1)
        y = G.mm(o, L["out"], True)
    else:
        NH, NKV, HD = d.n_heads, d.n_kv_heads, d.head_dim
        q, o = torch.empty(1, NH, HD, device=p.device, dtype=p.dtype), torch.empty(1, NH * HD, device=p.device, dtype=p.dtype)
        G._attn_prep_kernel[(1, NH + NKV)](p, PS, L["qn"], L["kn"], bb.inv_freq, st.pos, q, st.kc[i], st.vc[i], st.ML, 1, eps,
                                           NH=NH, NKV=NKV, HD=HD, RD=d.rotary_dim, num_warps=4)
        G._attn_decode_split[(1, NKV, st.ns)](q, st.kc[i], st.vc[i], st.pos, st.pm, st.pl, st.pa, st.ML, st.ns, HD ** -0.5,
                                              NH=NH, NKV=NKV, HD=HD, CH=G.ATTN_CH, BN=32, num_warps=4)
        G._attn_decode_merge[(1, NH)](st.pm, st.pl, st.pa, p, PS, o, st.ns, NH=NH, NKV=NKV, HD=HD, num_warps=4)
        rec = dict(projl=p[0], attnl=o[0])
        y = G.mm(o, L["o"], True)
    x = G.add_rmsnorm(h, y, L["post_w"], eps)
    a = G.silu_mul(G.mm(x, L["gu"], True))
    G.add_rmsnorm(h, G.mm(a, L["down"], True), bb.final_w, eps)              # adds the update to h in place
    st.pos.add_(1)
    st.n.fill_(0) if flush else st.n.add_(1)
    return rec | dict(actl=a[0], hl=h[0])


def stage2():
    bb, ids = load()
    run = fresh(bb, ids)
    for j in range(5):
        run.st.ids.copy_(ids[:, T + j])
        run._decode_step(run.st, False)                                      # five pending updates in the history
    m = mega_b1.prepare(bb, **KW)
    for kind, layers in (("Gated DeltaNet", bb.d.gdn_layers), ("attention", bb.d.attn_layers)):
        for flush in (False, True) if kind[0] == "G" else (False,):
            worst, states, err = {}, 0.0, 0
            for i in layers:
                a = copy.copy(run.st)                                        # copies of just this layer's states
                a.pos, a.n = run.st.pos.clone(), run.st.n.clone()
                a.conv, a.ssm, a.kc, a.vc = ({k: t.clone() if k == i else t for k, t in s.items()} for s in (a.conv, a.ssm, a.kc, a.vc))
                a.hist = {k: copy.deepcopy(t) if k == i else t for k, t in a.hist.items()}
                b = copy.copy(a)
                b.pos, b.n = a.pos.clone(), a.n.clone()
                b.conv, b.ssm, b.kc, b.vc = ({k: t.clone() if k == i else t for k, t in s.items()} for s in (a.conv, a.ssm, a.kc, a.vc))
                b.hist = {k: copy.deepcopy(t) if k == i else t for k, t in a.hist.items()}
                rec = current_layer(bb, i, a, bb.embed[a.ids].clone(), flush)
                m.launch(m.params(b, flush, first=i, layers=1, head=False))
                err = err or m.error()
                for k, x in rec.items():
                    if k not in ("corel", "attnl") or k == ("corel" if kind[0] == "G" else "attnl"):
                        y = mega_b1.words(m.words[k])[:x.numel()]
                        worst[k] = max(worst.get(k, (0, 0)), (rel(y, x), 1 - (y == x).float().mean().item()))
                pick = lambda s: ([s.conv[i], s.ssm[i], s.hist[i].k, s.hist[i].d, s.hist[i].g] if kind[0] == "G" else [s.kc[i], s.vc[i]]) + [s.pos, s.n]
                states = max([states] + [rel(u, v) for u, v in zip(pick(b), pick(a))])
            ok = err == 0 and states < 5e-3 and all(e < (1e-2 if k in ("actl", "hl") else 5e-3) for k, (e, _) in worst.items())
            say(f"{len(layers)} {kind} layers{', flush step' if flush else ''}", ok, "worst rel. error "
                + ", ".join(f"{k} {e:.0e} ({100 * q:.1f}% differ)" for k, (e, q) in worst.items()) + f", states {states:.0e}, error flag {err}")
            if err:
                return


# ============================================================================ stage 3
def stage3():
    bb, ids = load()
    n = 10 if DRY else 40

    def logits(b):
        return [b.decode(ids[:, T + j]) for j in range(n)]

    cur = fresh(bb, ids)
    ref = logits(cur)
    for name, blocks in (("", None), (", half the blocks", 0.5)):
        new = mega_b1.attach(bb, **KW)
        if blocks:
            new = mega_b1.attach(bb, blocks=max(1, new.mega.blocks // 2), **KW)
        new.prefill(ids[:, :T], T + 60)
        got = logits(new)                                                    # step 1 is a plain launch, the rest replay CUDA graphs
        e = new.mega.error()
        d = max((x.float() - y.float()).abs().max().item() for x, y in zip(ref, got))
        r = max(rel(y, x) for x, y in zip(ref, got))
        top = sum(int(x.argmax()) == int(y.argmax()) for x, y in zip(ref, got))
        kl = max(torch.nn.functional.kl_div(y.float().log_softmax(-1), x.float().log_softmax(-1), log_target=True, reduction="sum").item() for x, y in zip(ref, got))
        s = max(rel(new.st.ssm[i], cur.st.ssm[i]) for i in cur.st.ssm)
        say(f"{n} steps against the current decode{name}", e == 0 and r < 0.05 and top >= n - 2 and int(new.st.pos) == int(cur.st.pos),
            f"logits rel. error {r:.1e}, max |diff| {d:.3f}, KL {kl:.1e}, same top-1 {top}/{n}, S {s:.1e}, error flag {e}")
        if e:
            return


# ============================================================================ stage 4
def stage4():
    bb, ids = load()

    def make(b):
        b.st = None
        b.prefill(ids[:, :T], T + 60)
        for j in range(3):
            b.decode(ids[:, T + j])
        return b

    def period(b):                                                           # eight steps: seven normal, one with the flush
        st = b.st
        st.n.zero_()
        st.pos.fill_(T)
        for f in (False,) * 7 + (True,):
            b._decode_step(st, f) if DRY else st.graphs[f][0].replay()

    def ab(p, q, n):
        r = ([], [])
        for i in range(n):
            for j in ((0, 1) if i % 2 else (1, 0)):
                r[j].append(timed(lambda: period((p, q)[j])) / 8)
        return med(r[0]), med(r[1])

    n = 1 if DRY else 9
    cur, best, kw = make(copy.copy(bb)), None, dict(KW)
    new = make(mega_b1.attach(bb, **KW))
    a, b = ab(cur, new, 2 * n)
    say("time per step", new.mega.error() == 0, f"current {a:.3f} ms, persistent kernel {b:.3f} ms -> {a / b:.3f}x")
    best = (b, new)
    w = new.mega.window
    for trial in (dict(pf_mode=1), dict(pf_mode=0), dict(window=w // 4), dict(window=w // 2), dict(window=2 * w), dict(evict_first=True), dict(blocks=new.mega.blocks - 1)):
        t = make(mega_b1.attach(bb, **(kw | trial)))
        u, v = ab(best[1], t, n)
        won = v < 0.995 * u and t.mega.error() == 0
        say(f"  setting {trial}", t.mega.error() == 0, f"{v:.3f} ms against {u:.3f} ms{' <- kept' if won else ''}")
        if won:
            best, kw = (v, t), kw | trial
    a, b = ab(cur, best[1], 3 * n)
    say("RESULT", best[1].mega.error() == 0, f"current {a:.3f} ms, persistent kernel {b:.3f} ms -> {a / b:.3f}x, settings {kw}")
    # where the time goes: per kind of stage, the mean over blocks of waiting for inputs and of working
    m, st = best[1].mega, best[1].st
    N, EP = bb.d.n_layers, 128
    m.prof = torch.zeros(m.blocks * EP * 2, device=m.dev, dtype=torch.int64)
    m.cache.clear()
    st.n.zero_()
    st.pos.fill_(T)
    m.step(st, False)
    p = m.prof.view(m.blocks, EP, 2)[:, :5 * N + 1].double()
    start, end = p[..., 0].clone(), p[..., 1]
    core = torch.arange(N, device=m.dev) * 5 + 1
    start[:, core] = end[:, core - 1]                                        # the mixer is timed from the end of the projection
    prev = torch.cat([start[:, :1], end[:, :-1]], 1)
    work, wait = (end - start).mean(0) / 1e3, (start - prev).mean(0) / 1e3
    text = [f"{k} {work[o:5 * N:5].mean():.1f}+{wait[o:5 * N:5].mean():.1f}" for o, k in enumerate(("proj", "mixer (with its wait)", "out", "gate/up", "down"))]
    print(f"MEGA profile, us per stage as work+wait: {', '.join(text)}, head {work[-1]:.0f}+{wait[-1]:.1f}; "
          f"whole step {(end.max() - start.min()).item() / 1e3:.0f}", flush=True)


if __name__ == "__main__":
    k = next((a for a in sys.argv[1:] if a in "1234"), None)
    if not k:
        sys.exit(__doc__)
    if not DRY:
        timed.junk = torch.zeros(16 << 20, device="cuda")
    t0 = time.time()
    with torch.no_grad():
        globals()["stage" + k]()
    print(f"MEGA stage {k}: {'FAIL ' + str(FAILED) if FAILED else 'all ok'} ({time.time() - t0:.0f} s)", flush=True)
    sys.exit(bool(FAILED))
