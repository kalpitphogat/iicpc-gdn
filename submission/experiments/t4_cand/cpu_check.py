"""CPU checks of the fp16 path and of the T4 candidates (gdnk_t4.py), without a GPU: python cpu_check.py [part ...]
Needs torch, triton 3.6, numpy < 2.4 and g++ (C++20). The parts are independent and can run at the same time.

scan      t4_prep and t4_scan (gdnk_t4.cu in the emulator) against the reference: both input types, both state types,
          tiny keys, random schedules bitwise equal
faults    the same kernel with one line broken on purpose: every fault must be noticed
gemv      t4_gemv (emulator), _gemv_words (interpreter, plain integer arithmetic) and _gemv_w8 against fp64
triton    _wy_scan with fp16 operands, _wy_scan_split, the fused gate, the fp16 convolution kernels
model1a .. model3c   the whole fp16 Backbone in the interpreter on a small random model against the kit's model. 1: 1x33 + 8 steps (with one
          write-back), 2: 2x17 + 1, 3: 1x3 + 1 (at most 32 tokens); a: default path, b: ptx kernels and fused gate, c: split scan and fp16 for 1024 rows
Triton's interpreter truncates when it stores bf16, so bf16 outputs show about 4e-3 here; fp16 ones are rounded correctly."""
import ctypes, os, subprocess, sys, tempfile
os.environ["TRITON_INTERPRET"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [os.path.join(ROOT, "submission"), os.path.join(ROOT, "kit")]
import torch
torch.cuda.get_device_capability = lambda *a: (7, 5)              # this process only
import gdnk_backbone as G, gdnk_kernels as K, gdnk_prefill as P, gdnk_quant as Q, gdnk_t4 as X
from gdnbench import reference as R
BF, HF, F32 = torch.bfloat16, torch.float16, torch.float32
bad = 0
LIM = ((1.5e-2, 3e-2), (1.5e-2, 2.5e-2))                          # the kit's tolerances of gdn_prefill


def build(edit=None):
    d = tempfile.mkdtemp()
    os.makedirs(f"{d}/experiments/t4_cand")
    src = open(os.path.join(ROOT, "submission", "gdnk_t4.cu")).read()
    if edit:
        assert src.count(edit[0]) == 1, edit
        src = src.replace(*edit)
    open(f"{d}/gdnk_t4.cu", "w").write(src)
    for f in ("emu.h", "emu.cpp"):
        open(f"{d}/experiments/t4_cand/{f}", "w").write(open(os.path.join(HERE, f)).read())
    subprocess.run(["g++", "-O2", "-march=native", "-std=c++20", "-shared", "-fPIC", "-DT4_EMU", f"-I{d}/experiments/t4_cand",
                    f"{d}/experiments/t4_cand/emu.cpp", "-o", f"{d}/emu.so"], check=True)
    lib = ctypes.CDLL(f"{d}/emu.so")
    lib.emu_scan.restype = lib.emu_prep.restype = lib.emu_gemv.restype = ctypes.c_char_p
    return lib


ptr = lambda t: ctypes.c_void_p(t.data_ptr())


def emulated(lib, seed=1):
    """A stand-in for gdnk_t4._launch that runs the kernels of gdnk_t4.cu in the emulator."""
    def launch(name, grid, threads, a):
        if name == "t4_gemv":
            e = lib.emu_gemv(ptr(a[0]), ptr(a[1]), ptr(a[2]), ptr(a[3]), grid[0] * 8, a[4], ctypes.c_float(a[5]))
        elif name.startswith("t4_prep"):
            e = lib.emu_prep(*(ptr(t) for t in a[:9]), grid[1], a[9], a[10], a[11], int(name.endswith("bf16")), seed)
        else:
            e = lib.emu_scan(*(ptr(t) for t in a[:7]), grid[1] // 16, a[7], a[8], a[9], int(name.endswith("bf16")), seed)
        if e:
            raise RuntimeError(e.decode())
    return launch


def use(lib=None, seed=1, **opt):
    X.OPT.update(dict(prep="triton", attn="split", scan="triton", gemv="bytes", b1_fp16=(), gate="torch"), **opt)
    X._mod = {"emulator": True}
    if lib is not None:
        X._launch = emulated(lib, seed)


def err(x, y):
    x, y = x.double(), y.double()
    return (x - y).norm().item() / max(y.norm().item(), 1e-30), (x - y).abs().max().item() / max(y.abs().max().item(), 1e-30)


def report(name, ok, text=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {text}", flush=True)
    return ok


def inputs(B, T, ty, kind="normal"):
    q, a, b = torch.randn(B, T, 6144), torch.randn(B, T, 16), torch.randn(B, T, 16)
    if kind == "tiny k":
        q[..., 2048:4096] *= 1e-4; q[..., 4096:] *= 200
    if kind == "zero k":
        q[..., 2048:4096] = 0; q[..., 4096:] *= 200
    if kind == "correlated":                                      # keys nearly equal, almost no decay, large values: as hard as real text
        q[..., 2048:4096] += 3 * torch.randn(B, 1, 2048); q[..., 4096:] *= 8; a -= 6; b += 3
    return q.to(ty), a.to(ty), b.to(ty), torch.rand(16), torch.rand(16)


def prefill(x, sdt=F32):
    q, a, b, A, dt = x
    S = torch.full((q.shape[0], 16, 128, 128), float("nan"), dtype=sdt)
    return P.gdn_prefill_wy(q, a, b, 16, A, dt, S), S


def against_reference(name, x, sdt=F32):
    q, a, b, A, dt = x
    o, S = prefill(x, sdt)
    ro, rS = R.gdn_prefill(q.float(), a.float(), b.float(), A, dt)
    (e, m), (es, ms) = err(o, ro), err(S, rS)
    ok = bool(torch.isfinite(o).all() and torch.isfinite(S).all()) and e < LIM[0][0] and m < LIM[0][1] and es < LIM[1][0] and ms < LIM[1][1]
    return report(name, ok, f"o {e:.1e} / {m:.1e}  state {es:.1e} / {ms:.1e}"), o, S


def part_scan():
    lib = build()
    use(lib, prep="ptx", scan="ptx")
    for B, T, ty, sdt, kind in [(1, 1, HF, F32, "normal"), (1, 16, BF, F32, "normal"), (2, 37, HF, HF, "normal"), (1, 64, BF, F32, "normal"),
                                (1, 96, HF, F32, "correlated"), (1, 40, HF, F32, "tiny k"), (1, 40, BF, F32, "tiny k"), (1, 20, HF, F32, "zero k"), (1, 200, HF, F32, "normal")]:
        against_reference(f"scan {B}x{T} {str(ty)[6:]} state {str(sdt)[6:]} {kind}", inputs(B, T, ty, kind), sdt)
    x = inputs(1, 50, HF)
    first = None
    for seed in range(1, 7):
        use(lib, seed, prep="ptx", scan="ptx")
        r = prefill(x)
        first = first or r
        if not all(torch.equal(u, v) for u, v in zip(r, first)):
            report(f"schedule {seed}", False)
    report("scan 1x50: 6 random schedules", True, "bitwise equal" if not bad else "")


FAULTS = {"no barrier before the products": ("    bsync();\n    const Chunk& b", "    const Chunk& b"),
          "no barrier before the state update": ("    bsync();\n    if (ic + 1 < NCH) put", "    if (ic + 1 < NCH) put"),
          "single instead of double buffer": ("Chunk& b = m.c[ic & 1];\n    UNROLL", "Chunk& b = m.c[0];\n    UNROLL"),
          "transposed attn": ("ldm(a, rt);", "ldmt(a, rt);"),
          "decay of the wrong chunk": ("const float dc = cd[ic & 1];", "const float dc = cd[(ic + 1) & 1];"),
          "k scale of the wrong token": ("nq[i] = f[(l < 16 ? 0 : 4 * BT) + j];", "nq[i] = f[(l < 16 ? 0 : 4 * BT) + (j ^ 1)];"),
          "state rows swapped": ("ldmt(a, HP(b.k) + (t8 + r8) * D + 32 * w + 8 * mt);", "ldmt(a, HP(b.k) + (t8 + r8) * D + 32 * w + 8 * (mt ^ 1));")}


def part_faults():
    x = inputs(1, 50, HF)
    q, a, b, A, dt = x
    ro, rS = R.gdn_prefill(q.float(), a.float(), b.float(), A, dt)
    for name, edit in FAULTS.items():
        try:
            use(build(edit), scan="ptx")
            o, S = prefill(x)
            e = max(err(o, ro)[0], err(S, rS)[0])
            seen, text = not e < 5e-3, f"error {e:.1e}"
        except RuntimeError as ex:
            seen, text = True, str(ex)
        report(f"fault noticed: {name}", seen, text)


def part_gemv():
    lib = build()
    for N, KK in [(1024, 2048), (64, 3584), (512, 1024)]:
        w = torch.randn(N, KK) * torch.exp(torch.randn(N, 1)) * 0.02
        W = Q.QWeight(w.to(BF))
        exact = (W.w.double() * (W.s.double() / W.mul).repeat_interleave(64, 1))
        for kind in ("normal", "one large value", "zeros"):
            x = torch.randn(1, KK)
            if kind == "one large value":
                x[0, 5] = 3000.0
            x = (x * (kind != "zeros")).half()
            ref = (exact @ x.double()[0])[None]
            r = {}
            for m in ("ptx", "words", "bytes"):
                use(lib, gemv=m)
                if m == "words":
                    ker = X._gemv_words[(N // 16,)]
                    y = torch.empty(1, N, dtype=HF)
                    ker(x.view(torch.int64), W.w.view(torch.int32), W.s, y, N, 1.0 / W.mul, K=KK, G=64, BN=16, DP=False)
                else:
                    y = Q.matmul(x, W, True)
                r[m] = err(y, ref)[0]
            report(f"gemv {N}x{KK} {kind}", all(e < 6e-4 for e in r.values()), "  ".join(f"{m} {e:.1e}" for m, e in r.items()))


def part_triton():
    use()
    for kind, B, T in (("normal", 2, 37), ("tiny k", 1, 20), ("zero k", 1, 20), ("correlated", 1, 64)):
        x = inputs(B, T, HF, kind)
        for m in ("triton", "split"):
            use(scan=m)
            against_reference(f"_wy_scan {m} {B}x{T} {kind}", x)
    use()
    for B, T in ((1, 1), (2, 5)):                                 # the memory-efficient and the math attention return different strides
        NH, HD = 8, 256
        out, proj = torch.randn(B, NH, T, HD).half(), torch.randn(B * T, NH * 2 * HD + 1024).half()
        g = proj[:, :NH * 2 * HD].unflatten(1, (NH, 2 * HD))[:, :, HD:]
        want = (out.transpose(1, 2).reshape(B * T, NH, HD) * torch.sigmoid(g)).reshape(B * T, NH * HD)
        for name, o in (("contiguous", out), ("time first", out.transpose(1, 2).contiguous().transpose(1, 2))):
            got = X.gate(o, proj, T)
            report(f"gate {B}x{T} {name}", err(got, want)[0] < 5e-4 and err(got, want)[1] < 1e-3, f"{err(got, want)[0]:.1e}, equal {(got == want).float().mean().item():.4f}")
    # convolution: 64-bit state words of fp16, prefill then decode, exact states
    w = torch.randn(6144, 4).half()
    for B, T in ((1, 1), (2, 3), (1, 6)):
        x = torch.randn(B, T + 3, 6144).half()
        x[..., :8] = torch.tensor([-0.0, 65504.0, -65504.0, 6e-8, -6e-8, 1e-7, -1.0, 0.0]).half()          # sign bit, largest, subnormal
        y, st = K.conv1d_prefill(x[:, :T].contiguous(), w)
        ry, rs = R.conv1d_prefill(x[:, :T].float(), w.float())
        ok, e = torch.equal(st.float(), rs), err(y[..., 8:], ry[..., 8:])[0]
        for t in range(T, T + 3):
            y = K.conv1d_decode(x[:, t].contiguous(), st, w)
            ry = R.conv1d_decode(x[:, t].float(), rs, w.float())
            ok &= torch.equal(st.float(), rs)
            e = max(e, err(y[..., 8:], ry[..., 8:])[0])
        report(f"fp16 convolution {B}x{T} + 3 steps", ok and e < 5e-4, f"y {e:.1e}, states exact {ok}")


MODEL = {"model1": (1, 33, 8), "model2": (2, 17, 1), "model3": (1, 3, 1)}


def small_model():
    """Random weights: one layer of each kind, 512 tokens."""
    from gdnbench.config import Dims
    types = ("linear_attention", "full_attention")
    d = Dims(hidden=1024, n_layers=2, layer_types=types, vocab=512, intermediate=3584, eps=1e-6, n_heads=8, n_kv_heads=2, head_dim=256,
             rotary_dim=64, rope_theta=1e7, lin_heads=16, lin_dk=128, lin_dv=128, conv_k=4)
    g = torch.Generator().manual_seed(0)
    r = lambda *s, f=0.03: (torch.randn(*s, generator=g) * f).to(BF)
    W = {"embed_tokens.weight": r(d.vocab, 1024), "norm.weight": r(1024)}
    for i, t in enumerate(types):
        p = f"layers.{i}."
        W |= {p + "input_layernorm.weight": r(1024), p + "post_attention_layernorm.weight": r(1024), p + "mlp.gate_proj.weight": r(3584, 1024),
              p + "mlp.up_proj.weight": r(3584, 1024), p + "mlp.down_proj.weight": r(1024, 3584)}
        if t == "linear_attention":
            q = p + "linear_attn."
            W |= {q + "in_proj_qkv.weight": r(6144, 1024), q + "in_proj_z.weight": r(2048, 1024), q + "in_proj_b.weight": r(16, 1024), q + "in_proj_a.weight": r(16, 1024),
                  q + "out_proj.weight": r(1024, 2048), q + "conv1d.weight": r(6144, 1, 4, f=0.5), q + "A_log": r(16, f=1.0), q + "dt_bias": r(16, f=1.0) - 2, q + "norm.weight": 1 + r(128)}
        else:
            q = p + "self_attn."
            W |= {q + "q_proj.weight": r(4096, 1024), q + "k_proj.weight": r(512, 1024), q + "v_proj.weight": r(512, 1024), q + "o_proj.weight": r(1024, 2048),
                  q + "q_norm.weight": r(256), q + "k_norm.weight": r(256)}
    return W, d, g


def part_model(case, which):
    from gdnbench.model import Qwen35
    from gdnbench.slots import baseline_slots
    import gc, weakref
    W, d, g = small_model()
    base = Qwen35({k: v.float() for k, v in W.items()}, d)            # fp32, so that only the errors of the fp16 path are left
    mine = {k: v.clone() for k, v in W.items()}
    refs = {k: weakref.ref(v) for k, v in mine.items()}
    bb = G.Backbone(mine, d)
    del mine
    gc.collect()
    left = [k for k, v in refs.items() if v() is not None]
    report("private bf16 weight copy is freed after __init__", not left, " ".join(left[:4]))
    report("fp16 path chosen", bb.fp16 and bb.dt == HF and bb.mega is None)
    lib = build()
    cands = {"default": {}, "ptx + fused gate": dict(scan="ptx", gemv="ptx", gate="fused"), "split + fp16 for 1024 rows": dict(scan="split", b1_fp16=((1024, 2048), (1024, 3584)))}
    B, T, steps = MODEL[case]                                     # batch 1 also has the int8 rounding of random weights in it (about 2e-2)
    ids = torch.randint(0, d.vocab, (B, T + steps), generator=g)
    c = base.new_cache(B, T + steps)
    ref = [base.forward(ids[:, :T], c, baseline_slots())[:, -1].float()] + [base.forward(ids[:, T + j:T + j + 1], c, baseline_slots())[:, -1].float() for j in range(steps)]
    for name, opt in list(cands.items())[which:which + 1]:
        use(lib, **opt)
        types_seen = set()
        out = [bb.prefill(ids[:, :T], T + steps)]
        st = bb.st
        for j in range(steps):
            st.ids.copy_(ids[:, T + j])
            flush = st.pending == G.PERIOD - 1
            st.pending = 0 if flush else st.pending + 1
            out.append(bb.triton_step(st, flush))
        types_seen = {t.dtype for t in out} | {t.dtype for v in (st.conv, st.kc, st.vc) for t in v.values()}
        e = [err(o, x)[0] for o, x in zip(out, ref)]
        top = sum(int((o.argmax(-1) == x.argmax(-1)).sum()) for o, x in zip(out, ref))
        report(f"model {B}x{T} + {steps} steps, {name}", max(e) < (4e-2 if B == 1 else 1e-2) and types_seen == {HF}, f"worst logit error {max(e):.1e} (prefill {e[0]:.1e}), top-1 {top}/{B * (steps + 1)}, all fp16 {types_seen == {HF}}")


if __name__ == "__main__":
    torch.manual_seed(0)
    parts = dict(scan=part_scan, faults=part_faults, gemv=part_gemv, triton=part_triton)
    parts |= {f"{m}{c}": (lambda m=m, i=i: part_model(m, i)) for m in MODEL for i, c in enumerate("abc")}
    with torch.no_grad():
        for p in sys.argv[1:] or parts:
            parts[p]()
    print("failures:", bad)
    sys.exit(bool(bad))
