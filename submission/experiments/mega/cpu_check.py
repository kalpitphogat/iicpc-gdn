"""CPU checks of mega_b1.cu, without a GPU: python cpu_check.py [part ...]   (parts: layer model blocks long fault stream full)

layer   one layer of each kind from identical states: every stage's output against the plain PyTorch stages, tight limits
model   random weights that int8 and bf16 both hold exactly: the kit's model, a plain PyTorch model of the stages (below) and
        the kernel source in the emulator, step by step
blocks  the same steps with 1 to 40 blocks and random schedules must give bitwise equal logits and states
long    a long context (many attention splits per block)      fault   a word that never arrives must end in an error, not a hang
stream  the streaming test kernel                             full    24 layers and the whole vocabulary, one normal and one flush step
"""
import copy
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(ROOT, "submission"), os.path.join(ROOT, "kit")]
import gdnk_backbone as G  # noqa: E402
from gdnbench.config import Dims  # noqa: E402
from gdnbench.model import Qwen35  # noqa: E402
from gdnbench.reference import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill  # noqa: E402
from gdnbench.slots import baseline_slots  # noqa: E402
import mega_b1  # noqa: E402

G._use_fp16 = lambda dev: False                      # this test only: the CPU has no compute capability
BF = torch.bfloat16
LIN, ATT = "linear_attention", "full_attention"


def dims(types, vocab):
    return Dims(hidden=1024, n_layers=len(types), layer_types=tuple(types), vocab=vocab, intermediate=3584, eps=1e-6, n_heads=8,
                n_kv_heads=2, head_dim=256, rotary_dim=64, rope_theta=1e7, lin_heads=16, lin_dk=128, lin_dv=128, conv_k=4)


def weights(d, seed=0):
    g = torch.Generator().manual_seed(seed)

    def w(n, k):                                     # int8 x 2^-10..-12 with 127 in every group of 64: exact in int8 and bf16
        q = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8)
        q[:, ::64] = 127
        e = torch.randint(-12, -9, (n, k // 64), generator=g).float()
        return q.to(BF) * torch.exp2(e).to(BF).repeat_interleave(64, 1)

    r = lambda *s, f=0.1: (torch.randn(*s, generator=g) * f).to(BF)
    W = {"embed_tokens.weight": w(d.vocab, 1024), "norm.weight": r(1024)}
    for i, t in enumerate(d.layer_types):
        p = f"layers.{i}."
        W |= {p + "input_layernorm.weight": r(1024), p + "post_attention_layernorm.weight": r(1024), p + "mlp.gate_proj.weight": w(3584, 1024),
              p + "mlp.up_proj.weight": w(3584, 1024), p + "mlp.down_proj.weight": w(1024, 3584)}
        if t == LIN:
            q = p + "linear_attn."
            W |= {q + "in_proj_qkv.weight": w(6144, 1024), q + "in_proj_z.weight": w(2048, 1024), q + "in_proj_b.weight": w(16, 1024),
                  q + "in_proj_a.weight": w(16, 1024), q + "out_proj.weight": w(1024, 2048), q + "conv1d.weight": r(6144, 1, 4, f=0.5),
                  q + "A_log": r(16, f=1.0), q + "dt_bias": r(16, f=1.0) - 2, q + "norm.weight": 1 + r(128)}
        else:
            q = p + "self_attn."
            W |= {q + "q_proj.weight": w(4096, 1024), q + "k_proj.weight": w(512, 1024), q + "v_proj.weight": w(512, 1024),
                  q + "o_proj.weight": w(1024, 2048), q + "q_norm.weight": r(256), q + "k_norm.weight": r(256)}
    return W


class Plain:
    """The stages of the kernel in plain PyTorch: same order, same bf16 roundings, deferred state writes. For reading and checking."""

    def __init__(self, bb, st):
        self.bb, self.st, self.rec = bb, st, {}                             # rec: the last layer's stage outputs

    def mv(self, W, x):
        w = W.w.float() * (W.s.float() / W.mul).repeat_interleave(64, 1)
        return (w @ x.float()).to(BF)

    def norm(self, h, w):
        h = h.float()
        return (h * torch.rsqrt(h.square().mean() + 1e-6) * w).to(BF)

    def gdn(self, i, L, p, n, flush):
        st, S, hi = self.st, self.st.ssm[i][0], self.st.hist[i]
        c = st.conv[i][0]
        c[:] = torch.cat([c[:, 1:], p[:6144, None]], 1)                    # stage 0, epilogue
        y = (c.float() * L["conv_w"].float()).sum(1)
        q, k, v = (y * torch.sigmoid(y)).to(BF).float().view(3, 16, 128)
        z, b, a = p[6144:8192].float().view(16, 128), p[8192:8208].float(), p[8208:].float()
        q = q * torch.rsqrt(q.square().sum(1, True) + 1e-6) / 128 ** 0.5    # stage 1
        k = k * torch.rsqrt(k.square().sum(1, True) + 1e-6)
        g = -L["A_log"].exp() * F.softplus(a + L["dt_bias"])
        Gt = g + (hi.g[:, n - 1] if n else 0)
        Kh = hi.k[:, :n] * torch.exp(Gt[:, None] - hi.g[:, :n])[..., None]
        Dh = hi.d[:, :n]
        Sd = S * Gt.exp()[:, None, None]
        rd = lambda x: torch.einsum("hkv,hk->hv", Sd, x) + torch.einsum("hik,hk,hiv->hv", Kh, x, Dh)
        dl = (v - rd(k)) * torch.sigmoid(b)[:, None]
        o = (rd(q) + (k * q).sum(1, True) * dl).to(BF).float()
        if flush:
            S[:] = Sd + torch.einsum("hik,hiv->hkv", Kh, Dh) + k[:, :, None] * dl[:, None, :]
        else:
            hi.k[:, n], hi.d[:, n], hi.g[:, n] = k, dl, Gt
        self.rec |= dict(projl=torch.cat([(y * torch.sigmoid(y)).to(BF), p[6144:]]), corel=o.to(BF).view(-1))
        return (o * torch.rsqrt(o.square().mean(1, True) + 1e-6) * L["norm_w"] * (z * torch.sigmoid(z))).to(BF).view(-1)   # stage 2, input

    def attn(self, i, L, p, pos):
        st, b = self.st, lambda x: x.to(BF).float()
        q, k, v = p[:4096].float().view(8, 512), p[4096:4608].float().view(2, 256), p[4608:].view(2, 256)
        q, gate = q[:, :256], q[:, 256:]
        ang = pos * self.bb.inv_freq
        cs, sn = b(ang.cos()), b(ang.sin())

        def prep(x, w):
            x = b(x * torch.rsqrt(x.square().mean(1, True) + 1e-6) * w)
            x1, x2 = x[:, :32], x[:, 32:64]
            return torch.cat([b(b(x1 * cs) + b(-x2 * sn)), b(b(x2 * cs) + b(x1 * sn)), x[:, 64:]], 1)

        q = prep(q, L["qn"])
        st.kc[i][0, :, pos], st.vc[i][0, :, pos] = prep(k, L["kn"]).to(BF), v
        K, V = st.kc[i][0, :, :pos + 1].float(), st.vc[i][0, :, :pos + 1].float()
        sc = torch.einsum("gqd,gnd->gqn", q.view(2, 4, 256), K) / 16
        m = torch.cat([x.cummax(2).values for x in                          # running maximum per half split of 32 keys, as online softmax
                       [torch.stack([h.amax(2) for h in sp.split(32, 2)], 2) for sp in sc.split(64, 2)]], 2)
        m = m.repeat_interleave(32, 2)[..., :pos + 1]
        w, top = torch.exp(sc - m), torch.exp(m - sc.amax(2, True))         # weights rounded to bf16 against that maximum
        o = torch.einsum("gqn,gnd->gqd", b(w) * top, V) / (w * top).sum(2, True)
        y = (b(o.reshape(8, 256)) * b(torch.sigmoid(gate))).to(BF).view(-1)
        self.rec |= dict(projl=p, attnl=y)
        return y

    def step(self, flush, layers=None):
        bb, st = self.bb, self.st
        pos, n = int(st.pos), int(st.n)
        h = bb.embed[st.ids[0]]
        for i in range(len(bb.layers)) if layers is None else layers:
            L = bb.layers[i]
            p = self.mv(L["proj"], self.norm(h, L["in_w"]))
            y = self.gdn(i, L, p, n, flush) if L["gdn"] else self.attn(i, L, p, pos)
            h = (h.float() + self.mv(L["out"] if L["gdn"] else L["o"], y).float()).to(BF)
            g, u = self.mv(L["gu"], self.norm(h, L["post_w"])).float().chunk(2)
            y = ((g * torch.sigmoid(g)).to(BF).float() * u).to(BF)
            h = (h.float() + self.mv(L["down"], y).float()).to(BF)
            self.rec |= dict(actl=y, hl=h)
        st.pos += 1
        st.n.fill_(0 if flush else n + 1)
        if layers is not None:
            return self.rec
        return self.mv(bb.head, self.norm(h, bb.final_w))[None]


def fresh(bb, cache, T, ML):
    """A _State holding a copy of the kit model's caches after a prefill of T tokens."""
    st = G._State(bb, 1, ML)
    for i in st.conv:
        st.conv[i].copy_(cache.conv[i])
        st.ssm[i].copy_(cache.ssm[i])
    for i in st.kc:
        st.kc[i][:, :, :T] = cache.k[i][:, :, :T]
        st.vc[i][:, :, :T] = cache.v[i][:, :, :T]
    st.pos.fill_(T)
    return st


def setup(types, vocab, T, steps, seed=0):
    d = dims(types, vocab)
    W = weights(d, seed)
    kit = Qwen35({k: v.clone() for k, v in W.items()}, d)
    bb = G.Backbone(W, d)
    ids = torch.randint(0, vocab, (1, T + steps), generator=torch.Generator().manual_seed(seed + 1))
    cache = kit.new_cache(1, T + steps)
    kit.forward(ids[:, :T], cache, baseline_slots())
    return d, kit, bb, ids, cache


def tensors(st):
    r = []
    for i in st.conv:
        r += [st.conv[i], st.ssm[i], st.hist[i].k, st.hist[i].d, st.hist[i].g]
    for i in st.kc:
        r += [st.kc[i], st.vc[i]]
    return r + [st.pos, st.n]


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


FAILED = []


def say(name, ok, text):
    print(f"MEGA cpu {name}: {'ok' if ok else 'FAIL'}  {text}", flush=True)
    if not ok:
        FAILED.append(name)


def run(bb, st, ids, T, steps, blocks, seed=0, **kw):
    m = mega_b1.prepare(bb, blocks=blocks, **kw)
    m.seed = seed
    out = []
    for j in range(steps):
        st.ids.copy_(ids[:, T + j])
        out.append(m.step(st, j % 8 == 7))
        m.check()
    return out


def part_layer():
    T, warm = 62, 5
    d, kit, bb, ids, cache = setup([LIN, ATT], 500, T, 16, 21)
    for i, kind in ((0, "Gated DeltaNet"), (1, "attention")):
        for flush in (False, True) if i == 0 else (False,):
            a = fresh(bb, cache, T, T + 16)
            p = Plain(bb, a)
            for j in range(7 if flush else warm):    # build up a history with the plain stages, then copy the state
                a.ids.copy_(ids[:, T + j])
                p.step(False)
            b = copy.deepcopy(a)
            m = mega_b1.prepare(bb, blocks=5)
            m.launch(m.params(b, flush, first=i, layers=1, head=False))
            m.check()
            p.step(flush, [i])
            r = []
            for k, x in p.rec.items():
                if k in ("corel", "attnl") and k != ("attnl" if i else "corel"):
                    continue
                y = mega_b1.words(m.words[k])[:x.numel()]
                r.append((k, rel(y, x), (y == x).float().mean().item()))
            exact = all(q == 1 for k, _, q in r if k not in ("actl", "hl"))   # then the later stages must agree as well
            st = [rel(u, v) for u, v in zip(tensors(b), tensors(a)) if u.is_floating_point()]
            # a last-bit flip early in the layer spreads through the later products, so those have a wider limit
            ok = all(e < (5e-3 if k in ("actl", "hl") else 4e-4) and (q > 0.99 or not exact) for k, e, q in r) and max(st) < 2e-4 and int(b.pos) == int(a.pos) and int(b.n) == int(a.n)
            say(f"{kind} layer{', flush' if flush else ''}", ok, ", ".join(f"{k} {e:.0e} ({100 * q:.1f}% equal)" for k, e, q in r) + f"; states {max(st):.0e}")


def part_model():
    T, steps = 58, 18                                # crosses a 64-key split and two flushes
    d, kit, bb, ids, cache = setup([LIN, ATT, LIN], 1000, T, steps)
    a, b = fresh(bb, cache, T, T + steps), fresh(bb, cache, T, T + steps)
    plain, em = Plain(bb, a), run(bb, b, ids, T, steps, 3)
    k, p = [], []
    for j in range(steps):
        a.ids.copy_(ids[:, T + j])
        p.append(plain.step(j % 8 == 7))
        k.append(kit.forward(ids[:, T + j:T + j + 1], cache, baseline_slots())[:, -1])
    pk, ek, ep = (max(rel(x, y) for x, y in zip(u, v)) for u, v in ((p, k), (em, k), (em, p)))
    top = lambda u, v: sum(int(x.argmax()) == int(y.argmax()) for x, y in zip(u, v))
    say("plain PyTorch stages vs kit model", pk < 0.02, f"logits rel. error {pk:.1e}, top-1 {top(p, k)}/{steps}")
    say("kernel (emulated) vs kit model", ek < 0.02, f"logits rel. error {ek:.1e}, top-1 {top(em, k)}/{steps}")
    say("kernel (emulated) vs plain stages", ep < 0.02, f"logits rel. error {ep:.1e}, top-1 {top(em, p)}/{steps}")
    s = max(rel(b.ssm[i], a.ssm[i]) for i in b.ssm)
    c = max(rel(b.conv[i], a.conv[i]) for i in b.conv)
    kv = max(rel(b.kc[i], a.kc[i]) + rel(b.vc[i], a.vc[i]) for i in b.kc)
    h = max(rel(b.hist[i].d[:, :2], a.hist[i].d[:, :2]) for i in b.hist)
    say("states after the steps vs plain stages", max(s, c, kv, h) < 0.05, f"S {s:.1e}, conv {c:.1e}, K+V {kv:.1e}, history {h:.1e}")


def part_blocks():
    T, steps = 60, 9
    d, kit, bb, ids, cache = setup([LIN, ATT], 500, T, steps, 3)
    ref = None
    for blocks, seed in ((1, 0), (2, 5), (7, 11), (34, 1), (34, 2), (40, 3)):
        st = fresh(bb, cache, T, T + steps)
        got = run(bb, st, ids, T, steps, blocks, seed * 100, window=(16 << 10) * (1 + seed)) + tensors(st)
        ref = ref or got
        bad = sum(not torch.equal(x, y) for x, y in zip(ref, got))
        say(f"{blocks} blocks, schedule {seed}", bad == 0 and not got[0].isnan().any(), f"{bad} of {len(got)} tensors differ from the 1-block run")


def part_long():
    T, steps = 2100, 3
    d, kit, bb, ids, cache = setup([ATT], 300, T, steps, 5)
    a, b = fresh(bb, cache, T, 4352), fresh(bb, cache, T, 4352)
    em, plain = run(bb, b, ids, T, steps, 5), Plain(bb, a)
    e = 0
    for j in range(steps):
        a.ids.copy_(ids[:, T + j])
        e = max(e, rel(em[j], plain.step(False)))
    say("context 2100, 34 splits per head", e < 0.02, f"logits rel. error {e:.1e}")


def part_fault():
    T = 20
    d, kit, bb, ids, cache = setup([LIN, ATT], 500, T, 4, 7)
    st = fresh(bb, cache, T, T + 4)
    m = mega_b1.prepare(bb, blocks=4, timeout_ms=20)
    st.ids.copy_(ids[:, T])
    c = m.params(st, False, fault=True)
    y = torch.zeros(1, 500, dtype=BF)
    c.logits = y.data_ptr()
    m.launch(c)
    say("missing word", m.error() == 1 and y.isnan().all().item() and int(st.pos) == T, f"error {m.error()}, all logits NaN: {y.isnan().all().item()}")
    y2 = m.step(st, False)
    say("launch after an error", y2.isnan().all().item(), "returns NaN at once")
    m.reset()
    m.lib.emu_late(1)
    y5 = m.step(fresh(bb, cache, T, T + 4), False)
    m.lib.emu_late(0)
    say("a block that is not resident", m.error() == 1 and y5.isnan().all().item(), f"error {m.error()}, all blocks end, all logits NaN")
    m.reset()
    st = fresh(bb, cache, T, T + 4)
    st.ids.copy_(ids[:, T])
    y3 = m.step(st, False)
    say("after reset()", m.error() == 0 and torch.isfinite(y3).all().item(), "works again")
    st.pos.fill_(T + 4)
    y4 = m.step(st, False)
    say("position past the cache", m.error() == 2 and y4.isnan().all().item(), f"error {m.error()}")


def part_stream():
    d, kit, bb, ids, cache = setup([LIN, ATT], 500, 4, 4, 9)
    st = fresh(bb, cache, 4, 8)
    for sync in (0, 1, 2):
        m = mega_b1.prepare(bb, blocks=5)
        m.launch(m.params(st, False), sync=sync)
        say(f"streaming kernel, sync {sync}", m.error() == 0, f"error {m.error()}, barrier count {int(m.words['projl'][0])}")


def part_full():
    T, steps = 100, 8
    d, kit, bb, ids, cache = setup(([LIN] * 3 + [ATT]) * 6, 248320, T, steps, 11)
    st, sp = fresh(bb, cache, T, T + steps), fresh(bb, cache, T, T + steps)
    m, plain = mega_b1.prepare(bb, blocks=34), Plain(bb, sp)
    for name, j in (("normal", 0), ("flush", 7)):
        t0 = time.time()
        for s in (st, sp):
            s.ids.copy_(ids[:, T + j])
        y = m.step(st, j == 7)
        m.check()
        t1 = time.time()
        z = plain.step(j == 7)
        s = max(rel(st.ssm[i], sp.ssm[i]) for i in st.ssm)
        say(f"24 layers, full vocabulary, {name} step", rel(y, z) < 0.05 and s < 0.05, f"logits rel. error {rel(y, z):.1e}, "
            f"S {s:.1e}, top-1 equal: {int(y.argmax()) == int(z.argmax())}, emulated in {t1 - t0:.0f} s")


if __name__ == "__main__":
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    with torch.no_grad():
        for p in sys.argv[1:] or ["layer", "model", "blocks", "long", "fault", "stream", "full"]:
            t0 = time.time()
            globals()["part_" + p]()
            print(f"  ({p}: {time.time() - t0:.0f} s)", flush=True)
    sys.exit(bool(FAILED))
