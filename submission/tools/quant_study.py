"""Dev tool: top-1 / KL of fake-quantized backbones on ~12k WikiText positions, all candidates in lock-step with the base.
Weights: symmetric int8 per row and group of g columns, kept in fp32 (no second rounding). Activations: int8 per token
and group. Spec: 'w<g>[a<g>|a0]' (a0 = one scale per token), suffix '-head' leaves the LM head in bf16, '-dec' quantizes activations only in prefill, '-xdown' not for down_proj, 'exact' = no quantization."""
import sys, os, json, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
import gdnk_backbone as G
ROUNDS = 8
SRC = "wiki"
specs = []
for a in sys.argv[1:]:
    if a.startswith("n="): ROUNDS = int(a[2:])
    elif a.startswith("src="): SRC = a[4:]
    else: specs.append(a)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GDNK_MEMFRAC", "0.62")))      # the GPU is shared: never take all of it
W = load_weights(model_path(), "cuda", torch.bfloat16); dims = load_dims()
def q(t, g):
    s = t.float(); shp = s.shape; s = s.reshape(*shp[:-1], -1, g) if g else s.unsqueeze(-2)
    sc = s.abs().amax(-1, keepdim=True).clamp_min(1e-9) / 127
    return ((s / sc).round().clamp(-127, 127) * sc).reshape(shp)
def qclip(t, g):
    """per group, the clipping ratio with the least squared error"""
    s = t.float().reshape(t.shape[0], -1, g); m = s.abs().amax(-1, keepdim=True).clamp_min(1e-9); best = None
    for c in (1.0, .96, .92, .88, .84, .8, .75, .7):
        sc = m * c / 127; r = (s / sc).round().clamp(-127, 127) * sc; e = ((r - s) ** 2).sum(-1, keepdim=True)
        if best is None: best, be = r, e
        else: best = torch.where(e < be, r, best); be = torch.minimum(e, be)
    return best.reshape(t.shape)
class QW:
    """a weight with an activation quantizer attached"""
    def __init__(self, w, ag, ponly=False): self.w, self.ag, self.ponly, self.dtype, self.shape = w, ag, ponly, w.dtype, w.shape
DEC = [False]
orig = G.mm
def mm(x, w, *small):
    if isinstance(w, QW) and isinstance(x, G.Q8): raise TypeError
    if isinstance(w, QW):
        xx = x if w.ag is None or (w.ponly and DEC[0]) else q(x, w.ag)
        return F.linear(xx.half(), w.w).to(x.dtype)
    return orig(x, w, *small)
G.mm = mm
_ar, _gl, _rq, _rn = G.add_rmsnorm, G.glu, G.gated_rmsnorm_q8, G.gated_rmsnorm_strided
G.add_rmsnorm = lambda h, d, w, eps, q8=False: _ar(h, d, w, eps, q8 and isinstance(CUR[0].layers[0]["gu"], G.QWeight))
G.glu = lambda x, w: _gl(x, w) if isinstance(w, G.QWeight) else G.silu_mul(G.mm(x, w))
G.gated_rmsnorm_q8 = lambda x, z, zs, w, eps, M: _rq(x, z, zs, w, eps, M) if isinstance(CUR[0].layers[0]["gu"], G.QWeight) else _rn(x.view(-1, 128), z, zs, w, eps).view(M, -1)
def colscore(ws):                                                               # typical relative size of each input column
    return sum(((w.float() / w.float().pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-9)) ** 2).mean(0) for w in ws)
PR = colscore([W[k] for k in W if k.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "gate_proj.weight", "up_proj.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight"))] + [W["embed_tokens.weight"][::16]]).argsort(descending=True)
def had(n):
    h = torch.ones(1, 1, device="cuda")
    while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n ** .5
def qx(w, g, how):
    if how == "had": h = had(g); return ((q((w.float().view(w.shape[0], -1, g) @ h).view(w.shape), g)).view(w.shape[0], -1, g) @ h).view(w.shape)
    p = PR if w.shape[1] == 1024 else colscore([w]).argsort(descending=True) if w.shape[1] == 3584 else None
    if p is None: return q(w, g)
    r = torch.empty_like(w, dtype=torch.float32); r[:, p] = q(w[:, p], g); return r
EX = {}
def exact(w):                                                                   # unquantized fp16 copy, shared by the candidates
    k = (w.data_ptr(), tuple(w.shape)) if w is W["embed_tokens.weight"] else None
    if k is None: return w.half()
    if k not in EX: EX[k] = w.half()
    return EX[k]
def build(spec):
    # 'only=<tensor>:<g>[,<tensor>:<g>...]' quantizes just those (weights only); tensors: proj aproj gu down out o head
    if spec.startswith("only="):
        want = dict((a.split(":")[0], int(a.split(":")[1])) for a in spec[5:].split(","))
        keep = G.QWeight; G.QWeight = lambda w: w; bb = G.Backbone(W, dims); G.QWeight = keep
        for L in bb.layers:
            for k in ("proj", "gu", "down", "out", "o"):
                if k in L:
                    g = want.get("aproj" if k == "proj" and not L["gdn"] else k)
                    if g: L[k] = QW(q(L[k], g).half(), None)
        if "head" in want: bb.head = QW(torch.cat([q(c, want["head"]).half() for c in W["embed_tokens.weight"].split(16384)]), None)
        return bb
    if spec == "real32":                                                       # recurrent states in fp32
        bb = G.Backbone(W, dims); pf = bb.prefill
        def prefill(*a):
            k = G.STATE_DT; G.STATE_DT = torch.float32; l = pf(*a); G.STATE_DT = k; return l
        bb.prefill = prefill; return bb
    if spec == "realmax":                                                      # scales from the largest weight only
        import gdnk_quant as Q; k = Q.LEVELS; Q.LEVELS = (127.0,); bb = G.Backbone(W, dims); Q.LEVELS = k; return bb
    if spec == "real": return G.Backbone(W, dims)
    if spec == "realhs":                                                       # weight scales stored in fp16
        import gdnk_quant as Q; Q.SCALE_DT = torch.float16; bb = G.Backbone(W, dims); Q.SCALE_DT = torch.float32; return bb
    if spec == "realfp":                                                       # int8 weights, GDN matrices and state products in fp32 / TF32
        bb = G.Backbone(W, dims); bb.fp = True; return bb
    keep = G.QWeight; G.QWeight = lambda w: w                                  # start from the unquantized weights
    bb = G.Backbone(W, dims); G.QWeight = keep; Q = qclip if "-clip" in spec else (lambda t, g: qx(t, g, "had")) if "-had" in spec else (lambda t, g: qx(t, g, "perm")) if "-perm" in spec else q
    if spec == "exact": wg = ag = None; head = True
    else:
        head = "-head" not in spec; s = spec.split("-")[0]; wg = int(s[1:].split("a")[0]); ag = int(s.split("a")[1]) if "a" in s else None
    def f(w, a=ag, tail=0):
        r = exact(w) if wg is None else torch.cat([Q(c, wg).half() for c in w.split(16384)])
        if tail: r[-tail:] = w[-tail:].half()
        return QW(r, a, "-dec" in spec)
    for L in bb.layers:
        for k in ("proj", "gu", "down", "out", "o"):
            if k in L: L[k] = f(L[k], None) if k == "down" and "-xdown" in spec else f(L[k], tail=32 if k == "proj" and L["gdn"] and "-ab" in spec else 0)
    if head: bb.head = f(bb.head)
    return bb
import glob, random, gdnbench
KIT = os.path.join(os.path.dirname(gdnbench.__file__), "..")
if SRC == "wiki": toks = json.load(open("tools/wiki_tokens.json"))
elif SRC == "eval": toks = json.load(open(KIT + "/data/eval_tokens.json"))["token_ids"]
else:                                                                           # source code: the public kit
    from tokenizers import Tokenizer
    toks = Tokenizer.from_file(model_path() + "/tokenizer.json").encode("\n".join(open(f).read() for f in sorted(glob.glob(KIT + "/**/*.py", recursive=True)))).ids
RNG = random.Random(0)
base = SlotBackbone(W, dims, baseline_slots())
cands = {s: build(s) for s in specs}
import gdnk_prefill as P, triton.language as tl
wy = G.gdn_prefill_wy; CUR = [None]
G.gdn_prefill_wy = lambda *a, **k: wy(*a, mat=torch.float32, dt=tl.float32) if getattr(CUR[0], "fp", False) else wy(*a, **k); st = {s: [0, 0.0, 0] for s in specs}
# eager decode: fake-quant objects are not worth capturing in a graph
def dec(bb, ids):
    bb.st.ids.copy_(ids); DEC[0] = True; f = bb.st.pending == G.PERIOD - 1; bb.st.pending = 0 if f else bb.st.pending + 1; l = bb._decode_step(bb.st, f); DEC[0] = False; return l
B, T, D = 16, 64, 96
with torch.no_grad():
    for r in range(ROUNDS):
        if SRC == "wiki": x = torch.tensor(toks[r * B * (T + D): (r + 1) * B * (T + D)], device="cuda").view(B, T + D)
        else: x = torch.tensor([toks[o: o + T + D] for o in (RNG.randrange(len(toks) - T - D) for _ in range(B))], device="cuda")
        for j in range(D):
            lb = base.prefill(x[:, :T], T + D) if j == 0 else base.decode(x[:, T + j - 1])
            top, lp = lb.max(-1).values, F.log_softmax(lb.float(), -1)
            for s, bb in cands.items():
                CUR[0] = bb
                l = bb.prefill(x[:, :T], T + D) if j == 0 else dec(bb, x[:, T + j - 1])
                st[s][0] += (lb.gather(-1, l.argmax(-1)[:, None])[:, 0] == top).sum().item()
                st[s][1] += (lp.exp() * (lp - F.log_softmax(l.float(), -1))).sum().item(); st[s][2] += B
for s, bb in cands.items():
    if bb.st.ssm[0].dtype != torch.float32 or s == "real32": print(f"QUANT {s}: state {bb.st.ssm[0].dtype}, largest value {max(t.abs().max().item() for t in bb.st.ssm.values()):.3g}")
for s, (a, k, n) in st.items(): print(f"QUANT {SRC:5s}{s:12s} top1 {a / n:.4f}  KL {k / n:.2e}  ({n} positions)", flush=True)
