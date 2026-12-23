"""Dev tool: random batch shapes against the base model (crashes, non-finite values, pooled top-1 / KL) and random kernel shapes
against the reference tolerances. args: seconds seed"""
import sys, os, json, time, random, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights
from gdnbench.backbone import SlotBackbone
from gdnbench.slots import baseline_slots
from gdnbench import reference as R, settings as ST
import gdnk_backbone as G, gdnk_kernels as K
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GDNK_MEMFRAC", "0.62")))
END = time.time() + float(sys.argv[1]); rng = random.Random(int(sys.argv[2])); torch.manual_seed(int(sys.argv[2])); dev = "cuda"
W = load_weights(model_path(), dev, torch.bfloat16); dims = load_dims(); toks = json.load(open("tools/wiki_tokens.json"))
base, mine = SlotBackbone(W, dims, baseline_slots()), G.Backbone(W, dims); ok = n = cases = bad = kc = kbad = 0; kl = 0.0; worst = {}
tol = lambda name, x, y, i: (((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-9)).item(), ((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-9)).item())
@torch.no_grad()
def model_case():
    global ok, n, cases, bad, kl
    B = rng.choice([1, 1, 2, 3, 5, 8, 13, 16, 32, 48, 64]); T = min(int(2 ** rng.uniform(0, 12)), 6000 // B); T = max(T, 1); D = rng.choice([2, 9, 17, 33, 70])
    x = torch.tensor([toks[o:o + T + D] for o in (rng.randrange(len(toks) - T - D) for _ in range(B))], device=dev)
    for j in range(D):
        lb = base.prefill(x[:, :T], T + D) if j == 0 else base.decode(x[:, T + j - 1]); l = mine.prefill(x[:, :T], T + D) if j == 0 else mine.decode(x[:, T + j - 1])
        if not torch.isfinite(l.float()).all(): bad += 1; print(f"FUZZ NONFINITE B={B} T={T} step {j}", flush=True)
        ok += (lb.gather(-1, l.argmax(-1)[:, None])[:, 0] == lb.max(-1).values).sum().item(); n += B
        lp = F.log_softmax(lb.float(), -1); kl += (lp.exp() * (lp - F.log_softmax(l.float(), -1))).sum().item()
    base.cache = None; cases += 1
def kernel_case():
    global kc, kbad
    B, T, N = rng.randint(1, 9), rng.randint(1, 700), rng.randint(1, 5000); r = lambda *s: (torch.randn(*s, device=dev) * 10 ** rng.uniform(-1, 1)).bfloat16()
    A, dt, S = torch.randn(16, device=dev), torch.randn(16, device=dev), torch.randn(B, 16, 128, 128, device=dev) * .3; w = r(K.C, 4); q, a, b, st = r(B, T, K.C), r(B, T, 16), r(B, T, 16), r(B, K.C, 4)
    for name, args in dict(conv1d_prefill=(q, w), conv1d_decode=(q[:, 0].contiguous(), st, w), gdn_prefill=(q, a, b, A, dt), gdn_decode=(q[:, 0].contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), A, dt, S), gated_rmsnorm=(r(N, 128), r(N, 128), torch.rand(128, device=dev), 1e-6)).items():
        A1, A2 = [t.clone() if torch.is_tensor(t) else t for t in args], [t.clone() if torch.is_tensor(t) else t for t in args]; o1, o2 = getattr(R, name)(*A1), getattr(K, name)(*A2)
        o1, o2 = (list(o) if isinstance(o, tuple) else [o] for o in (o1, o2))
        if name == "conv1d_decode": o1.append(A1[1]); o2.append(A2[1])
        if name == "gdn_decode": o1.append(A1[5]); o2.append(A2[5])
        for i, (x, y) in enumerate(zip(o2, o1)):
            e = tol(name, x, y, i); lim = ST.TOLERANCES[name][i]; worst[f"{name}[{i}]"] = max(worst.get(f"{name}[{i}]", 0), round(e[0], 6))
            if not (e[0] <= lim[0] and e[1] <= lim[1]): kbad += 1; print(f"FUZZ KERNEL FAIL {name}[{i}] B={B} T={T} N={N} err {e} limit {lim}", flush=True)
    kc += 1
nxt = time.time() + 300
while time.time() < END:
    try: model_case(); kernel_case(); kernel_case()
    except Exception as e: bad += 1; print(f"FUZZ EXCEPTION {type(e).__name__} {str(e).splitlines()[0][:120]}", flush=True)
    if bad > 20: break
    if time.time() > nxt: nxt += 300; print(f"FUZZ so far: {cases} batches, {n} positions, top1 {ok / n:.4f}", flush=True)
print(f"FUZZ RESULT batches {cases}, positions {n}, top1 {ok / max(n, 1):.4f}, KL {kl / max(n, 1):.2e}, failures {bad}; kernel rounds {kc}, kernel failures {kbad}, worst rel L2 {json.dumps(worst)}", flush=True)
