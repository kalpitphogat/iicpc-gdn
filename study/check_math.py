"""CPU checks of the maths used by the submission, in fp64. No GPU, no model. usage: python study/check_math.py
The formulas are re-typed from submission/gdnk_prefill.py and gdnk_lazy.py; the Triton code itself is NOT run.
Reference: kit/gdnbench/reference.py (imported, unchanged)."""
import os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kit"))
from gdnbench import reference as R
torch.manual_seed(0)
f64 = torch.float64
rel = lambda x, y: ((x - y).norm() / y.norm()).item()


def sequential(q, k, v, g, beta):
    """One (batch, head): q, k, v [T, D]; g, beta [T]. The recurrence of the problem statement."""
    S = torch.zeros(q.shape[1], v.shape[1], dtype=f64)
    o = []
    for t in range(q.shape[0]):
        S = S * g[t].exp()
        S = S + torch.outer(k[t], beta[t] * (v[t] - S.T @ k[t]))
        o.append(S.T @ q[t])
    return torch.stack(o), S


def block_inverse(L, sb=16):
    """(I + L)^-1 as _wy_prep does it: substitution inside the diagonal blocks, then Horner over P."""
    n = L.shape[0]
    M = torch.eye(n, dtype=L.dtype) + L
    same = (torch.arange(n)[:, None] // sb) == (torch.arange(n)[None, :] // sb)
    Di = torch.zeros_like(L)
    for s in range(0, n, sb):
        X = torch.eye(sb, dtype=L.dtype)
        for i in range(1, sb):
            X[i] = X[i] - (M[s + i, s:s + sb, None] * X * (torch.arange(sb) < i)[:, None]).sum(0)
        Di[s:s + sb, s:s + sb] = X
    P = Di @ torch.where(same, 0.0, L)
    Ti = Di
    for _ in range(n // sb - 1):
        Ti = Di - P @ Ti
    return Ti


def chunked_raw(q, k, v, g, beta, BT):
    """The submission's form: only T and attn per chunk; q, k, v used directly; S carried between chunks."""
    T = q.shape[0]
    S = torch.zeros(q.shape[1], v.shape[1], dtype=f64)
    out = []
    for c0 in range(0, T, BT):
        qc, kc, vc, gg, bb = (x[c0:c0 + BT] for x in (q, k, v, g, beta))
        n = qc.shape[0]
        gc = gg.cumsum(0)
        low = torch.ones(n, n, dtype=torch.bool).tril()
        decay = torch.where(low, (gc[:, None] - gc[None, :]).clamp_max(0).exp(), 0.0)
        L = ((kc @ kc.T) * bb[:, None] * decay).tril(-1)
        pad = BT - n
        Ti = block_inverse(F.pad(L, (0, pad, 0, pad)))[:n, :n]
        attn = (qc @ kc.T) * decay
        eg = gc.exp()[:, None]
        X = bb[:, None] * (vc - eg * (kc @ S))
        vn = Ti @ X
        out.append(eg * (qc @ S) + attn @ vn)
        S = gc[-1].exp() * S + (kc * (gc[-1] - gc).exp()[:, None]).T @ vn
    return torch.cat(out), S


def rand_head(T, D=128):
    nrm = lambda x: x / (x.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
    q = nrm(torch.randn(T, D, dtype=f64)) * D ** -0.5
    k = nrm(torch.randn(T, D, dtype=f64))
    v = torch.randn(T, D, dtype=f64)
    g = -0.3 * torch.rand(T, dtype=f64)
    beta = torch.rand(T, dtype=f64)
    return q, k, v, g, beta


print("1. raw-input chunked form vs the token-by-token recurrence (fp64)")
for T, BT in [(1, 32), (37, 32), (37, 16), (64, 32), (200, 32), (1000, 16)]:
    a = rand_head(T)
    o1, S1 = sequential(*a)
    o2, S2 = chunked_raw(*a, BT)
    print(f"   T={T:5d} chunk={BT}: rel o {rel(o2, o1):.1e}  state {rel(S2, S1):.1e}")

print("2. this file's sequential() vs reference.delta_rule_sequential (the reference runs in fp32)")
q, k, v, g, beta = rand_head(200)
sh = lambda x: x[None, :, None]
ro, rS = R.delta_rule_sequential(sh(q), sh(k), sh(v), g[None, :, None], beta[None, :, None])
o1, S1 = sequential(q, k, v, g, beta)
print(f"   rel o {rel(ro[0, :, 0].double(), o1):.1e}  state {rel(rS[0, 0].double(), S1):.1e}")

print("3. deferred state writes (gdnk_lazy.py formulas, period 8) vs the in-place step, 40 steps (fp64)")
q, k, v, g, beta = rand_head(40)
o_ref, S_ref = sequential(q, k, v, g, beta)
S0 = torch.zeros(128, 128, dtype=f64)
hist, outs = [], []
for t in range(40):
    Gt = (hist[-1][2] if hist else 0.0) + g[t]
    S = S0 * torch.exp(torch.as_tensor(Gt))
    hk = [torch.exp(Gt - G) * kk for kk, _, G in hist]
    Sk = S.T @ k[t] + sum((h @ k[t]) * d for h, (_, d, _) in zip(hk, hist))
    dl = (v[t] - Sk) * beta[t]
    outs.append(S.T @ q[t] + sum((h @ q[t]) * d for h, (_, d, _) in zip(hk, hist)) + (k[t] @ q[t]) * dl)
    if t % 8 == 7:
        S0 = S + sum(torch.outer(h, d) for h, (_, d, _) in zip(hk, hist)) + torch.outer(k[t], dl)
        hist = []
    else:
        hist.append((k[t], dl, Gt))
print(f"   rel o {rel(torch.stack(outs), o_ref):.1e}  state after step 40 {rel(S0, S_ref):.1e}")

print("4. 2x2 worked example of the study guide")
h = 0.5 ** 0.5
q = torch.tensor([[h, 0], [0, h]], dtype=f64)
k = torch.tensor([[.6, .8], [1, 0]], dtype=f64)
v = torch.tensor([[1, 2], [3, 1]], dtype=f64)
g = torch.tensor([0.5, 0.5], dtype=f64).log()
beta = torch.tensor([.5, .5], dtype=f64)
o, S = sequential(q, k, v, g, beta)
o2, S2 = chunked_raw(q, k, v, g, beta, 32)
print("   o =", o.numpy().round(4).tolist(), "S =", S.numpy().round(4).tolist(), f"chunked differs by {rel(o2, o):.1e}")

print("5. inverting I + L in low precision: repeated squaring vs forward substitution")
print("   L = strictly lower triangle of all ones x beta (the worst case: all keys equal, no decay), N = 64")
for beta_ in (0.5, 0.9):
    L = torch.full((64, 64), beta_, dtype=f64).tril(-1)
    true = torch.linalg.solve_triangular(torch.eye(64, dtype=f64) + L, torch.eye(64, dtype=f64), upper=False)
    for dt in (torch.float64, torch.float32, torch.float16):
        A = L.to(dt)
        # (I + A)^-1 = (I - A)(I + A^2)(I + A^4)...(I + A^32) for nilpotent A
        X, P = torch.eye(64, dtype=dt) - A, A @ A
        for _ in range(5):
            X = X @ (torch.eye(64, dtype=dt) + P)
            P = P @ P
        Y = torch.eye(64, dtype=dt)
        for i in range(1, 64):
            Y[i] = Y[i] - A[i, :i] @ Y[:i]
        err = lambda Z: "inf/NaN" if not torch.isfinite(Z).all() else f"{rel(Z.double(), true):.1e}"
        print(f"   beta={beta_} {str(dt)[6:]:8s} squaring: {err(X):9s} substitution: {err(Y)}   largest |A^m| entry ~ "
              f"{max(float(torch.linalg.matrix_power(L, m).abs().max()) for m in (4, 8, 16, 32)):.1e}")
