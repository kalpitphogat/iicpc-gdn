"""Dev tool: register-resident recurrence vs the chunked gdn_prefill: errors and interleaved time."""
import sys, torch
sys.path.insert(0, ".")
import gdnk_prefill as P, gdnk_recur as Q
from gdnbench import reference as R
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.6); torch.manual_seed(0); r = lambda *s: torch.randn(*s, device=dev).bfloat16()
def tm(f):
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); f(); b.record(); b.synchronize(); return a.elapsed_time(b)
e = lambda x, y: f"{((x.float() - y.float()).norm() / y.float().norm()).item():.1e}"
cf = [(8, 1), (16, 1), (16, 2), (16, 4), (32, 2), (32, 4), (32, 8), (64, 4), (64, 8), (128, 8)]
for B, T in [(1, 1), (2, 37), (3, 1000), (1, 4096), (4, 2048), (1, 16384)]:
    q, a, b = r(B, T, 6144), r(B, T, 16), r(B, T, 16); A, dt = torch.rand(16, device=dev), torch.rand(16, device=dev); S = torch.empty(B, 16, 128, 128, device=dev); ro, rs = R.gdn_prefill(q, a, b, A, dt)
    o = Q.gdn_prefill_recur(q, a, b, 16, A, dt, S); line = f"RECUR {B}x{T}: err o {e(o, ro)} S {e(S, rs)}"
    if T > 2000:
        fs = {"ref": lambda: R.gdn_prefill(q, a, b, A, dt), "chunked": lambda: P.gdn_prefill_wy(q, a, b, 16, A, dt, S), **{c: (lambda c=c: Q.gdn_prefill_recur(q, a, b, 16, A, dt, S, *c)) for c in cf}}; t = {k: [] for k in fs}
        for f in fs.values(): f()
        for _ in range(7):
            for k, f in fs.items(): t[k].append(tm(f))
        m = {k: sorted(v)[3] for k, v in t.items()}; line += f"; ref {m['ref']:.2f} chunked {m['chunked']:.2f} ms ({m['ref'] / m['chunked']:.2f}x); recur " + "  ".join(f"{v:.2f} {k} ({m['ref'] / v:.2f}x)" for v, k in sorted((m[c], c) for c in cf)[:4])
    print(line, flush=True)
