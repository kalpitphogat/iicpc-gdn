"""Dev tool (not part of the submission): time the two gdn_prefill stages separately."""
import sys, torch, triton
sys.path.insert(0, ".")
import gdnk_kernels as S
torch.manual_seed(0)
dev = "cuda"
for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    qkv = torch.randn(B, T, S.C, device=dev, dtype=torch.bfloat16)
    a = torch.randn(B, T, S.H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, S.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(S.H, device=dev); dtb = torch.rand(S.H, device=dev)
    NC = triton.cdiv(T, S.CHUNK)
    f = dict(device=dev, dtype=torch.float32)
    w = torch.empty(B * S.H, NC, S.CHUNK, S.D, **f); u = torch.empty_like(w); qd = torch.empty_like(w); kd = torch.empty_like(w)
    at = torch.empty(B * S.H, NC, S.CHUNK, S.CHUNK, **f); cd = torch.empty(B * S.H, NC, **f); lsc = torch.empty(B * S.H, NC, S.CHUNK, S.CHUNK, **f); fsc = torch.empty(B * S.H, NC, 2, S.CHUNK, **f)
    o = torch.empty(B, T, S.H, S.D, device=dev, dtype=torch.bfloat16); St = torch.empty(B, S.H, S.D, S.D, **f)
    prep = lambda: S._gdn_chunk_prep[(NC, B * S.H)](qkv, a, b, A_log, dtb, w, u, qd, kd, at, cd, lsc, fsc, T, NC, HH=S.H, DD=S.D, BT=S.CHUNK, SB=16, PREC=S.PREFILL_PREC, num_warps=4, num_stages=1)
    scan = lambda: S._gdn_chunk_scan[(S.D // 32, B * S.H)](w, u, qd, kd, at, cd, o, St, T, NC, HH=S.H, DD=S.D, BT=S.CHUNK, BV=32, PREC=S.PREFILL_PREC, num_warps=4, num_stages=1)
    tp = triton.testing.do_bench(prep); ts = triton.testing.do_bench(scan)
    print(f"B={B} T={T}: prep {tp:.3f} ms   scan {ts:.3f} ms", flush=True)

# accuracy vs the reference, on the hardest real-like case: unit-ish keys with slow decay
from gdnbench import reference as R
for B, T, scale in [(2, 1000, 1.0), (1, 4096, 1.0), (1, 4096, 3.0)]:
    qkv = torch.randn(B, T, S.C, device=dev, dtype=torch.bfloat16)
    a = (torch.randn(B, T, S.H, device=dev) * scale - 2).to(torch.bfloat16)
    b = torch.randn(B, T, S.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(S.H, device=dev) - 2; dtb = torch.rand(S.H, device=dev)
    o1, s1 = S.gdn_prefill(qkv, a, b, A_log, dtb); o2, s2 = R.gdn_prefill(qkv, a, b, A_log, dtb)
    e = lambda x, y: (round(((x.float() - y.float()).norm() / y.float().norm()).item(), 6), round(((x.float() - y.float()).abs().max() / y.float().abs().max()).item(), 6))
    print(f"acc B={B} T={T}: o rel/max {e(o1, o2)}   state {e(s1, s2)}  (limits o 1.5e-2/3e-2, state 1.5e-2/2.5e-2)", flush=True)
