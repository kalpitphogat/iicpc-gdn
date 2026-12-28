"""Dev tool: gdnk_t4.cu -> PTX for sm_75 with nvcc (GDN_NVCC), checked by ptxas; prints it packed. Then, on any GPU that runs sm_75 code (all newer
ones do), checks gdn_prefill with these kernels against the reference."""
import base64, gzip, os, re, subprocess, sys, torch
sys.path.insert(0, ".")
nv = os.environ.get("GDN_NVCC", "nvcc")
subprocess.run([nv, "-std=c++17", "-O3", "-arch=sm_75", "-ptx", "gdnk_t4.cu", "-o", "gdnk_t4.ptx"], check=True)
t = open("gdnk_t4.ptx").read(); t = re.sub(r"(?m)^\.version .*$", ".version 7.0", t); t = re.sub(r"(?m)^//.*\n", "", t); open("gdnk_t4.ptx", "w").write(t)
r = subprocess.run([os.path.join(os.path.dirname(nv), "ptxas"), "-v", "-arch=sm_75", "gdnk_t4.ptx", "-o", os.devnull], capture_output=True, text=True)
print("PTXAS", r.returncode); print("\n".join("PTXAS " + l[:160] for l in (r.stdout + r.stderr).splitlines() if re.search("entry|spill|Used|error|warn", l)))
import gdnk_prefill as P, gdnk_t4 as T4
from gdnbench import reference as R
torch.zeros(1, device="cuda"); cap = torch.cuda.get_device_capability; torch.cuda.get_device_capability = lambda *a: (7, 5)
assert T4._kernels(), T4.error
torch.cuda.get_device_capability = cap
e = lambda x, y: (((x.double() - y.double()).norm() / y.double().norm()).item(), ((x.double() - y.double()).abs().max() / y.double().abs().max()).item())
for name in ("triton", "ptx"):
    T4.OPT["prep"] = name; torch.manual_seed(1)
    for B, T, ty, kind in [(1, 1, torch.float16, ""), (2, 37, torch.bfloat16, ""), (1, 1000, torch.float16, ""), (3, 160, torch.bfloat16, "hard"), (1, 40, torch.float16, "tiny"), (1, 4096, torch.bfloat16, "")]:
        q, a, b = (torch.randn(B, T, n, device="cuda") for n in (6144, 16, 16)); A, dt = torch.rand(16, device="cuda"), torch.rand(16, device="cuda")
        if kind == "hard": q[..., 2048:4096] += 3 * torch.randn(B, 1, 2048, device="cuda"); q[..., 4096:] *= 8; a -= 6; b += 3
        if kind == "tiny": q[..., 2048:4096] *= 1e-4; q[..., 4096:] *= 200
        q, a, b = q.to(ty).contiguous(), a.to(ty), b.to(ty); S = torch.full((B, 16, 128, 128), float("nan"), device="cuda")
        o = P.gdn_prefill_wy(q, a, b, 16, A, dt, S, mat=torch.float16, dt=P.tl.float16, cfg=P.CFG[False]); ro, rS = R.gdn_prefill(q.float(), a.float(), b.float(), A, dt)
        print(f"PREP {name} {B}x{T} {str(ty)[6:]} {kind}: o %.1e / %.1e  state %.1e / %.1e" % (*e(o, ro), *e(S, rS)))
if len(sys.argv) > 1: print("PTXGZ " + base64.b64encode(gzip.compress(t.encode())).decode())
