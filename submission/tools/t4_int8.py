"""Dev tool (rejected on 29 December: 2.2x slower than cuBLAS on a T4): the int8 matrix product of t4_int8.cu against exact arithmetic, and its time against cuBLAS fp16. arg `build`: compile with nvcc and print the PTX packed."""
import base64, ctypes, gzip, os, re, subprocess, sys, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import gdnk_quant as Q
if "build" in sys.argv:
    nv = os.environ.get("GDN_NVCC", "nvcc")
    subprocess.run([nv, "-std=c++17", "-O3", "-arch=sm_75", "-ptx", *[a for a in sys.argv if a.startswith("-D")], "tools/t4_int8.cu", "-o", "tools/t4_int8.ptx"], check=True)
    t = open("tools/t4_int8.ptx").read(); t = re.sub(r"(?m)^\.version .*$", ".version 7.0", t); t = re.sub(r"(?m)^//.*\n", "", t); open("tools/t4_int8.ptx", "w").write(t)
    r = subprocess.run([os.path.join(os.path.dirname(nv), "ptxas"), "-v", "-arch=sm_75", "tools/t4_int8.ptx", "-o", os.devnull], capture_output=True, text=True)
    print("PTXAS", r.returncode); print("\n".join("PTXAS " + l[:200] for l in (r.stdout + r.stderr).splitlines() if re.search("entry|spill|Used|error|warn", l)))
torch.zeros(1, device="cuda"); lib = ctypes.CDLL("libcuda.so.1"); mod = ctypes.c_void_p()
assert lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(open("tools/t4_int8.ptx", "rb").read() + b"\0")) == 0
fn = {}
for w in (1, 2, 4):
    fn[w] = ctypes.c_void_p(); assert lib.cuModuleGetFunction(ctypes.byref(fn[w]), mod, f"t4_gemm{w}".encode()) == 0
def gemm(x, W, w=4):
    M = x.shape[0]; y = torch.empty(M, W.N, device="cuda", dtype=torch.float16)
    c = [ctypes.c_void_p(a.data_ptr()) for a in (x.q, x.s, W.w, W.s, y)] + [ctypes.c_int(M), ctypes.c_int(W.N), ctypes.c_int(W.K), ctypes.c_float(1.0 / W.mul)]
    p = (ctypes.c_void_p * len(c))(*[ctypes.addressof(a) for a in c]); u = ctypes.c_uint
    e = lib.cuLaunchKernel(fn[w], u(-(-M // (32 * w))), u(-(-W.N // 64)), u(1), u(32 * w), u(1), u(1), u(0), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), p, None); assert e == 0, e
    return y
def ms(f, n=15):
    for _ in range(3): f()
    r = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
        for _ in range(n): f()
        b.record(); b.synchronize(); r.append(a.elapsed_time(b) / n)
    return sorted(r)[2]
SHORT = "short" in sys.argv; print("INT8", torch.cuda.get_device_name(), [a for a in sys.argv if a.startswith("-D")])
torch.manual_seed(0); tot = {}
for M, N, K, cnt in [(4096, 8224, 1024, 18), (4096, 7168, 1024, 24), (4096, 1024, 3584, 24), (4096, 1024, 2048, 24), (37, 8224, 1024, 0), (129, 1024, 2048, 0), (32, 7168, 1024, 0), (32, 1024, 3584, 0)][:1 if SHORT else None]:
    w, x = torch.randn(N, K, device="cuda") * .02, (torch.randn(M, K, device="cuda") * 3).half(); W, X = Q.QWeight(w), Q.quantize(x); wh = w.half()
    ref = torch.zeros(M, N, device="cuda", dtype=torch.float64)
    for g in range(K // 64): ref += (X.q[:, g * 64:g * 64 + 64].double() * X.s[:, g:g + 1].double()) @ (W.w[:, g * 64:g * 64 + 64].double() * W.s[:, g:g + 1].double()).T / W.mul
    err = {k: ((gemm(X, W, k).double() - ref).abs().max() / ref.abs().max()).item() for k in fn}
    T = dict(cublas=ms(lambda: F.linear(x, wh)), quant=ms(lambda: Q.quantize(x)), **{f"int8_{k}": ms(lambda: gemm(X, W, k)) for k in fn})
    print(f"INT8 {M}x{K} by {N}: err {' '.join('%.1e' % e for e in err.values())} |", "  ".join(f"{k} {v:.3f}" for k, v in T.items()), flush=True)
    for k, v in T.items(): tot[k] = tot.get(k, 0) + cnt * v
if not SHORT: print("INT8 whole prefill (ms):", {k: round(v, 1) for k, v in tot.items()})
if "build" in sys.argv and not SHORT: print("PTXGZ " + base64.b64encode(gzip.compress(t.encode())).decode())
