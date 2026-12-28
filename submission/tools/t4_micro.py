"""Dev tool: peak rate of the tensor-core instructions (t4_micro.cu), with the clock during each run. arg `build`: compile and print the PTX packed."""
import base64, ctypes, gzip, os, re, subprocess, sys, torch
if "build" in sys.argv:
    subprocess.run([os.environ.get("GDN_NVCC", "nvcc"), "-std=c++17", "-O3", "-arch=sm_75", "-ptx", "tools/t4_micro.cu", "-o", "tools/t4_micro.ptx"], check=True)
    t = open("tools/t4_micro.ptx").read(); t = re.sub(r"(?m)^\.version .*$", ".version 7.0", t); open("tools/t4_micro.ptx", "w").write(t)
out = torch.zeros(4, device="cuda"); lib = ctypes.CDLL("libcuda.so.1"); mod = ctypes.c_void_p()
assert lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(open("tools/t4_micro.ptx", "rb").read() + b"\0")) == 0
sms = torch.cuda.get_device_properties(0).multi_processor_count; u = ctypes.c_uint
for name in ("m_i8", "m_f16", "m_h16"):
    f = ctypes.c_void_p(); assert lib.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0
    n, th = 400000, 256
    c = [ctypes.c_void_p(out.data_ptr()), ctypes.c_int(n), u(0x00010001), u(0x00020001)]; p = (ctypes.c_void_p * 4)(*[ctypes.addressof(a) for a in c])
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    assert lib.cuLaunchKernel(f, u(sms), u(1), u(1), u(th), u(1), u(1), u(0), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), p, None) == 0
    b.record(); clk = subprocess.run("sleep 0.3; nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    b.synchronize(); ms = a.elapsed_time(b); mma = sms * th / 32 * 32 * n
    mhz = float(clk.split()[0]); print(f"MICRO {torch.cuda.get_device_name()} {name}: {mma * 1024 / ms / 1e9:.1f} TMAC/s, {ms:.0f} ms, clock/power {clk}, {ms * mhz * 1e3 / (th / 32 / 4 * 32 * n):.1f} clocks per instruction and sub-core", flush=True)
if "build" in sys.argv: print("PTXGZ " + base64.b64encode(gzip.compress(t.encode())).decode())
