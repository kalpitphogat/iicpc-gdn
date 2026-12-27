"""Dev probe: persistent int8 weight streaming vs the current decode graph (see mega_probe.cu)."""
import sys, os, struct, ctypes, torch
sys.path.insert(0, ".")
from gdnbench.cuda import load_cuda, ptr, stream
lib = load_cuda([os.path.abspath("tools/mega_probe.cu")], name="mega"); dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
gdn = [(8224, 1024), (1024, 2048), (7168, 1024), (1024, 3584)]; att = [(5120, 1024), (1024, 4096), (7168, 1024), (1024, 3584)]
shapes = [s for i in range(24) for s in (att if i % 4 == 3 else gdn)] + [(248320, 1024)]
W = [torch.randint(-127, 127, s, device=dev, dtype=torch.int8) for s in shapes]; X = torch.randn(4096, device=dev); Y = torch.zeros(248320, device=dev)
raw = b"".join(struct.pack("QQQii", w.data_ptr(), X.data_ptr(), Y.data_ptr(), *w.shape) for w in W); ops = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)
bar, err = torch.zeros(1, dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev); SM = torch.cuda.get_device_properties(0).multi_processor_count
GB = sum(w.numel() for w in W) / 1e9; print(f"MEGA {SM} SMs, {GB * 1000:.0f} MB per step", flush=True)
def tm(per, barrier):
    r = []
    for _ in range(21):
        bar.zero_(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); e = lib.run_stream(ptr(ops), len(W), ptr(bar), ptr(err), SM * per, barrier, stream()); b.record(); b.synchronize(); assert e == 0, e; r.append(a.elapsed_time(b))
        assert err.item() == 0, "barrier timeout"
    return sorted(r)[10]
for per in (1, 2, 3):
    for barrier in (0, 1):
        t = tm(per, barrier); print(f"MEGA {per} blocks/SM barrier={barrier}: {t:.3f} ms, {GB / t * 1000:.0f} GB/s", flush=True)
