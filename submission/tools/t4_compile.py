"""Dev tool: compile every kernel launch of the submission for a T4 (sm_75) without running it; report shared memory.
Captures each launch's real arguments on this GPU, then recompiles the same specialization for target sm_75."""
import sys, torch, triton
sys.path.insert(0, ".")
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import gdnk_kernels as K, gdnk_backbone as G
K.PREP_NQ = 4                                   # what a T4 (sm_75) would run
from gdnbench.config import load_dims, model_path
from gdnbench.weights import load_weights

seen = {}
orig_run = triton.runtime.jit.JITFunction.run
def spy(self, *args, grid, warmup, **kwargs):
    key = (self.fn.__name__, tuple(sorted((k, v) for k, v in kwargs.items() if isinstance(v, (int, bool, str)))))
    if key not in seen:
        seen[key] = (self, args, dict(kwargs))
    return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
triton.runtime.jit.JITFunction.run = spy

dev = "cuda"
for B, T in [(1, 4096), (4, 100)]:
    qkv = torch.randn(B, T, K.C, device=dev, dtype=torch.bfloat16); a = torch.randn(B, T, K.H, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(K.H, device=dev); dtb = torch.rand(K.H, device=dev); w = torch.randn(K.C, 4, device=dev, dtype=torch.bfloat16)
    K.conv1d_prefill(qkv, w); K.gdn_prefill(qkv, a, a, A_log, dtb)
    K.conv1d_decode(qkv[:, 0].contiguous(), torch.zeros(B, K.C, 4, device=dev, dtype=torch.bfloat16), w)
    K.gdn_decode(qkv[:, 0].contiguous(), a[:, 0].contiguous(), a[:, 0].contiguous(), A_log, dtb, torch.zeros(B, K.H, K.D, K.D, device=dev))
    K.gated_rmsnorm(qkv.view(-1, 128)[:4096], qkv.view(-1, 128)[:4096], A_log.repeat(8), 1e-6)
W = load_weights(model_path(), dev, torch.bfloat16); bb = G.Backbone(W, load_dims())
ids = torch.randint(1000, 150000, (2, 300), device=dev); bb.prefill(ids, 310); bb.decode(ids[:, 0]); bb.decode(ids[:, 1])
triton.runtime.jit.JITFunction.run = orig_run

target = GPUTarget("cuda", 75, 32)
for (name, _), (fn, args, kw) in sorted(seen.items(), key=lambda x: x[0][0]):
    try:
        # rebuild the signature the same way the runtime does, then compile for sm_75
        bound = fn.signature.bind(*args, **{k: v for k, v in kw.items() if k in fn.signature.parameters})
        bound.apply_defaults()
        sig, consts = {}, {}
        for i, (pname, val) in enumerate(bound.arguments.items()):
            p = fn.params[i]
            if p.is_constexpr:
                consts[pname] = val; sig[pname] = "constexpr"
            elif isinstance(val, torch.Tensor):
                sig[pname] = "*" + {torch.bfloat16: "bf16", torch.float32: "fp32", torch.float16: "fp16", torch.int64: "i64", torch.int32: "i32"}[val.dtype]
            elif isinstance(val, bool):
                sig[pname] = "i1"
            elif isinstance(val, int):
                sig[pname] = "i32" if -2**31 <= val < 2**31 else "i64"
            else:
                sig[pname] = "fp32"
        opts = {k: v for k, v in kw.items() if k in ("num_warps", "num_stages")}
        src = ASTSource(fn, sig, constexprs=consts)
        c = triton.compile(src, target=target, options=opts)
        print(f"OK    {name:22s} smem {c.metadata.shared / 1024:6.1f} KB  {dict((k, v) for k, v in consts.items() if k in ('BV','BN','BT','SB','PREC','BM','BI','CH','FUSE','SCR'))} {opts}", flush=True)
    except Exception as e:
        print(f"FAIL  {name:22s} {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True)
