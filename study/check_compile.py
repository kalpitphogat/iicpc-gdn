"""Compile the submission's Triton kernels for sm_75 / 80 / 89 / 90 on a machine without a GPU (Triton's bundled ptxas).
usage: python study/check_compile.py [path/to/submission]     needs torch and triton 3.6.0.
Checks only that code is generated within the compiler's limits; nothing is run. Launch settings are the Ampere-and-newer
ones of the code (T4 settings for sm_75). Attention sizes NH=8, NKV=2, HD=256 are assumed (model config not in the repo)."""
import inspect, os, sys
from triton.compiler import compile, ASTSource
from triton.backends.compiler import GPUTarget
import triton, triton.language as tl
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, "..", "submission"))
import gdnk_kernels as K, gdnk_prefill as P, gdnk_quant as Q, gdnk_lazy as Z, gdnk_backbone as G

PTRS = dict(bf="*bf16", f="*fp32", h="*fp16", b="*i8", i="*i32")


def types(fn, ptr_kinds):
    """Signature from a compact 'name:kind' string; every other non-constexpr argument is a scalar (eps, SM, scale: fp32)."""
    kinds = dict(item.split(":") for item in ptr_kinds.split())
    out = {}
    for p in inspect.signature(fn.fn).parameters.values():
        if "constexpr" in str(p.annotation) or "ConstExpr" in type(p.annotation).__name__:
            continue
        n = p.name
        out[n] = PTRS[kinds[n]] if n in kinds else ("fp32" if n in ("eps", "SM", "scale") else "i32")
    return out


def jobs(new):
    BT, BV, pw, sw, ss = (32, 32, 2, 4, 3) if new else (16, 16, 4, 4, 1)
    D = dict(HH=16, DD=128)
    A = dict(NH=8, NKV=2, HD=256)
    yield "rmsnorm", K._rmsnorm_kernel, "x_ptr:bf z_ptr:bf w_ptr:f y_ptr:bf", dict(HH=16, BN=16, DD=128), 4, 3
    yield "conv_prefill", K._conv_prefill_kernel, "x_ptr:bf w_ptr:bf y_ptr:bf st_ptr:bf", dict(CC=6144, KK=4, BT=32, BC=128), 4, 3
    yield "conv_decode", K._conv_decode_kernel, "x_ptr:bf st_ptr:bf w_ptr:bf y_ptr:bf", dict(CC=6144, KK=4, BC=256), 4, 3
    yield "gdn_decode", K._gdn_decode_kernel, "qkv_ptr:bf a_ptr:bf b_ptr:bf alog_ptr:f dtb_ptr:f s_ptr:f o_ptr:bf", dict(D, BV=32), 4, 3
    yield "wy_prep", P._wy_prep, "qkv_ptr:bf a_ptr:bf b_ptr:bf alog_ptr:f dtb_ptr:f t_ptr:bf at_ptr:bf f_ptr:f cd_ptr:f tmp_ptr:f", dict(D, BT=BT, NB=BT // 16), pw, 1
    yield "wy_scan", P._wy_scan, "qkv_ptr:bf t_ptr:bf at_ptr:bf f_ptr:f cd_ptr:f o_ptr:bf s_ptr:f", dict(D, BT=BT, BV=BV, DT=tl.bfloat16), sw, ss
    yield "gdn_lazy", Z._gdn_decode_lazy, "y_ptr:bf a_ptr:bf b_ptr:bf alog_ptr:f dtb_ptr:f s_ptr:f kh_ptr:f dh_ptr:f gh_ptr:f n_ptr:i o_ptr:bf", dict(D, BV=32, R=16, FLUSH=True), 4, 3
    yield "add_rmsnorm", G._add_rmsnorm_kernel, "h_ptr:bf d_ptr:bf w_ptr:f x_ptr:bf", dict(HD=1024, HAS_D=True), 4, 3
    yield "add_rmsnorm_q8", G._add_rmsnorm_q8, "h_ptr:bf d_ptr:bf w_ptr:f q_ptr:b s_ptr:f", dict(HD=1024, G=64, HAS_D=True), 4, 3
    yield "silu_mul", G._silu_mul_kernel, "gu_ptr:bf y_ptr:bf", dict(I=3584, BI=512), 4, 3
    yield "silu_mul_q8", G._silu_mul_q8, "gu_ptr:bf q_ptr:b s_ptr:f", dict(I=3584, G=64, BG=8), 4, 3
    yield "attn_prep", G._attn_prep_kernel, "p_ptr:bf qw_ptr:f kw_ptr:f invf_ptr:f pos_ptr:i q_ptr:bf kc_ptr:bf vc_ptr:bf", dict(A, RD=64), 4, 3
    yield "attn_split", G._attn_decode_split, "q_ptr:bf kc_ptr:bf vc_ptr:bf pos_ptr:i pm_ptr:f pl_ptr:f pa_ptr:f", dict(A, CH=64, BN=32), 4, 3
    yield "attn_merge", G._attn_decode_merge, "pm_ptr:f pl_ptr:f pa_ptr:f p_ptr:bf o_ptr:bf", A, 4, 3
    yield "quant", Q._quant_kernel, "x_ptr:bf q_ptr:b s_ptr:f", dict(K=1024, G=64, BG=4), 4, 3
    if new:
        yield "gemm_w8a8", Q._gemm_w8a8, "x_ptr:b sx_ptr:f w_ptr:b sw_ptr:h y_ptr:bf", dict(K=1024, G=64, BM=128, BN=128), 4, 3
    yield "gemm_w8", Q._gemm_w8, "x_ptr:bf w_ptr:b sw_ptr:h y_ptr:bf", dict(K=1024, G=64, BM=16, BN=16), 2, 4
    yield "gemv_w8", Q._gemv_w8, "x_ptr:bf w_ptr:b sw_ptr:h y_ptr:bf", dict(K=1024, G=64, BN=32), 8, 2


print("triton", triton.__version__)
failed = 0
for arch in (75, 80, 89, 90):
    for name, fn, ptrs, const, nw, ns in jobs(arch >= 80):
        try:
            k = compile(ASTSource(fn, types(fn, ptrs), constexprs=const), target=GPUTarget("cuda", arch, 32),
                        options={"num_warps": nw, "num_stages": ns})
            print(f"sm_{arch} {name}: ok, shared memory {k.metadata.shared} B", flush=True)
        except Exception as ex:
            failed += 1
            print(f"sm_{arch} {name}: FAIL {type(ex).__name__} {str(ex).strip().splitlines()[-1][:120]}", flush=True)
print("failures:", failed)
