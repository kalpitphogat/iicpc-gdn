# Experiments: drafts, UNTESTED ON GPU

Not imported by the submission, and not copied by `make_submission.sh`. Run from `submission/` with `gdnbench` importable
(the test scripts also add `../../kit` to the path).

| draft | target | idea | test |
|---|---|---|---|
| `wy_scan_t4.cu`, `wy_t4.py` | gdn_prefill on a T4 (2.8x) | the sequential scan in CUDA C++ with fp16 tensor cores (WMMA), state accumulated in fp32 | `python experiments/wy_t4_test.py` |
| `gemv_wide.py` | batch-1 decode on Ampere+ (3.83 ms) | int8 matrix-vector with 128 or 256 columns per step for the 48 products with 1024 rows | `python experiments/gemv_wide_test.py 900` |

## Expected gains (arithmetic and assumptions, not measurements)

**T4 scan.** 1 x 4096 needs about 6.4 GFLOP (3 x 2 x 128 x 128 x 16 per token). The submission takes 7.0 ms. At
cuBLAS's 24 TFLOPS that work is 0.3 ms. These tiles are small and each program is a serial chain, so I guess 1 to 2.5 ms
for gdn_prefill. In a B=1, 4096-token prefill, 18 layers x 7 ms = 126 of 749 ms are gdn_prefill, so even a large kernel
speedup gives at most 749 / (749 - 126) = 1.20x on that scenario; at 1 to 2.5 ms per layer it would be about 1.12x to 1.17x.
Risks: it needs `nvcc` on the scoring machine (`gdnbench.cuda` compiles on first use), and `gdnk_recur.py` attacks the
same spot without it. Compare the two and keep at most one.

**Wide matrix-vector.** Upper bound about 0.5 ms of 3.83 ms; zero if the latency explanation is wrong. See the header of
`gemv_wide.py`.

## What was checked, on a CPU only

- `nvcc 12.0 -arch=sm_75` compiles `wy_scan_t4.cu` (42,240 bytes of static shared memory).
- `python experiments/wy_t4_test.py --emu` (needs g++ 13, triton 3.6.0, numpy < 2.4): the same `.cu` source on 128 CPU
  threads with stand-in headers (`cpu_emu/`), stage 1 in Triton's interpreter. Shapes 1x1, 1x16, 2x37 and a 1x96 case with
  correlated keys pass the gdn_prefill tolerances (o rel_l2 about 1.5e-3, state up to 5e-4).
- `python experiments/gemv_wide_test.py --emu`: the draft kernel has the same error as the submission's `_gemv_w8` on
  64x2048 and 40x3584.
- `gemv_wide` compiles for sm_75, 80, 89, 90.

The emulation does not model real memory order, warp-collective WMMA behaviour in full, timing, or shared-memory limits
beyond the compiler's. A GPU run is still the first real test.
