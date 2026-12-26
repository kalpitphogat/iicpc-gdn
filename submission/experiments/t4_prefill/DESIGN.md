# gdn_prefill on a T4: the chunk scan in plain fp32

UNTESTED ON GPU. Times are estimates; the only measurements are the T4 numbers from `results/final_t4.json`.

**Now:** 7.00 ms at 1 x 4096 (baseline 19.9 ms, 2.85x), 6.8 ms in other runs. Two Triton kernels: preparation, then a scan over chunks.

**Operation count.** Per token, head and state element the scan needs three multiply-adds (k S, q S, update), whether it runs token by
token or in chunks: 4096 x 16 x 128 x 128 x 3 = 3.2 G. A T4 (40 SMs x 64 lanes, 1.59 GHz boost) can do 4.07 T/s, so 0.8 ms. The
current code is therefore near 11% of peak, and the loss is in data movement and stalls, not in arithmetic.

**Design** (`t4_scan.cu`, replaces only the second kernel; the first, `_wy_prep`, is reused unchanged with 16-token chunks and fp32 matrices):
- 64 blocks per sequence, each with 32 value columns of one head and 64 threads. A thread keeps the 64 state values of half a column in
  registers for the whole prompt. S is never in shared or global memory until the end.
- Products run over rows of S with 16 tokens at a time. The 16 bf16 values of a row are two 16-byte shared-memory loads for 16 FMAs.
- The two halves of a column meet once per chunk, through shared memory: 3 block barriers per chunk of 16 tokens.
- The next chunk is loaded into registers before the products of the current one, which hides global memory latency.
- Compiled for sm_75 with nvcc 13.2.86: 255 registers, no spills, 18,688 bytes of shared memory, so three blocks fit on an SM.

**Estimate.** The compiled loop has 3352 FMAs and about 8000 instructions per chunk and warp. A quarter of an SM issues one per clock and needs
two clocks per FMA, so a chunk takes at least 8000 clocks. 64 blocks on 40 SMs put two blocks (4 warps) on the busiest SMs, one warp per quarter:
256 chunks x 8000 = 2.05 M clocks = 1.3 ms at 1.59 GHz. At 50 to 70% of that rate: 1.8 to 2.6 ms. The time of the first stage alone was never
recorded; the test prints it. If it is about 1 ms, the total is 3 to 4 ms, 5 to 7x against the baseline.

**Why not cuBLAS fp16:** NOTES.md records a cuBLAS state loop that was slower than Triton. The products are only 16 x 128 x 128 per chunk, and each
call is a kernel launch, 256 chunks deep.

**Risks:** the unrolled loop is 126 KB of code and may miss the instruction cache; T4 clocks drop under load (70 W); 24 of 40 SMs get twice
the work of the other 16 at batch 1; a T4 machine needs an nvcc that matches its driver (the PyPI package for CUDA 12 holds only ptxas, not nvcc).

**Checked:** on the CPU emulator against `kit/gdnbench/reference.py` for 1x1, 2x37, 1x64, 3x200 and 1x700 (relative errors below 6e-5 for o, 2e-6 for S),
with the first stage recomputed in PyTorch, since Triton cannot run on a CPU.
