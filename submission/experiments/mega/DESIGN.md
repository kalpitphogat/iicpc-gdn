# One persistent kernel for the batch-1 decode step

UNTESTED ON GPU. Times below are estimates from arithmetic, except where a measurement is named.

## Why
A step reads 788 MB of weights: int8 per GDN layer 8224x1024 + 1024x2048 + 7168x1024 + 1024x3584 = 21.5 MB, per attention
layer 20.4 MB, head 254.3 MB, so 18 x 21.5 + 6 x 20.4 + 254.3 = 764.5 MB, plus 1/32 for the fp16 scales. The current path runs
245 kernels and takes 3.83 ms on an RTX 4060 Ti (HANDOFF.md) against 788 MB / 288 GB/s = 2.74 ms: DRAM idles at every kernel
boundary. Here one kernel holds the GPU for the whole step and keeps reading the next weights while it waits.

## Shape
- One block per SM (34 on the RTX 4060 Ti), 288 threads: 8 compute warps, 1 prefetch warp.
- Work split: rows (or units) `[N b / n, N (b + 1) / n)` for block b of n, in every stage. Inside a block, warps take batches of
  4 rows (K = 1024), 2 (2048) or 1 (3584) round robin, and issue all loads of a batch, about 4 KB, before using any.

| op | stage | input wait | units | output |
|---|---|---|---|---|
| 0 | in-projection of bf16(rmsnorm(h)); q, k, v rows run the convolution right there | all of h | 8224 or 5120 rows | `projl` |
| 1 | GDN: recurrence with deferred writes | q, k, v, a, b of the head | 128 (16 columns of a head) | `corel`, S or history |
| 1 | attention: split-K over 64 keys, then merge and gate | q, k, v rows; partials | 2 x splits, then 32 | `attnl`, K and V |
| 2 | out-projection of the gated norm (GDN) or the attention output; residual add | `corel` and z, or `attnl` | 1024 rows | `hl` |
| 3 | gate and up of bf16(rmsnorm(h)); bf16(bf16(silu(gate)) up) | all of h | 3584 pairs of rows | `actl` |
| 4 | down; residual add | all of `actl` | 1024 rows | `hl` |
| last | LM head of bf16(rmsnorm(h)) | all of h | 248320 rows | logits (bf16) |

Placing the convolution in op 0 gives every channel one owner, so the in-place state shift needs no ordering between blocks.
A block owns the same residual rows in ops 2 and 4 and keeps them in shared memory, so the residual add is local.

## Synchronisation: no grid barrier inside a step
Each activation is a 32-bit word, `epoch << 16 | bf16`, written with one relaxed store. A reader spins until the epoch is the
one it expects. Data and "ready" arrive together, so no fence is needed. The reference project measured 3-5 us per grid barrier
under full DRAM load and dropped barriers for this reason; test stage 1 measures both here.
- Single buffers are safe: each op needs a value from every block's previous op, so nobody can overwrite what is still being read.
- 128 epochs per step from a device counter; 16 bits repeat after 512 steps, and every word is rewritten in every step.
  Attention partials are not, so they are 64-bit words with a 32-bit epoch.
- Block 0 advances `pos` and `n` once it has all inputs of the LM head: by then every block has read them.

**No hangs.** Every wait (words, prefetch pacing, the barrier of the streaming test) gives up after `timeout_us` (400 ms by
default; two clocks are checked), sets a global error word and a flag in the block. Later waits then return at once, and all
compute warps leave together at the next layer, since a single warp leaving early would hang the others at a block barrier. A
failed step returns NaN logits, and later launches return at once until `reset()`. Before launch, the occupancy query must
allow the grid, and the launch is cooperative, so the driver also refuses a grid that cannot be resident as a whole.

## Prefetching while waiting
The prefetch warp walks this block's share of everything the step will read, in order (scales, weights, convolution state, S
columns and history, K and V), and touches one 32-byte sector per lane, at most `window` weight bytes ahead of the compute warps.
- Modes: `cp.async` of 16 bytes per sector into a scratch line that nobody reads (default), or `prefetch.global.L2`. Which one
  works better on Ada has to be measured. Without TMA these replace the reference's shared-memory ring.
- It is only a hint. The compute warps use plain loads, so a prefetch bug can cost time but not correctness.
- Window: L2 / (3 x blocks), between 32 and 256 KB. RTX 4060 Ti (32 MB): 256 KB per block, 8.7 MB in all, or 30 us of DRAM time.
  A hand-off of 4 us needs 288 GB/s / 34 x 4 us = 34 KB per block, so the window covers it several times over.
- Catching up: 8 warps x 4 KB in flight per ~1 us round trip is about 32 GB/s per block, against 8.5 GB/s of DRAM share.

## Budget per block (ptxas, nvcc 13.2.86)
| | sm_80 | sm_89 | sm_90 |
|---|---|---|---|
| registers per thread (limit at 288 threads: 168) | 168 | 168 | 168 |
| spill stores / loads, bytes | 20 / 20 | 48 / 112 | 144 / 364 |
| shared memory, bytes (static limit 49152) | 43664 | 43664 | 43664 |

Shared memory: one area reused from op to op, behind a block barrier: GEMV input 14.3 KB, recurrence about 18 KB, attention
41 KB (32 KB of it per-warp partial sums). Plus owned residual rows 2 KB and the prefetch scratch line 0.5 KB.
Parameters: 24 layers x 19 pointers and the rest fit the 4 KB kernel parameter space, so they come from the constant cache.

## Expected time (estimate)
Bytes per step at context 512: weights 788.4 MB, S 18.9 MB, convolution state and weights 1.8 MB, history about 1 MB, K and V 6.5 MB,
flush writes 18.9 / 8 = 2.4 MB: **819 MB**. At 288 GB/s that is 2.84 ms.
- At 88% of nominal bandwidth (the share the reference reports for int8, of measured bandwidth): 819 / 253 = **3.2 ms**. At 93%: 3.06 ms.
- Against 3.83 ms: 1.18x to 1.25x on this scenario, one of four, so end-to-end 5.08 x 1.18^(1/4) = 5.29 to 5.37.
- Hand-offs: 5 per layer plus the attention merge, 126 in all. At 3 us each this is 0.38 ms, hidden only if prefetching works. If it
  does not, expect 2.84 + 0.38 plus slower streaming, i.e. about today's time.

## Risks
1. **`cp.async` / `prefetch.L2` may not keep DRAM busy.** Stage 1 shows it: the "flag barrier" lines should come close to "no barrier".
2. **Latency under load.** Many polling threads share the memory path with the weight stream. The nap is 32 ns; tune it if waits dominate.
3. **Memory ordering** cannot be checked by the emulator. The argument above relies on value dependencies only.
4. Few SMs with a small L2 (RTX 3060: 3 MB) leave a window of about 37 KB; the gain may vanish there.
5. A 1-SM reservation by another process (MPS) makes the launch fail or time out. The caller must then fall back to the current path.
6. Registers are at the limit; the few spills are read back from memory at a cost not known yet.
7. The final submission would need `nvcc` on the scoring machine, so the current decode must stay as the fallback.

## Credit
Adapted from github.com/SamuelReeder/megakernels, `qwen3.5-0.8b` (MIT; commit adca80a): the exact list and the licence are in the header
of `mega_b1.cu`. Barrier cost, evict-first and swizzle observations quoted here come from its README.
