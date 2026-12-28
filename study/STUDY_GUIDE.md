# Study guide: your GDN submission, from zero

This describes the code of **28 December** (branch `main`). The older tag `submit-v2` has no persistent kernel, no fp16 states, no fused MLP kernel and no prefetching; it reached 5.08x on the 4060 Ti.

The T4 numbers are from Google Colab, 28 December. On that day the T4 path was rewritten: 4.73x became 8.65x.

Numbers come from `results/final_u7.json` (RTX 4060 Ti), `results/final_t4.json` (Tesla T4), `NOTES.md` and `results/night-*/results.txt`. Where a number is something I worked out by hand, it says so.

The code is in `submission/`.

---

## 0. The one-minute version

- The model is Qwen3.5-0.8B. It has 24 layers: 18 Gated DeltaNet (GDN) layers and 6 attention layers.
- Part 1: we rewrote five small functions of the GDN layers as GPU kernels (in Triton).
- Part 2: we rewrote the whole model (the "backbone"). It stores weights as int8. At batch 1, one CUDA kernel runs the whole decode step. For larger batches the step is 245 small kernels, recorded as a CUDA graph.
- Result: **5.91x** end to end on a 4060 Ti, **8.65x** on a T4 (runs differ by about 1%). Top-1 agreement 98.8% and 99.9%. The limit is 98%.

---

## 1. GPU words

**GPU.** A chip with thousands of small arithmetic units. It is good at doing the same work on lots of data.

**Kernel.** A function that runs on the GPU. You *launch* it from Python. Each launch has a fixed cost, a few microseconds, even if the work is tiny.

**Program** (Triton's word; CUDA says *thread block*). One independent piece of a kernel. A kernel is a *grid* of programs. Each program gets an id (`tl.program_id`) and uses it to decide which part of the data it handles.

**Thread.** One stream of instructions.

**Warp.** 32 threads that run the same instruction together. `num_warps=4` means 128 threads per program.

**SM (streaming multiprocessor).** A core group on the GPU. A 4060 Ti has 34. Programs are spread over the SMs.

**Register.** The fastest storage, private to a thread.

**Shared memory.** A small fast memory inside an SM, shared by the threads of one program. A program can use roughly 100 KB or less, depending on the GPU. An early version of our prefill asked for 139 KB and failed (`results/20261219-150019-eval.json`).

**Global memory / DRAM.** The big GPU memory. It is far slower than the arithmetic units. The 4060 Ti moves at most 288 GB per second.

**L2 cache.** A medium-speed memory between DRAM and the SMs.

**Coalesced access.** Neighbouring threads read neighbouring addresses, so the hardware fetches one big block. This is the fast way.

**Tensor core.** A special unit that multiplies two small matrices in one step. It is many times faster than doing the multiplications one by one.
- T4 (older, "Turing"): tensor cores take fp16 and int8.
- 4060 Ti ("Ampere and newer" group, called Ada): also bf16 and TF32.

**Compute capability.** NVIDIA's version number for a GPU. T4 is 7.5. 4060 Ti is 8.9. H100 is 9.0. Our code asks "is it at least 8.0?" and picks a path (`_use_fp16` in `gdnk_backbone.py`).

**FLOP.** One floating-point operation. **TFLOPS** = a million million per second.

**cuBLAS.** NVIDIA's library of fast matrix multiplications. PyTorch calls it. A matrix times a matrix is a **GEMM**. A matrix times a vector is a **GEMV**.

**CUDA graph.** A recording of a list of kernel launches. Later you replay the whole list with one call. Python is not involved for each kernel, so the launch overhead mostly disappears. The catch: shapes and memory addresses must stay the same.

**Triton.** A Python-like language for writing kernels. You work with small blocks of values ("tiles"). Triton decides which thread handles which value.

### Number formats

| name | bits | what it is | used here for |
|---|---|---|---|
| fp32 | 32 | normal float, about 7 digits | the recurrent state, sums, norms |
| bf16 | 16 | 8 exponent bits, 7 fraction bits. Big range, about 2–3 digits | weights and activations of the base model |
| fp16 | 16 | 5 exponent bits, 10 fraction bits. More digits, small range (max 65504) | T4 matrix products, int8 weight scales |
| TF32 | – | fp32 cut to 10 fraction bits, for tensor cores | stage 1 of our prefill (Ampere+) |
| int8 | 8 | a whole number from −128 to 127 | compressed weights |

Example of bf16 rounding: 1.01 is stored as 1.0078125.

**Weights** are the model's fixed numbers. **Activations** are the numbers that flow through the model for your input.

**Quantization** means storing numbers with fewer bits. For int8 you also keep a **scale**: a float that says how big one integer step is.

Worked example. Values `[0.50, -1.27, 0.02, 0.90]`. Largest size is 1.27. Scale = 1.27 / 127 = 0.01. Integers = `[50, -127, 2, 90]`. To get the values back, multiply by 0.01.

---

## 2. Attention, and what Gated DeltaNet changes

The model reads text as **tokens** (word pieces). **Prefill** means processing the whole prompt at once. **Decode** means producing one new token at a time.

### Attention

For each token the model makes three vectors:
- **query q**: what am I looking for?
- **key k**: what do I contain?
- **value v**: what do I pass on?

The new token compares its q with every earlier k (a dot product). **Softmax** turns those scores into weights that add to 1. The output is the weighted average of the v's.

Tiny example: q = [1, 0]. Keys k1 = [1, 0], k2 = [0, 1]. Scores are 1 and 0. Softmax gives 0.73 and 0.27. Output = 0.73·v1 + 0.27·v2.

The problem: you must keep every old k and v. This is the **KV cache**. It grows with every token, and each step reads all of it.

A **head** is one independent copy of this process. Several heads run side by side.

### Gated DeltaNet

A GDN head keeps one fixed table instead: the **state** S, size 128 × 128 (key dimension × value dimension), in fp32. It never grows. S is a memory that answers the question "for this key, what value goes with it?". You ask it by multiplying: **Sᵀ k**.

Per head, per sequence: 128 × 128 × 4 bytes = 64 KiB. With 16 heads and 18 layers that is about 18.9 MB per sequence, at any text length.

For each token, in this order:

1. **Prepare.** `q̂ = q / |q| / √128`, `k̂ = k / |k|`. Here |x| is the length of the vector (the code adds 1e-6 under the root for safety). This is **l2 normalization**.
2. **Decay.** `g = −exp(A_log) · softplus(a + dt_bias)`, then `S ← exp(g) · S`. g is never positive, so exp(g) is between 0 and 1: old memory fades. `softplus(x) = log(1 + eˣ)`.
3. **Delta rule.** `S ← S + k̂ (β (v − Sᵀ k̂))ᵀ`, with `β = sigmoid(b)`, a number between 0 and 1.
4. **Output.** `o = Sᵀ q̂`.

Read step 3 as: "Ask the memory what it thinks the value for this key is (Sᵀk̂). Take the difference from the true value. Store a fraction β of that difference." The difference is the *delta*.

`a`, `b` are one number per head per token, made by the model. `A_log`, `dt_bias` are one fixed number per head.

**Outer product** `k dᵀ`: a column times a row. The result is a whole matrix with entry (i, j) = kᵢ·dⱼ. This is why step 3 is called a **rank-one update**.

### The whole GDN layer (`Qwen35._gdn` in `kit/gdnbench/model.py`)

```
input x ─► qkv (6144 channels), z (2048), a (16), b (16)     4 matrix products
qkv ─► conv1d      (kernel 1 prefill / kernel 2 decode)
     ─► GDN recurrence (kernel 3 prefill / kernel 4 decode)
     ─► gated RMSNorm with z (kernel 5)
     ─► output matrix product
```

6144 = 3 (q, k, v) × 16 heads × 128.

---

## 3. The recurrence by hand (2 × 2)

One head, dimension 2. Keys are already normalized. q̂ is given directly. Decay exp(g) = 0.5 for both tokens. β = 0.5 for both. S starts at all zeros. Rows of S are the key dimension.

**Token 1:** k = [0.6, 0.8], v = [1, 2], q̂ = [0.707, 0].

- Decay: S is zero, stays zero.
- What does memory predict? Sᵀk = [0, 0].
- Delta: β·(v − [0,0]) = [0.5, 1.0].
- Update: S = k · delta = `[[0.6·0.5, 0.6·1], [0.8·0.5, 0.8·1]]` = `[[0.30, 0.60], [0.40, 0.80]]`.
- Output: Sᵀq̂ = 0.707 × first row = **[0.212, 0.424]**.

**Token 2:** k = [1, 0], v = [3, 1], q̂ = [0, 0.707].

- Decay: S = `[[0.15, 0.30], [0.20, 0.40]]`.
- Prediction: Sᵀk = first row = [0.15, 0.30].
- Delta: 0.5 × ([3, 1] − [0.15, 0.30]) = [1.425, 0.35].
- Update: add k·delta. Only row 1 changes: S = `[[1.575, 0.65], [0.20, 0.40]]`.
- Output: Sᵀq̂ = 0.707 × second row = **[0.141, 0.283]**.

The same numbers come out of `study/check_math.py`, section 4.

---

## 4. The five kernels

A **slot** is one of the five places where the pipeline calls your function. Speedup = baseline time / our time. The baseline is `kit/gdnbench/reference.py`: correct, plain PyTorch, many separate kernels.

| kernel | 4060 Ti | T4 | baseline kernel launches → ours |
|---|---|---|---|
| conv1d_prefill | 26.49x | 24.95x | 14 → 1 |
| conv1d_decode | 4.37x | 6.72x | 7 → 1 |
| gdn_prefill | 19.97x | 8.68x | 632 → 2 |
| gdn_decode | 5.15x | 5.47x | 29 → 1 |
| gated_rmsnorm | 7.36x | 9.03x | 11 → 1 |

(Launch counts: `results/night-20261225-2359/results.txt`.)

The main idea in four of them is the same: **fusion**. The baseline runs many small kernels. Each one reads its input from DRAM and writes its result back. We do all the steps in one kernel: read once, compute in registers, write once.

### 4.1 gated_rmsnorm (`_rmsnorm_kernel`, `gdnk_kernels.py`)

**Computes**, for each row of 128 numbers: `y = weight · x / sqrt(mean(x²) + eps) · silu(z)`.
- RMS = root mean square, the "typical size" of the row.
- `silu(z) = z · sigmoid(z)`. Here it works as a gate.

Example with a row of 2: x = [3, 4]. mean(x²) = 12.5. sqrt = 3.54. x/rms = [0.85, 1.13].

**Baseline:** 11 kernels (cast to fp32, square, mean, sqrt, multiply, …).

**Ours:** one kernel. One program takes a tile of BN rows × 128 columns: 1 row for N ≤ 64, 8 rows for N ≤ 4096 (both 1 warp), else 16 rows with 2 warps. All math in fp32 registers. One rounding to bf16 at the end.

**Trick:** `gated_rmsnorm_strided` can read z from the middle of a wider tensor. A **stride** is the distance in memory from one row to the next. The backbone uses this to avoid copying z out.

**Why faster:** 6 bytes per element (read x, read z, write y, 2 bytes each), one launch.

### 4.2 conv1d_prefill (`_conv_prefill_kernel`)

**Computes** a **causal convolution**: each output is a weighted sum of this token and the 3 before it, separately for each channel. "Causal" = never looks ahead. "Depthwise" = channels do not mix. Then SiLU. It also returns the last 4 inputs as `conv_state`, so decode can continue.

Example, one channel: inputs 1, 2, 3 and weights [0.1, 0.2, 0.3, 0.4] (oldest first). Missing inputs are 0. At the third token: 0.1·0 + 0.2·1 + 0.3·2 + 0.4·3 = 2.0. Then silu(2.0) = 1.76.

**Baseline:** pads the input, makes 4 shifted multiplications, 3 additions, SiLU, casts, then builds the state with more copies.

**Ours:** grid `(ceil(T/32), 6144/128, B)`. Each program makes a 32-token × 128-channel tile. It loads the input 4 times, each shifted by one row. Positions before the start are **masked** (skipped, read as 0). The 4 loads overlap, so the cache serves most of them. The programs for the first time block also copy the last 4 inputs into the state.

**Why faster:** about 4 bytes per element (2 in, 2 out). At 1 × 16384 the kernel must move 16384 × 6144 × 4 = 403 MB. At 288 GB/s that is at least 1.40 ms. Measured: 1.66 ms.

### 4.3 conv1d_decode (`_conv_decode_kernel`)

**Computes:** shift the state left by one, append the new input, take the weighted sum of the 4, then SiLU. The state is changed **in place** (same memory).

**Baseline:** `torch.cat`, `copy_`, multiply, sum, SiLU: 7 kernels.

**Ours:** the 4 state values of a channel are 4 × 16 bits, so one channel's state is a single **64-bit word**. Shifting the state left by one token is then one integer shift by 16 bits, plus the new value in the top 16 bits. One program does this for a block of channels (1024 for B < 128, else 512) and computes the output from the same registers.

**Why faster:** one launch. At small B the time is almost only launch cost (0.0041 ms at B = 1).

**Credit:** the same approach as the organisers' example `kit/examples/triton_conv_decode`. Say this openly.

### 4.4 gdn_decode (`_gdn_decode_kernel`)

**Computes** one step of section 2.

**Baseline:** 29 kernels, including a full copy of the state.

**Ours:** one kernel. Grid `(128/BV, B·16)`. One program owns a 128 × BV slice of one head's state (BV = "block of value columns": 32, or 16 when B ≥ 128; on the T4, 128 when B ≥ 32).

Why can we split by value columns? Look at column j of the update: `S[:, j] += k̂ · β·(v[j] − S[:, j]·k̂)`. It only uses column j. So columns are independent. Every program needs all of q and k, but only its own part of v. Each program redoes the normalization of q and k. That is a little extra arithmetic, but no communication.

**Why faster:** each state value is read once and written once. At B = 256: 256 × 16 × 128 × 128 × 4 bytes × 2 = 537 MB, at least 1.86 ms. Measured 2.10 ms (89% of peak bandwidth).

The state stays fp32: rounding errors would add up over hundreds of steps. The limit on state error is strict (1e-3).

---

## 5. gdn_prefill in depth (`gdnk_prefill.py`)

This is the most interesting kernel. Expect most interview questions here.

### 5.1 The problem

Running section 2 token by token is correct but slow: token t needs the state after token t−1.

The paper's answer: cut the text into **chunks**. Inside a chunk, turn the step-by-step work into matrix multiplications (tensor cores love these). Only the state S passes from one chunk to the next. We use chunks of **32** tokens (16 on the T4). The baseline uses 64.

### 5.2 Why the deltas inside a chunk depend on each other

Call the delta of token i `v'ᵢ`. S₀ is the state at the start of the chunk. gcᵢ = g₁ + … + gᵢ is the total log-decay so far in the chunk.

The state just before token i's update is the faded start state plus all faded earlier updates:

`Sᵢ = e^{gcᵢ} S₀ + Σ_{j<i} e^{gcᵢ − gcⱼ} kⱼ v'ⱼᵀ`

Put that into `v'ᵢ = βᵢ (vᵢ − Sᵢᵀ kᵢ)`:

`v'ᵢ = βᵢ (vᵢ − e^{gcᵢ} S₀ᵀkᵢ) − Σ_{j<i} [βᵢ (kᵢ·kⱼ) e^{gcᵢ−gcⱼ}] v'ⱼ`

The bracket is a number for each pair (i, j) with j < i. Put them in a **strictly lower triangular** matrix L (only below the diagonal). Then, for all tokens at once:

`(I + L) v' = X`,  where  `X = β (v − e^{gc} k S₀)`

I is the **identity matrix** (ones on the diagonal). So:

`v' = T X`,  where  **`T = (I + L)⁻¹`**

The **inverse** of a matrix M is the matrix that undoes it: M⁻¹M = I.

With the numbers of section 3: L has one entry, `β₂ (k₂·k₁) e^{g₂} = 0.5 × 0.6 × 0.5 = 0.15`. So `T = [[1, 0], [−0.15, 1]]`. X = `[[0.5, 1], [1.5, 0.5]]`. T·X = `[[0.5, 1], [1.425, 0.35]]`. These are exactly the two deltas we computed by hand.

### 5.3 Outputs and the next state

`o = e^{gc} (q S₀) + attn · v'`,  with `attn[i, j] = (qᵢ·kⱼ) e^{gcᵢ−gcⱼ}` for j ≤ i

`S_new = e^{gc_last} S₀ + (e^{gc_last − gc} k)ᵀ v'`

### 5.4 Why T lets us skip u and w

The paper (and `reference.py`, `delta_rule_chunked`) solves for two matrices:
- `u = T (β v)`
- `w = T (β e^{gc} k)`

and then does `v' = u − w S₀`. u and w are as large as v and k: 32 × 128 numbers each, per chunk and head. They must be written to memory and read back.

But `u − w S₀ = T (βv − β e^{gc} k S₀) = T X`. So we only need **T**, which is 32 × 32. That is 1,024 numbers instead of 8,192. We build X on the fly from q, k, v **read straight from the input**. Also never stored: scaled copies of q and k, and per-chunk states.

### 5.5 Kernel 1: `_wy_prep` (all chunks in parallel)

("WY" is the paper's name for this way of packing many updates into matrices.)

One program per (chunk, head). Nothing here depends on the state, so all chunks can run at once. It:

1. computes the norms of q and k, g, β, and gc (a **cumulative sum**);
2. computes `attn` and `L`;
3. inverts I + L into T;
4. writes T, attn, four numbers per token (`q scale·e^{gc}`, `β`, `β·e^{gc}·k scale`, `e^{gc_last−gc}·k scale`), and one number per chunk (`e^{gc_last}`).

It also uses a temporary fp32 matrix `tmp` to hold L and the small inverses.

### 5.6 Kernel 2: `_wy_scan` (in chunk order)

One program per (block of 32 value columns, head). It keeps a 128 × 32 piece of S **in registers** and loops over the chunks:

```
x  = v·β − (k @ S)·(β e^gc kscale)
v' = T @ x
o  = (q @ S)·(qscale e^gc) + attn @ v'
S  = S·e^gc_last + kᵀ @ (v'·e^(gc_last−gc) kscale)
```

The state is written only once, at the end.

**Why is it sequential?** Chunk n needs the S that chunk n−1 produced. So the chunks of one head cannot run in parallel. Different heads, different value blocks and different sequences can. At B = 1 that gives only (128/32) × 16 = **64 programs**, fewer than a big GPU could run. That is why the scan is the slow part.

### 5.7 The block inverse

T is 32 × 32. We split it into two 16 × 16 **blocks** on the diagonal plus one block below.

1. Invert each diagonal block by **forward substitution**: row i of the inverse is `eᵢ − Σ_{j<i} L[i,j] · (row j of the inverse)`. Rows are done in order. This is how you solve a triangular system by hand. It is done in fp32 registers. All diagonal blocks are done together.
2. Call the matrix of those small inverses D⁻¹. Then D⁻¹(I + L) = I + P, where P only has the block below the diagonal.
3. P is **nilpotent**: some power of it is exactly zero. With 2 blocks, P² = 0. So (I + P)⁻¹ = I − P, and `T = D⁻¹ − P D⁻¹`. That is one matrix product.

The code writes it as a loop (`Ti = Di - tl.dot(P, Ti)`, `NB − 1` times) so it also works for more blocks. This is **Horner's method**. On the T4 the chunk is 16, there is one block, and the loop runs zero times.

Tiny example with 1 × 1 blocks: M = `[[1, 0], [0.15, 1]]`. D⁻¹ = I. P = `[[0,0],[0.15,0]]`. P² = 0. So M⁻¹ = I − P = `[[1,0],[−0.15,1]]`.

### 5.8 The NaN story

**NaN** means "not a number". It appears after an overflow, for example infinity minus infinity.

What the repository records:
- `results/20261219-150159-eval.json`: an early gdn_prefill passed every random-shape test, but gave **NaN/Inf on "real activations #2"**.
- The first committed kernel (commit `a223025`) replaced the inverse with row-by-row forward substitution. Its comment says "stable, like solve_triangular".

The failing code itself was never committed, and `NOTES.md` does not tell the story. That the old inverse used **repeated squaring** comes from the task notes for this guide, not from the repo. Be careful in an interview: check that it matches your memory.

**The idea of repeated squaring.** For nilpotent A:
`(I + A)⁻¹ = (I − A)(I + A²)(I + A⁴)(I + A⁸)…`
It needs only a few matrix products, which looks perfect for tensor cores.

**Why it fails.** The *answer* T has small entries. The *powers* A⁴, A⁸, A¹⁶ can be enormous, and they must cancel each other. Cancellation of huge numbers destroys all correct digits, or overflows.

`study/check_math.py` section 5 shows this on CPU. It uses the worst case (all keys equal, no decay, β = 0.9, size 64). This is my reconstruction, not the original failing input:

| precision | repeated squaring | forward substitution |
|---|---|---|
| fp64 | 43% error | 1.8e-17 |
| fp32 | error 1.1e8 | 2.6e-8 |
| fp16 | inf/NaN | 9.7e-5 |

**Why only real text?** Random keys point in random directions, so kᵢ·kⱼ is small and L is small. Real text has many similar keys, so L is large. Lesson: **always test on real activations**, not only random tensors. (This explanation is reasoning, not a measurement.)

### 5.9 Precision and the two GPUs

| | Ampere and newer | T4 |
|---|---|---|
| chunk BT | 32 | 16 |
| value block BV | 32 | 32 |
| warps (prep, scan) | 2, 4 | 2, 4 |
| language | Triton | CUDA C++ (`gdnk_t4.cu`) |
| dot products | TF32 in prep, bf16 in scan | fp16 tensor cores, fp32 sums |
| speedup | 19.97x | 8.68x |

T and attn are stored in bf16. Norms, decays, substitution and state are fp32. Worst relative errors: 3.6e-3 (o) and 2.7e-3 (state). Limits are 1.5e-2.

A last chunk that is not full is **masked**: missing tokens get g = 0, β = 0, k = 0, so they change nothing.

**Why CUDA on the T4?** Triton's `tl.dot` does not use the T4's tensor cores: the compiled code has no tensor-core instruction. With Triton the T4 reached 3.4x. The two CUDA kernels issue these instructions directly (`mma.sync`, with `ldmatrix` to load operands):
- `t4_prep`: one block of 64 threads per (chunk, head). One warp computes k kᵀ, the other q kᵀ. Then 16 threads each solve one column of T = (I + L)⁻¹.
- `t4_scan`: one block of 128 threads per (head, 32 value columns). The state stays in registers as the fp32 sums of the tensor-core instructions.
- q and k are scaled to unit length first. Otherwise a tiny key gives a factor near 1000, and fp16 overflows above 65504.

The file `gdnk_t4.ptx` is the compiled form, so no `nvcc` is needed. If it does not load, the Triton kernels run.

---

## 6. The backbone (`gdnk_backbone.py`, `gdnk_quant.py`, `gdnk_lazy.py`)

### 6.1 Merged projections

A **projection** is a matrix product with a weight matrix. In a GDN layer, qkv, z, b and a all multiply the same input x. So we glue the four weight matrices into one (`proj`, 8224 × 1024) and do one product. Same for gate|up, and for q|k|v. Each layer then has **4** products instead of 7 or 8. Later kernels read their part of the big output using a stride, without copying.

### 6.2 int8 weights in groups of 64 (`QWeight`)

Each weight row is cut into groups of 64 columns. Each group has its own scale. One big value only spoils the precision of its own 64 neighbours, not the whole row.

Cost: 1 byte per weight plus a 2-byte scale per 64 weights = 1.03 bytes, instead of 2 bytes for bf16.

Scales are stored in fp16 as 4096 × scale (small scales would otherwise lose precision in fp16).

### 6.3 Why activations are int8 only in prefill

**Prefill** has many tokens, so it is limited by arithmetic. int8 × int8 runs on int8 tensor cores (`_gemm_w8a8`): each group of 64 is summed exactly in **int32**, then multiplied by the two scales and added in fp32. The kernels that produce activations write int8 directly.

**Decode** has one token per sequence, so it is limited by reading weights from memory. Quantizing activations would save almost no time and add more error. So activations stay bf16. Every int8 integer is exact in bf16, so only the weights are approximate. The presentation reports that int8 activations in decode gave 97.6% top-1, below the limit.

Batched decode uses `_gemm_w8`. Batch 1 uses the persistent kernel (section 6.9), or `_gemv_w8` when that falls back to Triton. Prompts of at most 32 tokens in total (`SMALL_ROWS`) use it too: with so few tokens, reading the weights is the limit there as well.

**Choosing the scale (`best_scale`).** The simplest scale is (largest value ÷ 127). A slightly smaller scale clips the largest value but rounds the other 63 more finely. We try 31 candidates per group and keep the one with the smallest total squared error. This changes only the numbers stored, so it costs no speed.

**Prefetching.** Between two matrix products, small kernels run and memory is nearly idle. So the last programs of each product ask for the start of the next weight matrix (or state) to be loaded into the L2 cache. This is only a hint to the hardware: it cannot change a result. It made decode about 6% faster at batch 2, 9% at batch 8 and 2% at batch 32.

### 6.4 The T4 path

No bf16 tensor cores there. So all activations, the convolution states and the KV cache are fp16, and nothing is converted between kernels.
Products (`DualWeight`):
- prefill and batched decode: fp16 weights with cuBLAS;
- batch-1 decode: int8 with the CUDA kernel `t4_gemv`. It loads 16 weights at a time and uses `dp2a`, an instruction that multiplies two pairs of integers and adds them. The activations become 16-bit integers for this. One step went from 6.5 to 4.1 ms.

Attention:
- prefill: PyTorch's memory-efficient kernel. It needs as many K, V heads as query heads, so K and V are repeated;
- decode: two batched cuBLAS products with a softmax between them (`attn_decode`). At batch 32 a step went from 17.9 to 13.0 ms.

Three of these ideas come from another team's public report (AuraFamerCode): fp16 everywhere, repeated K and V, decode attention as batched products. The code is ours, and the documents credit them. Say this openly if asked.

The T4 therefore keeps two copies of each weight matrix. This costs memory.

### 6.5 Fused kernels

- residual add + RMSNorm (`_add_rmsnorm_kernel`). A **residual** adds a layer's input to its output.
- the **MLP** (the small two-layer network in each block). In prefill, one kernel (`_gemm_glu_w8a8`) computes the gate and up products, silu(gate) × up, and the int8 output. Two large intermediate arrays (59 MB per layer at 4,096 tokens) never go to memory. It is 1.37x faster than separate kernels, with bit-identical output. In decode, silu(gate) × up is its own small kernel (`_silu_mul_kernel`).
- attention preparation (`_attn_prep_kernel`): norm of q and k, **RoPE** (rotates q and k by an angle that depends on position), writing the KV cache.
- decode attention, **split-K**: the keys are cut into slices of 64. Each program handles one slice for the 4 query heads that share a key head. It keeps a running maximum, sum and weighted total (**online softmax**, so it never needs all scores at once). A second kernel merges the slices (`_attn_decode_split`, `_attn_decode_merge`).

Prefill attention is PyTorch's built-in `scaled_dot_product_attention`.

### 6.6 Deferred state writes (`gdnk_lazy.py`)

gdn_decode reads S (64 KiB per head) and writes it back. But a step only needs Sᵀk and Sᵀq.

Keep the old S₀ in memory. For 7 steps, do not rewrite it. Save only each update's k, delta and total decay in a small **history**. Then:

`S = e^{G} S₀ + Σᵢ e^{G−Gᵢ} kᵢ dᵢᵀ`

The kernel reads S₀, adds the effect of the history, and gets the same Sᵀk and Sᵀq. On the 8th step it writes the full state back and empties the history. Per 8 steps: 8 reads + 1 write instead of 8 + 8. The maths is the same. `check_math.py` section 3 confirms it in fp64.

For batches above 1, the stored state is **fp16** instead of fp32, which halves the traffic again. All arithmetic on it stays fp32; only the stored copy is rounded, and only once every 8 steps. Batch 1 keeps fp32.

Note: the backbone uses this. The part-1 `gdn_decode` slot does not (its contract says the state must be updated every call).

### 6.7 The CUDA graph

All inputs of a decode step live in fixed buffers (`_State`): token ids, states, conv states, KV cache, a **position counter on the GPU** and a count of pending updates.

The first decode step for a new (batch, max length) runs normally. Then the step is **recorded twice**: once without the state write-back and once with it. Every later step copies the new tokens into the buffer and replays one of the two graphs.

The counter must be on the GPU, because a replay cannot take new Python values.

At batch 1 the graph holds **1 kernel** (section 6.9). For larger batches it holds **245**. The baseline launches **1,861**.

### 6.8 Memory for large batches

Prefill processes at most 16,384 tokens at a time (`PREFILL_TOKENS`). Sequences do not depend on each other, so splitting the batch changes nothing but memory use.

### 6.9 The persistent batch-1 kernel (`gdnk_mega.cu`, `gdnk_mega.py`)

**The problem.** At batch 1 the step is limited by reading 776 MB of weights. But with 245 kernels in a chain, memory goes idle at every boundary: one kernel winds down, the next starts up.

**The idea.** Launch **one** CUDA C++ kernel that runs all 24 layers and the LM head. It has one block per SM (34 on the 4060 Ti). Each block computes its own share of the rows of every matrix.

**How blocks exchange results.** Every block needs the whole activation vector before the next matrix. A normal barrier would make all blocks wait for the slowest one, every time. Instead each activation is a 32-bit word: the upper 16 bits are a **step number** (epoch), the lower 16 bits are the bf16 value. A reader looks at the word until the epoch is the one it expects. Value and epoch are written together, so a reader can never see a new epoch with an old value.

**Keeping memory busy.** Each block has 9 warps: 8 compute, and 1 only **prefetches** the next weights into L2, a fixed distance ahead. While the compute warps wait for activations, DRAM keeps streaming.

**What can go wrong, and what we do:**
- Blocks wait for each other, so all of them must be on the GPU at the same time. We use exactly one per SM and launch cooperatively.
- Every wait has a 2-second **timeout**. If one fires, the logits are NaN, and from the next prefill on the Triton decode is used.
- When the model is loaded, 4 steps are compared with the Triton decode. If they differ, or `nvcc` is missing, or the GPU is older than Ampere (like the T4), the Triton decode is used from the start.
- On a GPU with many more SMs the single kernel might be slower. So both decodes are also **timed** at load, and the faster one is kept.

**Result:** 3.83 → 3.13 ms per step on the 4060 Ti.

**Credit:** the scheme (one block per SM, a warp that only streams weights, step numbers stored with the data) is adapted from SamuelReeder/megakernels, MIT licence. The file header lists what was adapted and what was written for this project. **Say this openly in the interview.**

---

## 7. Where the time goes, by hand

**Floor** = the fastest possible time. Either bytes ÷ bandwidth (**memory-bound**), or FLOPs ÷ peak TFLOPS (**compute-bound**).

### Batch-1 decode on the 4060 Ti

Count the weights read in one step (my arithmetic from the shapes):

| part | weights |
|---|---|
| 18 GDN layers: proj 8224×1024 + out 2048×1024 + gu 7168×1024 + down 3584×1024 | 387.5 million |
| LM head 248,320 × 1024 | 254.3 million |
| MLPs of 6 attention layers | 66.1 million |
| q, k, v, o of 6 attention layers (assumes 8 query heads, 2 key heads, head size 256, from the model config, which is not in this repo) | about 44 million |
| **total** | **about 752 million** |

In int8 with scales: 752 M × 1.03 = 776 MB. At 288 GB/s: **2.69 ms**. Add the GDN states (18.9 MB read per step, one write every 8 steps, about 0.07 ms): about **2.77 ms**.

Measured: **3.13 ms**. So we run at about 88% of the memory limit. With 245 separate kernels it was 3.83 ms (72%). In bf16 the weights alone would be 1.5 GB, at least 5.2 ms. So int8 moved the floor, not only our time.

(`NOTES.md` says "about 90% of the floor, 1.6 GB". That is about the older bf16 version.)

The rest: real memory never reaches its full rated speed, and blocks still wait for each other a little. (A likely explanation, not a profile.)

### The other floors (4060 Ti)

| case | bytes | floor | measured |
|---|---|---|---|
| gated_rmsnorm, N = 262,144 | 201 MB | 0.70 ms | 0.81 ms |
| conv1d_prefill, 1 × 16384 | 403 MB | 1.40 ms | 1.66 ms |
| gdn_decode, B = 32 | 67 MB | 0.23 ms | 0.27 ms |
| gdn_decode, B = 256 | 537 MB | 1.86 ms | 2.10 ms |

### A compute floor: the gdn_prefill recurrence

Per token and head: Sᵀk, Sᵀq and the update are each 128 × 128 multiply-adds = 3 × 32,768 FLOP ≈ 98,000. Times 16 heads ≈ 1.6 million FLOP per token. At 4096 tokens: about 6.4 billion FLOP. On a T4 at 24 TFLOPS (the cuBLAS fp16 rate in `NOTES.md`) that is about 0.27 ms. We take 7.0 ms. So the T4 has a lot of room.

### End-to-end results

| scenario | 4060 Ti: baseline → ours (ms) | speedup | T4: baseline → ours (ms) | speedup |
|---|---|---|---|---|
| prefill B=1, T=4096 | 605.8 → 84.1 | 7.20x | 2872 → 354.5 | 8.27x |
| prefill B=8, T=512 | 591.7 → 75.1 | 7.88x | 2426 → 288.2 | 8.47x |
| decode B=1 | 12.08 → 3.13 | 3.84x | 42.99 → 4.12 | 10.36x |
| decode B=32 | 31.78 → 5.58 | 5.70x | 100.6 → 12.97 | 7.72x |
| **geometric mean** | | **5.94x** (final run: 5.91x) | | **8.65x** |

The **geometric mean** of 4 numbers is the 4th root of their product. It stops one big speedup from dominating. (A speedup is the median of paired ratios, so it can differ a little from the ratio of the two times.)

The final scoring may use other sizes. Over 29 sizes on the 4060 Ti: decode 3.3–5.9x, prefill with 1,024 or more tokens in total about 7–9x. The weakest is one prompt of about 128 tokens: 2.9x.

In a 1×4096 prefill on the 4060 Ti, the matrix products take about half of the time.

---

## 8. How correctness is checked

### Kernels

Each output is compared with `reference.py` (fp32) on tiny shapes, odd shapes, benchmark shapes and real activations. Two numbers:
- **relative L2 error** = length of (ours − ref) ÷ length of ref: the average error;
- **max relative error** = largest single difference ÷ largest value in ref: the worst error.

Conv states must be exact. All our cases pass. (`study/check_interp.py` also runs the real kernels on a CPU for small shapes.) The evaluator also checks that inputs were not changed, and that outputs change when inputs change (no caching).

### Backbone

**Logits** are the model's scores for every word in the vocabulary. **Top-1** is the highest one. At every position our top-1 must be a token that the base model also ranks first. Need ≥ 98%. Also the **KL divergence** (how different the two probability lists are) must be below 1e-2.

| | dev set top-1 | mismatches of 1,712 | mean KL |
|---|---|---|---|
| 4060 Ti | 98.77% | 21 | 1.6e-3 |
| T4 | 99.94% | 1 | 5.2e-4 |

### Why top-1 is close to the limit on the 4060 Ti

98% of 1,712 allows 34 misses. We have 21. **The margin is 13 positions.** Before `best_scale` it was only 4.

Reasons:
1. Even exact code is not at 100%. The organisers report 99.1–99.2% for optimized bf16 kernel sets. When two words have nearly the same score, any tiny rounding can swap them.
2. int8 weights add more noise, in every one of the 97 products, plus int8 activations in prefill.

The T4 scores higher because its prefill and batched decode use fp16 weights, not int8.

Larger test of this exact code: about 472,000 WikiText positions with random batch shapes gave **98.5%**, with no failure. By kind of text (about 24,600 positions each, code of 27 December morning): the organisers' text 98.6%, WikiText 98.7%, source code 98.9%.

---

## 9. What was tried and rejected

| idea | result | why | source |
|---|---|---|---|
| inverse without substitution (squaring) | NaN on real activations | cancellation and overflow | section 5.8 |
| put the causal conv inside gdn_prefill stage 1 | 0.97–0.98x | 4 shifted loads cost more than the round trip saved; logits changed slightly | NOTES.md |
| own Triton GEMM for batched decode (before int8) | 0.99x–1.005x | same speed as cuBLAS inside a graph | NOTES.md |
| int8 weight-only, first version | layers 97.96% (fail), head only 98.42% | too much error | NOTES.md. The final design (groups of 64) replaced this decision |
| one scale per whole weight row | rejected for accuracy | one large value spoils the row | presentation |
| int8 activations in decode | 97.6% top-1 | below the limit | presentation |
| cuBLAS loop for the T4 state pass | slower than Triton | many small launches | NOTES.md |
| replaying short prefills as CUDA graphs | at most 1.05x | the kernels themselves take most of the time | 27 December |
| the first two gdn_prefill versions in CUDA C++ for the T4 | 0.6–0.7x and 0.8–0.9x of the Triton version | the third one (state in registers, inputs loaded ahead) is 2x faster and is used | 27–28 December |
| int8 matrix products on the T4 in CUDA C++ | 2.2x slower than cuBLAS fp16 (351 against 161 ms per 4,096-token prompt) | it waits for memory; even without any loading it would be only 1.2x faster | 29 December |
| all-bf16 backbone prefill (old design) | 98.7% vs 98.9% | a bit less accurate | NOTES.md |

---

## 10. What is yours and what is credited

**Credited:**
- Gated DeltaNet and the chunkwise (WY) algorithm: the paper *Gated Delta Networks*, ICLR 2025 (arXiv 2412.06464); its authors are credited in `README.md`.
- Group-wise int8 quantization: a standard published technique.
- conv1d_decode approach: the organisers' Triton example.
- PyTorch (cuBLAS, scaled dot-product attention, CUDA graphs) and Triton.
- SamuelReeder/megakernels (MIT): the scheme of the persistent batch-1 kernel (section 6.9).
- flash-linear-attention: used only as a speed comparison (7.5 ms against our 2.35 ms at 1 × 16384 on the 4060 Ti).

**Ours:** the Triton kernels, the prefill rewrite on raw inputs with T = (I+L)⁻¹, the backbone, int8 kernels, deferred state writes, the graph design.

**Say it carefully:** the rewrite in 5.4 is simple algebra on the paper's formulas. Present it as "our implementation choice". Do not claim nobody has done it. Delayed (batched) low-rank updates are also a known idea in numerical computing.

**AI tools** were used to build this. The rules allow it. Be honest, and be able to explain every line.
