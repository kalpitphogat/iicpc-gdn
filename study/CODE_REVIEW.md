# Code review of `submit-v2`

> Written on 26 December about the older code (`submit-v2`). Line numbers and some findings no longer apply; the guide and the interview questions describe the current code.

Reviewed as the organisers' reviewer would: `submission/` and `docs_src/` against `kit/CODEBASE.md` and the rules in the problem statement. File and line numbers are those of tag `submit-v2`. Submission code was **not** changed.

**Short verdict:** I found no wrong result for B 1–64 and T 1–4096, no result caching, no input detection and no changed PyTorch flags. The serious problems are accuracy margin, one packaging trap and some claims in the PDFs.

How I looked: reading the code; `study/check_math.py` (formulas in fp64); `study/check_interp.py` (the real kernels on CPU, small shapes only); the committed result files. `study/check_compile.py` (compile only). **Nothing was run on a GPU.**

---

## Serious

### S1. Accuracy margin on Ampere and newer is 4 positions
- **Where:** int8 weights everywhere (`gdnk_backbone.py:300-312`), int8 activations in prefill (`:359`). Data: `results/final_u7.json`.
- **What:** top-1 is 98.25% on the dev set: 30 misses of 1,712. 34 are allowed. The T4 run has 99.01%.
- **Why it matters:** the hidden test set is different and larger. Failing gives 0 for the whole end-to-end part (40 points).
- **Proposed fix:** first measure the final code on several large text sets (`tools/quant_study.py`, spec `real`, several `src=`). If any is below about 98.3%, keep the LM head (or the matrices with the largest effect) in fp16 and accept slower decode. `quant_study.py` supports `only=` to find which.
- **Unsure:** how hard the hidden text is.

### S2. The large accuracy figure was measured on older code
- **Where:** `docs_src/backbone.html` ("On 1.25 million positions … agrees on 98.4%"), `docs_src/presentation.html` slide "How we checked correctness".
- **What:** the two fuzz runs (515,250 + 741,189 positions) are in `results/night-20261224-2338`, run on 23 December. The int8 weight scales changed from fp32 to fp16 afterwards (commit `cdc16c8`; at `c2f93ea` `gdnk_quant.py` stored them in fp32), and launch settings were re-tuned.
- **Why it matters:** the PDF says "the RTX 4060 Ti version agrees". A side test showed fp16 scales cost a little (98.50% vs 98.54%), so the direction is slightly unfavourable.
- **Proposed fix:** re-run `night_fuzz.py` on the final code and update the number, or say "an earlier version".
- The same applies to the "more than 5,000 kernel rounds" claim.

### S3. Building the package from `main` gives a broken submission
- **Where:** `make_submission.sh` (the `cp` line) and `submission/gdnk_backbone.py` **on `main`**, which imports `gdnk_b1`.
- **What:** the script copies a fixed list of files. `gdnk_b1.py` is not in it. `import gdnk_backbone` would fail in `dist/submission`.
- **Why it matters:** a submission that does not import scores 0.
- **Proposed fix:** build from the tag (`git checkout submit-v2`). If you keep the experiments, add `gdnk_b1.py` to the list (and `gdnk_recur.py` if it gets imported), then run `evaluate.py` on `dist/submission` itself.

### S4. Upload `dist/submission`, not `submission/`
- **Where:** `submission/tools/` is inside the submission directory in git.
- **What:** tools monkey-patch modules (`quant_study.py` replaces `gdnk_backbone.mm`) and call `torch.cuda.set_per_process_memory_fraction`. Both are listed as disqualifying in rule 4 if they ran. They are never imported by `solution.py`.
- **Why it matters:** the rules are enforced by code review. A reviewer who sees these files may have to ask.
- **Proposed fix:** submit what `make_submission.sh` builds (it leaves tools out). `NOTES.md` already says so.

### S5. Untested on the possible scoring GPUs A100 / H100
- **Where:** `gdnk_quant.py:88` (`_gemm_w8a8`, int8 `tl.dot` with int32 output), launch settings in `gdnk_quant.py:14`, `gdnk_prefill.py` `CFG`.
- **What:** any GPU with capability ≥ 8.0 takes the int8 path. It has only run on a 4060 Ti (8.9).
- **Why it matters:** if a kernel fails to compile on sm_80 or sm_90 (shared memory, instruction support), the backbone fails completely.
- **Already done on CPU:** `study/check_compile.py` compiles the backbone's and slots' Triton kernels with Triton 3.6.0 for sm_75, 80, 89 and 90: no failures (`_gemm_w8a8` does not compile for sm_75, and the T4 path never launches it). Attention sizes were assumed.
- **Still open:** nothing was run on A100 or H100, and the launch settings are untuned there.
- **Proposed fix:** run `evaluate.py --quick` on one if you can rent it.
- **Unsure:** this is a risk, not a known failure.

---

## Claims in the documents that the code or data do not support

| # | file | claim | what the data say | fix |
|---|---|---|---|---|
| C1 | `docs_src/conv1d_decode.html` "What limits it now" | "At B = 1 **and B = 32** the time is essentially the cost of one kernel launch (about 4 µs)" | B = 32 takes **18.4 µs** (`final_u7.json`), 20.6 µs on the T4. **This is wrong.** | Say only B = 1 is launch-bound. |
| C2 | same | "the data is only 0.07–2 MB"; "At B = 256 the kernel moves 25 MB" | The sentence leaves out the state write-back. Counting state read and write, x, y, weights once: about 0.17 MB (B=1), 4 MB (B=32), 31 MB (B=256). My arithmetic. | Correct the numbers. |
| C3 | `docs_src/backbone.html`, decode section | "64 × 4096 peaks at **7.4 GiB** in our test, including the base model's weights" | No committed file shows 7.4. The T4 stress runs show **12.65–12.93 GiB** (`results/kaggle-20261223-*`); `NOTES.md` says 13.7 GiB (shared weights) on the T4. | Name the GPU and give the T4 number too. |
| C4 | `docs_src/gdn_decode.html` | "88–89% of peak bandwidth" for B = 32 and 256 | B = 32: 0.233 / 0.271 = **86%**. B = 256: 89%. | "86–89%". |
| C5 | `docs_src/conv1d_prefill.html`, `presentation.html` | "1.65 ms (85%)" | `final_u7.json` has 1.656 ms: **1.66 ms, 84%**. Typed by hand, not filled from the file. | Use a `{{ms:…}}` field. |
| C6 | `presentation.html` | "three large memory-bound kernels now run at 85–90%" | 84%, 86% (`gated_rmsnorm` 0.70/0.81), 89%. | "84–89%". |
| C7 | `docs_src/gdn_prefill.html` | "Per chunk and head it writes T and attn, plus four numbers per token" | It also writes and re-reads an fp32 `BT × BT` scratch matrix `tmp` (`gdnk_prefill.py:66-80`), as many bytes as T and attn together, and one `cd` value. | Mention the scratch matrix. |
| C8 | same | "one program per (chunk, head) … 2 warps" | 4 warps on the T4 (`CFG[False]`). | Say "(4 on older GPUs)". |
| C9 | `gdn_prefill.html`, `presentation.html` | flash-linear-attention took 7.6 ms at 1×16384 | No committed output holds this number. It may well be right. | Re-run `tools/vs_fla.py` and save the output. |
| C10 | `presentation.html` | "int8 tensor cores: nearly twice cuBLAS bf16 speed"; "97.6% top-1" | No committed output holds either. | Same: save the outputs. |

The `{{…}}` fields are filled from the score files, so those numbers are consistent by construction.

A reviewer may also ask why a PDF mentions "sweeps" (`gdn_decode.html`): the rules say not to describe tuning history. It is one short sentence; removing it is safest.

**Credit:** deferred (batched) low-rank updates are a known idea in numerical computing. `backbone.html` calls it "our own". The code is; consider not implying the idea is new.

---

## Lower priority: correctness and robustness

### R1. int32 offset overflow in conv1d_prefill above 349,525 tokens in total
- **Where:** `gdnk_kernels.py:56` (`xb = x_ptr + b * T * XS`), `:65` (`y_ptr + b * T * CC + t[:, None] * CC`).
- **What:** `b`, `T`, `XS` are int32. With XS = 6144 the product passes 2³¹ when B·T > 349,525.
- **Effect:** wrong memory accessed. **Not reachable** within B ≤ 64, T ≤ 4096 (largest offset 1.61e9). The benchmark's 1×16384 is safe. The rules say kernels must work for "any B and T", so a reviewer could try, say, 64×8192 (needs about 13 GB for x and y).
- **Fix:** `b.to(tl.int64) * T * XS` in both places, as `gdn_prefill` already does.
- The same pattern at much larger sizes: `gated_rmsnorm` (`:28`, `:31`) above 16.7 million rows (8.4 million for the output of a 2048-stride z). Not realistic.
- Not demonstrated: found by reading only.

### R2. conv1d_decode updates the state in place without an explicit ordering guarantee
- **Where:** `gdnk_kernels.py:97-102`.
- **What:** one thread may load `state[c, j+1]` while the owner of that element stores it. It is safe if Triton gives all 4 taps of a channel to one thread, or if the load is fully done first. The code has no barrier.
- **Evidence it works:** the state matches exactly in all checks on two GPUs. The organisers' own example uses the same pattern.
- **Fix if you want certainty:** read the state into the tile from separate addresses before any store, with a `tl.debug_barrier()`, or check the generated PTX.
- **Unsure:** probably fine. Also the PDF says "all reads come before the store", which relies on this.

### R3. No guard on decode length or batch size
- **Where:** `gdnk_backbone.py:405-423`, `_attn_prep_kernel` `:131`.
- **What:** more than `max_len − T` decode steps would write past the KV cache on the GPU, silently.
- **Within contract** the caller never does this. A one-line `assert` using a host-side counter would be free.

### R4. T4 memory is tight at the largest sizes
- **Where:** `DualWeight` (`gdnk_backbone.py:214-218`) keeps fp16 and int8 copies; `_State` (`:231`) keeps all caches after the call.
- **What:** peak 12.65–12.93 GiB in the stress test with a second model loaded; 13.7 GiB noted for shared weights. Final scoring uses a private weight copy (+1.5 GB) on a card with about 15 GB.
- **Why it matters:** "runs out of memory in any timed scenario gets no end-to-end points".
- **Fix:** lower `PREFILL_TOKENS` when `self.fp16`, and re-run the stress test with a private weight copy. Dropping one of the two weight copies would save more but costs speed.
- **Unsure:** whether a 64×4096 scenario is used at all (the reference baseline would need more memory than the T4 has, I expect).

### R5. On the T4 the logits can depend on how a batch is grouped
- **Where:** `gdnk_backbone.py:224` with `:401`.
- **What:** the last-token head product uses int8 if the group has 1 row, else fp16. With T = 4096 and B = 5, groups are 4 + 1, so row 5 is computed differently from rows 1–4.
- **Effect:** tiny, within the check. **Fix:** decide by the full batch size.

### R6. CUDA graphs share one memory pool and are replayed out of capture order
- **Where:** `gdnk_backbone.py:413-418`.
- **What:** PyTorch documents care when graphs share a pool and replay in another order. Here every value that lives across steps is preallocated outside the graph, and `logits` is cloned right after replay, so I believe it is safe.
- **Unsure:** low. No change proposed.

---

## Process-global state (rule 4)

Checked: no changes to TF32, matmul precision, cuDNN, default dtype/device, environment variables, device limits, other streams or other modules in the five submitted files. Triton launches on PyTorch's current stream.

Two things to be ready to explain:
- `torch.cuda.graph` itself synchronizes and empties the allocator cache when a capture starts. This is PyTorch's own behaviour and the rules allow CUDA graphs.
- Graphs are kept per (batch, max length). They cache **recorded kernel launches, not results**.

---

## Stale comments and dead code

| file:line | issue | fix |
|---|---|---|
| `gdnk_backbone.py:5` | says 244 launches; it is 245 (`results/night-20261225-2359`) | 245 |
| `gdnk_quant.py:1` | header says int8 is for capability ≥ 8.0; `DualWeight` also uses it on the T4 for batch-1 decode | adjust |
| `gdnk_quant.py:24` | the fp32 branch of `SCALE_DT` is used only by a tool | remove or keep knowingly |
| `gdnk_prefill.py:119` | `mat`, `dt`, `cfg` parameters are used only by tools | fine; say so |
| `NOTES.md:42-43` | "int8 weight-only quantization was rejected" and "B=1 is at about 90% of the floor (1.6 GB)" describe an older version | update before you quote them in an interview |
| `NOTES.md:52` | the file list of `dist/submission` misses quant, prefill, lazy | update |

`NOTES.md` is not submitted.

---

## What I checked and found correct

- Shapes: T < 4, T not a multiple of 32 or 16, partial last chunk (masked g, β, k), decode splits past the current length (empty partials get weight 0).
- int64 casts in `gdn_prefill`, attention and int8 kernels for all in-contract sizes.
- Deferred-write algebra: `check_math.py` section 3 and `check_interp.py` (10 steps, one write-back).
- Raw-input prefill algebra including the block inverse: `check_math.py` section 1, fp64, about 5e-16.
- Real kernels on CPU, small shapes: all five match the reference up to bf16 rounding; conv states exact. `gdn_prefill` was run with fp32 dot operands because the interpreter's bf16 `tl.dot` is broken.
- Required files: five kernel PDFs plus `backbone.pdf`, each one page; no `requirements.txt` needed.
