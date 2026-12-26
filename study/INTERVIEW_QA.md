# Interview questions, from easy to hard

Short answers in spoken style. Say them in your own words. Section numbers point to `STUDY_GUIDE.md`.

## Basics

**1. What did you build?**
"Fast GPU code for Qwen3.5-0.8B. Five Triton kernels for its Gated DeltaNet layers, and a full backbone with int8 weights and a CUDA-graph decode step. On the organisers' tool it is about 5 times faster than the baseline on a 4060 Ti, and 4.8 times on a T4."

**2. What is a GPU kernel?**
"A function that runs on the GPU as many independent blocks of threads. Each block picks its part of the data from its id."

**3. What is a warp? Why do you care?**
"32 threads that execute together. I choose warps per program. More warps means a bigger program. Fewer means more programs in flight, which can hide memory delay better."
*Follow-up: where did that matter?* "gated_rmsnorm uses 16 rows and 4 warps for small N, and 2 rows with 1 warp for large N."

**4. What is Gated DeltaNet?**
"A linear attention layer. Instead of a growing cache it keeps a 128 by 128 matrix per head. Each token decays it, then corrects it with the difference between the true value and what the matrix predicted."

**5. Why is that better than attention? What is the cost?**
"Memory and decode time stay the same at any length: 64 KiB per head. The cost is that the matrix is a compressed memory, so it cannot recall everything exactly. That is why this model still has 6 full attention layers."

**6. What are q, k, v, a, b and z?**
"q asks, k labels, v is the content. a sets how fast memory decays. b sets how strongly to write. z gates the output."

**7. bf16, fp16, int8: the difference?**
"bf16 has a large range and few digits. fp16 has more digits but overflows above 65504. int8 is a whole number from −128 to 127 and needs a scale."

**8. What is a tensor core?**
"Hardware that multiplies small matrix blocks in one step. On the T4 it takes fp16 and int8. Ampere added bf16 and TF32."

## The five kernels

**9. Why is your kernel faster than PyTorch for gated_rmsnorm?**
"PyTorch runs 11 kernels, and each one goes to memory and back. Mine does one pass: 6 bytes per element, one launch."

**10. How do you handle T = 1 in the causal convolution?**
"Loads before the start of the sequence are masked and read as zero. The saved state is zero-padded the same way. Tiny shapes are in the correctness check."

**11. You update the conv state in place. Is that safe?**
"Each channel of each sequence belongs to one program. A program loads the old tile and then stores the new one."
*Follow-up: can one thread overwrite a value before another reads it?* "Inside a program, that depends on how Triton assigns the 4 taps to threads. It passes the exact-match check, and the organisers' example uses the same pattern. I would not claim Triton guarantees it." (CODE_REVIEW, lower-priority list.)

**12. Why can gdn_decode split the state into column blocks?**
"The update of value column j only reads column j, plus q and k. So the columns are independent. Each program redoes the normalization of q and k; that is cheap and avoids communication."

**13. Why does the block size change with B and with the GPU?**
"It trades tile size against number of programs. I measured several sizes and picked the best: 32, or 16 for very large batches on Ampere. The T4 sweep gave 128 for B ≥ 32."

**14. Why is the state fp32?**
"Errors add up over hundreds of steps. The state limit is 1e-3, ten times stricter than the others."

**15. How close is gdn_decode to the hardware limit?**
"At batch 256 it moves 537 MB. At 288 GB/s that is 1.86 ms. I measure 2.10 ms, so 89%."

## gdn_prefill

**16. Why is prefill harder than decode?**
"Each token needs the state after the previous one, so the obvious loop is sequential."

**17. How does chunking help?**
"Inside a chunk of 32 tokens the dependence between tokens becomes a triangular system, which I solve with matrix products. Only the state goes from chunk to chunk."

**18. What is T = (I + L)⁻¹? What is in L?**
"L[i,j], for j before i, is β_i times (k_i · k_j) times the decay from j to i. It says how much token j's update affects token i's delta. T solves the whole chunk at once."

**19. Why does storing T let you drop u and w?**
"The paper computes u = Tβv and w = Tβe^gc k, then u − wS. Factor out T: it is T times β(v − e^gc kS). I can form that from the inputs on the fly. T is 32×32; u and w together are 8 times more numbers."

**20. Which part is parallel and which is sequential?**
"Stage 1 runs all chunks and heads at once. Stage 2 walks the chunks in order, because the state flows from one to the next."

**21. How do you invert the matrix?**
"Invert the two 16×16 diagonal blocks by forward substitution in fp32. Then the rest is nilpotent, so one matrix product finishes it."
*Follow-up: what is nilpotent?* "Some power of it is zero. So the series I − P + P² … stops."

**22. Did anything go wrong there?**
"An early version gave NaN on real activations only. Repeated squaring builds huge intermediate powers that must cancel, and in low precision they do not. Substitution never builds those powers."
*Check this story against your own memory: the failing code is not in the repo (guide 5.8).*

**23. Why did random tests not catch it?**
"Random keys are nearly at right angles, so L is small. Real keys are similar to each other, so L is large. After that I always tested on recorded real activations."

**24. What happens if you double the chunk size to 64?**
"Fewer sequential steps in the scan, so more work per step and better use of tensor cores. But T and attn are BT × BT, so their total size grows about 2 times: n/BT chunks times BT². Stage 1 does more work per program and needs more shared memory, which can fail to compile. The inverse gets 4 blocks, so 3 Horner steps instead of 1, and error can grow. On Ampere the tool wy_test.py included BT = 64 in its sweep, and 32 is what we kept."
*Follow-up: and with 16?* "Twice as many sequential steps, smaller matrices. That is what we use on the T4."

**25. What happens if the sequence length is not a multiple of 32?**
"The last chunk is padded in registers. Padded tokens have g = 0, β = 0 and zero keys, so they change nothing. Their outputs are not stored."

**26. Why is it only 2.8x on the T4?**
"Triton does not use the T4's tensor cores for tl.dot, so my matrix products run on the ordinary units. The fix would be cuBLAS or CUDA with tensor-core instructions. I tried a cuBLAS loop for the state pass and it was slower, because of many small launches."

**27. What would you try next there?**
"Two ideas. Keep the 128 × BV state in registers and do the recurrence with no matrix products at all. Or write the scan in CUDA C++ with WMMA, which is the direct way to use T4 tensor cores. Neither is in the submission." (Only say this if you have looked at `gdnk_recur.py` or `submission/experiments/`.)

## Backbone

**28. What did you change besides the kernels?**
"Merged projections, int8 weights, fused small operations, deferred state writes, and decode recorded as a CUDA graph."

**29. Why groups of 64 for int8?**
"One scale per row lets a single large weight ruin the whole row. A scale per 64 keeps errors local and costs only 3% extra bytes. 64 also fits a tensor-core operand."
*Follow-up: why not 16?* "More scale bytes and more scale multiplications. I did not sweep this in the final code, so I will not claim 64 is optimal."

**30. Why not int4?**
"int4 halves the bytes again, so batch-1 decode could get faster. But we are already only 4 positions from the accuracy limit with int8. int4 has 16 levels instead of 256. There is no int4 tensor core on these GPUs through Triton, so prefill would need unpacking. It would need something smarter, like fitting the quantization to the data. I did not try it."

**31. Why int8 activations only in prefill?**
"Prefill is limited by arithmetic, so int8 tensor cores help. Decode is limited by reading weights, so int8 activations would add error for little speed. The test gave 97.6%, a fail."

**32. Explain deferred state writes. Is it exact?**
"A step needs only Sᵀk and Sᵀq. I keep the old state, save each rank-one update in a history, and add the history's effect when reading. Every 8th step I write it all back. In exact arithmetic it equals the normal update. In fp32 the rounding differs slightly."
*Follow-up: why 8?* "A longer history saves more writes but costs more arithmetic per read. The history buffer has 16 rows, the minimum size for a Triton dot. The period is 8."

**33. Why does a CUDA graph help? What are the limits?**
"A decode step is 245 small kernels. Launching each from Python costs a few microseconds. A graph replays them with one call. But shapes and addresses must be fixed, so everything is preallocated, and anything that changes per step, like the position, lives in GPU memory."
*Follow-up: what if decode is called more than max_len − T times?* "It would write past the cache. The interface promises it will not happen. There is no check in my code."

**34. Why is batch-1 decode still 30% above its floor?**
"A step reads about 776 MB, at least 2.7 ms. I measure 3.83 ms. There are about 97 matrix-vector kernels and 150 small ones in a strict chain. Each has start and end periods where memory is not saturated. That explanation is my best guess; I have not profiled it kernel by kernel."

**35. What happens to memory at batch 64 and length 4096?**
"Prefill is done in groups of at most 16k tokens. On the T4 the stress test with both models loaded peaked at 12.65 to 12.93 GiB; NOTES says 13.7 GiB with shared weights. It is tight there."

## Correctness and honesty

**36. How do you know it is correct?**
"Every kernel is compared with the reference on tiny, odd and real inputs. The backbone is compared with the base model token by token. I also ran more than 5,000 random-shape kernel rounds with no kernel failure."

**37. How do you know the hidden test will pass?**
"I don't know for certain, and this is my biggest risk. On the dev set the 4060 Ti gets 98.25%, only 4 positions above the limit. A larger test of 1.25 million WikiText positions gave 98.4%, but it ran before my last change to the weight scales. If the hidden text is much harder than these, it could fail on an Ampere GPU. On the T4 the margin is larger, 99.0%, but I have no large test there."
*Follow-up: what would you do to get margin?* "Keep the LM head, or a few sensitive matrices, in higher precision. It costs decode speed. I would measure that trade before choosing."

**38. What changes on an H100?**
"Capability 9.0, so it takes the same path as my 4060 Ti: int8, bf16, 32-token chunks. The kernels compile for it, but I have not run them there. Much more bandwidth and many more SMs mean small kernels become limited by launch and start-up cost, so speedups could be lower. Block sizes and warp counts were tuned on a 4060 Ti and need re-tuning. int8 tensor-core behaviour through Triton on Hopper is something I must check."

**39. Did you specialize for the benchmark?**
"No. Only the model's fixed sizes: 16 heads, 128, 6144, width 4. Batch and length are free. Nothing is cached between calls. But the launch settings were tuned by timing the benchmark shapes, which the rules allow."

**40. What are the weaknesses of your work?**
"Thin accuracy margin on Ampere. Weak gdn_prefill on the T4. Batch-1 decode well above its memory floor. Settings tuned on only two GPUs. The int8 path never tested on A100 or H100. And some numbers in my documents are from earlier runs."

**41. Did you use AI tools?**
"Yes, heavily, to write and tune code. The rules allow and encourage it. I directed the work, ran the measurements on real GPUs, and I can explain the design and the trade-offs." Then offer to walk through gdn_prefill on a whiteboard. *Only claim what is true for you. Practise the whiteboard walk first.*

**42. What here is original?**
"The algorithm is the authors'. My implementation choices are the rewrite on raw inputs with a stored inverse, the fused kernels, the deferred state writes inside the graph, and the backbone. These use known ideas, and I don't claim they are new research."

**43. Show me a case where your intuition was wrong.**
"I expected fusing the convolution into prefill to help. It was 2–3% slower. I expected my own decode GEMM to beat cuBLAS. It was the same."

**44. Your one-page says 7.4 GiB peak. On which GPU?**
"Not the T4; the T4 is near 13 GiB. That sentence should name the GPU." (See CODE_REVIEW.)

## Two-day study plan

**Day 1: understand**
| time | do |
|---|---|
| 1 h | Guide sections 0–2. Say what a kernel, warp, tensor core and state are without looking. |
| 1 h | Section 3. Redo the 2×2 example on paper. Then run `python study/check_math.py`. |
| 2 h | Section 4. Open `gdnk_kernels.py` next to it. For each kernel, say what one program does. |
| 3 h | Section 5. Derive `v' = T X` on paper. Read `_wy_prep` and `_wy_scan` line by line. |

**Day 2: defend**
| time | do |
|---|---|
| 2 h | Section 6. Read `gdnk_backbone.py` from `class Backbone` down, then `gdnk_quant.py` and `gdnk_lazy.py`. |
| 1 h | Section 7. Compute the batch-1 decode floor and one kernel floor by hand. |
| 1 h | Sections 8–10. Read `CODE_REVIEW.md`. |
| 2 h | Answer all questions aloud. Mark the weak ones. |
| 1 h | Whiteboard drill, three times: the recurrence, T = (I+L)⁻¹, deferred writes. |
