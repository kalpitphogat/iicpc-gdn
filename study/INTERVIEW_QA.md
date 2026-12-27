# Interview questions, from easy to hard

Short answers in spoken style. Say them in your own words. Section numbers point to `STUDY_GUIDE.md`.

## Basics

**1. What did you build?**
"Fast GPU code for Qwen3.5-0.8B. Five Triton kernels for its Gated DeltaNet layers, and a full backbone with int8 weights, where one persistent CUDA kernel runs the whole batch-1 decode step. On the organisers' tool it is about 5.9 times faster than the baseline on a 4060 Ti, and 4.7 times on a T4."

**2. What is a GPU kernel?**
"A function that runs on the GPU as many independent blocks of threads. Each block picks its part of the data from its id."

**3. What is a warp? Why do you care?**
"32 threads that execute together. I choose warps per program. More warps means a bigger program. Fewer means more programs in flight, which can hide memory delay better."
*Follow-up: where did that matter?* "gated_rmsnorm uses small tiles with 1 warp for small N, and 16 rows with 2 warps for large N."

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
"Yes. The four 16-bit values of a channel are one 64-bit word, and each word is read and written by one thread only. It shifts the word by 16 bits, adds the new value and stores it."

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
"I already tried two versions of the scan in CUDA C++. One uses the T4's tensor cores directly, the other avoids matrix products. Both are correct, but on the T4 they reach only 0.8 to 0.9 and 0.6 to 0.7 of my Triton version's speed, so I left them out. Next I would profile where the tensor-core version waits."

## Backbone

**28. What did you change besides the kernels?**
"Merged projections, int8 weights, fused operations, deferred state writes, prefetching, and decode as a CUDA graph. At batch 1 that graph is a single kernel."

**29. Why groups of 64 for int8?**
"One scale per row lets a single large weight ruin the whole row. A scale per 64 keeps errors local and costs only 3% extra bytes. 64 also fits a tensor-core operand."
*Follow-up: why not 16?* "More scale bytes and more scale multiplications. I did not sweep this in the final code, so I will not claim 64 is optimal."

**30. Why not int4?**
"int4 halves the bytes again, so batch-1 decode could get faster. But int8 already uses about 60% of the misses the limit allows: 21 of 34. int4 has 16 levels instead of 256. There is no int4 tensor core on these GPUs through Triton, so prefill would need unpacking. It would need something smarter, like fitting the quantization to the data. I did not try it."

**31. Why int8 activations only in prefill?**
"Prefill is limited by arithmetic, so int8 tensor cores help. Decode is limited by reading weights, so int8 activations would add error for little speed. The test gave 97.6%, a fail."

**32. Explain deferred state writes. Is it exact?**
"A step needs only Sᵀk and Sᵀq. I keep the old state, save each rank-one update in a history, and add the history's effect when reading. Every 8th step I write it all back. In exact arithmetic it equals the normal update. In floating point the rounding differs slightly. For batches the stored copy is fp16, with all arithmetic in fp32."
*Follow-up: why 8?* "A longer history saves more writes but costs more arithmetic per read. The history buffer has 16 rows, the minimum size for a Triton dot. The period is 8."

**33. Why does a CUDA graph help? What are the limits?**
"For batches, a decode step is 245 small kernels. Launching each from Python costs a few microseconds. A graph replays them with one call. But shapes and addresses must be fixed, so everything is preallocated, and anything that changes per step, like the position, lives in GPU memory."
*Follow-up: what if decode is called more than max_len − T times?* "It would write past the cache. The interface promises it will not happen. There is no check in my code."

**34. How close is batch-1 decode to its floor?**
"A step reads about 776 MB of weights, so at least 2.8 ms with the states. I measure 3.13 ms, about 88% of the memory limit. With 245 separate kernels it was 3.83 ms, because memory went idle at every kernel boundary."

**35. What happens to memory at batch 64 and length 4096?**
"Prefill is done in groups of at most 16k tokens. On the T4 the stress test peaked at 13.1 GiB of 15. It is tight there, but it fits."

## Correctness and honesty

**36. How do you know it is correct?**
"Every kernel is compared with the reference on tiny, odd and real inputs. The backbone is compared with the base model token by token. I also ran more than 5,000 random-shape kernel rounds with no kernel failure."

**37. How do you know the hidden test will pass?**
"I don't know for certain. On the dev set the 4060 Ti gets 98.77%: 21 misses, and 34 are allowed. A test of the same code on 472,000 WikiText positions gave 98.5%, and three kinds of text gave 98.6 to 98.9%. If the hidden text is much harder than these, it could still fail. An exact version reaches only about 99.2%, because near ties flip with any rounding."
*Follow-up: what would you do to get margin?* "I already choose each int8 scale for the least rounding error, which cut the misses from 30 to 21 at no cost in speed. The next step would be to keep a few sensitive matrices in higher precision, which costs decode speed."

**38. What changes on an H100?**
"Capability 9.0, so it takes the same path as my 4060 Ti: int8, bf16, 32-token chunks and the persistent kernel, with one block per SM. The kernels compile for it, but I have not run them there. Much more bandwidth and many more SMs mean small kernels become limited by launch and start-up cost, so speedups could be lower. Block sizes and warp counts were tuned on a 4060 Ti and need re-tuning. int8 tensor-core behaviour through Triton on Hopper is something I must check."

**39. Did you specialize for the benchmark?**
"No. Only the model's fixed sizes: 16 heads, 128, 6144, width 4. Batch and length are free. Nothing is cached between calls. But the launch settings were tuned by timing the benchmark shapes, which the rules allow."

**40. What are the weaknesses of your work?**
"Accuracy is about half a point above the limit on large tests. Weak gdn_prefill on the T4. One prompt of about 128 tokens gains only 2.9 times. The persistent kernel needs nvcc and falls back without it. Settings tuned on only two GPUs. The int8 path never tested on A100 or H100."

**41. Did you use AI tools?**
"Yes, heavily, to write and tune code. The rules allow and encourage it. I directed the work, ran the measurements on real GPUs, and I can explain the design and the trade-offs." Then offer to walk through gdn_prefill on a whiteboard. *Only claim what is true for you. Practise the whiteboard walk first.*

**42. What here is original?**
"The algorithm is the authors'. My implementation choices are the rewrite on raw inputs with a stored inverse, the fused kernels, the deferred state writes inside the graph, and the backbone. The scheme of the persistent batch-1 kernel is adapted from an MIT-licensed project, which I credit. These use known ideas, and I don't claim they are new research."

**43. Show me a case where your intuition was wrong.**
"I expected fusing the convolution into prefill to help. It was 2–3% slower. I expected my own decode GEMM to beat cuBLAS. It was the same."

### The persistent kernel (expect questions here)

**44. How does one kernel run the whole model?**
"One block per SM. Each block computes its share of the rows of every matrix, layer after layer. Eight warps compute, and a ninth only prefetches the next weights into L2."

**45. How do blocks wait for each other without a barrier?**
"Each activation is a 32-bit word: a step number in the upper half and the bf16 value in the lower half. The reader waits until the number is the expected one. They are written together, so it never sees a new number with an old value."
*Follow-up: why not a normal barrier?* "Everyone would wait for the slowest block after each operation. Here a reader waits only for the words it needs."

**46. Can it deadlock?**
"All blocks must be resident at the same time, so I use one per SM and check that they fit. Every wait also has a two-second timeout. If it fires, that batch returns NaN and the next prefill switches to the Triton decode."

**47. Did you write this kernel yourself?**
"The scheme comes from SamuelReeder's megakernels project, under the MIT licence, and the file header lists what I adapted. The matrix loop, the recurrence with deferred writes, the attention part and the error handling were written for this project." *(See question 41 for the role of AI tools.)*

**48. What if the scoring machine has no nvcc?**
"The model prints a warning and uses the Triton decode. I tested that: it still passes, at 3.83 ms instead of 3.13 ms."

**48b. What if the single kernel is slower on a bigger GPU?**
"At load time I check it and also time both decodes for a few steps, and keep the faster one. I tested this by making the kernel slow on purpose: it switched to Triton and gave the same tokens."

**49. What does the L2 prefetch in the Triton kernels do? Can it break a result?**
"The last programs of a product ask for the start of the next matrix to be loaded into L2, so memory works while small kernels run. It is only a hint and changes no value. I checked that the logits are bit-identical."

**50. How did you choose the int8 scales?**
"For each group of 64 weights I try 31 scales and keep the one with the least squared rounding error. A slightly smaller scale clips one large value but rounds the others more finely."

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
