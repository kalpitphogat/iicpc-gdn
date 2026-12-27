# Drafts for the documents: the fp16 path on a T4

Nothing here is in `docs_src` yet. `@T4@` marks a number that must come from a T4 run. Use only the variants whose switch is on in the final version
(`OPT` in `gdnk_t4.py`): the one-pagers may describe only the final version, not candidates or tries. Each block replaces the text named above it, so
the pages stay at one page; render and check with `make_submission.sh` (it reports the page count).

## docs_src/backbone.html

**Always (fp16 path).** Replace the bullet "GPUs without bf16 tensor cores (T4)" with:

```html
<li><b>GPUs without bf16 tensor cores (T4):</b> all activations, convolution states and the KV cache are fp16, so nothing is converted between kernels. Prefill and batched decode multiply fp16 weights with cuBLAS; batch-1 decode uses int8. Prefill attention repeats K and V for the query heads that share them, so that PyTorch can use its memory-efficient kernel.</li>
```

**If `gemv` is "ptx".** Add at the end of the same bullet:

```html
Its int8 products read 16 weights per load and multiply them with 16-bit integers (<code>dp2a</code>), without converting each weight to float.
```

**If `gemv` is "words".** Add instead:

```html
Its int8 products read four weights per 32-bit word and multiply them with 16-bit integers (<code>dp2a</code>), without converting each weight to float.
```

**If `b1_fp16` is set.** Add: `The products with only 1,024 rows stay in fp16 there.`

**If `gate` is "fused".** In "Fused kernels", replace "Prefill attention is PyTorch SDPA." with:
`Prefill attention is PyTorch SDPA; on the T4 its output gate is one more fused kernel.`

**"What limits it now".** Add: `On the T4, batch-1 decode takes @T4@ ms per step; reading its int8 weights at the nominal 320 GB/s would take about 2.5 ms.`

**"Correctness".** The 58,000-position T4 figure (99.2%) is from the older bf16 path. Replace it with a new measurement, `@T4@`, or remove it.
The 13.7 GiB peak on the T4 is also from the older path: `@T4@`.

**"Existing code used"** (credit; add always):

```html
Expanding K and V for the memory-efficient attention, and fp16 activations throughout on a T4, follow the public technical report of AuraFamerCode/gdn-kernel-challenge; the code is ours.
```

Before using that sentence, Kalpit should confirm that this is where the two ideas came from. If `b1_fp16` is set, add "and keeping some batch-1 products in fp16".

## docs_src/gdn_prefill.html

**If `scan` is "ptx".** Replace the third bullet of "How the work is divided" with:

```html
<li>Chunks have 32 tokens. <b>On a T4</b> they have 16, and the scan is a CUDA C++ kernel: Triton's dots compile to ordinary fp32 instructions there, so we issue the fp16 tensor-core instructions ourselves. One block of 4 warps owns 32 value columns of a head. The state stays in registers as the fp32 accumulators of its own update; shared memory holds an fp16 copy as operand. A chunk needs two barriers, and the inputs of the next two chunks are loaded ahead. It ships as PTX, so no <code>nvcc</code> is needed.</li>
```

In "Data movement and precision", add: `On the T4 the operands are fp16; k is scaled to unit length first, so that no factor can overflow.`

In "What limits it now", replace the last sentence with: `On a T4 the scan takes @T4@ of @T4@ ms at 1 &times; 4096.`

**If `scan` is "split".** Replace the third bullet with:

```html
<li>Chunks have 32 tokens (16 on GPUs older than Ampere). There the scan keeps its state in two halves of the key dimension, which avoids register spills.</li>
```

and add to "Existing work used": `Splitting the state into two key halves on older GPUs follows the public technical report of AuraFamerCode/gdn-kernel-challenge; the code is ours.`
Keep the sentence "On a T4, Triton's dots run on the ordinary fp32 units"; it is confirmed by the compiled code.

**If `scan` stays "triton".** Only add the sentence about fp16 operands and unit k.

**"Existing work used", if "ptx".** Replace "both kernels are our own Triton code" with `the kernels are our own code (Triton, and CUDA C++ for the T4 scan)`.

## docs_src/presentation.html

**Line "T4: no bf16 tensor cores ..."**, replace with:

```html
<li><b>T4:</b> no bf16 tensor cores, so all activations are fp16 there, and batch-1 decode uses int8 weights.</li>
```

**One new slide or a bullet on an existing one, if "ptx" is used for either kernel:**

```html
<li><b>Read the machine code:</b> on a T4, Triton's <code>dot</code> contained no tensor-core instruction, and its int8 product loaded one byte at a time. Two small CUDA C++ kernels fix that: gdn_prefill {{k:t:gdn_prefill}}, batch-1 decode {{e2ems:t:2}} ms per step.</li>
```

(These two fields are filled from `results/final_t4.json`, so that file must be the new T4 run.)

**Credits slide:** add `Ideas from the public technical report of AuraFamerCode/gdn-kernel-challenge: fp16 throughout on a T4, expanded K and V.` Add `state in two key halves` if "split" is used.

**Large samples bullet:** the 99.2% on 58,000 T4 positions is from the older path: `@T4@`.
