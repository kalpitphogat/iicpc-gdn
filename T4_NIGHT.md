# T4 night, 28 December 2026 (branch `cloud/t4-night`)

No GPU was available, so **there is no new speed in this file**. The T4 times quoted are from your earlier Kaggle runs. All candidates are off by default.

## Run this in the morning (one Tesla T4)

```
git fetch origin && git checkout cloud/t4-night
./kaggle.sh 'python evaluate.py $SUB --share-weights --out /kaggle/working/before.json; (cd $SUB && python tools/t4_round2.py --apply); python evaluate.py $SUB --share-weights'
grep -E 'R2|x$|PASS|FAIL' results/kaggle-*/output.txt | tail -80
```

1. The first `evaluate.py` measures the fp16 path of main for the first time on a T4 (compare with 4.73x of `submit-v3`).
2. `t4_round2.py` checks each candidate, times it against the current version (lines `R2`), and switches the winners on **in the Kaggle copy only**.
   It was written to take about 10 minutes; that is not measured. After 10 minutes it skips most of what is left.
3. The second `evaluate.py` measures the result with the winners.

To keep the result, copy the three values of the line `R2 RESULT` (`OPT`, `GEMV`, `SPLIT`) into `submission/gdnk_t4.py`, then run the RTX 4060 Ti check once
more and `./make_submission.sh`. If the second run is not better or not PASS, keep the switches off. If the first is worse than 4.73x, `submit-v3` stays the one.

Optional, for memory at the limits (64 x 4096): `./kaggle.sh 'cd $SUB && python tools/stress.py all'`.

## What I found

1. **Triton uses no tensor cores on a T4.** I compiled every kernel for sm_75 with Triton 3.6.0 (the Kaggle version): no tensor-core instruction in any of them;
   on sm_80 and sm_89 the same dots have them. So the fp16 operands in the WY products of main can only save conversions. Only cuBLAS, PyTorch's attention or our
   own CUDA code reach the T4's tensor cores. This fits your earlier T4 probe: `tl.dot` 5.4 TFLOPS in fp16 and 5.5 in bf16, cuBLAS 24 in fp16.
2. **Batch-1 decode is limited by instructions, not by int8-to-float conversion or launches.**
   - The compiled `_gemv_w8` loads **one byte per load instruction** and adds up over the lanes with five shuffles per row and group: 226 instructions per warp
     for 256 weights. For 750 M weights that is about 0.66 G warp instructions. A T4 can issue at most 40 SMs x 4 x 1.59 GHz = 254 G per
     second, so issuing alone needs at least 2.6 ms, as much as reading the memory (about 2.5 ms), and stalls come on top.
   - Conversion: NVIDIA lists 16 int-to-float conversions per clock and SM for compute capability 7.x, so 750 M take at least 0.74 ms, in parallel with the rest. Not the limit.
   - Launches: the 97 products alone, timed one by one on your T4 on 23 December, already took 6.9 ms in the settings of that day. The LM head, one single launch,
     read 254 MB in 1.67 ms (152 GB/s). So most of the time is inside the products.
3. **Products with 1,024 rows are the worst** (57 to 64 GB/s in that same run, against 120 to 150 for the others): too few bytes are being loaded at a time.
4. **Memory:** the private weight copy is freed after `__init__` (checked), so a private copy and `--share-weights` need the same afterwards. The new K, V expansion adds
   about 0.13 GB per prefill group. The peak at 64 x 4096 itself could not be measured.

## Bugs fixed (small commits)

| bug | effect | fix |
|---|---|---|
| `gdn_prefill` with fp16 operands (new on main): the factor 1/\|k\| can reach 1000 and overflow fp16 | **NaN output** if a head's keys are almost zero (about 1e-4) and its values are large (reproduced with 200). Real text did not show it | keys are scaled to unit length first, only with fp16 operands (so `tools/fp16_path.py` on the RTX 4060 Ti tests it too) |
| `experiments/mega/mega_b1.py` looked for the emulator in the wrong folder (also on main) | the CPU check of the persistent kernel did not start | one line |
| `study/check_compile.py` referred to a kernel that no longer exists | the check did not start | updated; it now also covers the fp16 path |

Reviewed without finding a bug: bit layout of the fp16 convolution state (with -0, largest and subnormal values), types between prefill and decode, prompts of up to 32 tokens,
prefill groups, leftover bf16 conversions, tensors in the CUDA graph (by reading only).
**GPUs with compute capability >= 8.0:** the machine code of the changed kernels is identical to main for sm_80 and sm_89; every other change is behind an fp16 test.

## Candidates (switches in `OPT`, `submission/gdnk_t4.py`)

| switch | what it is |
|---|---|
| `scan="ptx"` | gdn_prefill scan on the fp16 tensor cores (`gdnk_t4.cu`). State in registers, two barriers per chunk, next chunks loaded ahead. No spills, 31 KB shared memory |
| `scan="split"` | Triton scan with the state in two halves of the key dimension. No spills with 16 or 32 columns (`SPLIT`); the current one spills |
| `gemv="ptx"` | int8 matrix-vector product with 16-byte loads and integer dot products (`dp2a`): 248 instructions for 4,096 weights instead of 226 for 256 |
| `gemv="words"` | the same idea in Triton: 4-byte loads, about a quarter to a half of the instructions |
| `b1_fp16=((1024, 2048), (1024, 3584))` | batch-1 products with 1,024 rows in fp16 with cuBLAS |
| `gate="fused"` | attention output gate of prefill in one kernel instead of separate passes |

**No nvcc is needed:** `gdnk_t4.ptx` is the compiled form of `gdnk_t4.cu`, and the GPU driver finishes it. If it does not load, the Triton path runs.
If a `ptx` switch wins, both files must be in the submission; `make_submission.sh` already copies them.

Credit: the split state and keeping some products in fp16 are ideas from the public report of `AuraFamerCode/gdn-kernel-challenge`. I read only its README.md and
TECHNICAL_REPORT.md, no code. Drafts for the documents, with credits, are in `study/T4_DOC_DRAFTS.md`.

## Checks that ran (all on a CPU, all passed in the end)

| check | result |
|---|---|
| Byte-compile everything | ok |
| `study/check_interp.py`, `study/check_math.py` | pass, same numbers as before |
| `study/check_compile.py` for sm_75, 80, 89 | 0 failures |
| `experiments/wy_t4_test.py --emu`, `gemv_wide_test.py --emu`, `t4_prefill.py --cpu` | pass |
| `experiments/mega/cpu_check.py`, all parts except `full` | pass |
| `gdnk_t4.cu` compiled with nvcc 13.2.86, PTX accepted by the ptxas of CUDA 12.8 for sm_75 | ok, no spills |
| `experiments/t4_cand/cpu_check.py scan` (new; kernel source in an emulator) | 9 cases within limits, worst o error 1.7e-3 (limit 1.5e-2); 6 random schedules bitwise equal |
| `... faults` | 7 of 7 planted bugs noticed |
| `... gemv` | all three kernels within 2.4e-4 of fp64 |
| `... triton` | main's scan, split scan, gate (bit-equal), fp16 convolutions: pass |
| `... model1a` to `model3c` (whole fp16 Backbone, 2 layers, random weights, against the kit's model in fp32) | 9 of 9 pass, top-1 equal at every position |
| `tools/t4_round2.py --dry` | runs through, also with a candidate that fails |

## Not checked

- **Any run on a GPU, and every speed.** A candidate may well be slower than the current version.
- **The real weights:** huggingface.co is blocked in this environment, so there is no top-1 on real text. `t4_round2.py` does the 1,712-position check for the winners.
- Operand layouts of the tensor-core instructions are from my knowledge of NVIDIA's PTX manual; the emulator uses the same assumption. If they were wrong, `t4_round2.py` prints `WRONG` and skips that kernel.
- Loading the PTX with Kaggle's driver, launching it inside a CUDA graph, and how fast `dp2a` is on a T4 (no public figure found).
- docs.nvidia.com and arxiv.org are blocked too. The conversion rate is from a web search summary of the
  [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.2.2/cuda-c-programming-guide/index.html), "Throughput of Native Arithmetic Instructions"; I could not open the table. Please check it before quoting it.
- The Kaggle command itself.
