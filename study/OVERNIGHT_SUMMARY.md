# Overnight summary

Branch `cloud/overnight` (pushed). `main`, the tags and the submission code are unchanged.

## Done
| file | what |
|---|---|
| `study/STUDY_GUIDE.md` | the design and code of `submit-v2`, from zero, with a 2×2 worked example and by-hand floors |
| `study/INTERVIEW_QA.md` | 44 questions with spoken answers, and a two-day plan |
| `study/CODE_REVIEW.md` | serious risks, unsupported claims in the PDFs, smaller bugs and stale comments |
| `submission/experiments/` | two drafts, off by default: a T4 tensor-core scan for gdn_prefill (CUDA), a wide-load int8 GEMV for batch-1 decode |

## Checked (CPU only, no GPU, no model)
- `study/check_math.py`: the raw-input prefill and deferred-write formulas in fp64 match the recurrence (about 5e-16).
- `study/check_interp.py`: the real `submit-v2` kernels in Triton's interpreter match `reference.py` on small shapes, up to
  bf16 rounding. gdn_prefill was run with fp32 dot operands (the interpreter's bf16 dot is broken).
- `study/check_compile.py`: the Triton kernels compile for sm_75/80/89/90 (no failures; the int8 GEMM is left out on sm_75).
- Drafts: the CUDA source compiles for sm_75 and passes the gdn_prefill tolerances when emulated on CPU threads.

## Untested
All new kernel code on a GPU: speed and real correctness. No speed gain has been measured. `evaluate.py` was not run.

## Three most important findings
1. **Accuracy margin is 4 positions** on the 4060 Ti (98.25%, limit 98%). The 1.25 M-position test behind "98.4%" ran
   before the int8 scales changed to fp16.
2. **A package built from `main` will not import:** `main`'s backbone imports `gdnk_b1.py`, which `make_submission.sh`
   does not copy. Build from `submit-v2`.
3. **Two PDF claims are wrong or incomplete:** conv1d_decode at B = 32 is not launch-bound (18.4 µs, not about 4 µs); the
   backbone's "64 × 4096 peaks at 7.4 GiB" does not hold on the T4 (12.65–13.7 GiB). The rules say the code review compares
   claims with code. Fix the text before submitting.

## Please check yourself
- The **NaN story**: the repo records the NaN (`results/20261219-150159-eval.json`) but not its cause. "Repeated squaring"
  comes from the task text; my explanation of why it fails is a reconstruction. Confirm it before telling it.
- The attention head sizes used in the byte count (8, 2, 256) are not in the repo.

## Try first on a GPU
1. `git checkout submit-v2`, build, and run `evaluate.py` on `dist/submission` itself.
2. Accuracy of the final code on several large text sets (`tools/quant_study.py ... real`).
3. 4060 Ti: `python experiments/gemv_wide_test.py 900` (cheap; answers the latency question).
4. T4: `python experiments/wy_t4_test.py`, then compare with `tools/recur_test.py` from `main`; keep at most one.
