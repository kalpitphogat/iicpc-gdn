# Handoff, 27 December 2026 (night)

## State
- **`submit-v2` (tag) is the version to submit.** 5.08x end-to-end on an RTX 4060 Ti, 4.82x on a T4, all checks pass. Do not change it.
- No submission link, exact deadline, scoring GPU or scoring formula had been published by 26 December. The invitation says the
  hackathon ends on 30 December. Rules: individual entry, private repo until the deadline, README, credits, own work.
- Best credible public results of other teams: 5.47x (RTX 4050) and 5.29x (T4, quick run, gdn_prefill 3.8x). Their code is
  off limits (sharing solutions is forbidden); only their published numbers were compared.

## Where we lose time
- **Batch-1 decode, Ampere and newer: 3.83 ms per step** on the RTX 4060 Ti (288 GB/s). A step reads about 790 MB of int8 weights
  and scales, so the floor is about 2.75 ms: we are at about 71%. 245 kernels per step; each boundary drains and refills the GPU.
- **gdn_prefill on a T4: 2.8x.**

## Experiments, off by default
- `submission/gdnk_b1.py`, flag `MERGED_B1` in `gdnk_backbone.py`: merged batch-1 kernels in Triton. Correct. Idle RTX 4060 Ti:
  mode "gdn" 0.95x, mode "norm" 1.029x after tuning with `CFG["proj"] = (8, 4, 1)`; mode "all" is being tuned overnight.
- `submission/gdnk_recur.py`: register-resident gdn_prefill for old GPUs. Correct (error 4.5e-5). Best on the 4060 Ti: 3.3 ms at 1x4096
  against 0.64 ms for the chunked one, as expected. Its T4 timing is running on Kaggle.
- `submission/tools/mega_probe.cu/.py`: a probe that has not run yet (nvcc was not found at /usr/local/cuda-13.0/bin/nvcc on user7).

## Main idea to pursue: one persistent CUDA kernel for the batch-1 decode step
- Reference design, not a contest entry, MIT licence: github.com/SamuelReeder/megakernels, directory `qwen3.5-0.8b` (README, `docs/`,
  `csrc/megakernel.cu`). Its int8 version reaches 88% of real bandwidth on an RTX 5080. Reuse is allowed by contest rule 1 with credit.
- At 88% we would need about 3.1 ms per step: batch-1 decode from about 3.05x to about 3.8x, end-to-end from 5.08x to about 5.35x.
- Needs `nvcc`; the kit supports `.cu` files through `gdnbench.cuda.load_cuda`. If compiling fails, fall back to the Triton path.
- Must hold: sm_80+ (no TMA), never assume more co-resident blocks than fit, a timeout in every grid barrier (a hung GPU would hurt
  other users), the same logits as the current decode up to rounding, and the deferred state write every 8th step.

## Unattended jobs (results need the laptop)
- user7: `./night/night.sh collect`. Kaggle T4: `./kaggle.sh fetch`. Branch `cloud/overnight`: study guide, Q&A, code review.

## Working rules
- Commit only as Kalpit <kalpit.phogat@iiitb.ac.in>, with no AI or co-author lines. Keep everything private. No personal names
  other than Kalpit in files. Never leave solution code on shared machines. Report only what was measured.
