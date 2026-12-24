# IICPC Winter AI Hackathon 2026: GPU track (Gated DeltaNet Kernel Challenge)

## How to run (code never stays on user7)
- `./gdn.sh eval --quick --share-weights`: full check (kernels and end-to-end); the score goes to `results/*.json`
- `./gdn.sh eval --kernels-only --quick --share-weights --slots gdn_prefill`: one kernel only
- `./gdn.sh py tools/<script>.py`: run a dev script from `submission/tools/` on user7
- The submission is streamed over SSH into `/dev/shm` on user7, with all caches there, and wiped on exit.
- The public kit is at `~/kalpit/gdn_kit`, the model at `~/kalpit/models/Qwen3.5-0.8B`, and the env at `~/kalpit/gdn_env`.
- user7's GPU (RTX 4060 Ti 16 GB) is shared: timings are noisy, so use `--share-weights`.

## Current version (2026-12-24)
- All documents take their numbers from `results/final_u7.json` and `results/final_t4.json` (`docs_src/fill.py`, run by `make_submission.sh`).
  They hold the overnight results of the build just before the last tuning; replace them with `final_*.idle-GPU.json`
  (`./night/night.sh collect`) and the T4 `score.json` (`./kaggle.sh fetch`), then rebuild.
- `gdnk_prefill.py`: gdn_prefill in two kernels on the raw inputs (20x). `gdnk_quant.py`: int8 products, groups of 64, fp16 scales.
  `gdnk_lazy.py`: recurrent state written back every 8th decode step.
- Idle RTX 4060 Ti: 4.82 / 4.83 / 4.86x before tuning, 5.08x with the tuned settings.
- Accuracy: 98.44% top-1 over 1.25 M random-shape WikiText positions; organizers' text 98.5%, WikiText 98.5%, code 98.9% (34k each).
- The fuzz test's 39 out-of-memory messages on user7 came from our own 40% memory cap; the T4 run had none.

## Status of `safe-v1` (2026-12-20, full official runs)
| part | RTX 4060 Ti (user7) | Tesla T4 (Kaggle) |
|---|---|---|
| conv1d_prefill | 26.4x | 24.9x |
| gated_rmsnorm | 7.4x | 8.4x |
| gdn_prefill | 7.4x | 2.0x |
| gdn_decode | 5.2x | 5.1x |
| conv1d_decode | 4.4x | 6.2x |
| end-to-end | **3.00x** (top-1 98.8%) | **4.21x** (top-1 99.5%) |

The scoring GPU is reportedly a **T4** (from a competitor's public notes; not yet confirmed). T4-specific handling:
fp16 GEMMs and attention on compute capability < 8.0 (cuBLAS bf16 2.4 vs fp16 24 TFLOPS on a T4), per-GPU prefill
launch settings (8 warps on the T4), k k^T / q k^T of stage 1 and all of stage 3 of gdn_prefill on cuBLAS fp16 (T4 only;
a cuBLAS state-pass loop was slower than the tuned Triton one), and stage 1 of gdn_prefill in 4 head-dim slices (18 KB of shared memory; the T4
allows 64 KB). Run on a T4 with `./kaggle.sh '<command>'` (a private Kaggle kernel; the token is in ~/.kaggle/access_token).

## Decisions and experiments
- Backbone prefill keeps only u, w in fp32; states, qd, kd and attn are bf16 (top-1 98.9%). All-bf16 gives 98.7%. The slot kernel is all-bf16 (its tolerances pass 4x).
- cuBLAS GEMMs run at 44-46 TFLOPS (the 4060 Ti's bf16 peak); the GEMM layout makes no difference. Decode GEMVs inside the graph run at about 290 GB/s (the memory floor).
- gdn_prefill launch settings were swept: the current ones are within 1% of the best.
- A Triton skinny GEMM for decode (M <= 64) was rejected: inside the CUDA graph it is the same speed as cuBLAS (0.99x at B=1, 1.005x at B=32), so cuBLAS is kept, since it is better tuned for other GPUs.
- Fusing the causal conv into gdn_prefill's first stage was rejected: 0.97-0.98x (slower; the 4 shifted loads per element cost more than the saved round trip) and slightly different logits.
- int8 weight-only quantization was rejected: layers 97.96% top-1 (fail), LM head only 98.42% (too thin a margin).
- Decode B=1 is at about 90% of the weight-read floor (1.6 GB per step); prefill is mostly cuBLAS GEMMs (near peak).

## Files
- `submission/gdnk_kernels.py`: the five Triton kernels, plus strided variants used by the backbone
- `submission/gdnk_backbone.py`: merged GEMMs, fused add+RMSNorm, silu*mul, attention prep and decode kernels, CUDA-graph decode
- `submission/solution.py`: the entry point
- `submission/tools/`: dev scripts (profiling, fla comparison). **Remove before the final submission.**

## Final submission (built by `./make_submission.sh`)
- `dist/submission/`: `solution.py`, `gdnk_kernels.py`, `gdnk_backbone.py`, and `docs/<kernel>.pdf` (5) plus `docs/backbone.pdf`. All are one page; dev tools are excluded. `dist/submission.zip` is the same as a zip.
- `presentation/presentation.pdf`: the 9-slide final presentation. Sources are in `docs_src/*.html` (rendered with headless Chrome).
- Verified 2026-12-19: the packaged copy passes the full evaluate.py (e2e 2.94x, top-1 98.89%, all kernels correct).
- Stress-tested at the limits against the base model: 1-token prompt + 256 decode steps, T = 63/64/65, B = 64 x T = 1/1024/4096
  (64 x 4096 peaks at 7.6 GiB with grouped prefill). No extra libraries, so no requirements.txt is needed.

## Checklist (problem statement, section 7 and the rules)
- [x] solution.py with all five kernels and the Backbone; all correctness checks pass
- [x] a one-page PDF per optimized kernel and docs/backbone.pdf (each says what is our own and what is credited)
- [x] the final presentation (presentation/presentation.pdf)
- [x] rules: no global flags or stream misuse, no result caching, no input detection; code stays in the submission directory
- [ ] when the organizers publish the scoring GPU and timing document: re-run `./gdn.sh eval` there if possible, then update
      the numbers in docs_src and rebuild (the PDFs quote RTX 4060 Ti numbers)
- [ ] submit dist/submission (and the presentation) through the organizers' portal before the deadline

## Possible further work (small expected gains on the 4060 Ti)
- (Tried) conv fused into the gdn_prefill preparation kernel: slower. A silu*mul custom down-GEMM was not tried (cuBLAS is at peak).
- Re-tune block sizes on the scoring GPU (H100/A100 have different SM counts and bandwidth).
