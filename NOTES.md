# IICPC Winter AI Hackathon 2026: GPU track (Gated DeltaNet Kernel Challenge)

## How to run (code never stays on user7)
- `./gdn.sh eval --quick --share-weights`: full check (kernels and end-to-end); the score goes to `results/*.json`
- `./gdn.sh eval --kernels-only --quick --share-weights --slots gdn_prefill`: one kernel only
- `./gdn.sh py tools/<script>.py`: run a dev script from `submission/tools/` on user7
- The submission is streamed over SSH into `/dev/shm` on user7, with all caches there, and wiped on exit.
- The public kit is at `~/kalpit/gdn_kit`, the model at `~/kalpit/models/Qwen3.5-0.8B`, and the env at `~/kalpit/gdn_env`.
- user7's GPU (RTX 4060 Ti 16 GB) is shared: timings are noisy, so use `--share-weights`.

## Status (2026-12-19, full run on an idle 4060 Ti)
| part | result |
|---|---|
| conv1d_prefill | 26.4x (85% of the memory-bandwidth floor) |
| gated_rmsnorm | 7.4x (near the floor at large N) |
| gdn_prefill | 6.5x (on par with fla's speed and more accurate: o error 3.5e-3 vs fla 4.3e-3) |
| gdn_decode | 5.2x (near the floor at B=32/256) |
| conv1d_decode | 4.4x (launch-bound at 4 us) |
| end-to-end | 2.82x: prefill 3.4-3.5x, decode 1.9x (B=1) / 2.8x (B=32); top-1 98.95%, KL 7.9e-4 |

## Decisions and experiments
- Backbone prefill uses fp32 intermediates: top-1 99.1% vs 98.7% with bf16 (the slot kernel uses bf16; its tolerances pass 4x).
- int8 weight-only quantization was rejected: layers 97.96% top-1 (fail), LM head only 98.42% (too thin a margin).
- Decode B=1 is at about 90% of the weight-read floor (1.6 GB per step); prefill is mostly cuBLAS GEMMs (near peak).

## Files
- `submission/gdnk_kernels.py`: the five Triton kernels, plus strided variants used by the backbone
- `submission/gdnk_backbone.py`: merged GEMMs, fused add+RMSNorm, silu*mul, attention prep and decode kernels, CUDA-graph decode
- `submission/solution.py`: the entry point
- `submission/tools/`: dev scripts (profiling, fla comparison). **Remove before the final submission.**

## Next steps (by expected gain)
1. Done: gdn_prefill split into state and output passes (the same split as fla; credit fla in the PDF).
2. Rejected: int8 decode weights (top-1).
3. Done: gdn_decode tuned.
4. Prefill: fuse conv/silu into GEMM epilogues (small gains, since GEMMs dominate).
5. Write the one-page PDFs (docs/<kernel>.pdf and docs/backbone.pdf) and the presentation; ask at the meet which GPU is used for scoring.
