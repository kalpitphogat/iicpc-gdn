# IICPC Winter AI Hackathon 2026: GPU track (Gated DeltaNet Kernel Challenge)

## How to run (code never stays on user7)
- `./gdn.sh eval --quick --share-weights`: full check (kernels and end-to-end); the score goes to `results/*.json`
- `./gdn.sh eval --kernels-only --quick --share-weights --slots gdn_prefill`: one kernel only
- `./gdn.sh py tools/<script>.py`: run a dev script from `submission/tools/` on user7
- The submission is streamed over SSH into `/dev/shm` on user7, with all caches there, and wiped on exit.
- The public kit is at `~/kalpit/gdn_kit`, the model at `~/kalpit/models/Qwen3.5-0.8B`, and the env at `~/kalpit/gdn_env`.
- user7's GPU (RTX 4060 Ti 16 GB) is shared: timings are noisy, so use `--share-weights`.

## Status (2026-12-19, quick runs on a shared 4060 Ti)
| part | result |
|---|---|
| conv1d_prefill | 28x |
| gated_rmsnorm | 8-10x |
| gdn_decode | 7x |
| gdn_prefill | 6-7x (my error 3.1e-3, fla 4.3e-3; limit 1.5e-2) |
| conv1d_decode | 4.5x |
| end-to-end | 2.66x, top-1 99.1% (limit 98%), KL 7.9e-4 (limit 1e-2) |

## Files
- `submission/gdnk_kernels.py`: the five Triton kernels, plus strided variants used by the backbone
- `submission/gdnk_backbone.py`: merged GEMMs, fused add+RMSNorm, silu*mul, attention prep and decode kernels, CUDA-graph decode
- `submission/solution.py`: the entry point
- `submission/tools/`: dev scripts (profiling, fla comparison). **Remove before the final submission.**

## Next steps (by expected gain)
1. gdn_prefill: split the scan into a sequential state pass and a parallel-over-chunks output pass, and use bf16
   intermediates. fla does this and is 2x faster at B=1 T=16384 (credit fla in docs/gdn_prefill.pdf).
2. Decode: int8 weight-only GEMV for the layers and the LM head. Decode is bound by weight reads (1.6 GB per step).
   Check that top-1 stays at least 98% and KL stays at most 1e-2.
3. gdn_decode at large B: tune the block size and warps (B=256 is at 3.9x; the memory floor is about 2x faster).
4. Prefill: fuse silu*mul into the down GEMM input; fuse conv into the projection epilogue.
5. Write the one-page PDFs (docs/<kernel>.pdf and docs/backbone.pdf) and the presentation; ask at the meet which GPU is used for scoring.
