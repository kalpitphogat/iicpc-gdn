# Gated DeltaNet kernels and backbone for Qwen3.5-0.8B

Kalpit · IICPC Winter AI Hackathon 2026 · GPU Inference Optimisation track

Five Triton kernels for the Gated DeltaNet slots, and a backbone with int8 weights that runs a batch-1 decode step as one
persistent CUDA kernel.

## Requirements
- Linux with an NVIDIA GPU. Tested on an RTX 4060 Ti and a Tesla T4.
- PyTorch with CUDA and Triton (tested: 2.11 with 3.6 on the RTX 4060 Ti, 2.14 with 3.8 on the T4; Triton comes with PyTorch), `safetensors`, `huggingface_hub`.
- `nvcc` for the batch-1 decode kernel (compute capability 8.0 and newer), found as the handout does: `GDN_NVCC`, `PATH`, or
  `/usr/local/cuda/bin`. It is compiled on first use. **Without `nvcc` everything still runs**, with a slower Triton decode at batch 1
  and a warning. Tested with nvcc 13.2; it must match the driver.
- All other kernels are built by Triton on first use. The CUDA kernels for the Tesla T4 ship compiled as PTX and need no `nvcc`.

## Run
From a clean checkout:
```
cd kit                                   # the evaluator from the organizers' handout, unmodified
pip install -r requirements.txt
hf download Qwen/Qwen3.5-0.8B            # or set GDN_MODEL_PATH to a local copy
python evaluate.py ../submission         # full check; writes ../submission/score.json
```
Add `--quick` for a faster run, or `--share-weights` on GPUs with little memory.

## Layout
| path | contents |
|---|---|
| `technical_document.pdf`, `technical_document.tex` | **start here:** two-page technical document and its LaTeX source |
| `submission/solution.py` | entry point: the five kernels and `Backbone` |
| `submission/gdnk_kernels.py`, `gdnk_prefill.py` | the five slot kernels, with strided variants for the backbone |
| `submission/gdnk_backbone.py`, `gdnk_quant.py`, `gdnk_lazy.py` | the backbone: model, int8 products, deferred state writes |
| `submission/gdnk_mega.cu`, `gdnk_mega.py` | batch-1 decode in one persistent CUDA kernel, and its launcher |
| `submission/gdnk_t4.cu`, `gdnk_t4.ptx`, `gdnk_t4.py` | CUDA kernels for the Tesla T4 (source and PTX), and their launcher |
| `submission/docs/` | one-page description of each kernel and of the backbone |
| `presentation/presentation.pdf` | final presentation |
| `kit/` | the organizers' evaluator, baseline and development data |

## Results (organizers' `evaluate.py`, full run)
| | RTX 4060 Ti | Tesla T4 |
|---|---|---|
| conv1d_prefill | {{k:u:conv1d_prefill}} | {{k:t:conv1d_prefill}} |
| conv1d_decode | {{k:u:conv1d_decode}} | {{k:t:conv1d_decode}} |
| gdn_prefill | {{k:u:gdn_prefill}} | {{k:t:gdn_prefill}} |
| gdn_decode | {{k:u:gdn_decode}} | {{k:t:gdn_decode}} |
| gated_rmsnorm | {{k:u:gated_rmsnorm}} | {{k:t:gated_rmsnorm}} |
| end-to-end | {{E:u}} | {{E:t}} |
| top-1 agreement (limit 98%) | {{top1:u}} | {{top1:t}} |
