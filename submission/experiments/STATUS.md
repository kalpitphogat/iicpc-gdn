# Status, 27 December 2026: persistent decode kernel and T4 prefill

**Nothing here has run on a GPU, and there are no timings.** `submit-v2` stays the version to submit until stages 1 to 4 below pass.

## Run first in the morning (each about a minute; stop at the first FAIL)
```
git fetch origin cloud/megakernel && git checkout cloud/megakernel
ssh user7 '~/kalpit/gdn_env/bin/python -m pip install --target ~/kalpit/nvcc13 nvidia-cuda-nvcc==13.2.86 nvidia-cuda-crt==13.2.86 nvidia-nvvm==13.2.86 nvidia-cuda-runtime==13.2.86 nvidia-cuda-cccl'
./gdn.sh py experiments/mega/gpu_test.py 1     # timeout path first, then streaming with and without barriers
./gdn.sh py experiments/mega/gpu_test.py 2     # single layers against the current kernels
./gdn.sh py experiments/mega/gpu_test.py 3     # 40 steps against the current logits, launched and in CUDA graphs
./gdn.sh py experiments/mega/gpu_test.py 4     # time against the current decode, settings, profile per stage
```
The pip line supplies the missing nvcc in its own folder (283 MB) and leaves `gdn_env` alone; it needs a driver for CUDA 13. If a launch returns an error in
stage 1 or 3, retry with `GDNK_COOP=0` in front (plain instead of cooperative launch). T4: `experiments/t4_prefill/t4_prefill.py`, where nvcc must match the driver.

## Done
| part | files |
|---|---|
| Decode step in one launch: 24 layers and LM head, one block per SM, no grid barriers, every wait with a timeout | `mega/mega_b1.cu`, `mega/mega_b1.py`, `mega/DESIGN.md` |
| Staged GPU tests; `--dry` runs the script on the emulator | `mega/gpu_test.py` |
| CPU check: the kernel source on an emulator, and a plain PyTorch model of the stages | `mega/cpu_check.py`, `host_emu.h`, `emu.cpp` |
| gdn_prefill scan for the T4 with operation count | `t4_prefill/` |

The reference (SamuelReeder/megakernels, MIT) was reachable; what was adapted, and its licence, are in the header of `mega_b1.cu`.

## Checked, and how (CPU only, random weights that int8 and bf16 both hold exactly)
- **Compiled** with nvcc 13.2.86 (PyPI) for sm_80, sm_89, sm_90 without warnings. 168 registers; 43,664 bytes of shared memory; spills (stores / loads): 20 / 20,
  48 / 112, 144 / 364 bytes. The T4 scan for sm_75: 255 registers, no spills, 18,688 bytes.
- **One layer of each kind, emulated, against the plain stages:** GDN and attention agree in every bf16 value. The flush step differs in a few last bits, which then spread.
- **18 steps, 3 layers, against `kit/gdnbench/model.py`:** logits within 0.8%, top-1 equal in 17 of 18; the plain stages also get 17.
- **24 layers, full vocabulary, one normal and one flush step:** within 1.1% of the plain stages, same top-1.
- **1 to 40 blocks, random schedules:** bitwise equal logits and states. Eleven bugs planted on purpose were all caught, after two rounds of tightening the checks.
- **Failure path, emulated:** a missing word, a block that is not resident and a bad position all end with an error flag and NaN logits, without a hang.
- **T4 scan, emulated:** within 6e-5 (o) and 2e-6 (S) of the reference, up to 700 tokens. Its first stage was a PyTorch copy.

## Not tested
Any GPU run; all speeds; CUDA graph capture; the cooperative launch; `cp.async` and `prefetch.L2`; memory ordering between blocks; the current Triton kernels
against this one (only my PyTorch model of them); the real weights; top-1 on the test set.

## Known risks
- **The gain is an estimate:** 3.1 to 3.2 ms against 3.83 ms, about 5.3x end-to-end (DESIGN.md). It depends on the prefetch keeping DRAM busy; stage 1 shows that at once.
- An error is only seen when `check()` is called or the logits are NaN. There is no automatic return to the current decode yet.
- The scoring machine may have no nvcc, so a submission needs the current path as a fallback. `mega_b1.py` is not connected to `solution.py`.
- The T4 estimate (3 to 4 ms against 7.0 ms) assumes about 1 ms for the first stage, which was never timed alone.
