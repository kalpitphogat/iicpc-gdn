// The kernel source on the CPU emulator (see host_emu.h). Built by mega_b1.py: load_emulator().
#define MEGA_HOST
#include "../../gdnk_mega.cu"
extern "C" int mega_sizeof_params() { return (int)sizeof(Params); }
extern "C" int emu_launch(const Params* P, int grid, int seed, int sync) {
  return emu::run(grid, (u64)seed + 1, [=]() {
    emu::Block& b = emu::blocks[emu::cur->block];
    if (sync < 0) step_body(*P, *b.smem, b.sink); else stream_body(*P, *b.smem, b.sink, sync);
  });
}
extern "C" void emu_late(int on) { emu::late = on; }                       // one block is not resident until the others are gone
