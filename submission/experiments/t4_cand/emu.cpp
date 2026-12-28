// The kernels of gdnk_t4.cu as CPU functions: g++ -O2 -std=c++17 -shared -fPIC -DT4_EMU -I<this folder> emu.cpp
#include "../../gdnk_t4.cu"
extern "C" const char* emu_scan(const u16* q, const u16* T_, const u16* A, const float* F, const float* Cd, u16* o, void* S, int B, int T, int NCH, int shalf, int bf, int seed) {
  static Scan m;
  emu::rng = seed * 2654435761ull + 88172645463325252ull;
  for (int y = 0; y < B * H; y++) for (int x = 0; x < D / BV; x++) {
    for (size_t i = 0; i < sizeof m / 4; i++) ((u32*)&m)[i] = emu::rnd() * 2654435761u;
    const char* e = emu::run(128, x, y, [&] { bf ? scan_body<true>(q, T_, A, F, Cd, o, S, T, NCH, shalf, m) : scan_body<false>(q, T_, A, F, Cd, o, S, T, NCH, shalf, m); });
    if (e) return e;
  }
  return nullptr;
}
extern "C" const char* emu_gemv(const u16* x, const uint4* W, const u16* sw, u16* y, int N, int K, float SM) {
  for (int b = 0; b < N / 8; b++) if (const char* e = emu::run(32, b, 0, [&] { gemv_body(x, W, sw, y, K, SM); })) return e;
  return nullptr;
}
extern "C" const char* emu_prep(const u16* q, const u16* a, const u16* b, const float* A, const float* dt, u16* T_, u16* At, float* F, float* Cd, int NB, int T, int NCH, int AS, int bf, int seed) {
  static Prep m;
  emu::rng = seed * 2654435761ull + 88172645463325252ull;
  for (int y = 0; y < NB; y++) for (int x = 0; x < NCH; x++) {
    for (size_t i = 0; i < sizeof m / 4; i++) ((u32*)&m)[i] = emu::rnd() * 2654435761u;
    const char* e = emu::run(64, x, y, [&] { bf ? prep_body<true>(q, a, b, A, dt, T_, At, F, Cd, T, NCH, AS, m) : prep_body<false>(q, a, b, A, dt, T_, At, F, Cd, T, NCH, AS, m); });
    if (e) return e;
  }
  return nullptr;
}
