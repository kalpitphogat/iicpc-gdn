// Runs wy_scan_t4.cu on 128 CPU threads, one program after another. Same arguments as wy_scan_launch.
#include <thread>
#include <vector>
#define GDN_EMU
#include "../wy_scan_t4.cu"
extern "C" int wy_scan_launch(const void* qkv, const void* Tinv, const void* attn, const void* f, const void* cd, void* o,
                              void* state, int B, int T, int NC, void*) {
    std::vector<std::thread> ts;
    for (int tid = 0; tid < wy::THREADS; ++tid)
        ts.emplace_back([=] {
            threadIdx = {tid, 0, 0};
            for (int bh = 0; bh < B * wy::H; ++bh)
                for (int pv = 0; pv < wy::D / wy::BV; ++pv) {
                    blockIdx = {pv, bh, 0};
                    wy::scan_kernel((const __nv_bfloat16*)qkv, (const __half*)Tinv, (const __half*)attn, (const float*)f,
                                    (const float*)cd, (__nv_bfloat16*)o, (float*)state, T, NC);
                    __syncthreads();
                }
        });
    for (auto& t : ts) t.join();
    return 0;
}
