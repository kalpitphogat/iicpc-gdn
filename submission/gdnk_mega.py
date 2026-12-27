"""Batch-1 decode as one persistent CUDA kernel (gdnk_mega.cu), for compute capability >= 8.0.

    m = create(backbone)       # None if it cannot be used here: the backbone then keeps its Triton decode
    logits = m.step(st, flush) # st: the backbone's _State with B == 1; same contract as Backbone._decode_step

step() launches on the current stream and can be recorded in a CUDA graph. The kernel advances st.pos and st.n itself.
If a wait inside the kernel times out, the logits are NaN and later launches return at once, until reset().
"""
import copy
import ctypes
import os
import warnings

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HID, INTER, GDN_ROWS, ATT_ROWS, NLMAX, PSTRIDE = 1024, 3584, 8224, 5120, 24, 258
P, I = ctypes.c_void_p, ctypes.c_int


class CLayer(ctypes.Structure):
    _fields_ = [(k, P) for k in ("pw", "ow", "gw", "dw", "ps", "os", "gs", "ds", "in_w", "post_w")] + [("m", P * 9)]


class CParams(ctypes.Structure):
    _fields_ = ([("L", CLayer * NLMAX)]
                + [(k, P) for k in ("embed", "head_w", "head_s", "final_w", "invf", "hl", "projl", "corel", "attnl", "actl",
                                    "part", "ids", "pos", "n", "step", "err", "logits", "prof")]
                + [(k, I) for k in ("l0", "nl", "attn_mask", "vocab", "ml", "ns", "flush", "advance", "pf_mode", "window",
                                    "timeout_us", "fault")])


def words(t):
    """The bf16 values of a buffer of activation words."""
    return (t & 0xffff).to(torch.int32).bitwise_left_shift(16).view(torch.float32).to(torch.bfloat16)


class MegaB1:
    def __init__(self, bb, blocks=None, pf_mode=1, window=None, timeout_ms=2000, evict_first=True, coop=True, emulator=None):
        """blocks: grid size (default: one per SM). pf_mode: 0 no prefetch, 1 prefetch.L2, 2 cp.async into a scratch line.
        window: how many weight bytes per block the prefetch runs ahead (default: from the L2 size)."""
        d = bb.d
        assert (d.hidden, d.intermediate, d.lin_heads, d.lin_dk, d.lin_dv, d.conv_k) == (1024, 3584, 16, 128, 128, 4), "model sizes"
        assert (d.n_heads, d.n_kv_heads, d.head_dim, d.rotary_dim) == (8, 2, 256, 64) and d.eps == 1e-6, "model sizes"
        assert d.n_layers <= NLMAX and not bb.fp16, "needs int8 weights and compute capability >= 8.0"
        self.bb, self.dev, self.cpu = bb, bb.device, bb.device.type == "cpu"
        if self.cpu:
            self.lib, self.blocks, l2 = emulator, blocks or 3, 1 << 25                 # tests only
        else:
            from gdnbench.cuda import load_cuda
            self.lib = load_cuda([os.path.join(HERE, "gdnk_mega.cu")], name="gdnk_mega", extra_flags=(f"-DMEGA_EVICT_FIRST={int(evict_first)}",))
            fit, sms, l2b = I(), I(), I()
            e = self.lib.mega_info(ctypes.byref(fit), ctypes.byref(sms), ctypes.byref(l2b))
            assert e == 0, f"CUDA error {e}"
            self.blocks, l2 = blocks or sms.value, l2b.value
            assert self.blocks <= fit.value, f"{self.blocks} blocks cannot be resident at once (at most {fit.value})"
        assert self.lib.mega_sizeof_params() == ctypes.sizeof(CParams), "CParams does not match Params in gdnk_mega.cu"
        self.window = window or max(32 << 10, min(256 << 10, l2 // (3 * self.blocks)))
        self.pf_mode, self.timeout_us, self.coop, self.seed = pf_mode, int(timeout_ms * 1000), int(coop), 0
        z = lambda n, t=torch.int32: torch.zeros(n, device=self.dev, dtype=t)
        self.words = dict(hl=z(HID), projl=z(GDN_ROWS), corel=z(2048), attnl=z(2048), actl=z(INTER))
        self.step_no, self.err, self.part, self.prof = z(1), z(1), z(0, torch.int64), None
        self.cache = {}

    # ------------------------------------------------------------------ parameters
    def params(self, st, flush, first=0, layers=None, head=True, advance=True, fault=False):
        """The kernel parameters for a state; by default all layers and the LM head."""
        bb, d = self.bb, self.bb.d
        assert st.B == 1, "batch 1 only"
        need = 2 * st.ns * 4 * PSTRIDE
        if self.part.numel() < need:
            assert self.cpu or not torch.cuda.is_current_stream_capturing(), "call bind(st) before capturing a graph"
            self.part = torch.zeros(need, device=self.dev, dtype=torch.int64)
            self.cache.clear()
        c = CParams()
        mask = 0
        for i, L in enumerate(bb.layers):
            q, out = c.L[i], L["out"] if L["gdn"] else L["o"]
            for k, W in (("p", L["proj"]), ("o", out), ("g", L["gu"]), ("d", L["down"])):
                assert W.w.dtype == torch.int8 and W.s.dtype == torch.float16 and W.mul == 4096.0 and W.w.is_contiguous()
                setattr(q, k + "w", W.w.data_ptr())
                setattr(q, k + "s", W.s.data_ptr())
            assert L["proj"].N == (GDN_ROWS if L["gdn"] else ATT_ROWS)
            q.in_w, q.post_w = L["in_w"].data_ptr(), L["post_w"].data_ptr()
            if L["gdn"]:
                h = st.hist[i]
                m = [st.conv[i], L["conv_w"], L["A_log"], L["dt_bias"], L["norm_w"], st.ssm[i], h.k, h.d, h.g]
            else:
                m = [L["qn"], L["kn"], st.kc[i], st.vc[i]]
                mask |= 1 << i
            for j, t in enumerate(m):
                q.m[j] = t.data_ptr()
        ptrs = dict(embed=bb.embed, head_w=bb.head.w, head_s=bb.head.s, final_w=bb.final_w, invf=bb.inv_freq, part=self.part,
                    ids=st.ids, pos=st.pos, n=st.n, step=self.step_no, err=self.err, **self.words)
        for k, t in ptrs.items():
            assert t.device.type == self.dev.type
            setattr(c, k, t.data_ptr())
        c.prof = self.prof.data_ptr() if self.prof is not None else None
        c.l0, c.nl, c.attn_mask = first, d.n_layers - first if layers is None else layers, mask
        c.vocab, c.ml, c.ns = bb.head.N if head else 0, st.ML, st.ns
        c.flush, c.advance, c.fault = int(flush), int(advance), int(fault)
        c.pf_mode, c.window, c.timeout_us = self.pf_mode, self.window, self.timeout_us
        return c

    def bind(self, st):
        """Build (once) and return {flush: parameters}; the state's tensors stay at fixed addresses."""
        key = id(st)
        if key not in self.cache or self.cache[key][0] is not st:
            p = {f: self.params(st, f) for f in (False, True)}              # may clear the cache, so before storing
            self.cache = {key: (st, p)}                                    # one state at a time: do not keep old ones alive
        return self.cache[key][1]

    # ------------------------------------------------------------------ launches
    def launch(self, c, sync=-1):
        if self.cpu:
            self.seed += 1
            e = self.lib.emu_launch(ctypes.byref(c), self.blocks, self.seed, sync)
        else:
            from gdnbench.cuda import stream
            e = self.lib.mega_launch(ctypes.byref(c), self.blocks, self.coop, sync, stream())
        if e:
            raise RuntimeError(f"gdnk_mega launch failed: {'the grid does not fit on the GPU' if e == -1 else f'error {e}'}")

    def step(self, st, flush):
        """One decode step: reads st.ids, updates every state of st, returns the logits [1, vocab] (bf16, a new tensor)."""
        c = self.bind(st)[bool(flush)]
        logits = torch.empty(1, c.vocab, device=self.dev, dtype=torch.bfloat16)
        c.logits = logits.data_ptr()                                       # the launch copies the parameters
        self.launch(c)
        return logits

    def error(self):
        return int(self.err.item())                                        # 1: a wait timed out, 2: bad position or token

    def check(self):
        if self.error():
            raise RuntimeError(f"gdnk_mega: error {self.error()} inside the kernel; the state of this batch is lost")

    def reset(self):
        """After an error: forget it. The recurrent states of the batch are not restored."""
        for t in (*self.words.values(), self.part, self.err):
            t.zero_()


def step_ms(bb, st, step, rounds=5):
    """GPU time of a decode step replayed as CUDA graphs, as Backbone.decode does: the best of a few 8-step periods."""
    graphs, best = {}, float("inf")
    for f in (False, True):
        graphs[f] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[f]):
            out = step(st, f)
    t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(rounds):
        st.pos.zero_()
        st.n.zero_()
        torch.cuda.synchronize()
        t0.record()
        for i in range(8):
            graphs[i == 7].replay()
        t1.record()
        t1.synchronize()
        best = min(best, t0.elapsed_time(t1) / 8)
    del out
    return best


def create(bb):
    """The kernel, after a check against the backbone's own decode; None if anything fails (no nvcc, too few SMs, ...) or
    if the Triton decode is faster on this GPU."""
    try:
        m = MegaB1(bb)
        a, b = bb.new_state(1, 64), bb.new_state(1, 64)
        for flush in (False, False, True, False):
            for st in (a, b):
                st.ids.fill_(1000 + int(flush))
            x, y = m.step(a, flush).float(), bb.triton_step(b, flush).float()
            m.check()
            if not (x - y).norm() < 0.05 * y.norm():                    # also catches NaN
                raise RuntimeError("logits differ from the Triton decode")
        t_mega, t_triton = step_ms(bb, a, m.step), step_ms(bb, b, bb.triton_step)
        m.check()
        m.cache.clear()
        if t_mega > t_triton:                                           # possible on GPUs with many more SMs
            return None
        return m
    except Exception as e:                                              # noqa: BLE001  every failure has the same remedy
        warnings.warn(f"persistent decode kernel not used, keeping the Triton decode: {str(e)[:300]}")
        return None
