"""Test access to ../../gdnk_mega.py: prepare() and attach() with options, and the CPU emulator (host_emu.h)."""
import copy
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SUB)
from gdnk_mega import *  # noqa: E402,F401,F403
from gdnk_mega import MegaB1, words  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))        # again: the star import above brings gdnk_mega's own HERE


def load_emulator():
    """The kernel source compiled for the CPU with g++."""
    src = [os.path.join(HERE, "emu.cpp"), os.path.join(HERE, "host_emu.h"), os.path.join(SUB, "gdnk_mega.cu")]
    so = os.path.join(HERE, ".build", "mega_emu.so")
    if not os.path.exists(so) or os.path.getmtime(so) < max(map(os.path.getmtime, src)):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        subprocess.run(["g++", "-O2", "-march=native", "-std=c++17", "-shared", "-fPIC", "-fno-strict-aliasing",
                        "-Wno-unknown-pragmas", "-I", HERE, "-o", so, src[0]], check=True)
    return ctypes.CDLL(so)


def prepare(backbone, **kw):
    if backbone.device.type == "cpu":
        kw["emulator"] = load_emulator()
    return MegaB1(backbone, **kw)


def attach(backbone, **kw):
    """A shallow copy of the backbone (same weights) that decodes batch 1 with the kernel and everything else as before."""
    base = type(backbone)

    class MegaBackbone(base):
        def _decode_step(self, st, flush):
            if st.B != 1:
                return super()._decode_step(st, flush)
            st.flush = flush
            return self.mega.step(st, flush)

    bb = copy.copy(backbone)
    bb.__class__, bb.st = MegaBackbone, None
    bb.mega = prepare(bb, **kw)
    return bb
