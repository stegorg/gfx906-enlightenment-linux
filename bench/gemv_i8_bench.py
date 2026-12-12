#!/usr/bin/env python3
"""gemv_i8_bench.py - 2026-12-09 (Claude Code). Checks and times nodes/gfx906_fast/gemv/gemv_i8.py on one gfx906 card against
(a) an fp64 reference and (b) the pack's current GFX906_INT8=fp32 decode path, F.linear(x, q.float() * s) (dequantize the whole
weight to fp32 every call). Shapes = Qwen3-VL-8B's text linears (Ideogram 4.6 magic prompt) + its 151936-row lm_head, M = 1..16.
Prints one line per (shape, M): max relative error of both paths vs fp64, their max difference, ms per call, effective GB/s, and
the per-token estimate for the whole 36-layer model + lm_head. Usage (in the image, one card): python3 gemv_i8_bench.py [--quick]
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.environ.get("GEMV_DIR", ""), os.path.join(HERE, "..", "kernels", "gemv"), "/comfyui/custom_nodes/gfx906_fast/gemv"):
    if p and os.path.exists(os.path.join(p, "gemv_i8.py")):
        sys.path.insert(0, p); break
import gemv_i8 as G  # noqa: E402

# (N, K, count per layer) for Qwen3-VL-8B text: q / o 4096x4096, k / v 1024x4096, gate / up 12288x4096, down 4096x12288
LAYER = [(4096, 4096, 2), (1024, 4096, 2), (12288, 4096, 2), (4096, 12288, 1)]
LM_HEAD = (151936, 4096, 1)
LAYERS = 36


def timeit(fn, reps):
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ms", default="1,2,4,8,16")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    print(f"device {torch.cuda.get_device_name(0)}, torch {torch.__version__}, R={G.R_ROWS}", flush=True)
    ms = [int(m) for m in a.ms.split(",")]
    tot = {}
    for (N, K, cnt) in LAYER + [LM_HEAD]:
        q = torch.randint(-127, 128, (N, K), dtype=torch.int8, device=dev)
        s = (torch.rand(N, device=dev) * 0.02 + 0.001)
        b = torch.randn(N, device=dev) * 0.1 if N == 1024 else None
        for M in ms:
            x = torch.randn(M, K, device=dev)
            assert G.supported(x, q)
            y = G.gemv_i8(x, q, s, b)
            ref = (x.double() @ q.double().T) * s.double() + (b.double() if b is not None else 0)
            old = F.linear(x, q.float() * s.reshape(-1, 1), b)
            scale = ref.abs().max().item()
            e_new = ((y.double() - ref).abs().max() / scale).item()
            e_old = ((old.double() - ref).abs().max() / scale).item()
            d = ((y - old).abs().max() / old.abs().max()).item()
            reps = 5 if a.quick else (20 if N > 100000 else 100)
            t_new = timeit(lambda: G.gemv_i8(x, q, s, b), reps)
            t_old = timeit(lambda: F.linear(x, q.float() * s.reshape(-1, 1), b), max(3, reps // 4))
            gbs = N * K / t_new / 1e6
            tot.setdefault(M, [0.0, 0.0])
            mult = cnt * (LAYERS if (N, K, cnt) != LM_HEAD else 1)
            tot[M][0] += t_new * mult; tot[M][1] += t_old * mult
            print(f"N {N:6d} K {K:5d} M {M:2d}: rel err vs fp64 new {e_new:.2e} old {e_old:.2e}, new-old {d:.2e}; "
                  f"new {t_new:7.3f} ms ({gbs:5.0f} GB/s int8)  old {t_old:7.3f} ms  -> x{t_old / t_new:5.1f}", flush=True)
        del q
        torch.cuda.empty_cache()
    for M, (n, o) in sorted(tot.items()):
        print(f"per token (36 layers + lm_head, linears only) M {M:2d}: new {n:7.1f} ms, old {o:7.1f} ms -> x{o / n:4.1f}", flush=True)


if __name__ == "__main__":
    main()
