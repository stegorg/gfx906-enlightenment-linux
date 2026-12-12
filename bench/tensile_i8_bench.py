"""tensile_i8_bench.py - 2026-12-09 (Claude Code). One-card test of tools/tensile_i8 (rocBLAS's tuned gfx906 Int8x4 Tensile kernels
launched directly):
  1. EXACTNESS: int32 result == fp64 reference (int8 values -128..127, odd and H3 shapes, GSU > 1 and WGM 8 kernels included).
  2. GEMM SPEED at the H3 linear shapes: picked kernel vs torch fp16 / fp32 F.linear (TOPS / TF, median of 5).
  3. W8A8 LINEAR (kitchen's stock numerics: Hadamard-rotate x, per-row int8, int8 GEMM, scale) vs today's pack modes
     GFX906_INT8=fp32 (dequant w, fp32 GEMM) and fp16n: wall ms and rel RMS error vs an fp64 linear on the same rotated x.
  --sweep: every valid assembly solution at one H3 shape (is the table's pick the best?).
Usage (in localhost/comfy-gfx906 image, one card): python3 tensile_i8_bench.py [--quick] [--sweep] [--out FILE]"""
import os, sys, time, statistics, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "i8"))
import torch, torch.nn.functional as F
import tensile_i8 as T

dev = "cuda"
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
QUICK = "--quick" in sys.argv
LINES = []


def say(m):
    print(m, flush=True)
    LINES.append(m)


def timed(fn, n=5):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def rnd8(*shape, g=None):
    return torch.randint(-128, 128, shape, dtype=torch.int8, device=dev, generator=g)


g = torch.Generator(device=dev); g.manual_seed(1209)
say(f"# {time.strftime('%F %T %Z')} torch {torch.__version__} device {torch.cuda.get_device_name(0)}; lib {T._lib_dir()}")
sols = T.solutions()
say(f"# assembly solutions: {len(sols)}")

# 1. exactness
shapes = [(37, 64, 64), (1000, 136, 1000), (257, 28672, 5376), (4096, 5376, 14336), (15787, 5376, 7168), (8192, 21504, 5376)]
if QUICK:
    shapes = shapes[:4]
forced = [s for s in sols if s.gsu > 1][:2] + [s for s in sols if abs(s.wgm) > 1 and s.gsu == 1][:2]
bad = 0
for M, N, K in shapes:
    x, w = rnd8(M, K, g=g), rnd8(N, K, g=g)
    ref = (x.double() @ w.double().T).to(torch.int64)
    for s in [None] + (forced if M <= 4096 else []):
        y = T.gemm_i8(x, w, sol=s)
        torch.cuda.synchronize()
        used = s or T.pick(M, N, K)
        ok = bool(torch.equal(y.to(torch.int64), ref))
        bad += not ok
        say(f"exact M{M} N{N} K{K} {used}: {'EXACT' if ok else 'WRONG max abs diff %d' % int((y.to(torch.int64) - ref).abs().max())}")
    del x, w, ref
say(f"# exactness: {'all exact' if not bad else str(bad) + ' WRONG'}")
if bad:
    sys.exit(1)

# 2. GEMM speed
H3W = [(21504, 5376), (28672, 5376), (5376, 7168), (5376, 14336)]
TOK = [8192, 15787] if QUICK else [8192, 15787, 39884]
rows = []
for M in TOK:
    for N, K in H3W:
        x, w = rnd8(M, K, g=g), rnd8(N, K, g=g)
        ops = 2.0 * M * N * K
        ti8 = timed(lambda: T.gemm_i8(x, w))
        x16, w16 = x.half(), w.half()
        t16 = timed(lambda: F.linear(x16, w16))
        del x16, w16
        x32, w32 = x.float(), w.float()
        t32 = timed(lambda: F.linear(x32, w32))
        del x32, w32
        r = dict(M=M, N=N, K=K, sol=repr(T.pick(M, N, K)), i8_ms=ti8 * 1e3, i8_tops=ops / ti8 / 1e12, fp16_tf=ops / t16 / 1e12,
                 fp32_tf=ops / t32 / 1e12)
        rows.append(r)
        say(f"gemm M{M} N{N} K{K}: int8 {ti8*1e3:.1f} ms {r['i8_tops']:.1f} TOPS | fp16 {r['fp16_tf']:.1f} TF | fp32 {r['fp32_tf']:.1f} TF"
            f" | {r['sol']}")
        del x, w
        torch.cuda.empty_cache()

# 3. W8A8 linear vs the pack's fp32 / fp16n modes
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
import comfy_kitchen.backends.eager.quantization as eq


def lin_w8a8(x, w8, ws, h):
    xr = _rotate_activation(x, h, 256)
    q, xs = eq.quantize_int8_rowwise(xr)
    y = T.gemm_i8(q, w8)
    return (y.float() * (xs * ws.reshape(1, -1))).to(torch.float32)


def lin_fp32(x, w8, ws, h):
    xr = _rotate_activation(x, h, 256)
    return F.linear(xr, w8.float() * ws.reshape(-1, 1))


def lin_fp16n(x, w8, ws, h):
    K = x.shape[-1]
    xr = _rotate_activation(x, h, 256)
    div = 1.0
    while 127.0 * K / div >= 65000.0:
        div *= 2.0
    rs = xr.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20).mul_(div)
    out = F.linear((xr / rs).half(), w8.half()).float().mul_(rs)
    return out.mul_(ws.reshape(1, -1))


h32 = _build_hadamard(256, device=dev, dtype=torch.float32)
for M in ([15787] if QUICK else [8192, 15787]):
    for N, K in H3W:
        x = torch.randn(M, K, device=dev, generator=g) * (1 + 4 * torch.rand(1, K, device=dev, generator=g))   # uneven channels
        w8 = rnd8(N, K, g=g).clamp_(-127, 127)
        ws = torch.rand(N, device=dev, generator=g) * 1e-3 + 1e-4
        xr = _rotate_activation(x, h32, 256).double()
        ref = xr @ (w8.double() * ws.double().reshape(-1, 1)).T
        res = {}
        for name, fn in (("w8a8", lin_w8a8), ("fp32", lin_fp32), ("fp16n", lin_fp16n)):
            y = fn(x, w8, ws, h32)
            err = float(((y.double() - ref).norm() / ref.norm()))
            t = timed(lambda: fn(x, w8, ws, h32))
            res[name] = (t, err)
            del y
        say(f"linear M{M} N{N} K{K}: " + " | ".join(f"{k} {v[0]*1e3:.1f} ms err {v[1]:.2e}" for k, v in res.items())
            + f" | w8a8 vs fp32 x{res['fp32'][0] / res['w8a8'][0]:.2f}, vs fp16n x{res['fp16n'][0] / res['w8a8'][0]:.2f}")
        del x, w8, ref, xr
        torch.cuda.empty_cache()

# sweep
if "--sweep" in sys.argv:
    M, N, K = 15787, 21504, 5376
    x, w = rnd8(M, K, g=g), rnd8(N, K, g=g)
    ref = None
    res = []
    for s in sols:
        if not s.ok(N, M, K // 4):
            continue
        t = timed(lambda: T.gemm_i8(x, w, sol=s), n=3)
        res.append((2.0 * M * N * K / t / 1e12, s))
    res.sort(key=lambda r: -r[0])
    say(f"sweep M{M} N{N} K{K}: table pick {T.pick(M, N, K)}")
    for tops, s in res[:10]:
        say(f"  {tops:.1f} TOPS {s}")
if OUT:
    open(OUT, "w").write("\n".join(LINES) + "\n")
