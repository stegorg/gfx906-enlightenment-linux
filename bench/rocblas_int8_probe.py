"""rocblas_int8_probe.py - 2026-12-09. Does rocBLAS int8 GEMM (rocblas_gemm_ex i8 x i8 -> i32) work on gfx906 under ROCm 10.1,
is it EXACT, and how fast is it at MiniMax H3 linear shapes vs the fp16 / fp32 GEMMs our GFX906_INT8 modes use today?
Idea from github.com/Archimedes1618/renaissance (scripts/w8a8.py, rocblas_int8_probe.py: 39.6 TOPS vs ~18 TF fp16 on an MI60,
HIP SDK 5.7 with pack_int8x4; that flag is gone from current rocBLAS, so the plain int8 layout is tried here).
Why it matters: comfy_kitchen's stock int8_linear (eager/quantization.py) = Hadamard rotate -> per-row int8 activations ->
int8 x int8 -> int32 via torch.int8_mm if present, else torch._int_mm (hipBLASLt, no gfx906 kernels). An exact int32 GEMM
gives the SAME numbers as the CUDA / R9700 stock path, so it would be a pixel-neutral switch (unlike fp16n).
Run (one EMPTY, unclaimed card N; inside our ComfyUI image, cores 3N..3N+2):
  sudo podman run --rm --device /dev/kfd --device /dev/dri/renderD$((128+N)) --group-add 105 --group-add 44 \
    --cpuset-cpus 3N-3N+2 --security-opt label=disable -v $PWD/tools:/t:ro --entrypoint python3 \
    localhost/comfy-gfx906:ray-0.46.0-4 /t/rocblas_int8_probe.py
"""
import ctypes, glob, sys, time
import torch

vp, ci = ctypes.c_void_p, ctypes.c_int
OP_N, OP_T = 111, 112
I8, I32 = 160, 162                      # rocblas_datatype_i8_r / i32_r


def load_rocblas():
    for p in sorted(glob.glob("/opt/rocm*/lib/librocblas.so*")) + sorted(glob.glob("/opt/rocm/core-*/lib/librocblas.so*")):
        try:
            rb = ctypes.CDLL(p); print("rocBLAS", p); break
        except OSError:
            continue
    else:
        sys.exit("librocblas not found")
    rb.rocblas_gemm_ex.restype = ci
    rb.rocblas_gemm_ex.argtypes = [vp, ci, ci, ci, ci, ci, vp, vp, ci, ci, vp, ci, ci, vp, vp, ci, ci, vp, ci, ci,
                                   ci, ci, ctypes.c_int32, ctypes.c_uint32]
    h = vp(); assert rb.rocblas_create_handle(ctypes.byref(h)) == 0
    assert rb.rocblas_set_stream(h, vp(torch.cuda.current_stream().cuda_stream)) == 0
    return rb, h


def int8_mm_rocblas(rb, h, x8, w8, flags=0):
    """x8 [M,K] int8 row-major, w8 [N,K] int8 row-major (the stored weight, no transpose copy) -> [M,N] int32."""
    m, k = x8.shape; n = w8.shape[0]
    y = torch.empty((m, n), dtype=torch.int32, device=x8.device)
    one, zero = ctypes.c_int32(1), ctypes.c_int32(0)
    st = rb.rocblas_gemm_ex(h, OP_T, OP_N, n, m, k, ctypes.byref(one), vp(w8.data_ptr()), I8, k,
                            vp(x8.data_ptr()), I8, k, ctypes.byref(zero), vp(y.data_ptr()), I32, n,
                            vp(y.data_ptr()), I32, n, I32, 0, 0, flags)
    if st != 0:
        raise RuntimeError(f"rocblas_gemm_ex status {st}")
    return y


def bench(fn, reps=10):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps


def main():
    d = torch.device("cuda"); print(torch.__version__, torch.cuda.get_device_name(0))
    rb, h = load_rocblas()
    g = torch.Generator(device=d).manual_seed(0)
    # exactness: a slice checked against fp64 (exact for these sums)
    x8 = torch.randint(-127, 128, (256, 5376), device=d, dtype=torch.int8, generator=g)
    w8 = torch.randint(-127, 128, (1024, 5376), device=d, dtype=torch.int8, generator=g)
    ref = (x8.double() @ w8.double().T)
    for fl in (0, 1):     # 1 = rocblas_gemm_flags_pack_int8x4 (old enum; byte-identical layout for K-contiguous operands)
        try:
            y = int8_mm_rocblas(rb, h, x8, w8, fl)
            print(f"flags={fl}:", "EXACT" if torch.equal(y.double(), ref) else f"MISMATCH max {(y.double() - ref).abs().max().item()}")
        except RuntimeError as e:
            print(f"flags={fl}: {e}")
    print(f"{'M':>6} {'K':>6} {'N':>6} | {'i8 TOPS':>7} {'i8x4 TOPS':>9} {'fp16 TF':>8} {'fp32 TF':>8} | i8 ms  i8x4 ms  fp16 ms  fp32 ms")
    for m in (16384, 40960):
        for k, n in ((5376, 14336), (14336, 5376), (5376, 5376), (5376, 16128)):
            xa = torch.randint(-127, 128, (m, k), device=d, dtype=torch.int8, generator=g)
            wa = torch.randint(-127, 128, (n, k), device=d, dtype=torch.int8, generator=g)
            xh, wh = xa.half(), wa.half(); xf, wf = xa.float(), wa.float()
            ti = bench(lambda: int8_mm_rocblas(rb, h, xa, wa))
            try:
                tp = bench(lambda: int8_mm_rocblas(rb, h, xa, wa, 1))
            except RuntimeError:
                tp = float("inf")
            th = bench(lambda: torch.nn.functional.linear(xh, wh))
            tf = bench(lambda: torch.nn.functional.linear(xf, wf), reps=4)
            fl = 2 * m * k * n
            print(f"{m:6d} {k:6d} {n:6d} | {fl / ti / 1e12:7.1f} {fl / tp / 1e12:9.1f} {fl / th / 1e12:8.1f} {fl / tf / 1e12:8.1f} | "
                  f"{ti * 1e3:6.1f} {tp * 1e3:7.1f} {th * 1e3:7.1f} {tf * 1e3:8.1f}")
            del xa, wa, xh, wh, xf, wf; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
