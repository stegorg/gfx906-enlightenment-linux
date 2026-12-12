"""gemv_i8.py - 2026-12-09 (Claude Code, comfy-movie). Weight-only int8 GEMV for gfx906 (MI50 / MI60), for the decode steps of
an LLM text encoder (Ideogram 4.6's magic prompt: Qwen3-VL-8B int8_convrot through ComfyUI's generate()).

    y[m, n] = s[n] * sum_k x[m, k] * q[n, k]  (+ b[n])      x fp32 [M, K], q int8 [N, K] row-major, s / b fp32 [N]; M <= 16

The pack's GFX906_INT8=fp32 path computes the same product as F.linear(x, q * s): it writes the whole weight as fp32 on every call
(4 B / element written + read back) - for M = 1 that is ~9 B of memory traffic per weight element and the GEMM itself is idle.
This kernel reads each int8 code once (1 B / element), accumulates in fp32 and applies the per-row scale after the dot product:
the same numbers in a different rounding order (relative difference ~1e-7, no precision lost: int8 * fp32 products are exact up
to fp32 rounding, the scale is applied once instead of K times).
Layout: one wavefront (64 lanes) per R output rows; lane l reads the 16-byte chunks k = 16 l + 1024 i of each row (coalesced 1 KB
per row and step), keeps R x M fp32 partial sums, then a fixed-order shuffle-tree reduction: the result is deterministic for a
given shape. Needs K % 16 == 0 and 16-byte-aligned rows (the host checks; anything else returns None -> caller falls back).
Compiled at first use with ROCm's hipRTC (libhiprtc.so) and launched on torch's current stream through the libamdhip64 torch has
loaded - the same mechanism as the pack's flash/ port.
"""
import ctypes
import glob
import os
import threading

import torch

vp = ctypes.c_void_p
R_ROWS = int(os.environ.get("GFX906_GEMV_R", "4"))   # output rows per wavefront
WAVES = 4                                             # wavefronts per block (256 threads)

SRC = r"""
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));

extern "C" __global__ void __launch_bounds__(256)
gemv_i8_m%(M)d(const float* __restrict__ x, long long ldx, const signed char* __restrict__ q, long long ldq,
               const float* __restrict__ s, const float* __restrict__ b, float* __restrict__ y, long long ldy, int N, int K)
{
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int n0 = (blockIdx.x * %(W)d + wave) * %(R)d;
    if (n0 >= N) return;                              // uniform per wavefront: every lane of it leaves together
    float acc[%(M)d][%(R)d];
    #pragma unroll
    for (int m = 0; m < %(M)d; ++m)
        #pragma unroll
        for (int r = 0; r < %(R)d; ++r) acc[m][r] = 0.f;
    for (int k = lane * 16; k < K; k += 1024) {
        i4 w[%(R)d];
        #pragma unroll
        for (int r = 0; r < %(R)d; ++r)
            w[r] = (n0 + r < N) ? *(const i4*)(q + (long long)(n0 + r) * ldq + k) : (i4)(0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int m = 0; m < %(M)d; ++m) {
                const f4 xv = *(const f4*)(x + (long long)m * ldx + k + 4 * j);
                #pragma unroll
                for (int r = 0; r < %(R)d; ++r) {
                    const int u = w[r][j];
                    float a = acc[m][r];
                    a = __builtin_fmaf(xv.x, (float)((u << 24) >> 24), a);
                    a = __builtin_fmaf(xv.y, (float)((u << 16) >> 24), a);
                    a = __builtin_fmaf(xv.z, (float)((u << 8) >> 24), a);
                    a = __builtin_fmaf(xv.w, (float)(u >> 24), a);
                    acc[m][r] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < %(M)d; ++m)
        #pragma unroll
        for (int r = 0; r < %(R)d; ++r) {
            float v = acc[m][r];
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
            acc[m][r] = v;
        }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < %(R)d; ++r) {
            const int n = n0 + r;
            if (n < N) {
                const float sc = s[n], bb = b ? b[n] : 0.f;
                #pragma unroll
                for (int m = 0; m < %(M)d; ++m) y[(long long)m * ldy + n] = acc[m][r] * sc + bb;
            }
        }
    }
}
"""

_lock = threading.RLock()
_rtc = _hip = None
_funcs = {}


def _loaded_lib(stem):
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.rsplit(" ", 1)[-1].strip()
                if os.path.basename(p).startswith(stem):
                    return p
    except OSError:
        pass
    return None


def _libs():
    global _rtc, _hip
    if _hip is None:
        torch.cuda.init()
        path = os.environ.get("GFX906_FLASH_HIPRTC") or next(
            (p for p in ["/opt/rocm/lib/libhiprtc.so"] + sorted(glob.glob("/opt/rocm*/lib/libhiprtc.so*"))
             + sorted(glob.glob("/opt/rocm/core-*/lib/libhiprtc.so*")) if os.path.exists(p)), None)
        if path is None:
            raise ImportError("gemv_i8: libhiprtc.so not found (set GFX906_FLASH_HIPRTC)")
        _rtc = ctypes.CDLL(path)
        _hip = ctypes.CDLL(_loaded_lib("libamdhip64.so") or "libamdhip64.so")
        _hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp] * 3
    return _rtc, _hip


def _func(M):
    with _lock:
        f = _funcs.get(M)
        if f is not None:
            return f
        rtc, hip = _libs()
        name = f"gemv_i8_m{M}"
        src = SRC % {"M": M, "R": R_ROWS, "W": WAVES}
        prog = vp()
        assert rtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"gemv_i8.hip", 0, None, None) == 0
        opts = [b"--offload-arch=gfx906", b"-O3", b"-ffp-contract=off"]
        if rtc.hiprtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts)) != 0:
            n = ctypes.c_size_t(); rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value); rtc.hiprtcGetProgramLog(prog, buf)
            raise RuntimeError("gemv_i8 compile failed:\n" + buf.value.decode(errors="replace"))
        n = ctypes.c_size_t(); rtc.hiprtcGetCodeSize(prog, ctypes.byref(n))
        code = ctypes.create_string_buffer(n.value); rtc.hiprtcGetCode(prog, code)
        mod, fn = vp(), vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
        assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0
        _funcs[M] = (fn, code)          # keep the code object alive with the module
        return _funcs[M]


def supported(x2d, q):
    """True when gemv_i8 can take this call (caller falls back otherwise)."""
    return (x2d.dim() == 2 and q.dim() == 2 and x2d.dtype == torch.float32 and q.dtype == torch.int8
            and 1 <= x2d.shape[0] <= 16 and x2d.shape[1] == q.shape[1] and q.shape[1] % 16 == 0
            and x2d.is_cuda and q.device == x2d.device and x2d.stride(1) == 1 and q.stride(1) == 1
            and x2d.stride(0) % 4 == 0 and q.stride(0) % 16 == 0 and x2d.data_ptr() % 16 == 0 and q.data_ptr() % 16 == 0)


def gemv_i8(x2d, q, s, b=None, out=None):
    """y = (x2d @ q.T) * s (+ b) in fp32, x2d [M <= 16, K] fp32, q [N, K] int8, s [N] fp32, b [N] fp32 or None."""
    M, K = x2d.shape
    N = q.shape[0]
    s = s.reshape(-1).to(device=x2d.device, dtype=torch.float32).contiguous()
    if s.numel() == 1:
        s = s.expand(N).contiguous()
    if b is not None:
        b = b.reshape(-1).to(device=x2d.device, dtype=torch.float32).contiguous()
    y = out if out is not None else torch.empty((M, N), dtype=torch.float32, device=x2d.device)
    fn, _ = _func(M)
    if torch.cuda.current_device() != x2d.device.index:
        torch.cuda.set_device(x2d.device)
    args = [vp(x2d.data_ptr()), ctypes.c_longlong(x2d.stride(0)), vp(q.data_ptr()), ctypes.c_longlong(q.stride(0)),
            vp(s.data_ptr()), vp(b.data_ptr() if b is not None else 0), vp(y.data_ptr()), ctypes.c_longlong(y.stride(0)),
            ctypes.c_int(N), ctypes.c_int(K)]
    argp = (vp * len(args))(*[ctypes.cast(ctypes.byref(a), vp) for a in args])
    rows = WAVES * R_ROWS
    rc = _hip.hipModuleLaunchKernel(fn, (N + rows - 1) // rows, 1, 1, 64 * WAVES, 1, 1, 0,
                                    vp(torch.cuda.current_stream(x2d.device).cuda_stream), argp, None)
    if rc != 0:
        raise RuntimeError(f"gemv_i8: hipModuleLaunchKernel rc={rc}")
    return y
