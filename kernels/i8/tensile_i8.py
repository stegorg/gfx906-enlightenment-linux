"""tensile_i8.py - 2026-12-09 (Claude Code). EXACT int8 x int8 -> int32 GEMM on gfx906 (MI50 / MI60) by launching rocBLAS's own
tuned Tensile kernels directly.

Why: rocBLAS >= 4 never builds the Tensile problem type "Int8x4" (no Int8x4 anywhere in rocBLAS rocm-6.4.0 tensile_host.cpp), so
rocblas_gemm_ex(i8, i8 -> i32) lands on the I8I *fallback* kernels: 5.8-10.8 TOPS on an MI50 (probe 2026-12-09), slower than fp16.
The tuned gfx906 int8 kernels still ship, unused: library/gfx906/TensileLibrary_Type_4xi8I_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_
gfx906.{co,dat}; Tensile's own record in that .dat: 35-38 TOPS at large sizes (MT128x128 DU16 kernels).
Layout: y[M, N] = x[M, K] @ w[N, K].T with both operands K-contiguous (torch row-major). Tensile names it Contraction_l_Alik_Bljk:
free index i = N (A = w), j = M (B = x), bound l = K / 4 in Int8x4 elements (Tensile counts one Int8x4 element as 4 MACs,
ContractionProblem.cpp flopsPerMac = 2 * packing). With K contiguous, int8x4 "packing" IS the plain int8 layout: no repacking.
Kernel arguments: Tensile rocm-6.4.0 ContractionSolution::generateSingleCall for assembly kernels without preloaded kernargs,
checked against the code object's metadata (research/2026-12-09-int8/co/notes_Alik_Bljk.txt: names and offsets):
  Tensor2dSizeA u64, Tensor2dSizeB u64, D, C, A, B (ptr), alpha i32, beta i32, StridesD/C/A/B (2 x u32 each), SizesFree (I, J,
  batch), SizesSum (L), OrigStaggerUIter i32, NumWorkGroups0/1 [, NumFullBlocks, WgmRemainder1, MagicNumberWgmRemainder1 when
  |WGM| > 1], zero pad to a multiple of 8 bytes (metadata: kernarg_segment_size 120 / 128).
Grid: (ceil(I / MT0), ceil(J / MT1) * GSU, batch) workgroups of wg0 * wg1 * wg2 threads. GSU > 1 kernels add into D atomically
(int32: exact, order-free) -> D is zeroed first (Tensile runs a beta-only kernel there; beta = 0 here).
Selection: Tensile's Matching table (nearest [I, J, L], Euclidean), assembly solutions only; GFX906_I8_SOL forces one.
API:  gemm_i8(x8, w8, out=None, sol=None) -> int32 [M, N] on torch's current stream.   solutions() / pick(M, N, K).
Env:  GFX906_I8_LIB = the rocBLAS library/gfx906 folder (default: searched under /opt/rocm*).   GFX906_I8_SOL = kernel-name
      substring or solution index (bench / debugging).
Loader: hipModuleLoad of the .co (a compressed offload bundle); if this HIP refuses it, the gfx906 ELF is unbundled with
clang-offload-bundler into GFX906_I8_CACHE (default ~/.cache/tensile_i8) and loaded from there."""
import ctypes, glob, math, os, struct, subprocess, threading
import torch

OP = "Contraction_l_Alik_Bljk_Cijk_Dijk"
STEM = f"TensileLibrary_Type_4xi8I_HPA_{OP}_gfx906"
_LOCK = threading.RLock()
_S = {}           # lazily: hip, module, sols, table, funcs, picks


def _lib_dir():
    d = os.environ.get("GFX906_I8_LIB")
    if d:
        return d
    for pat in ("/opt/rocm/core-*/lib/rocblas/library/gfx906", "/opt/rocm/lib/rocblas/library/gfx906",
                "/opt/rocm*/lib/rocblas/library/gfx906", "/opt/rocm*/lib/rocblas/library"):
        for c in sorted(glob.glob(pat)):
            if os.path.exists(os.path.join(c, STEM + ".dat")):
                return c
    raise FileNotFoundError(f"{STEM}.dat not found (set GFX906_I8_LIB)")


def _loaded_lib(stem):
    try:
        for line in open("/proc/self/maps"):
            p = line.split()[-1]
            if os.path.basename(p).startswith(stem):
                return p
    except OSError:
        pass
    return None


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed: hipError {rc}")


KNOWN_TRUE = {"OperationIdentifierEqual": OP, "StridedBatched": True, "TypesEqual": ["Int8x4", "Int8x4", "Int32", "Int32"],
              "HighPrecisionAccumulate": True, "F32XdlMathOp": "Float", "StochasticRounding": False,
              "ArithmeticUnitCompatible": "VALU", "DeterministicMode": False}   # what gemm_i8's problem satisfies


class Sol:
    __slots__ = ("index", "name", "mt0", "mt1", "du", "wg", "gsu", "wgm", "stagger_u", "stagger_shift", "store_lim", "load_lim",
                 "asm", "func", "unknown")

    def __init__(self, s):
        sm = s["sizeMapping"]
        self.index, self.name = s["index"], s["name"]
        self.mt0, self.mt1 = sm["macroTile"][0], sm["macroTile"][1]
        self.du, self.wg, self.gsu = sm["depthU"], list(sm["workGroup"]), sm["globalSplitU"]
        self.wgm, self.stagger_u, self.stagger_shift = sm["workGroupMapping"], sm["staggerU"], sm["staggerStrideShift"]
        self.store_lim, self.load_lim, self.asm, self.func, self.unknown = None, None, False, None, None
        for p in s["problemPredicate"].get("value", []):
            t = p.get("type")
            if t == "BufferStoreOffsetLimitCheck":
                self.store_lim = p["value"]
            elif t == "BufferLoadOffsetLimitCheck":
                self.load_lim = p["value"]
            elif t == "KernelLanguageCompatible":
                self.asm = p["value"] == "Assembly"
            elif t in ("StrideAEqual", "StrideBEqual", "StrideCEqual", "StrideDEqual"):
                known = p.get("index") == 0 and p.get("value") == 1          # unit stride in dim 0: true by construction
            elif t in KNOWN_TRUE:
                known = p.get("value") == KNOWN_TRUE[t]
            else:
                known = False
            if t not in ("BufferStoreOffsetLimitCheck", "BufferLoadOffsetLimitCheck", "KernelLanguageCompatible") and not known:
                self.unknown = f"{t}={p.get('value')}"
        if sm.get("preloadKernargs") or sm.get("streamK") or sm.get("persistentKernel") or sm.get("globalAccumulation") \
                or sm.get("packSummationDims") or sm.get("packBatchDims"):
            self.asm = False     # argument layouts this launcher does not build

    def ok(self, I, J, L):
        """Tensile's problem predicates for this solution (strides are 1 by construction; Int8x4 / Int32 = 4 bytes)."""
        P32 = 1 << 32
        if self.load_lim and not ((L * self.load_lim["DUorMT0"] + self.load_lim["ShiftPtrElemA"]) * 4 < P32
                                  and (L * self.load_lim["DUorMT1"] + self.load_lim["ShiftPtrElemB"]) * 4 < P32):
            return False
        if self.store_lim and not (I * 4 * self.store_lim < P32):
            return False
        return self.asm and self.unknown is None    # fail closed on any predicate this launcher does not evaluate

    def __repr__(self):
        return f"Sol({self.index} MT{self.mt0}x{self.mt1} DU{self.du} WG{self.wg} GSU{self.gsu} WGM{self.wgm})"


def _load():
    with _LOCK:
        if "hip" not in _S:
            _load_locked()


def _unpack_msgpack(buf):
    """Minimal pure-Python msgpack unpacker (used when the msgpack package is not installed, e.g. single-card image)."""
    mv, n, pos = memoryview(buf), len(buf), 0
    _u = struct.unpack_from

    def read():
        nonlocal pos
        b = mv[pos]; pos += 1
        if b < 0x80:
            return b
        if b >= 0xe0:
            return b - 256
        if b < 0x90:
            return {read(): read() for _ in range(b & 0x0f)}
        if b < 0xa0:
            return [read() for _ in range(b & 0x0f)]
        if b < 0xc0:
            k = b & 0x1f; s = bytes(mv[pos:pos + k]).decode("utf-8"); pos += k; return s
        if b == 0xc0:
            return None
        if b == 0xc2:
            return False
        if b == 0xc3:
            return True
        if b in (0xc4, 0xc5, 0xc6):
            fmt, sz = (("B", 1), ("!H", 2), ("!I", 4))[b - 0xc4]
            k = _u(fmt, mv, pos)[0]; pos += sz; out = bytes(mv[pos:pos + k]); pos += k; return out
        if b == 0xca:
            v = _u("!f", mv, pos)[0]; pos += 4; return v
        if b == 0xcb:
            v = _u("!d", mv, pos)[0]; pos += 8; return v
        if 0xcc <= b <= 0xd3:
            fmt, sz = (("B", 1), ("!H", 2), ("!I", 4), ("!Q", 8), ("b", 1), ("!h", 2), ("!i", 4), ("!q", 8))[b - 0xcc]
            v = _u(fmt, mv, pos)[0]; pos += sz; return v
        if b in (0xd9, 0xda, 0xdb):
            fmt, sz = (("B", 1), ("!H", 2), ("!I", 4))[b - 0xd9]
            k = _u(fmt, mv, pos)[0]; pos += sz; s = bytes(mv[pos:pos + k]).decode("utf-8"); pos += k; return s
        if b in (0xdc, 0xdd):
            fmt, sz = (("!H", 2), ("!I", 4))[b - 0xdc]
            k = _u(fmt, mv, pos)[0]; pos += sz; return [read() for _ in range(k)]
        if b in (0xde, 0xdf):
            fmt, sz = (("!H", 2), ("!I", 4))[b - 0xde]
            k = _u(fmt, mv, pos)[0]; pos += sz; return {read(): read() for _ in range(k)}
        raise ValueError(f"unsupported msgpack tag 0x{b:02x} at {pos - 1}/{n}")

    return read()


def _load_dat(path):
    raw = open(path, "rb").read()
    try:
        import msgpack
        return msgpack.unpackb(raw, raw=False, strict_map_key=False)
    except ImportError:
        return _unpack_msgpack(raw)


def _load_locked():
    torch.cuda.init()
    hip = ctypes.CDLL(_loaded_lib("libamdhip64.so") or "libamdhip64.so")
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
    d = _lib_dir()
    lib = _load_dat(os.path.join(d, STEM + ".dat"))
    sols = {s["index"]: Sol(s) for s in lib["solutions"]}
    rows = lib["library"]["rows"]
    assert len(rows) == 1 and rows[0]["library"]["type"] == "Matching", "unexpected library layout"
    props = [p["type"] for p in rows[0]["library"]["properties"]]
    assert props == ["FreeSizeA", "FreeSizeB", "BoundSize"], props
    table = [(tuple(e["key"]), e["index"], e["speed"]) for e in rows[0]["library"]["table"]]
    mod = ctypes.c_void_p()
    co = os.path.join(d, STEM + ".co")
    rc = hip.hipModuleLoad(ctypes.byref(mod), co.encode())
    if rc != 0:
        cache = os.environ.get("GFX906_I8_CACHE") or os.path.expanduser("~/.cache/tensile_i8")
        os.makedirs(cache, exist_ok=True)
        elf = os.path.join(cache, STEM + ".elf")
        if not os.path.exists(elf):
            bundler = next(iter(sorted(glob.glob("/opt/rocm*/llvm/bin/clang-offload-bundler"))), "clang-offload-bundler")
            subprocess.run([bundler, "--type=o", f"--input={co}", "--unbundle", "--targets=hipv4-amdgcn-amd-amdhsa--gfx906",
                            f"--output={elf}"], check=True)
        _check(hip.hipModuleLoad(ctypes.byref(mod), elf.encode()), f"hipModuleLoad({elf})")
    _S.update(hip=hip, module=mod, sols=sols, table=table, funcs={}, picks={}, lib=d)


def solutions():
    _load()
    return [s for s in _S["sols"].values() if s.asm]


def _func(s):
    f = _S["funcs"].get(s.index)
    if f is None:
        f = ctypes.c_void_p()
        _check(_S["hip"].hipModuleGetFunction(ctypes.byref(f), _S["module"], s.name.encode()), f"hipModuleGetFunction({s.name})")
        _S["funcs"][s.index] = f
    return f


def _force():
    v = os.environ.get("GFX906_I8_SOL", "").strip()
    if not v:
        return None
    for s in solutions():
        if (v.isdigit() and s.index == int(v)) or (not v.isdigit() and v in s.name):
            return s
    raise ValueError(f"GFX906_I8_SOL={v}: no assembly solution matches")


def pick(M, N, K):
    """The solution Tensile's table picks for y[M, N] = x[M, K] @ w[N, K].T (nearest key, valid assembly solutions)."""
    _load()
    I, J, L = N, M, K // 4
    key = (I, J, L)
    s = _S["picks"].get(key)
    if s is None:
        s = _force()
        if s is None:
            for k, idx, _ in sorted(_S["table"], key=lambda e: math.dist(e[0], key)):
                c = _S["sols"].get(idx)
                if c is not None and c.ok(I, J, L):
                    s = c
                    break
        if s is None:
            raise RuntimeError(f"no valid int8x4 solution for M={M} N={N} K={K}")
        _S["picks"][key] = s
    return s


def _stagger(s, L):
    u = s.stagger_u
    iters = L // s.du // s.gsu
    shifted = 1 << s.stagger_shift
    while u > 1:
        if iters >= u * shifted:
            break
        u //= 2
    if u >= 1:
        u -= 1
    return u


def gemm_i8(x8, w8, out=None, sol=None):
    """int32 [M, N] = x8 [M, K] @ w8 [N, K].T, exact. Both int8, contiguous, same device; K % 4 == 0."""
    if x8.dtype != torch.int8 or w8.dtype != torch.int8:
        raise TypeError("gemm_i8 wants int8 tensors")
    if x8.dim() != 2 or w8.dim() != 2 or x8.shape[1] != w8.shape[1]:
        raise ValueError(f"shapes {tuple(x8.shape)} x {tuple(w8.shape)}")
    if not x8.is_cuda or w8.device != x8.device or (out is not None and out.device != x8.device):
        raise ValueError(f"gemm_i8 wants x8, w8 (and out) on one GPU, got {x8.device} / {w8.device}")
    M, K = x8.shape
    N = w8.shape[0]
    if K % 4:
        raise ValueError(f"K = {K} is not a multiple of 4")
    x8, w8 = x8.contiguous(), w8.contiguous()
    with _LOCK:
        _load()
        s = sol or pick(M, N, K)
        f = _func(s)
    I, J, L = N, M, K // 4
    if out is None:
        out = (torch.zeros if s.gsu > 1 else torch.empty)((M, N), dtype=torch.int32, device=x8.device)
    else:
        assert out.dtype == torch.int32 and out.shape == (M, N) and out.is_contiguous()
        if s.gsu > 1:
            out.zero_()
    nwg0, nwg1 = -(-I // s.mt0), -(-J // s.mt1)
    a = [struct.pack("<QQQQQQii", I * L, J * L, out.data_ptr(), out.data_ptr(), w8.data_ptr(), x8.data_ptr(), 1, 0),
         struct.pack("<IIIIIIII", I, I * J, I, I * J, L, I * L, L, J * L),
         struct.pack("<IIIIiII", I, J, 1, L, _stagger(s, L), nwg0, nwg1)]
    if abs(s.wgm) > 1:
        if s.wgm > 0:
            full, rem = nwg1 // s.wgm, nwg1 % s.wgm
        else:
            full, rem = nwg0 // -s.wgm, nwg0 % -s.wgm
        if rem == 0:
            rem = s.wgm                       # Tensile: uint32 <- int (a negative WGM wraps, CS.cpp:853-855)
        rem &= 0xFFFFFFFF
        a.append(struct.pack("<III", full & 0xFFFFFFFF, rem, ((1 << 31) // rem + 1) & 0xFFFFFFFF))
    raw = b"".join(a)
    raw += b"\0" * (-len(raw) % 8)      # Tensile's "pad": the kernarg segment is the args rounded up to 8 bytes (120 / 128)
    buf = ctypes.create_string_buffer(raw, len(raw))
    size = ctypes.c_size_t(len(buf.raw))
    extra = (ctypes.c_void_p * 5)(1, ctypes.cast(buf, ctypes.c_void_p), 2, ctypes.cast(ctypes.byref(size), ctypes.c_void_p), 3)
    torch.cuda.set_device(x8.device)        # hipModuleLaunchKernel runs on HIP's current device
    stream = torch.cuda.current_stream(x8.device).cuda_stream
    _check(_S["hip"].hipModuleLaunchKernel(f, nwg0, nwg1 * s.gsu, 1, s.wg[0] * s.wg[1] * s.wg[2], 1, 1, 0,
                                           ctypes.c_void_p(stream), None, extra), f"launch {s.name}")
    return out
