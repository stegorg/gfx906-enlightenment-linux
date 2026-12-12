"""gfx906_fast - 2026-11-21 (PLAN.md Phase 4 A1/A3). ComfyUI custom node pack for AMD gfx906 (MI50): no nodes, import-time patches.

GFX906_INT8 = stock | fp16 (default) | fp16n | fp32 | i8
  i8 (2026-12-09) = W8A8, kitchen's stock numerics (Hadamard-rotated activations quantized per row with kitchen's own
  quantize_int8_rowwise, int8 x int8 -> int32, scales in fp32) on rocBLAS's tuned gfx906 Int8x4 Tensile kernels launched
  directly (i8/tensile_i8.py; rocBLAS itself can no longer reach them). Exact GEMM, 37-42.5 TOPS at the H3 shapes vs fp16 18-20 TF
  / fp32 10-12 TF; whole linear 2.5-3.25x the fp32 mode. Less precise than fp32 / fp16n (activations become int8, as on stock
  hardware). GFX906_I8_CHUNK_MB (512): int32 rows per GEMM chunk. Falls back to fp16n if the kernels cannot be loaded.
  fp16 OVERFLOWS on MiniMax H3 (2026-11-21 21:36 ET: black video; a 5376x14336 linear with |x| up to 4024 leaves the fp16 range):
  use fp32 or fp16n there. fp16n = overflow-proof fp16 GEMM: raw int8 codes x per-row normalized activations, scales applied in fp32 (same linear map).
  Stock: kitchen's eager int8_linear quantizes the activations and calls torch._int_mm, which this torch routes to hipBLASLt; hipBLASLt
  has no gfx906 kernels -> HIPBLAS_STATUS_INVALID_VALUE (measured 2026-11-21 17:00 ET: every int8_convrot model fails at its first step).
  fp16 / fp32: int8 storage, floating math. The weight stays in its rotated int8 basis; the ACTIVATION is rotated with the Hadamard (as
  stock does), the int8 weight is scaled to fp16 per call (q * scale: ~57 G params/s on an MI50) and multiplied with rocBLAS GEMM.
  Same linear map as stock without the activation quantization (so closer to the float model than stock W8A8).
Stock path: do not mount this folder, or GFX906_INT8=stock GFX906_NA=stock GFX906_FULL_LOAD_GB=0 GFX906_VAE_FREE_GB=0.
Other switches: see install_na, install_full_load, install_vae_free, install_te_drop (GFX906_TE_DROP, 2026-12-03)."""
import logging, os
import torch
import torch.nn.functional as F

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
log = logging.getLogger("gfx906_fast")
if os.environ.get("RAYLIGHT_WORKER_IMPORTS"):      # inside a ray worker the root logger may have no INFO handler
    logging.basicConfig(level=logging.INFO)
    log.info = lambda m, *a: print("[gfx906_fast worker] " + (m % a if a else m), flush=True)   # worker logs: INFO is dropped, print is shown
    log.warning = log.info
MODE = os.environ.get("GFX906_INT8", "fp16").strip().lower()
STATS = {"calls": 0}
# GFX906_SYNC = off | attn | all: torch.cuda.synchronize() after each attention call / also after each int8 linear. Test arm for
# the 2026-11-21 21:19 ET finding that H3 video ran a step in 123 s under the (synchronizing) profiler and none in 15 min without.
SYNC = os.environ.get("GFX906_SYNC", "off").strip().lower()
NANCHECK = os.environ.get("GFX906_NANCHECK", "0") == "1"   # debugging: report the first int8 linears whose output is not finite
PROF = {}


def install_int8():
    import comfy_kitchen as ck
    from comfy_kitchen.registry import registry
    import comfy_kitchen.backends.eager.quantization as eq
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    work = torch.float16 if MODE in ("fp16", "fp16n") else torch.float32
    NORM = MODE == "fp16n"
    T8 = None
    if MODE == "i8":
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "i8"))
            import tensile_i8 as T8
            T8._load()
            log.info("gfx906_fast: GFX906_INT8=i8 -> tensile_i8 (%d assembly solutions, %s)", len(T8.solutions()), T8._S.get("lib"))
        except Exception as e:      # no kernels / no HIP: keep running on the overflow-proof fp16 path
            log.warning("gfx906_fast: GFX906_INT8=i8 unavailable (%r): using fp16n", e)
            T8, NORM, work = None, True, torch.float16
    # GFX906_GEMV = 1 (2026-12-09, default 0): with fp32 math, calls with <= GFX906_GEMV_MAXM (16) rows - LLM decode steps (the
    # Ideogram 4.6 magic prompt's Qwen3-VL-8B generate()) - run gemv/gemv_i8.py: int8 codes read once, fp32 accumulation, the scale
    # applied after the dot product (same numbers, other rounding order) instead of writing the whole weight as fp32 per call.
    GV = None
    GEMV_MAXM = int(os.environ.get("GFX906_GEMV_MAXM", "16"))
    if os.environ.get("GFX906_GEMV", "0").strip() == "1" and work == torch.float32 and T8 is None:
        try:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemv"))
            import gemv_i8 as GV
            log.info("gfx906_fast: GFX906_GEMV=1 -> int8 GEMV for calls with <= %d rows", GEMV_MAXM)
        except Exception as e:
            log.warning("gfx906_fast: GFX906_GEMV unavailable (%r): fp32 dequant path for every call", e)
            GV = None
    actual_mode = "i8" if T8 is not None else ("fp16n" if NORM else MODE)
    CHUNK = int(os.environ.get("GFX906_I8_CHUNK_MB", "512")) << 20
    ONE16 = torch.ones((), dtype=torch.float16)
    seen = set()
    rotate, dequant = _rotate_activation, torch.mul
    if PROF:
        rotate, dequant = PROF["timed"]("int8.rotate", rotate), PROF["timed"]("int8.dequant", dequant)

    def float_int8_linear(x, weight, weight_scale, bias=None, out_dtype=torch.bfloat16, convrot=False, convrot_groupsize=256,
                          input_act=None, input_act_weight=None, input_act_eps=0.0, residual=None, residual_scale=None):
        x = eq._apply_input_act(x, input_act, input_act_weight, input_act_eps)
        if x.shape[-1] != weight.shape[-1]:
            raise ValueError(f"Input and weight inner dimensions must match, got {x.shape[-1]} and {weight.shape[-1]}")
        weight = weight.to(device=x.device)
        scale = weight_scale.to(device=x.device, dtype=work).reshape(-1)
        if scale.numel() not in (1, weight.shape[0]):
            raise ValueError(f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)}")
        key = (tuple(weight.shape), bool(convrot), str(x.dtype))
        if key not in seen:
            seen.add(key)
            if len(seen) <= 12:
                log.info("gfx906_fast int8->%s linear: weight %s convrot=%s x %s out %s", actual_mode, key[0], convrot, x.dtype, out_dtype)
        x0 = x
        shape = x.shape
        if T8 is not None and shape[-1] % 4 == 0:
            # i8: W8A8 as stock. Rotate in fp32, kitchen's per-row quantizer, exact int8 GEMM in row chunks, scales in fp32.
            x = x.float()
            if convrot:
                h = _build_hadamard(convrot_groupsize, device=x.device, dtype=torch.float32)
                x = rotate(x, h, convrot_groupsize)
            q, xs = eq.quantize_int8_rowwise(x.reshape(-1, shape[-1]))
            del x
            w8 = weight.contiguous()
            m, n = q.shape[0], w8.shape[0]
            sc = weight_scale.to(device=q.device, dtype=torch.float32).reshape(1, -1)
            b32 = None if bias is None else bias.to(device=q.device, dtype=torch.float32).reshape(1, -1)
            out = torch.empty((m, n), dtype=out_dtype, device=q.device)
            rows = max(256, CHUNK // (4 * n) // 128 * 128)
            for i in range(0, m, rows):
                j = min(m, i + rows)
                y = T8.gemm_i8(q[i:j], w8).float().mul_(xs[i:j].float() * sc)
                if b32 is not None:
                    y.add_(b32)
                out[i:j] = y
                del y
            out = out.reshape(*shape[:-1], n)
        elif NORM:
            # fp16n: overflow-proof fp16 GEMM. Rotate in fp32, scale every row to |x| <= 1/div, multiply by the RAW int8 codes
            # (exact in fp16, |q| <= 127): any partial sum is <= 127 * K / div < 65504. Scales and bias are applied in fp32.
            x = x.float()
            if convrot:
                h = _build_hadamard(convrot_groupsize, device=x.device, dtype=torch.float32)
                x = rotate(x, h, convrot_groupsize)
            div = 1.0
            while 127.0 * shape[-1] / div >= 65000.0:
                div *= 2.0
            rs = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20).mul_(div)
            x = (x / rs).to(torch.float16)
            out = F.linear(x.reshape(-1, shape[-1]), dequant(weight, ONE16.to(x.device)))
            out = out.float().reshape(*shape[:-1], weight.shape[0]).mul_(rs)
            sc = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)
            out.mul_(sc)
            if bias is not None:
                out.add_(bias.to(device=x.device, dtype=torch.float32))
            out = out.to(out_dtype)
        elif GV is not None and x.numel() // shape[-1] <= GEMV_MAXM and shape[-1] % 16 == 0:
            # GFX906_GEMV: decode-size call -> int8 GEMV (fp32 accumulate), falls through to the dequant path if unsupported
            x = x.to(work)
            if convrot:
                h = _build_hadamard(convrot_groupsize, device=x.device, dtype=work)
                x = rotate(x, h, convrot_groupsize)
            x2 = x.reshape(-1, shape[-1]).contiguous()
            w8 = weight if weight.is_contiguous() else weight.contiguous()
            if GV.supported(x2, w8):
                out = GV.gemv_i8(x2, w8, scale, bias).to(out_dtype).reshape(*shape[:-1], weight.shape[0])
            else:
                w = dequant(weight, scale.reshape(-1, 1) if scale.numel() > 1 else scale)
                b = None if bias is None else bias.to(device=x.device, dtype=work)
                out = F.linear(x2, w, b)
                del w
                out = out.to(out_dtype).reshape(*shape[:-1], weight.shape[0])
        else:
            x = x.to(work)
            if convrot:
                h = _build_hadamard(convrot_groupsize, device=x.device, dtype=work)
                x = rotate(x, h, convrot_groupsize)
            w = dequant(weight, scale.reshape(-1, 1) if scale.numel() > 1 else scale)   # int8 * fp -> fp, one pass
            b = None if bias is None else bias.to(device=x.device, dtype=work)
            out = F.linear(x.reshape(-1, shape[-1]), w, b)
            del w
            out = out.to(out_dtype).reshape(*shape[:-1], weight.shape[0])
        STATS["calls"] += 1
        if NANCHECK and STATS.get("nan", 0) < 6 and not bool(torch.isfinite(out).all()):
            STATS["nan"] = STATS.get("nan", 0) + 1
            xin = x0.float()
            log.warning("gfx906_fast NANCHECK: non-finite output at int8 linear call %d, weight %s; input finite=%s absmax=%.4g; rotated absmax=%.4g; out_dtype %s",
                        STATS["calls"], tuple(weight.shape), bool(torch.isfinite(xin).all()), float(torch.nan_to_num(xin, 0, 0, 0).abs().max()),
                        float(torch.nan_to_num(x.float(), 0, 0, 0).abs().max()), out_dtype)
        if SYNC == "all":
            torch.cuda.synchronize()
        return eq._apply_residual(out, residual, residual_scale)

    orig_get = registry.get_implementation

    def get_implementation(name, *a, **kw):
        if name == "int8_linear":
            return float_int8_linear
        return orig_get(name, *a, **kw)

    registry.get_implementation = get_implementation
    eq.int8_linear = float_int8_linear
    log.info("gfx906_fast: int8_linear -> %s GEMM (GFX906_INT8=%s)", actual_mode, MODE)


def install_vae_free():
    """GFX906_VAE_FREE_GB (default 14; 0 = stock): before a VAE decode / encode, if less than that many GB are free on the card,
    unload the other models first. On gfx906 the video VAEs run eager attention whose memory ComfyUI under-estimates (LTX 2.5
    decode OOM beside the resident 21 GB transformer, 2026-11-21 17:19 ET). Reload from pinned RAM costs ~1 s per 20 GB."""
    need = float(os.environ.get("GFX906_VAE_FREE_GB", "14")) * 2**30
    if need <= 0:
        return
    import comfy.sd, comfy.model_management as mm

    def wrap(name):
        orig = getattr(comfy.sd.VAE, name)

        def inner(self, *a, **kw):
            try:
                free = mm.get_free_memory(self.device)
                if free < need:
                    log.info("gfx906_fast: %.1f GB free before VAE.%s -> unloading other models", free / 2**30, name)
                    mm.unload_all_models(); mm.soft_empty_cache()
            except Exception:
                log.exception("gfx906_fast: vae free failed")
            return orig(self, *a, **kw)
        setattr(comfy.sd.VAE, name, inner)
    for n in ("decode", "decode_tiled", "encode", "encode_tiled"):
        wrap(n)
    log.info("gfx906_fast: VAE calls free the card below %.0f GB free", need / 2**30)


def install_full_load():
    """GFX906_FULL_LOAD_GB (default 4; 0 = stock): ComfyUI's inference-memory estimate for video models is far above what the
    chunked attention on gfx906 needs, so a 21 GB transformer was loaded only 12 GB deep on a 32 GB card and streamed the rest
    every step (h3-video, 2026-11-21 17:17 ET: no step finished in 9 min). When the requested models fit the card with at least
    this much headroom, cap the estimate so they load completely."""
    head = float(os.environ.get("GFX906_FULL_LOAD_GB", "4")) * 2**30
    if head <= 0:
        return
    import comfy.model_management as mm
    orig = mm.load_models_gpu

    def load_models_gpu(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False):
        try:
            dev = mm.get_torch_device()
            size = sum(m.model_size() for m in models if getattr(m, "load_device", None) == dev)
            cap = mm.get_total_memory(dev) - size * 1.1 - mm.extra_reserved_memory() - 2**30
            if size > 0 and cap >= head:
                if memory_required > cap:
                    log.info("gfx906_fast: inference estimate %.1f GB capped to %.1f GB so %.1f GB of models load completely",
                             memory_required / 2**30, cap / 2**30, size / 2**30)
                    memory_required = cap
                if minimum_memory_required is not None and minimum_memory_required > cap:
                    minimum_memory_required = cap
        except Exception:
            log.exception("gfx906_fast: full-load cap failed")
        return orig(models, memory_required=memory_required, force_patch_weights=force_patch_weights,
                    minimum_memory_required=minimum_memory_required, force_full_load=force_full_load)

    mm.load_models_gpu = load_models_gpu
    log.info("gfx906_fast: full-load cap active (headroom %.0f GB)", head / 2**30)


def install_te_reserve():
    """GFX906_TE_RESERVE_GB (default 0 = stock) - 2026-11-27 (Claude Code): when a TEXT ENCODER is loaded, keep this many GB of the
    card free for its activations (the rest of the encoder streams from pinned RAM, ComfyUI lowvram). The H3 ref2va prompt runs
    Qwen3-VL-32B on ~7.3k tokens with fp32 activations on gfx906; ComfyUI loaded the 25.9 GB encoder completely and the MLP then
    asked 716 MiB with 616 MiB free (results/swapjob-s1w1-ray4-attnbasic-20261127_083828)."""
    gb = float(os.environ.get("GFX906_TE_RESERVE_GB", "0"))
    if gb <= 0:
        return
    need = gb * 2**30
    import comfy.model_management as mm
    orig = mm.load_models_gpu

    def load_models_gpu(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False):
        try:
            if any("TEModel" in type(getattr(m, "model", None)).__name__ for m in models):
                log.info("gfx906_fast: text encoder load keeps %.0f GB free for activations (asked %.1f GB)", gb, memory_required / 2**30)
                memory_required = max(memory_required, need)
                minimum_memory_required = max(minimum_memory_required or 0, need)
        except Exception:
            log.exception("gfx906_fast: te reserve failed")
        return orig(models, memory_required=memory_required, force_patch_weights=force_patch_weights,
                    minimum_memory_required=minimum_memory_required, force_full_load=force_full_load)

    mm.load_models_gpu = load_models_gpu
    log.info("gfx906_fast: text encoder loads keep %.0f GB free", gb)


def install_conv3d():
    """GFX906_CONV3D = stock (default) | conv2d - 2026-11-27 (Claude Code). MIOpen's 3-D convolutions are slow on gfx906 (no CK
    grouped-conv library): the H3 video VAE encode of a 39-frame 1344x768 clip spent 187 of 210 s in F.conv3d (2856 calls, fp16,
    results/swapjob-vaetest39-prof-*). conv2d: the same convolution as kt conv2d calls over the folded (batch x time) axis, summed
    (out[t] = sum_k conv2d(x[t*st + k*dt], w[:, :, k])). Same math up to the summation order. Falls back to stock for anything
    it does not cover (string padding, non-5-D input)."""
    if os.environ.get("GFX906_CONV3D", "stock").strip().lower() != "conv2d":
        return
    orig = F.conv3d
    seen = set()

    def trip(v):
        return tuple(v) if isinstance(v, (tuple, list)) else (v, v, v)

    def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if isinstance(padding, str) or input.dim() != 5 or weight.dim() != 5:
            return orig(input, weight, bias, stride, padding, dilation, groups)
        st, sh, sw = trip(stride); pt, ph, pw = trip(padding); dt, dh, dw = trip(dilation)
        kt = weight.shape[2]
        if pt:
            input = F.pad(input, (0, 0, 0, 0, pt, pt))
        n, c, t, h, w = input.shape
        to = (t - dt * (kt - 1) - 1) // st + 1
        if to <= 0:
            return orig(input, weight, bias, (st, sh, sw), (0, ph, pw), (dt, dh, dw), groups)
        key = (tuple(weight.shape), (st, sh, sw), str(input.dtype))
        if key not in seen and len(seen) < 16:
            seen.add(key); log.info("gfx906_fast conv3d->conv2d: weight %s stride %s %s", key[0], key[1], key[2])
        out = None
        for k in range(kt):
            xk = input[:, :, k * dt: k * dt + st * (to - 1) + 1: st]          # (n, c, to, h, w)
            xk = xk.transpose(1, 2).reshape(n * to, c, h, w)
            yk = F.conv2d(xk, weight[:, :, k], bias if k == 0 else None, (sh, sw), (ph, pw), (dh, dw), groups)
            out = yk if out is None else out.add_(yk)
            del xk, yk
        ho, wo = out.shape[-2], out.shape[-1]
        return out.reshape(n, to, -1, ho, wo).transpose(1, 2).contiguous()

    F.conv3d = conv3d
    torch.conv3d_gfx906_orig = orig
    log.info("gfx906_fast: F.conv3d -> conv2d sum over the time kernel (GFX906_CONV3D=conv2d)")


def install_ray_host_free():
    """GFX906_RAY_HOST_FREE = 0 (default) | 1 - 2026-11-27 (Claude Code). On a Raylight lane the host process shares card 0 with
    Ray worker 0. ComfyUI keeps the host's models (the 25.7 GB Qwen3-VL text encoder after the H3 reference conditioning) on the
    card, so worker 0 could not even allocate 6 MB for its comm test (results/swapjob-s1w1-ray4-tereserve-20261127_085034:
    "Failed to CUDA calloc 6291456 bytes"). 1: before any Ray* / XFuser* node runs, the host unloads its models to RAM and empties
    its cache (they reload from pinned RAM if a later host node needs them)."""
    if os.environ.get("GFX906_RAY_HOST_FREE", "0") != "1":
        return
    import sys, threading, time, inspect
    if not sys.argv or not sys.argv[0].endswith("main.py"):     # the ComfyUI host process only, not the Ray workers
        return

    def wrap_all():
        import nodes
        import comfy.model_management as mm
        t0 = time.time()
        while "RayInitializerAdvanced" not in nodes.NODE_CLASS_MAPPINGS and time.time() - t0 < 600:
            time.sleep(1)
        time.sleep(5)          # the other Ray node packs register in the same pass
        done = []
        for name, cls in list(nodes.NODE_CLASS_MAPPINGS.items()):
            if not (name.startswith("Ray") or name.startswith("XFuser")):
                continue
            fn_name = getattr(cls, "FUNCTION", None)
            raw = inspect.getattr_static(cls, fn_name, None) if fn_name else None
            if raw is None:
                continue
            kind = type(raw) if isinstance(raw, (classmethod, staticmethod)) else None
            fn = raw.__func__ if kind else raw
            if not callable(fn) or getattr(fn, "_gfx906_host_free", False):
                continue

            def make(fn, name):
                def inner(*a, **kw):
                    try:
                        if mm.current_loaded_models:
                            dev = mm.get_torch_device()
                            before = mm.get_free_memory(dev)
                            mm.unload_all_models(); mm.soft_empty_cache()
                            log.info("gfx906_fast: host models unloaded before %s (card free %.1f -> %.1f GB)", name,
                                     before / 2**30, mm.get_free_memory(dev) / 2**30)
                    except Exception:
                        log.exception("gfx906_fast: ray host free failed")
                    return fn(*a, **kw)
                inner._gfx906_host_free = True
                return inner
            w = make(fn, name)
            setattr(cls, fn_name, kind(w) if kind else w)
            done.append(name)
        log.info("gfx906_fast: host frees its card before %d Ray/XFuser nodes (GFX906_RAY_HOST_FREE=1): %s", len(done), ", ".join(done))

    threading.Thread(target=wrap_all, daemon=True).start()


def install_te_drop():
    """GFX906_TE_DROP = 0 (default = stock) | 1 - 2026-12-03 (Claude Code). A text encoder that ComfyUI unloads from the card is DROPPED
    (its weights go to the meta device: no copy in RAM) instead of offloaded to RAM, and is re-read from its file the next time it has
    to encode. ComfyUI caches the conditioning, so the same prompt again never reloads it; a new prompt pays one file read. Why: on a
    Raylight pi-H3 lane the VAE-free unload before the first-frame encode copied the 26 GB Qwen3-VL int8 encoder to RAM, where it sat
    beside the Ray workers' 21 GB model loads; with the prod stacks up that pushed the lane over its RAM cap (2026-12-03: 7 of 15
    renders killed at 88 / 92 GiB). Host process only; only encoders loaded by comfy.sd.load_clip (CLIPLoader and friends), whose
    reload is the same call with the same arguments (same weights, same conditioning). When the card has room (file size + 2.5 GB
    free), the encoder is BUILT on the card (ComfyUI's initial_device, its stock path on big cards): the 2026-12-03 15f test showed the
    RAM build (26 GB) of a re-read on a warm 2-card lane colliding with the workers' 2 x 22 GB models in RAM (Ray kill at 84.5 / 88 GB). Built on the card the cold H3 text phase also fell 54.5 -> 18.0 s; same-seed renders
    40.7 dB vs the RAM-built path = the lane-to-lane floor (results/compare, HANDOFF 2026-12-03 14:00 ET)."""
    if os.environ.get("GFX906_TE_DROP", "0") != "1":
        return
    import sys, time
    if os.environ.get("RAYLIGHT_WORKER_IMPORTS") and not (sys.argv and sys.argv[0].endswith("main.py")):
        return
    import comfy.sd, comfy.model_management as mm
    meta = torch.device("meta")
    orig_load_clip = comfy.sd.load_clip

    def load_clip(ckpt_paths, embedding_directory=None, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION, model_options={},
                  disable_dynamic=False):
        opts = dict(model_options)
        try:     # build it straight on the card when it fits: weights go file cache -> GPU, no 26 GB copy in RAM (stock path of big cards)
            dev = mm.text_encoder_device()
            if "initial_device" not in opts and "load_device" not in opts and mm.is_device_cuda(dev):
                size = sum(os.path.getsize(x) for x in ckpt_paths); free = mm.get_free_memory(dev)
                if free > size + 2.5 * 2**30:      # on the card it takes its file size (25.3 GB); ~300-token prompts need < 1 GB more
                    opts["initial_device"] = dev
                    log.info("gfx906_fast: text encoder built on %s (%.1f GB file, %.1f GB free)", dev, size / 2**30, free / 2**30)
                else:
                    log.info("gfx906_fast: text encoder built in RAM (%.1f GB file, only %.1f GB free on %s)", size / 2**30, free / 2**30, dev)
        except Exception:
            log.exception("gfx906_fast: te-drop device choice failed (stock: built in RAM)")
            opts = dict(model_options)
        clip = orig_load_clip(ckpt_paths, embedding_directory, clip_type, opts, disable_dynamic)
        try:
            m = clip.cond_stage_model
            m._gfx906_reload = (list(ckpt_paths), embedding_directory, clip_type, dict(model_options), disable_dynamic)
            m._gfx906_te_drop = True
        except Exception:
            log.exception("gfx906_fast: te-drop tag failed (this encoder is offloaded to RAM as stock)")
        return clip
    comfy.sd.load_clip = load_clip

    orig_unload = mm.LoadedModel.model_unload

    def model_unload(self, memory_to_free=None, unpatch_weights=True):
        p = self.model
        if p is None or not unpatch_weights or not getattr(getattr(p, "model", None), "_gfx906_te_drop", False):
            return orig_unload(self, memory_to_free, unpatch_weights)
        keep = p.offload_device
        p.offload_device = meta                # the whole encoder, never a partial RAM copy
        try:
            r = orig_unload(self, None, unpatch_weights)
        finally:
            p.offload_device = keep
        log.info("gfx906_fast: text encoder %s dropped (no RAM copy; re-read from its file on the next new prompt)",
                 type(p.model).__name__)
        return r
    mm.LoadedModel.model_unload = model_unload

    orig_clip_load_model = comfy.sd.CLIP.load_model

    def clip_load_model(self, tokens={}):
        m = self.cond_stage_model
        args = getattr(m, "_gfx906_reload", None)
        if args is not None and any(t.is_meta for t in m.parameters()):
            t0 = time.time()
            new = load_clip(*args)
            old = self.patcher
            self.cond_stage_model, self.patcher, self.tokenizer = new.cond_stage_model, new.patcher, new.tokenizer
            for k in ("patches", "patches_uuid", "object_patches"):     # a clone's own patches (none on the H3 graphs)
                if hasattr(old, k) and getattr(old, k):
                    setattr(self.patcher, k, getattr(old, k))
            log.info("gfx906_fast: text encoder re-read from %s in %.1f s", ", ".join(os.path.basename(x) for x in args[0]),
                     time.time() - t0)
        return orig_clip_load_model(self, tokens)
    comfy.sd.CLIP.load_model = clip_load_model
    log.info("gfx906_fast: text encoders are dropped on unload and re-read from file (GFX906_TE_DROP=1)")


def install_na():
    """GFX906_NA = lean (default) | stock. kitchen's eager neighborhood attention (LTX 2.5 VAE: na3d / window_attention) assumes
    SDPA never materializes the scores on CUDA and stacks many tiles per call; on gfx906 SDPA is the math path, so one call asked
    for 11.3 GiB and the decode ran out of memory even on an emptied card (2026-11-21 20:55 ET). Lean: the same tiles and masks,
    but the attention is a manual matmul / in-place softmax / matmul, chunked over the stacked batch by free memory (manual bmm is
    also ~2x the SDPA math path here, micro-c0.txt). Same math, same precision."""
    if os.environ.get("GFX906_NA", "lean").strip().lower() != "lean":
        return
    import types
    import comfy_kitchen.backends.eager.na as ena
    frac = float(os.environ.get("GFX906_NA_MEM_FRAC", "0.3"))

    def lean_sdpa(q, k, v, attn_mask=None, scale=None, enable_gqa=False, **kw):
        b, nh, nq, hd = q.shape
        if enable_gqa and k.shape[1] != nh:
            r = nh // k.shape[1]
            k = k.repeat_interleave(r, dim=1); v = v.repeat_interleave(r, dim=1)
        nk = k.shape[2]
        if scale is None:
            scale = hd ** -0.5
        kt = k.transpose(-1, -2)
        if q.is_cuda:
            free = torch.cuda.mem_get_info(q.device)[0] + torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
        else:
            free = 8 * 2**30
        rows = max(1, int(free * frac) // max(1, nh * nq * nk * q.element_size() * 2))   # x2: scores + matmul workspace margin
        if rows >= b:
            rows = b
        out = torch.empty((b, nh, nq, v.shape[-1]), device=q.device, dtype=v.dtype)
        for i in range(0, b, rows):
            s = torch.matmul(q[i:i + rows], kt[i:i + rows])
            if scale != 1.0:
                s.mul_(scale)
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    s.masked_fill_(~attn_mask, float("-inf"))
                else:
                    s.add_(attn_mask)
            torch.softmax(s, dim=-1, out=s)
            out[i:i + rows] = torch.matmul(s, v[i:i + rows])
            del s
        return out

    ena.functional = types.SimpleNamespace(scaled_dot_product_attention=lean_sdpa)
    log.info("gfx906_fast: kitchen neighborhood attention -> lean manual attention (GFX906_NA=lean)")


def install_prof():
    """GFX906_PROF=1: profiling arm (NOT for timed runs: it synchronizes after every wrapped op). Cumulative seconds per op class,
    logged every 30 s while they change. Shows where a sampler step goes: int8 linear phases, plain linears, attention matmuls,
    softmax, norms, convs, casts."""
    if os.environ.get("GFX906_PROF", "0") != "1":
        return
    import threading, time
    tot, cnt = {}, {}
    depth = threading.local()

    def timed(name, fn):
        def inner(*a, **kw):
            if getattr(depth, "d", 0):                 # only the outermost wrapped op is charged
                return fn(*a, **kw)
            depth.d = 1
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tot[name] = tot.get(name, 0.0) + time.perf_counter() - t; cnt[name] = cnt.get(name, 0) + 1
                depth.d = 0
        return inner
    PROF["timed"] = timed; PROF["tot"] = tot; PROF["cnt"] = cnt
    for mod, names in ((torch, ("einsum", "bmm", "baddbmm", "matmul", "softmax", "cat", "stack", "addmm")),
                       (F, ("linear", "layer_norm", "group_norm", "rms_norm", "scaled_dot_product_attention", "conv1d", "conv2d", "conv3d",
                            "gelu", "silu", "interpolate", "softmax", "pad"))):
        for n in names:
            if hasattr(mod, n):
                setattr(mod, n, timed(f"{mod.__name__.split('.')[-1]}.{n}", getattr(mod, n)))
    for n in ("to", "float", "half", "softmax", "contiguous", "__matmul__", "clone"):
        setattr(torch.Tensor, n, timed(f"Tensor.{n}", getattr(torch.Tensor, n)))

    def report():
        last = None; t0 = time.perf_counter()
        while True:
            time.sleep(30)
            snap = sorted(tot.items(), key=lambda kv: -kv[1])
            if snap != last and snap:
                last = snap
                log.info("gfx906_fast PROF wall %.0f s | %s", time.perf_counter() - t0,
                         " | ".join(f"{k} {v:.1f}s/{cnt[k]}" for k, v in snap[:18]))
    threading.Thread(target=report, daemon=True).start()
    log.info("gfx906_fast: PROFILING ON (every wrapped op synchronizes; numbers are for attribution, not speed)")


_FLASH = {}


def flash_mod():
    """2026-12-09 (Claude Code): the gfx906 flash attention of La Ruota (BSD-3) with Renaissance's v7 forward kernel
    (Apache-2.0; github.com/Archimedes1618/renaissance), Linux port in flash/ (hipRTC + the HIP runtime torch loaded).
    Bench (results/flash-bench-c6-2026-12-09.txt, card 6, fp16 d128): 14.2-14.3 TFLOPS at 8k-40k tokens vs our lean bmm
    attention 6.4-11.9; error vs fp32 rel RMS 2.9e-4 (lean fp16 6.5e-4); no score matrix (no chunking, no 52 GiB SDPA).
    Loaded on first use (hipRTC compiles the kernel once per process, ~1-2 s). None when it cannot load (logged once)."""
    if "mod" not in _FLASH:
        try:
            import sys as _sys
            _d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flash")
            if _d not in _sys.path:
                _sys.path.insert(0, _d)
            import flash906
            flash906.waehle(os.environ.get("GFX906_FLASH_VARIANT", "v7"))
            turbo = os.environ.get("GFX906_FLASH_TURBO", "0").strip().lower() in ("1", "true", "on", "yes")
            flash906.TURBO = turbo
            if turbo:
                import flash_turbo906
                flash_turbo906.setze_variante(flash906.AVANTI128)
            _FLASH["mod"] = flash906
            log.info("gfx906_fast: flash attention loaded (variant %s, d256 %s, turbo %s, hiprtc %s)",
                     flash906.AVANTI128, flash906._hd256(flash906.AVANTI128), flash906.TURBO, flash906.HIPRTC)
        except Exception:
            log.exception("gfx906_fast: flash attention unavailable, using lean")
            _FLASH["mod"] = None
    return _FLASH["mod"]


FLASH_DIMS = (64, 128, 256)
FLASH_CHECK = [int(os.environ.get("GFX906_FLASH_CHECK", "0") or 0)]


def install_yunchang():
    """GFX906_YC = lean (default) | stock. Only where yunchang is importable (raylight workers, via RAYLIGHT_WORKER_IMPORTS).
    raylight's plain-torch attention (XFuser_attention TORCH_*) calls yunchang.kernels.pytorch_attn_forward = SDPA, which on
    gfx906 is the math path and materializes (heads/P) x S x S scores at once (H3 video: 26 / 13 / 6.5 GiB fp32 at P = 2 / 4 / 8,
    beside a 21 GB model). Lean: the same attention as manual matmul / in-place softmax / matmul, query rows chunked by free
    memory. Contract (yunchang kernels/attention.py): q, k, v = (batch, seq, heads, head_dim); returns (out same layout,
    lse (batch, heads, seq)); lse is zeros, as the stock math path returns (valid at ring_degree 1 only)."""
    yc_mode = os.environ.get("GFX906_YC", "lean").strip().lower()
    if yc_mode not in ("lean", "flash"):
        return
    try:
        from yunchang import kernels
    except Exception:
        return
    frac = float(os.environ.get("GFX906_ATTN_MEM_FRAC", "0.6"))
    # GFX906_YC_DTYPE = auto (default: the input dtype, as before) | fp16 - 2026-11-27 (Claude Code): the H3 ref2va swap runs
    # its ~94k-token joint attention in fp32 (int8 fp32 mode) at ~810 s/step on 4 cards vs 96 s on the workstation; fp16
    # halves the score traffic and doubles the gfx906 matmul rate. Scores are q*scale . k (|s| small), softmax is computed by
    # torch in fp32 internally for fp16 input; the output is cast back. CHANGES PIXELS slightly: gate with parity_qc.py.
    yc16 = os.environ.get("GFX906_YC_DTYPE", "auto").strip().lower() == "fp16"
    # GFX906_PV = plain (default) | auto - 2026-11-27 (Claude Code): the P@V bmm (scores (bh, rows, sk) @ v (bh, sk, d)) gets
    # an erratic rocBLAS kernel on gfx906 by size: 5.5 TF/s at sk 39884 / 23461 but 17-18 at 46962 / 17000; split into
    # 2048-key chunks summed in fp32 it is 15-16 TF/s at every size measured (tickets/pv_bench2.py, card 4). auto = on the
    # first call of each shape both are timed once and the faster one is kept. Same math up to the summation order.
    pv_mode = os.environ.get("GFX906_PV", "plain").strip().lower()
    pv_pick = {}

    def pv_split(sc, vh_):
        acc = None
        for j in range(0, sc.shape[2], 2048):
            y = torch.bmm(sc[:, :, j:j + 2048], vh_[:, j:j + 2048])
            acc = y.float() if acc is None else acc.add_(y)
        return acc.to(vh_.dtype)

    def pv(sc, vh_):
        if pv_mode != "auto":
            return torch.bmm(sc, vh_)
        key = (sc.shape[0], sc.shape[1], sc.shape[2], vh_.shape[2], str(sc.dtype))
        how = pv_pick.get(key)
        if how is None:
            import time as _t
            tms = {}
            for name, fn in (("plain", lambda: torch.bmm(sc, vh_)), ("split", lambda: pv_split(sc, vh_))):
                fn(); torch.cuda.synchronize(); t0 = _t.perf_counter(); r = fn(); torch.cuda.synchronize()
                tms[name] = _t.perf_counter() - t0
            how = pv_pick[key] = min(tms, key=tms.get)
            if len(pv_pick) <= 12:
                log.info("gfx906_fast P@V %s: plain %.0f ms, split-2048 %.0f ms -> %s", key[:4], tms["plain"] * 1e3,
                         tms["split"] * 1e3, how)
        return torch.bmm(sc, vh_) if how == "plain" else pv_split(sc, vh_)
    seen = set()

    def lean_attn_forward(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, *args, **kwargs):
        if causal or dropout_p:
            raise NotImplementedError("gfx906_fast lean yunchang kernel: causal / dropout not supported")
        b, sq, h, d = q.shape
        sk = k.shape[1]
        scale = d ** -0.5 if softmax_scale is None else softmax_scale
        odt = v.dtype
        # GFX906_YC = flash - 2026-12-09 (Claude Code): the gfx906 flash kernel (fp16 work, fp32 softmax state) when the head dim
        # is 64 / 128 / 256; anything else takes the lean path below. lse stays zeros as in the lean / stock math path.
        if yc_mode == "flash" and d in FLASH_DIMS and k.shape[3] == d and flash_mod() is not None:
            fkey = ("flash", b * h, sq, sk, str(q.dtype))
            if fkey not in seen and len(seen) < 6:
                seen.add(fkey); log.info("gfx906_fast yunchang flash attention: %d heads x %d x %d tokens, %s", b * h, sq, sk, odt)
            o = flash_mod().sdpa_fa(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), scale)
            return o.permute(0, 2, 1, 3).to(odt), torch.zeros((b, h, sq), device=q.device, dtype=odt)
        if yc16 and q.dtype == torch.float32:
            q, k, v = q.half(), k.half(), v.half()
        qh = (q * scale).permute(0, 2, 1, 3).reshape(b * h, sq, d)
        kt = k.permute(0, 2, 3, 1).reshape(b * h, d, sk).contiguous()
        vh = v.permute(0, 2, 1, 3).reshape(b * h, sk, d).contiguous()
        key = (b * h, sq, sk, str(q.dtype))
        if key not in seen and len(seen) < 6:
            seen.add(key); log.info("gfx906_fast yunchang lean attention: %d heads x %d x %d tokens, %s (work %s)", b * h, sq, sk, odt, q.dtype)
        free = torch.cuda.mem_get_info(q.device)[0] + torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
        per_row = b * h * sk * q.element_size() * 2.2
        rows = sq if per_row * sq <= free * frac else max(64, int(free * frac / per_row))
        out = torch.empty(b * h, sq, d, device=q.device, dtype=v.dtype)
        i = 0
        while i < sq:
            end = min(i + rows, sq)
            try:
                s = torch.bmm(qh[:, i:end], kt)
                s = s.softmax(dim=-1) if rows == sq else torch.softmax(s, dim=-1, out=s)
                out[:, i:end] = pv(s, vh)
                del s
                i = end
            except torch.OutOfMemoryError:
                s = None
                torch.cuda.empty_cache()
                if rows <= 64:
                    raise
                rows = max(64, rows // 2)
                log.warning("gfx906_fast yunchang lean attention: out of memory, query chunk now %d rows", rows)
        out = out.reshape(b, h, sq, d).permute(0, 2, 1, 3).to(odt)
        lse = torch.zeros((b, h, sq), device=q.device, dtype=odt)
        return out, lse

    kernels.pytorch_attn_forward = lean_attn_forward
    log.info("gfx906_fast: yunchang.kernels.pytorch_attn_forward -> %s attention (GFX906_YC=%s)", yc_mode, yc_mode)


try:
    install_yunchang()
except Exception:
    log.exception("gfx906_fast: yunchang install failed")

try:
    install_prof()
except Exception:
    log.exception("gfx906_fast: prof install failed")

def install_attn():
    """GFX906_ATTN = stock (default) | lean | fp16 | flash (2026-12-09: gfx906 flash kernel for unmasked calls, else lean). Replaces the body of ComfyUI's active attention function (sub-quadratic by
    default on gfx906; measured 2026-11-21: Qwen edit 20.2 s/it sub-quad vs 9.3 s/it --use-split-cross-attention, and the
    profile says the score matrix traffic, not the GEMM flops, is the cost: 24 heads x 8.5k x 8.5k fp32 = 7 GB per attention).
    lean: same dtype as stock; q is pre-scaled (no extra pass over the scores), softmax in place, query rows chunked by free
          memory only when needed. Same math as split attention up to rounding order.
    fp16: lean, but q/k/v are cast to fp16 first when they arrive fp32 (halves the score traffic). CHANGES PIXELS slightly:
          gate with tools/comfy_compare.py before use."""
    mode = os.environ.get("GFX906_ATTN", "stock").strip().lower()
    if mode not in ("lean", "fp16", "flash"):
        return
    import comfy.ldm.modules.attention as A
    import comfy.model_management as mm
    import comfy.ops
    frac = float(os.environ.get("GFX906_ATTN_MEM_FRAC", "0.7"))
    seen = set()

    def fast_attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if skip_reshape:
            b, _, _, dim_head = q.shape
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
        scale = kwargs.get("scale", dim_head ** -0.5)
        # GFX906_ATTN = flash - 2026-12-09 (Claude Code): unmasked attention with head dim 64 / 128 / 256 runs the gfx906 flash
        # kernel (fp16 work, output in the input dtype); masked or GQA calls and other head dims take the lean path below.
        if mode == "flash" and mask is None and dim_head in FLASH_DIMS and not kwargs.get("enable_gqa", False) \
                and flash_mod() is not None:
            if skip_reshape:
                qh, kh, vh = q, k, v
            else:
                qh, kh, vh = (t.reshape(b, -1, heads, dim_head).permute(0, 2, 1, 3) for t in (q, k, v))
            fkey = ("flash", b * heads, qh.shape[2], kh.shape[2], str(q.dtype))
            if fkey not in seen and len(seen) < 8:
                seen.add(fkey); log.info("gfx906_fast attention flash: %d heads x %d x %d tokens, in %s", b * heads, qh.shape[2], kh.shape[2], q.dtype)
            r = flash_mod().sdpa_fa(qh, kh, vh, scale)
            # GFX906_FLASH_CHECK = N (default 0): on the first N flash calls, log the error of 256 query rows x 2 heads vs an fp32
            # reference (and vs the same rows computed in fp16 by torch) - real activations, diagnosis only.
            if FLASH_CHECK[0] > 0:
                FLASH_CHECK[0] -= 1
                with torch.no_grad():
                    qs, ks, vs = qh[0, :2, :256].float(), kh[0, :2].float(), vh[0, :2].float()
                    ref = torch.softmax(qs @ ks.transpose(1, 2) * scale, -1) @ vs
                    h16 = (torch.softmax((qs.half() @ ks.half().transpose(1, 2)).float() * scale, -1).half() @ vs.half()).float()
                    got = r[0, :2, :256].float()
                    nrm = ref.pow(2).mean().sqrt().clamp_min(1e-12)
                    log.info("gfx906_fast FLASH_CHECK %s q %s |q|max %.3g |k|max %.3g |v|max %.3g: flash rel rms %.3e max %.3e;"
                             " torch-fp16 rel rms %.3e; nan %s", tuple(qh.shape), q.dtype, qs.abs().max().item(), ks.abs().max().item(),
                             vs.abs().max().item(), ((got - ref).pow(2).mean().sqrt() / nrm).item(), (got - ref).abs().max().item(),
                             ((h16 - ref).pow(2).mean().sqrt() / nrm).item(), bool(torch.isnan(r).any().item()))
            if not skip_output_reshape:
                r = r.permute(0, 2, 1, 3).reshape(b, -1, heads * dim_head)
            if SYNC in ("attn", "all"):
                torch.cuda.synchronize()
            return r
        if skip_reshape:
            if kwargs.get("enable_gqa", False):
                k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[-3], -3)
            q, k, v = map(lambda t: t.reshape(b * heads, -1, dim_head), (q, k, v))
        else:
            q, k, v = A._reshape_qkv_to_heads(q, k, v, b, heads, dim_head, kwargs.get("enable_gqa", False))
            q, k, v = map(lambda t: t.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head), (q, k, v))
        out_dtype = q.dtype
        work = torch.float16 if (mode == "fp16" and q.dtype in (torch.float32, torch.bfloat16)) else q.dtype
        q = (q * scale).to(work)
        kt = k.to(work).transpose(1, 2).contiguous()
        v = v.to(work).contiguous()
        bh, nq, nk = q.shape[0], q.shape[1], kt.shape[2]
        key = (bh, nq, nk, str(out_dtype))
        if key not in seen and len(seen) < 8:
            seen.add(key); log.info("gfx906_fast attention %s: %d heads x %d x %d tokens, in %s work %s", mode, bh, nq, nk, out_dtype, work)
        if mask is not None:
            bs = 1 if len(mask.shape) == 2 else mask.shape[0]
            mask = mask.reshape(bs, -1, mask.shape[-2], mask.shape[-1]).expand(b, heads, -1, -1).reshape(-1, mask.shape[-2], mask.shape[-1])
            if mask.dtype != torch.bool:
                mask = mask.to(work)
        per_row = bh * nk * q.element_size() * 2.2          # scores + bmm workspace / softmax temp margin
        rows = nq
        free = mm.get_free_memory(q.device)
        if per_row * nq > free * frac:
            rows = max(64, int(free * frac / per_row))
        r = torch.empty(bh, nq, v.shape[2], device=q.device, dtype=work)
        i = 0
        while i < nq:
            end = min(i + rows, nq)
            try:
                s = torch.bmm(q[:, i:end], kt)
                if mask is not None:
                    m = mask if mask.shape[-2] == 1 else mask[..., i:end, :]
                    if m.dtype == torch.bool:
                        s.masked_fill_(~m, float("-inf"))
                    else:
                        s.add_(m)
                s = soft(s)
                r[:, i:end] = torch.bmm(s, v)
                del s
                i = end
            except Exception as e:
                mm.raise_non_oom(e)
                s = None
                mm.soft_empty_cache(True)
                if rows <= 64:
                    raise
                rows = max(64, rows // 2)
                log.warning("gfx906_fast attention: out of memory, query chunk now %d rows", rows)
        del q, kt, v
        r = r.to(out_dtype).unsqueeze(0).reshape(b, heads, -1, dim_head)
        if not skip_output_reshape:
            r = r.permute(0, 2, 1, 3).reshape(b, -1, heads * dim_head)
        if SYNC in ("attn", "all"):
            torch.cuda.synchronize()
        return r

    state = {"inplace": True}

    def soft(s):
        if state["inplace"]:
            try:
                return torch.softmax(s, dim=-1, out=s)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise
                state["inplace"] = False
                log.warning("gfx906_fast attention: in-place softmax refused (%s), using a temp", str(e)[:80])
        return s.softmax(dim=-1)

    done = []
    for name in ("attention_sub_quad", "attention_split"):
        w = getattr(A, name)
        if w is not A.optimized_attention and w is not A.optimized_attention_masked:
            continue
        idx = w.__code__.co_freevars.index("func")
        w.__closure__[idx].cell_contents = fast_attention
        done.append(name)
    # GFX906_ATTN_BASIC = stock (default) | lean - 2026-11-27 (Claude Code): the text encoders ask for small_input attention
    # (llama.py / qwen_vl.py: optimized_attention_for_device(..., small_input=True)); without pytorch attention that is
    # attention_basic, which materializes all the scores at once. The H3 ref2va prompt (Qwen3-VL-32B + a 141-frame reference
    # video, ~10k tokens x 64 heads) asked 12.79 GiB in one einsum beside the 25.9 GB encoder and OOMed (results/swapjob-
    # probe-lean-20261127_082556). lean: the same chunked attention as above (same math, query rows chunked by free memory).
    if os.environ.get("GFX906_ATTN_BASIC", "stock").strip().lower() == "lean":
        w = A.attention_basic
        idx = w.__code__.co_freevars.index("func")
        w.__closure__[idx].cell_contents = fast_attention
        done.append("attention_basic")
    log.info("gfx906_fast: attention %s -> gfx906 %s attention (GFX906_ATTN=%s)", done, mode, mode)


try:
    install_attn()
except Exception:
    log.exception("gfx906_fast: attention install failed")

try:
    install_na()
except Exception:
    log.exception("gfx906_fast: na install failed")

try:
    install_full_load()
except Exception:
    log.exception("gfx906_fast: full-load install failed")

try:
    install_te_reserve()
except Exception:
    log.exception("gfx906_fast: te-reserve install failed")

try:
    install_conv3d()
except Exception:
    log.exception("gfx906_fast: conv3d install failed")

try:
    install_ray_host_free()
except Exception:
    log.exception("gfx906_fast: ray host free install failed")

try:
    install_te_drop()
except Exception:
    log.exception("gfx906_fast: te-drop install failed")

try:
    install_vae_free()
except Exception:
    log.exception("gfx906_fast: vae-free install failed")

if MODE in ("fp16", "fp16n", "fp32", "i8"):
    try:
        install_int8()
    except Exception:
        log.exception("gfx906_fast: install failed, int8 stays stock")
else:
    log.info("gfx906_fast: GFX906_INT8=%s, nothing patched", MODE)
