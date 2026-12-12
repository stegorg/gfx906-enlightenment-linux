"""flash_bench.py - 2026-12-09. gfx906 flash attention (tools/gfx906_flash: La Ruota kernel + Renaissance v7, Linux port) vs our
current attention (gfx906_fast lean: bmm -> in-place softmax -> P@V, split-K 2048 when faster = GFX906_PV=auto) vs torch SDPA,
fp16, head_dim 128, at MiniMax H3 shapes (56 heads; under raylight USP each rank holds 56/P heads over the full sequence).
Error: vs an fp32 reference on 256 query rows of 2 heads (max abs, rel RMS). TFLOPS = 4*BH*Sq*Sk*D / t.
Run in our ComfyUI image on one EMPTY card (see rocblas_int8_probe.py for the podman line), with -v tools:/t:ro."""
import os, sys, time
import torch
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "kernels", "flash"))
import flash906  # noqa: E402

D = int(os.environ.get("BENCH_D", "128"))


def lean(q, k, v):          # q,k,v (BH, S, D) fp16 -> (BH, S, D); the pack's yunchang lean path, no chunking needed here
    scale = D ** -0.5
    out = torch.empty_like(q)
    free = torch.cuda.mem_get_info()[0]
    rows = max(64, min(q.shape[1], int(free * 0.6 / (q.shape[0] * k.shape[1] * 2 * 2.2))))
    kt = k.transpose(1, 2).contiguous()
    for i in range(0, q.shape[1], rows):
        s = torch.bmm(q[:, i:i + rows] * scale, kt)
        torch.softmax(s, dim=-1, out=s)
        acc = None
        for j in range(0, s.shape[2], 2048):           # split-K P@V (GFX906_PV=auto picks this at H3 sizes)
            y = torch.bmm(s[:, :, j:j + 2048], v[:, j:j + 2048])
            acc = y.float() if acc is None else acc.add_(y)
        out[:, i:i + rows] = acc.to(q.dtype)
        del s
    return out


def timeit(fn, reps):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps


def main():
    print(torch.__version__, torch.cuda.get_device_name(0), "hiprtc", flash906.HIPRTC, "hip", flash906.HIPLIB)
    shapes = [int(x) for x in os.environ.get("BENCH_S", "8192,15787,39884").split(",")]
    heads = [int(x) for x in os.environ.get("BENCH_BH", "56,28").split(",")]
    g = torch.Generator(device="cuda").manual_seed(0)
    print(f"{'BH':>3} {'S':>6} | {'method':12s} {'ms':>9} {'TFLOPS':>7} | {'max abs':>9} {'rel rms':>9}")
    for bh in heads:
        for s in shapes:
            q, k, v = (torch.randn(1, bh, s, D, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))
            qr, kr, vr = q[0, :2, :256].float(), k[0, :2].float(), v[0, :2].float()
            ref = torch.softmax(qr @ kr.transpose(1, 2) * D ** -0.5, -1) @ vr
            fl = 4 * bh * s * s * D
            reps = 3 if s > 20000 else 6
            meths = []
            for var, turbo in (("v7", False), ("v7", True), ("alt", False)):
                def f(var=var, turbo=turbo):
                    flash906.waehle(var); flash906.TURBO = turbo; return flash906.sdpa_fa(q, k, v)
                meths.append((f"flash {var}{'+tb' if turbo else ''}", f))
            meths.append(("lean+pvsplit", lambda: lean(q[0], k[0], v[0]).unsqueeze(0)))
            if s <= 16384:
                meths.append(("torch sdpa", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)))
            for name, fn in meths:
                try:
                    o = fn(); torch.cuda.synchronize()
                    e = o[0, :2, :256].float() - ref
                    t = timeit(fn, reps)
                    print(f"{bh:3d} {s:6d} | {name:12s} {t * 1e3:9.1f} {fl / t / 1e12:7.2f} | {e.abs().max().item():9.2e} "
                          f"{(e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item():9.2e}", flush=True)
                    del o
                except Exception as ex:
                    print(f"{bh:3d} {s:6d} | {name:12s} FAILED {type(ex).__name__}: {str(ex)[:120]}", flush=True)
                torch.cuda.empty_cache()
            del q, k, v


if __name__ == "__main__":
    main()
