# gfx906-enlightenment-linux

Linux ROCm port of [Archimedes1618/renaissance](https://github.com/Archimedes1618/renaissance) (`@e7bd3624`) Flash Attention & INT8 acceleration for **AMD Instinct MI50 / MI60 (`gfx906`, Vega 20)**, plus a drop-in **ComfyUI** custom node pack (`gfx906_fast`).

Verified on **AMD Instinct MI50 32 GB** (`gfx906`), Linux ROCm 10.1 / PyTorch 2.14.1+gfx906, ComfyUI 0.46.0 & 0.48.0.

---

## What's Included

### 1. Standalone Linux Kernels (`kernels/`)
- **`kernels/flash/flash906.py`** — Linux port of Renaissance's `scripts/flash_gfx906.py` wrapping La Ruota's `fa_gfx906.py` (BSD-3) with Renaissance's **Flash v6/v7** kernels for `head_dim ∈ {64, 128, 256}` (FP16/BF16, compiles on first use via ROCm `libhiprtc.so` and launches on PyTorch's active stream via the already-mapped `libamdhip64.so`).
- **`kernels/flash/flash_turbo906.py`** — Linux port of Renaissance's `scripts/flash_turbo.py`: **Flash Turbo v7** (`v_dot4_i32_i8` SageAttention-style `int8 Q·K^T`, FP16 `P·V`) for `head_dim ∈ {128, 256}`.
- **`kernels/i8/tensile_i8.py`** — Exact `int8 × int8 → int32` W8A8 GEMM launcher that directly loads and dispatches rocBLAS's own shipped `TensileLibrary_Type_4xi8I_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx906.{co,dat}` assembly kernels (82 solutions, **35–42 TOPS** on MI50). Includes a zero-dependency pure-Python msgpack fallback when `msgpack` is not installed.
  - *Why this is needed:* Modern rocBLAS (`>= 4`) dropped host routing for `Int8x4`, causing `rocblas_gemm_ex(i8, i8 -> i32)` to hit slow 6–10 TOPS fallbacks and `torch._int_mm` (hipBLASLt) to fail with `HIPBLAS_STATUS_INVALID_VALUE` on `gfx906` — even though the tuned assembly kernels still ship inside `/opt/rocm/.../lib/rocblas/library/gfx906/`.
- **`kernels/gemv/gemv_i8.py`** — hipRTC weight-only `int8` GEMV kernel (`M ≤ 16`) for fast LLM / text-encoder token decode on `gfx906`.

### 2. Drop-in ComfyUI Custom Node Pack (`comfyui_node/gfx906_fast/`)
Import-time acceleration patches (no new graph nodes; every switch can be reverted to stock via env vars):

| Env Var | Values | Purpose |
|---|---|---|
| `GFX906_ATTN` | `flash` \| `lean` \| `stock` | Route ComfyUI `optimized_attention` through `flash906` (`v7` D64/D128/D256) |
| `GFX906_FLASH_TURBO` | `0` (default) \| `1` | Enable `flash_turbo906` (`int8 Q·K^T` for `head_dim` 128 & 256) |
| `GFX906_INT8` | `i8` \| `fp16n` \| `fp16` \| `fp32` \| `stock` | Replace broken `comfy_kitchen` `int8_linear` (`i8` = exact W8A8 via `tensile_i8`; `fp16n` = overflow-proof FP16 GEMM; `fp32` = exact FP32 ref) |
| `GFX906_CONV3D` | `conv2d` \| `stock` | Decompose 3D VAE `F.conv3d` over `k_t` into `F.conv2d` (avoids slow/OOMing MIOpen 3D conv on `gfx906`) |
| `GFX906_GEMV` | `0` \| `1` | Use `gemv_i8` for `M ≤ 16` decode steps in `fp32` mode |

### 3. Benchmarks (`bench/`)
- `bench/flash_bench.py` — Flash v7 & Turbo v7 vs lean BMM attention vs PyTorch SDPA (`BENCH_D=128` or `256`)
- `bench/tensile_i8_bench.py` — Exactness vs FP64, GEMM TOPS, and W8A8 `int8_linear` speed
- `bench/gemv_i8_bench.py` — `gemv_i8` accuracy and GB/s at Qwen3-VL-8B shapes
- `bench/rocblas_int8_probe.py` — Probes stock `librocblas.so` `rocblas_gemm_ex` int8 behavior

---

## Quick Usage

### Standalone PyTorch (Flash Attention & Flash Turbo)
```python
import sys, torch
sys.path.insert(0, "kernels/flash")
import flash906

# q, k, v: [B, H, S, D], float16 or bfloat16, D in {64, 128, 256}
q = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)

out = flash906.sdpa_fa(q, k, v)              # Flash v7 (FP16)
out_turbo = flash906.sdpa_fa(q, k, v, turbo=True)  # Flash Turbo v7 (int8 Q·K^T, D=128/256)
```

### Standalone PyTorch (`tensile_i8` W8A8 GEMM)
```python
import sys, torch
sys.path.insert(0, "kernels/i8")
import tensile_i8

x8 = torch.randint(-128, 128, (4096, 4608), device="cuda", dtype=torch.int8)
w8 = torch.randint(-128, 128, (13824, 4608), device="cuda", dtype=torch.int8)
y32 = tensile_i8.gemm_i8(x8, w8)  # exact int32 [4096, 13824] == x8.int() @ w8.int().T
```

### ComfyUI Drop-In
Copy `comfyui_node/gfx906_fast` into `<ComfyUI>/custom_nodes/gfx906_fast` and start ComfyUI with your desired switches, e.g.:
```bash
GFX906_INT8=i8 GFX906_ATTN=flash GFX906_FLASH_TURBO=1 GFX906_CONV3D=conv2d \
  python3 main.py --disable-dynamic-vram
```

### Environment Variables for Non-Standard ROCm Paths
- `GFX906_FLASH_HIPRTC=/path/to/libhiprtc.so` — override `libhiprtc.so` discovery
- `GFX906_I8_LIB=/path/to/rocblas/library/gfx906` — override Tensile `4xi8I_HPA` `.co`/`.dat` directory
- `GFX906_I8_CACHE=~/.cache/tensile_i8` — cache directory if `clang-offload-bundler` unbundling is needed

---

## Measured Numbers on 1× AMD Instinct MI50 32 GB (`gfx906`)

### Kernel Benchmarks
- **Flash Attention `D=256`, 18 heads** (Ideogram 4.6 shapes):
  - `L=4,416`: alt `42.9 ms` (8.4 TF) → **v7 `33.9 ms` (10.6 TF)** → **Turbo v7 `22.6 ms` (15.9 TF, 1.90×)**
  - `L=16,500`: alt `601.5 ms` → **v7 `477.4 ms` (10.5 TF)** → **Turbo v7 `309.3 ms` (16.2 TF, 1.94×)**
- **Flash Attention `D=128`, 56 heads** (video DiT shapes):
  - `L=8,192`: **v7 `134.6 ms`** → **Turbo v7 `111.0 ms` (17.3 TF, 1.21×)**
  - `L=15,787`: **v7 `500.8 ms`** → **Turbo v7 `411.9 ms` (17.4 TF, 1.22×)**
- **Tensile W8A8 `int8` GEMM (`tensile_i8.py`)**:
  - Exact `int32` match against FP64 reference across all tested shapes; **37–42.5 TOPS** vs ~18–20 TFLOPS FP16 / ~10–12 TFLOPS FP32.

### End-to-End ComfyUI Wall Times (1× MI50 32 GB)
- **Ideogram 4.6 Dev (1 MP `832×1248`, 12 steps):** `112.7 s` (`fp32`) → `79.8 s` (`fp16n` + v7) → `51.4 s` (`i8` + v7) → **`47.2 s`** (`i8` + Turbo v7, **2.37×**)
- **Ideogram 4.6 Dev (2 MP `1184×1760`, 12 steps):** `169.9 s` (`fp16n` + v7) → `122.3 s` (`i8` + v7) → **`106.3 s`** (`i8` + Turbo v7, **1.60×**)
- **MiniMax H3 Video Turbo (2 s, `864×480`, 56f, 8 steps):** `486.1 s` (lean `fp32`) → `348.7 s` (`fp32` + v7) → `172.4 s` (`i8` + v7) → **`163.1 s`** (`i8` + Turbo v7, **2.98×**)
- **RelayVSR x2 (`864×480` → `1728×960`, 56f):** **`43.4 s`** warm (`i8` + v7, 7.9 GiB VRAM)

---

## Requirements
- Linux with ROCm (`libamdhip64.so`, `libhiprtc.so`, and for `tensile_i8`: rocBLAS `library/gfx906/TensileLibrary_Type_4xi8I_HPA_*_gfx906.{co,dat}`)
- PyTorch built for ROCm `gfx906`
- AMD Vega 20 GPU (`gfx906`: MI50, MI60, Radeon VII)

## Credits & License
- Flash Attention v6/v7 & Flash Turbo v7 kernels and W8A8 concept: **[Archimedes1618/renaissance](https://github.com/Archimedes1618/renaissance)** (Apache-2.0)
- Base gfx906 Flash Attention (`fa_gfx906.py`): **La Ruota / 2 Solution** (BSD 3-Clause)
- See [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE](LICENSE) for full details.
