# Third-Party Notices & Attribution

This repository contains Linux ROCm ports of kernels and tools originally written for Windows / ZLUDA / ROCm-Windows, along with unmodified third-party kernel code. All original copyright notices and licenses are preserved.

## 1. Renaissance (`Archimedes1618/renaissance`)
- **Upstream:** https://github.com/Archimedes1618/renaissance (ported from commit `e7bd3624`)
- **License:** Apache License 2.0 (`LICENSE`, `kernels/flash/LICENSE-Apache-2.0-renaissance`)
- **Files derived from Renaissance:**
  - `kernels/flash/flash906.py` (Linux port of `scripts/flash_gfx906.py`: Flash Attention v6/v7 for `head_dim` 64, 128, 256)
  - `kernels/flash/flash_turbo906.py` (Linux port of `scripts/flash_turbo.py`: `v_dot4_i32_i8` int8 `Q·K^T` Flash Turbo v7 for `head_dim` 128 and 256)
  - `kernels/i8/tensile_i8.py` & `bench/rocblas_int8_probe.py` (direct rocBLAS Tensile `4xi8I_HPA` int8 GEMM concept inspired by Renaissance's `scripts/w8a8.py` / `rocblas_int8_probe.py`, implemented from scratch for Linux ROCm Tensile `.co`/`.dat` code objects)
- **What changed for Linux ROCm:**
  - Replaced Windows `hiprtc07xx.dll` / `amdhip64.dll` / `LoadLibraryEx` loaders and hipRTC 5.7 `exp2` workarounds with Linux ROCm `libhiprtc.so` discovery and reuse of the process's already-mapped `libamdhip64.so` (via `/proc/self/maps`).
  - Added 16-byte pointer alignment guard in `flash_turbo906.unterstuetzt()` matching `fa_gfx906._prepara`.
  - All HIP kernel sources and launch math are preserved from upstream.

## 2. La Ruota Flash Attention (`fa_gfx906.py`)
- **Copyright:** Copyright (c) 2026 2 Solution
- **License:** BSD 3-Clause License (`kernels/flash/LICENSE-BSD3`)
- **Files:** `kernels/flash/fa_gfx906.py` (included unchanged, and mirrored under `comfyui_node/gfx906_fast/flash/`).
