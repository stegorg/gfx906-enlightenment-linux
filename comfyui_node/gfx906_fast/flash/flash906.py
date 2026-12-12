# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Anbindung der gfx906-Flash-Attention aus La Ruota (third_party/la_ruota_flash/fa_gfx906.py) an PyTorch.
Funktioniert mit beiden Umgebungen:
  - venv-zluda (CUDA-PyTorch ueber ZLUDA): hipRTC 5.7 aus dem HIP SDK (C:\\flux-train\\hip57), mit exp2-Ersatz;
  - venv-rocm (AMD-Wheel, ROCm 10.3, Marconi-Shim): hipRTC des Wheels (_rocm_sdk_core\\bin\\hiprtc07xx.dll).
Die Kernel laufen ueber die HIP-Laufzeit des Treibers (System32\\amdhip64.dll), die in beiden Faellen
auch PyTorch selbst verwendet (direkt bzw. ueber das Shim).

    from flash_gfx906 import sdpa_fa
    o = sdpa_fa(q, k, v)      # q,k,v: [B, H, S, D], D in {64,128,256}; Ausgabe im Typ von q
"""
# flash906.py - 2026-12-09 (Claude Code, comfy-movie): LINUX port of Renaissance's scripts/flash_gfx906.py
# (github.com/Archimedes1618/renaissance @e7bd3624, Apache-2.0, LICENSE-Apache-2.0-renaissance; updated from @a385af3e
# with commit a9623636: Flash v7 for head_dim 256 and Turbo routing for head_dim 128/256), which wraps the gfx906 flash
# attention of La Ruota (fa_gfx906.py here, UNCHANGED, BSD-3, LICENSE-BSD3). Changed vs upstream: only the loader (lines 13-71
# upstream: Windows hipRTC DLL paths, LoadLibraryEx, the hipRTC 5.7 exp2 substitute and its disk cache), _bus_hip (amdhip64.dll),
# and the module name flash_turbo -> flash_turbo906 -> ROCm's libhiprtc.so and the libamdhip64.so torch has already loaded.
# The kernel variants (_v6, _v7, _avanti128, _hd256, waehle), pruefe_geraet and sdpa_fa below are upstream's text.
import ctypes
import glob
import os
import sys

import torch

_HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HIER)
import fa_gfx906 as _fa  # noqa: E402

NATIV = True


def _loaded_lib(stem):
    """Path of a shared library already mapped into this process (the one torch uses), else None."""
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.rsplit(" ", 1)[-1].strip()
                if os.path.basename(p).startswith(stem):
                    return p
    except OSError:
        pass
    return None


torch.cuda.init()
HIPRTC = os.environ.get("GFX906_FLASH_HIPRTC") or next(
    (p for p in ["/opt/rocm/lib/libhiprtc.so"] + sorted(glob.glob("/opt/rocm*/lib/libhiprtc.so*"))
     + sorted(glob.glob("/opt/rocm/core-*/lib/libhiprtc.so*")) if os.path.exists(p)), None)
if HIPRTC is None:
    raise ImportError("flash906: libhiprtc.so not found (set GFX906_FLASH_HIPRTC)")
_fa._percorsi_hiprtc = lambda: [HIPRTC]
_fa._carica_dll = lambda p: ctypes.CDLL(p)
HIPLIB = _loaded_lib("libamdhip64.so") or "libamdhip64.so"
_fa._hip = ctypes.CDLL(HIPLIB)
_fa._hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3




def _ersetze(src, alt, neu):
    if src.count(alt) != 1:
        raise RuntimeError(f"flash_gfx906: Stelle im La-Ruota-Kernel nicht eindeutig gefunden: {alt[:60]!r}")
    return src.replace(alt, neu)


def _v6(src):
    """v5 plus zwei Aenderungen (29.11.2026, scripts\\flash_pv_probe.py), 86,0 statt 93,5 ms bei S=8704:
    - P·V liest V^T aus der LDS mit ds_read_b128 statt 32x ds_read_b32: jeder Thread haelt die Ausgabespalten
      d = 4*tc + 64*w + z statt d = tc + 16*u (gleiche Rechnung je Element, nur andere Zuordnung der Threads);
    - Zeilenmaximum und -summe ueber die 16 Lanes einer Zeile per DPP row_ror statt __shfl_xor (ds_bpermute).
      Maximum exakt gleich, die Summe entsteht je Lane in anderer Reihenfolge (~1 ulp)."""
    src = _ersetze(src, """                for (int u = 0; u < DU; ++u) {
                    const h2 vv = come_h2(KV[(kp4 + e) * VSTR + tc + 16 * u]);
                    #pragma unroll
                    for (int i = 0; i < RI; ++i) o[i][u] = DOT2(come_h2(el(pa[i], e)), vv, o[i][u]);
                }""", """                for (int w = 0; w < DU / 4; ++w) {
                    const u4 v4 = *(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(v4, z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                }""")
    src = _ersetze(src, "for (int u = 0; u < DU; ++u) riga[tc + 16 * u] = (f16)(o[i][u] * inv);",
                   "for (int u = 0; u < DU; ++u) riga[4 * tc + 64 * (u / 4) + (u % 4)] = (f16)(o[i][u] * inv);")
    for n_alt, n_neu in ((1, 8), (2, 4), (4, 2), (8, 1)):
        src = _ersetze(src, f"mx = fmaxf(mx, __shfl_xor(mx, {n_alt}, 16));", f"mx = fmaxf(mx, ROR16(mx, {n_neu}));")
        src = _ersetze(src, f"somma += __shfl_xor(somma, {n_alt}, 16);", f"somma = somma + ROR16(somma, {n_neu});")
    return ("#define ROR16(x, n) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, (x)), "
            "0x120 + (n), 0xF, 0xF, false))\n" + src)


def _v7(src):
    """v6 bei BC=64 plus (01.12.2026, scripts\\flash_zeitanteile.py ... flash_v7_pruefung.py), 1,23x gegen v6:
    - 64 statt 32 Keys je Block: 4x4-Registerkachel in Q*K^T, 8 dot2 je ds_read_b128 statt ~5,3 (war LDS-gebunden);
    - LDS "slot-major" ohne Padding: Q, K und P spaltenblockweise (Adresse = u4-Block * Zeilen*4 + Zeile*4), damit
      lesen 16 Lanes verschiedener Zeilen am selben Block verschiedene Banks (konfliktfrei, Adresse bleibt Basis +
      Konstante); Q 32 KB + K bzw. V^T 16 KB + P 16 KB = genau die 64 KB von gfx906;
    - P*V liest V^T fuer das naechste Schluesselpaar, bevor es mit dem aktuellen rechnet (128-VGPR-Grenze: sonst
      wird jeder Lesebefehl sofort abgewartet);
    - Dropout-Zweig entfernt (nur Inferenz: soglia 0, riscala 1 -> p * 1 = p);
    - V als u4 statt einzelner Dwords laden (scripts\flash_v7_vload.py, 1,25x statt 1,23-1,24x).
    Fehler gegen fp32 gleich v6 (9,9e-5, auch bei krummen Laengen und Sq != Sk); nicht bitgleich zu v6 (max 1,2e-4,
    andere Blockung des Online-Softmax). 125 VGPR, kein Scratch."""
    def ers(s, alt, neu):
        if s.count(alt) != 1:
            raise RuntimeError(f"flash_gfx906 v7: Stelle nicht eindeutig: {alt[:70]!r}")
        return s.replace(alt, neu)

    src = _v6(src)
    # Dropout raus
    src = ers(src, "        sr[i] = seme_riga(s0, s1, bh, r0 + tr + RS * i);\n", "")
    src = ers(src, "    unsigned int sr[RI];\n", "")
    src = ers(src, "(soglia == 0u || tenuto(sr[i], c0 + tc + 16 * j, soglia)) ? p * riscala : 0.0f", "p")
    # P*V: V^T des naechsten Schluesselpaars vorziehen
    src = ers(src, """            #pragma unroll
            for (int e = 0; e < 4; ++e)
                #pragma unroll
                for (int w = 0; w < DU / 4; ++w) {
                    const u4 v4 = *(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(v4, z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                }""", """            u4 vcur[DU / 4];
            #pragma unroll
            for (int w = 0; w < DU / 4; ++w) vcur[w] = *(const u4*)(KV + kp4 * VSTR + 4 * tc + 64 * w);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                u4 vnext[DU / 4];
                if (e < 3) {
                    #pragma unroll
                    for (int w = 0; w < DU / 4; ++w) vnext[w] = *(const u4*)(KV + (kp4 + e + 1) * VSTR + 4 * tc + 64 * w);
                }
                #pragma unroll
                for (int w = 0; w < DU / 4; ++w)
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(vcur[w], z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                if (e < 3) {
                    #pragma unroll
                    for (int w = 0; w < DU / 4; ++w) vcur[w] = vnext[w];
                }
            }""")
    # V global als u4 laden (je Thread ein Schluesselpaar x 4 Dword-Spalten) statt 8 einzelner Dwords (+1-2 %)
    src = ers(src, """        unsigned int va[NV], vz[NV];
        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const int k = c0 + 2 * (vk + n * (NT / D2));
            va[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;
            vz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;
        }
""", """        static_assert((BC / 2) * (D2 / 4) == NT, "V-Load: ein Paar x 4 Spalten je Thread");
        const int vp_ = t / (D2 / 4), vg_ = t % (D2 / 4), vk0 = c0 + 2 * vp_;  /* D2/4 Gruppen zu 8 Werten (128: 16) */
        u4 vA = {0u, 0u, 0u, 0u}, vB = {0u, 0u, 0u, 0u};
        if (vk0 < Sk) vA = *(const u4*)(Vp + (i64)vk0 * vs_ + 8 * vg_);
        if (vk0 + 1 < Sk) vB = *(const u4*)(Vp + (i64)(vk0 + 1) * vs_ + 8 * vg_);
""")
    src = ers(src, """        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const h2 ha = come_h2(va[n]), hz = come_h2(vz[n]);
            const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
            u2 x = {come_u(lo), come_u(hi)};
            *(u2*)(KV + (vk + n * (NT / D2)) * VSTR + 2 * vc) = x;
        }
""", """        {
            unsigned int w[8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const h2 ha = come_h2(el(vA, e)), hz = come_h2(el(vB, e));
                const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
                w[2 * e] = come_u(lo);
                w[2 * e + 1] = come_u(hi);
            }
            u4 w0 = {w[0], w[1], w[2], w[3]}, w1 = {w[4], w[5], w[6], w[7]};
            *(u4*)(KV + vp_ * VSTR + 8 * vg_) = w0;
            *(u4*)(KV + vp_ * VSTR + 8 * vg_ + 4) = w1;
        }
""")
    # LDS ohne Padding, Q/K/P slot-major
    src = ers(src, "#define QSTR (D2 + 4)", "#define QSTR (D2)")
    src = ers(src, "#define VSTR (HEAD_DIM + 4)", "#define VSTR (HEAD_DIM)")
    src = ers(src, "#define PSTR (BC / 2 + 4)", "#define PSTR (BC / 2)")
    src = ers(src, "        *(u4*)(dst + riga * QSTR + col) = x;", "        *(u4*)(dst + (col >> 2) * (righe * 4) + riga * 4) = x;")
    src = ers(src, "qa[i] = *(const u4*)(Qs + (tr + RS * i) * QSTR + c);",
              "qa[i] = *(const u4*)(Qs + (c >> 2) * (BR * 4) + (tr + RS * i) * 4);")
    src = ers(src, "kb[j] = *(const u4*)(KV + (tc + 16 * j) * QSTR + c);",
              "kb[j] = *(const u4*)(KV + (c >> 2) * (BC * 4) + (tc + 16 * j) * 4);")
    src = ers(src, "Ph[(tr + RS * i) * (2 * PSTR) + tc + 16 * j] = (f16)s[i][j];",
              "Ph[2 * (((tc + 16 * j) >> 3) * (BR * 4) + (tr + RS * i) * 4 + (((tc + 16 * j) >> 1) & 3))"
              " + ((tc + 16 * j) & 1)] = (f16)s[i][j];")
    return ers(src, "pa[i] = *(const u4*)(Ps + (tr + RS * i) * PSTR + kp4);",
               "pa[i] = *(const u4*)(Ps + (kp4 >> 2) * (BR * 4) + (tr + RS * i) * 4);")


def _avanti128(variante):
    """Vorwaertskernel fuer head_dim 128 waehlen (FLUX.2 klein: 24 Koepfe x 128). La Ruota selbst bleibt unveraendert.
      "alt": SORGENTE_AVANTI, 256 Threads, 64 Queries x 64 Keys, 178 VGPR -> eine Wavefront je SIMD (7,1 TFLOPS)
      "v5" : SORGENTE_AVANTI_256 (allgemein in NT/HEAD_DIM), 512 Threads, 128 x 32, 128 VGPR -> zwei je SIMD
             (10,0 TFLOPS, 1,38-1,41x; 16 Byte Scratch)
      "v2" : wie v5 mit 256 Threads, 64 x 32, 118 VGPR, ohne Scratch (9,4 TFLOPS, 1,32x)
      "v6" : v5 + V^T per ds_read_b128 + DPP-Zeilenreduktion (10,8 TFLOPS, 1,53x; siehe _v6)
      "v7" : v6 mit 64 Keys je Block, LDS slot-major ohne Padding, V-Pipeline, ohne Dropout (13,1-13,7 TFLOPS,
             1,23x gegen v6; siehe _v7). Nur Vorwaerts ohne Dropout (Server); das Training bleibt "alt".
    Messung 29.11.2026 (scripts\\flash_varianten.py): Fehler gegen fp32 bei allen gleich (9,9e-5), Abweichung zum alten
    Kernel max 1,2e-4 (fp16-Rundung, andere Blockung des Online-Softmax). Rueckwaertskernel unveraendert."""
    # Seit 01.12.2026 beliebig oft umschaltbar (Server: je Auftrag "flash": "v7"): Kernel und avanti werden immer vom
    # Original aus gesetzt (keine Huellen-Kette), uebersetzte Kernel bleiben je Variante im Speicher (kein Neukompilieren).
    global AVANTI128
    with _fa._lock:
        vorher = globals().get("AVANTI128")
        if vorher == variante:
            return
        if vorher is not None and ("fa_avanti", 128) in _fa._funzioni:
            _UEBERSETZT[vorher] = _fa._funzioni[("fa_avanti", 128)]
        if vorher is not None and ("fa_avanti", 256) in _fa._funzioni:
            _UEBERSETZT_256[_hd256(vorher)] = _fa._funzioni[("fa_avanti", 256)]
        AVANTI128 = variante
        _fa.kernel, _fa.avanti = _KERNEL_ORIG, _AVANTI_ORIG
        if variante != "alt":
            nt, br, bc = {"v5": (512, 128, 32), "v2": (256, 64, 32), "v6": (512, 128, 32),
                          "v7": (512, 128, 64)}[variante]
            src = _fa.SORGENTE_AVANTI_256.replace("#define BR 64", f"#define BR {br}").replace("#define BC 32",
                                                                                              f"#define BC {bc}")
            if variante == "v6":
                src = _v6(src)
            elif variante == "v7":
                src = _v7(src)

                def avanti(q, k, v, causale=False, scala=None, dropout=0.0, seme=0):
                    if dropout and q.shape[-1] == 128:
                        raise RuntimeError("Flash v7 rechnet ohne Dropout (FT_FLASH_AVANTI128=v6 oder alt verwenden)")
                    return _AVANTI_ORIG(q, k, v, causale, scala, dropout, seme)

                _fa.avanti = avanti

            src256 = {"v6": _v6, "v7": _v7}.get(_hd256(variante), lambda q: None)(_fa.SORGENTE_AVANTI_256)

            def kernel(nome, head_dim, _src=src, _nt=nt, _br=br, _src256=src256):
                if nome == "fa_avanti" and head_dim == 128:
                    return (f"#define NT {_nt}\n" + _src, _nt, _br)
                if nome == "fa_avanti" and head_dim == 256 and _src256:
                    return ("#define NT 512\n" + _src256, 512, 64)
                return _KERNEL_ORIG(nome, head_dim)

            _fa.kernel = kernel
        if variante in _UEBERSETZT:
            _fa._funzioni[("fa_avanti", 128)] = _UEBERSETZT[variante]
        else:
            _fa._funzioni.pop(("fa_avanti", 128), None)
        if _hd256(variante) in _UEBERSETZT_256:
            _fa._funzioni[("fa_avanti", 256)] = _UEBERSETZT_256[_hd256(variante)]
        else:
            _fa._funzioni.pop(("fa_avanti", 256), None)
    if "flash_turbo906" in sys.modules:  # Turbo-Kernel passend mitwechseln (v7-Bauart nur bei "v7")
        sys.modules["flash_turbo906"].setze_variante(variante)


def _hd256(variante):
    """Vorwaertskernel fuer head_dim 256 (Ideogram 4.6: 18 Koepfe x 256) je Variante, 512 Threads, 64 Queries x 32 Keys
    (BC 32 wegen des V-Ladewegs: (BC/2) * (D2/4) = NT). Bei L 4116: La Ruotas KERNEL_256 ("alt") 40,3 ms, v6 34,3 ms,
    v7 30,3 ms (10,3 TF); bei L 16500: 632 / 538 / 476 ms. Fehler gegen fp32 bei allen 2,8e-4 (10.12.2026; v7 brauchte
    die allgemeine V-Zuordnung t / (D2/4) statt t >> 4). 128 Queries sprengen die LDS."""
    return variante if variante in ("v6", "v7") else "alt"


_KERNEL_ORIG, _AVANTI_ORIG = _fa.kernel, _fa.avanti
_UEBERSETZT_256 = {}  # "v6"/"v7"/"alt" -> uebersetzter Vorwaertskernel D=256
_UEBERSETZT = {}  # Variante -> uebersetzter Vorwaertskernel D=128 (Eintrag aus _fa._funzioni)
_avanti128(os.environ.get("FT_FLASH_AVANTI128", "alt"))


def waehle(variante):
    """Vorwaertskernel D=128 fuer die folgenden Aufrufe: "v6" oder "v7" (der Turbo-Kernel wechselt mit)."""
    if variante not in ("alt", "v2", "v5", "v6", "v7"):
        raise ValueError(f"Flash-Variante {variante!r} unbekannt")
    _avanti128(variante)


def _bus_hip():
    hip = _fa._hip
    d = ctypes.c_int(-1)
    assert hip.hipGetDevice(ctypes.byref(d)) == 0
    buf = ctypes.create_string_buffer(64)
    assert hip.hipDeviceGetPCIBusId(buf, 64, d) == 0
    return int(buf.value.decode().split(":")[1], 16)


def pruefe_geraet(device=None):
    """Stellt sicher, dass das aktuelle HIP-Geraet (dort laufen die Kernel) dieselbe Karte ist wie das torch-Geraet."""
    device = torch.device(device or torch.cuda.current_device())
    torch.cuda.set_device(device)
    hip_bus = _bus_hip()
    if NATIV:
        torch_bus = getattr(torch.cuda.get_device_properties(device), "pci_bus_id", hip_bus)
    else:  # Bus des torch-Geraets ueber die CUDA-Treiber-API (unter ZLUDA dessen nvcuda.dll, bereits geladen)
        cu = ctypes.CDLL("nvcuda.dll")
        cubuf = ctypes.create_string_buffer(64)
        cudev = ctypes.c_int()
        assert cu.cuDeviceGet(ctypes.byref(cudev), device.index or 0) == 0
        assert cu.cuDeviceGetPCIBusId(cubuf, 64, cudev) == 0
        torch_bus = int(cubuf.value.decode().split(":")[1], 16)
    if hip_bus != torch_bus:
        raise RuntimeError(f"HIP-Geraet (Bus {hip_bus}) != torch {device} (Bus {torch_bus})")
    return hip_bus


class _FA(torch.autograd.Function):
    """Rechnet in fp16 und gibt Ausgabe/Gradienten im Eingangstyp zurueck."""

    @staticmethod
    def forward(ctx, q, k, v, scala):
        typ = q.dtype
        q16, k16, v16 = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        o, lse2 = _fa.avanti(q16, k16, v16, False, scala)
        ctx.save_for_backward(q16, k16, v16, o, lse2)
        ctx.scala, ctx.typ = scala, typ
        return o.to(typ)

    @staticmethod
    def backward(ctx, do):
        q16, k16, v16, o, lse2 = ctx.saved_tensors
        dq, dk, dv = _fa.indietro(do.to(torch.float16), q16, k16, v16, o, lse2, False, ctx.scala)
        return dq.to(ctx.typ), dk.to(ctx.typ), dv.to(ctx.typ), None


_geprueft = set()

# Turbomodus (scripts\flash_turbo.py): Q·K^T in int8, nur Vorwaerts ohne Gradienten, head_dim 128. Wird vom
# API-Worker je Auftrag gesetzt ("turbo": true), sonst immer aus. ~15 % schnellere Attention, Kosinus ~0,99996.
TURBO = False


def sdpa_fa(q, k, v, scala=None):
    if q.device.index not in _geprueft:  # einmal pro Geraet: laufen die HIP-Kernel auf derselben Karte?
        pruefe_geraet(q.device)
        _geprueft.add(q.device.index)
    if TURBO and q.shape[-1] in (128, 256) and not (torch.is_grad_enabled()
                                                    and (q.requires_grad or k.requires_grad or v.requires_grad)):
        import flash_turbo906 as flash_turbo

        q16, k16, v16 = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        if flash_turbo.unterstuetzt(q16, k16, v16):
            return flash_turbo.turbo(q16, k16, v16, scala).to(q.dtype)
    return _FA.apply(q, k, v, scala)
