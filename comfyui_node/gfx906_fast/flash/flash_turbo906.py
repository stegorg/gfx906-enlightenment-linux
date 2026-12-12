# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
# flash_turbo906.py - 2026-12-09 (comfy-movie): LINUX port of Renaissance's scripts/flash_turbo.py
# (github.com/Archimedes1618/renaissance @e7bd3624, Apache-2.0, LICENSE-Apache-2.0-renaissance; commit a9623636:
# Turbo v7 for head_dim 128 and head_dim 256). Changed vs upstream: only `import flash906 as flash_gfx906` and
# `_hip = _fa._hip` instead of `ctypes.CDLL("amdhip64.dll")` (reuses the libamdhip64.so torch loaded) plus a 16-byte
# alignment guard in unterstuetzt() matching fa_gfx906._prepara. All kernel sources (QUELLE, _v7, QUELLE_V7, BR_256)
# and launch logic are upstream's text.
"""Turbomodus der Flash-Attention fuer gfx906 (29.11.2026 / 10.12.2026): Q·K^T in int8 mit v_dot4_i32_i8, Rest wie Kernel v6/v7.

Verfahren wie SageAttention (Zhang et al. 2024), angepasst an gfx906:
  - K wird vorab um seinen Mittelwert ueber die Sequenz verschoben ("smoothing"). Das aendert die Softmax nicht
    (q·(k - m) = q·k - q·m, konstant je Query-Zeile), macht K aber symmetrischer -> kleinerer Quantisierungsfehler.
  - Q und K je Token (Zeile von 128 oder 256 Werten) symmetrisch auf int8 quantisiert: Skala = max|x| / 127.
    Die Q-Skala enthaelt zusaetzlich softmax-Skala * log2(e) (der Kernel rechnet mit exp2).
  - Kernel: Q·K^T als int32-Summe ueber sdot4, dann * sq * sk;
    Softmax (DPP-Reduktion), P in fp16 und P·V (ds_read_b128) wie v6/v7, also unveraendert fp16-genau.
Nur Vorwaerts, head_dim 128 oder 256, ohne Maske/Dropout. Alles andere bleibt beim normalen Kernel (flash906.sdpa_fa).
"""
import ctypes
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash906 as flash_gfx906  # noqa: E402

_fa = flash_gfx906._fa
vp = ctypes.c_void_p
LOG2E = 1.4426950408889634

QUELLE = r"""
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef unsigned int u4 __attribute__((ext_vector_type(4)));
typedef unsigned int u2 __attribute__((ext_vector_type(2)));
typedef long long i64;
#define D2 (HEAD_DIM / 2)          /* dword je fp16-Zeile (V, O) */
#define DQ (HEAD_DIM / 4)          /* dword je int8-Zeile (Q8, K8) */
#define QSTR (DQ + 4)              /* LDS-Zeilenabstand int8: 36 dword = 9 vec4 (ungerade, keine Bankkonflikte) */
#define VSTR (HEAD_DIM + 4)
#define DU (HEAD_DIM / 16)
#define NT 512
#define BR 128
#define BC 32
#define NJ (BC / 16)
#define RS (NT / 16)
#define RI (BR / RS)
#define PSTR (BC / 2 + 4)
#define KVN (BC * QSTR > (BC / 2) * VSTR ? BC * QSTR : (BC / 2) * VSTR)
#define NV ((BC / 2) * D2 / NT)
__device__ inline h2 come_h2(unsigned int x) { return __builtin_bit_cast(h2, x); }
__device__ inline unsigned int come_u(h2 x) { return __builtin_bit_cast(unsigned int, x); }
__device__ inline unsigned int el(u4 v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; }
#define DOT2(a, b, c) __builtin_amdgcn_fdot2((a), (b), (c), false)
#define ROR16(x, n) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, (x)), 0x120 + (n), 0xF, 0xF, false))

/* 'righe' int8-Zeilen ab r0 (je DQ dword, dicht gepackt) in die LDS, Nullen jenseits von n */
__device__ inline void carica8(unsigned int* dst, const unsigned int* src, int r0, int righe, int n, int t) {
    for (int idx = t; idx < righe * (DQ / 4); idx += NT) {
        const int riga = idx / (DQ / 4), col = (idx - riga * (DQ / 4)) * 4;
        u4 x = {0u, 0u, 0u, 0u};
        if (r0 + riga < n) x = *(const u4*)(src + (i64)(r0 + riga) * DQ + col);
        *(u4*)(dst + riga * QSTR + col) = x;
    }
}

/* Vorlauf: eine Zeile (Token) je Thread, x[B,H,S,HEAD_DIM] fp16 (beliebige Strides, letzte Dim. dicht)
   -> X8[B*H*S][DQ] int8 gepackt, SC[B*H*S] = max|x - media| / 127 * fattore. media: [B*H][HEAD_DIM] fp32 oder null */
extern "C" __global__ __launch_bounds__(256)
void fa_quant(const f16* __restrict__ X, i64 xb_, i64 xh_, i64 xs_, int H, int S, long long n,
              const float* __restrict__ media, float fattore, unsigned int* __restrict__ X8, float* __restrict__ SC)
{
    const i64 riga = (i64)blockIdx.x * 256 + threadIdx.x;
    if (riga >= n) return;
    const int bh = (int)(riga / S), s = (int)(riga - (i64)bh * S), b = bh / H, h = bh - b * H;
    const f16* src = X + b * xb_ + h * xh_ + s * xs_;
    float x[HEAD_DIM];
    float amax = 0.0f;
    #pragma unroll
    for (int c = 0; c < HEAD_DIM / 8; ++c) {
        const u4 w = *(const u4*)(src + 8 * c);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const h2 p = come_h2(el(w, e));
            float a = (float)p.x, z = (float)p.y;
            if (media) { a -= media[(i64)bh * HEAD_DIM + 8 * c + 2 * e]; z -= media[(i64)bh * HEAD_DIM + 8 * c + 2 * e + 1]; }
            x[8 * c + 2 * e] = a; x[8 * c + 2 * e + 1] = z;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(z)));
        }
    }
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    unsigned int* dst = X8 + riga * DQ;
    #pragma unroll
    for (int c = 0; c < DQ; c += 4) {
        u4 w;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int d = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int q = (int)__builtin_rintf(x[4 * (c + e) + k] * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                d |= ((unsigned int)q & 0xFFu) << (8 * k);
            }
            if (e == 0) w.x = d; else if (e == 1) w.y = d; else if (e == 2) w.z = d; else w.w = d;
        }
        *(u4*)(dst + c) = w;
    }
    SC[riga] = amax / 127.0f * fattore;
}

extern "C" __global__ __launch_bounds__(NT)
void fa_turbo(const unsigned int* __restrict__ Q8, const unsigned int* __restrict__ K8, const f16* __restrict__ V,
              const float* __restrict__ SQ, const float* __restrict__ SK, f16* __restrict__ O,
              i64 vb_, i64 vh_, i64 vs_, int H, int G, int Sq, int Sk)
{
    __shared__ unsigned int Qs[BR * QSTR];
    __shared__ unsigned int KV[KVN];       /* K (int8), dann V transponiert zu Schluesselpaaren (fp16) */
    __shared__ unsigned int Ps[BR * PSTR];

    const int t = threadIdx.x, tr = t >> 4, tc = t & 15;
    const int bh = blockIdx.y, b = bh / H, h = bh - b * H;
    const int hk = b * (H / G) + h / G;
    const int r0 = blockIdx.x * BR;
    const unsigned int* Kp = K8 + (i64)hk * Sk * DQ;
    const float* SKp = SK + (i64)hk * Sk;
    const f16* Vp = V + b * vb_ + (h / G) * vh_;

    carica8(Qs, Q8 + (i64)bh * Sq * DQ, r0, BR, Sq, t);

    float o[RI][DU], m[RI], l[RI], sq[RI];
    #pragma unroll
    for (int i = 0; i < RI; ++i) {
        const int r = r0 + tr + RS * i;
        m[i] = -__builtin_inff(); l[i] = 0.0f;
        sq[i] = r < Sq ? SQ[(i64)bh * Sq + r] : 0.0f;
        #pragma unroll
        for (int u = 0; u < DU; ++u) o[i][u] = 0.0f;
    }

    const int n_blocchi = (Sk + BC - 1) / BC;
    const int vc = t & (D2 - 1), vk = t / D2;

    for (int bk = 0; bk < n_blocchi; ++bk) {
        const int c0 = bk * BC;
        __syncthreads();
        carica8(KV, Kp, c0, BC, Sk, t);
        float sk[NJ];
        #pragma unroll
        for (int j = 0; j < NJ; ++j) { const int c = c0 + tc + 16 * j; sk[j] = c < Sk ? SKp[c] : 0.0f; }
        unsigned int va[NV], vz[NV];
        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const int k = c0 + 2 * (vk + n * (NT / D2));
            va[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;
            vz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;
        }
        __syncthreads();

        int si[RI][NJ];
        #pragma unroll
        for (int i = 0; i < RI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j) si[i][j] = 0;
        #pragma unroll 2
        for (int c = 0; c < DQ; c += 4) {
            u4 qa[RI], kb[NJ];
            #pragma unroll
            for (int i = 0; i < RI; ++i) qa[i] = *(const u4*)(Qs + (tr + RS * i) * QSTR + c);
            #pragma unroll
            for (int j = 0; j < NJ; ++j) kb[j] = *(const u4*)(KV + (tc + 16 * j) * QSTR + c);
            #pragma unroll
            for (int i = 0; i < RI; ++i)
                #pragma unroll
                for (int j = 0; j < NJ; ++j)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        si[i][j] = __builtin_amdgcn_sdot4((int)el(qa[i], e), (int)el(kb[j], e), si[i][j], false);
        }

        f16* Ph = (f16*)Ps;
        #pragma unroll
        for (int i = 0; i < RI; ++i) {
            float s[NJ];
            float mx = -__builtin_inff();
            #pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int c = c0 + tc + 16 * j;
                s[j] = c < Sk ? (float)si[i][j] * sq[i] * sk[j] : -__builtin_inff();
                mx = fmaxf(mx, s[j]);
            }
            mx = fmaxf(mx, ROR16(mx, 8));
            mx = fmaxf(mx, ROR16(mx, 4));
            mx = fmaxf(mx, ROR16(mx, 2));
            mx = fmaxf(mx, ROR16(mx, 1));
            const float mn = fmaxf(m[i], mx);
            float corr = 1.0f, somma = 0.0f;
            if (mn != -__builtin_inff()) {
                corr = __builtin_amdgcn_exp2f(m[i] - mn);
                #pragma unroll
                for (int j = 0; j < NJ; ++j) { s[j] = __builtin_amdgcn_exp2f(s[j] - mn); somma += s[j]; }
            } else {
                #pragma unroll
                for (int j = 0; j < NJ; ++j) s[j] = 0.0f;
            }
            somma = somma + ROR16(somma, 8);
            somma = somma + ROR16(somma, 4);
            somma = somma + ROR16(somma, 2);
            somma = somma + ROR16(somma, 1);
            l[i] = l[i] * corr + somma;
            m[i] = mn;
            #pragma unroll
            for (int u = 0; u < DU; ++u) o[i][u] *= corr;
            #pragma unroll
            for (int j = 0; j < NJ; ++j) Ph[(tr + RS * i) * (2 * PSTR) + tc + 16 * j] = (f16)s[j];
        }
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const h2 ha = come_h2(va[n]), hz = come_h2(vz[n]);
            const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
            u2 x = {come_u(lo), come_u(hi)};
            *(u2*)(KV + (vk + n * (NT / D2)) * VSTR + 2 * vc) = x;
        }
        __syncthreads();

        #pragma unroll 2
        for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {
            u4 pa[RI];
            #pragma unroll
            for (int i = 0; i < RI; ++i) pa[i] = *(const u4*)(Ps + (tr + RS * i) * PSTR + kp4);
            #pragma unroll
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
                }
        }
    }

    #pragma unroll
    for (int i = 0; i < RI; ++i) {
        const int r = r0 + tr + RS * i;
        if (r < Sq) {
            const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
            f16* riga = O + ((i64)bh * Sq + r) * HEAD_DIM;
            #pragma unroll
            for (int u = 0; u < DU; ++u) riga[4 * tc + 64 * (u / 4) + (u % 4)] = (f16)(o[i][u] * inv);
        }
    }
}
"""

QUELLE_V6 = QUELLE


def _v7(src):
    """Turbo-Kernel mit der Technik von flash_gfx906 v7 (01.12.2026):
    64 statt 32 Keys je Block, P*V liest V^T fuer das naechste Schluesselpaar vor, Q*K-Schleife nicht abgerollt."""
    def ers(s, alt, neu):
        if s.count(alt) != 1:
            raise RuntimeError(f"flash_turbo906 v7: Stelle nicht eindeutig: {alt[:70]!r}")
        return s.replace(alt, neu)

    src = ers(src, "#define BC 32\n", "#define BC 64\n")
    src = ers(src, "        #pragma unroll 2\n        for (int c = 0; c < DQ; c += 4) {",
              "        #pragma unroll 1\n        for (int c = 0; c < DQ; c += 4) {")
    return ers(src, """            #pragma unroll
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


QUELLE_V7 = _v7(QUELLE_V6)

_lock = threading.Lock()
_mod = {}
_hip = None
_module = {}


def setze_variante(variante):
    """Turbo-Kernel passend zum fp16-Kernel waehlen: "v7" -> QUELLE_V7, sonst die bisherige Bauart."""
    global QUELLE
    neu = QUELLE_V7 if variante == "v7" else QUELLE_V6
    with _lock:
        if neu is not QUELLE:
            if _mod:
                _module[id(QUELLE)] = dict(_mod)
            QUELLE = neu
            _mod.clear()
            _mod.update(_module.get(id(neu), {}))


setze_variante(getattr(flash_gfx906, "AVANTI128", os.environ.get("FT_FLASH_AVANTI128", "alt")))


def _funzione(nome):
    global _hip
    with _lock:
        if not _mod:
            _hip = _fa._hip
            codice = _fa.compila(QUELLE, 128)
            mod = vp()
            assert _hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
            _mod["mod"], _mod["codice"] = mod, codice
            for n in ("fa_quant", "fa_turbo"):
                f = vp()
                assert _hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
                _mod[n] = f
        return _mod[nome]


# head_dim 256 (Ideogram 4.6, 10.12.2026): der v7-Quelltext (64 Keys je Block, V^T-Vorauslesen) mit HEAD_DIM 256 und
# 64 Queries je Workgroup (LDS 59,9 KB). Ideogram-Form 18 Koepfe: L 4116 20,9 ms (v6-Bauart 27,6, fp16 v7 30,3),
# L 16500 322 ms (426, 476); Fehler gegen fp32 1,0e-2 wie bei 128. Eigenes Modul, unabhaengig von setze_variante.
BR_256 = 64
_mod256 = {}


def _funzione256(nome):
    global _hip
    with _lock:
        if not _mod256:
            if _hip is None:
                _hip = _fa._hip
            codice = _fa.compila(QUELLE_V7.replace("#define BR 128", f"#define BR {BR_256}"), 256)
            mod = vp()
            assert _hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
            _mod256["mod"], _mod256["codice"] = mod, codice
            for n in ("fa_quant", "fa_turbo"):
                f = vp()
                assert _hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
                _mod256[n] = f
        return _mod256[nome]


def _lancia(nome, griglia, nt, argomenti, d=128):
    f = _funzione(nome) if d == 128 else _funzione256(nome)
    args = (vp * len(argomenti))(*[ctypes.cast(ctypes.byref(x), vp) for x in argomenti])
    rc = _hip.hipModuleLaunchKernel(f, griglia[0], griglia[1], 1, nt, 1, 1, 0,
                                    vp(torch.cuda.current_stream().cuda_stream), args, None)
    if rc != 0:
        raise RuntimeError(f"{nome}: hipModuleLaunchKernel rc={rc}")


def _quantizza(x, media, fattore):
    """x [B,H,S,D] fp16 (D 128 oder 256) -> (int8 gepackt [B*H*S, D/4] als int32, Skalen [B*H*S] fp32)."""
    B, H, S, D = x.shape
    n = B * H * S
    x8 = torch.empty(n, D // 4, device=x.device, dtype=torch.int32)
    sc = torch.empty(n, device=x.device, dtype=torch.float32)
    p = lambda t: vp(t.data_ptr())
    _lancia("fa_quant", ((n + 255) // 256, 1), 256,
            [p(x), *[ctypes.c_longlong(s) for s in x.stride()[:3]], ctypes.c_int(H), ctypes.c_int(S),
             ctypes.c_longlong(n), vp(media.data_ptr()) if media is not None else vp(0), ctypes.c_float(fattore),
             p(x8), p(sc)], D)
    return x8, sc


def unterstuetzt(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
    return (attn_mask is None and not dropout_p and not is_causal and q.dim() == 4 and q.shape[-1] in (128, 256)
            and q.dtype == k.dtype == v.dtype == torch.float16 and q.is_cuda and k.shape == v.shape
            and q.shape[1] % k.shape[1] == 0 and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
            and all(t.data_ptr() % 16 == 0 for t in (q, k, v))
            and all(s % 8 == 0 for t in (q, k, v) for s in t.stride()[:3]))


def turbo(q, k, v, scala=None):
    """Attention mit int8-Q·K^T. q,k,v: [B,H,S,D] fp16, D 128 oder 256 (letzte Dim. dicht). Ausgabe [B,H,Sq,D]."""
    B, H, Sq, D = q.shape
    Hk, Sk = k.shape[1], k.shape[2]
    sc = scala if scala is not None else D ** -0.5
    media = torch.mean(k, dim=2, dtype=torch.float32).contiguous()  # [B,Hk,D]: Glaetten von K
    q8, sq = _quantizza(q, None, sc * LOG2E)
    k8, sk = _quantizza(k, media, 1.0)
    o = torch.empty(B, H, Sq, D, device=q.device, dtype=torch.float16)
    p = lambda t: vp(t.data_ptr())
    br = 128 if D == 128 else BR_256
    _lancia("fa_turbo", ((Sq + br - 1) // br, B * H), 512,
            [p(q8), p(k8), p(v), p(sq), p(sk), p(o), *[ctypes.c_longlong(s) for s in v.stride()[:3]],
             ctypes.c_int(H), ctypes.c_int(H // Hk), ctypes.c_int(Sq), ctypes.c_int(Sk)], D)
    return o
