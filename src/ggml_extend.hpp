#pragma once
//
// ggml_extend.hpp -- Winograd F(4x4, 3x3) convolution for ggml (CPU).
//
// Chosen over F(2x2,3x3) by an interleaved A/B at full CPU clock (3.7GHz):
// F(4,3) 1029ms vs F(2,3) 1374ms (~25% faster). NOTE: at a throttled clock
// (laptop on battery / powersave ~1.8GHz) F(2,3) looked faster -- at low clock
// F(4,3)'s heavier 6x6 transforms dominate; at full clock its ~4x GEMM-multiply
// reduction wins. Always benchmark plugged in with the CPU at full frequency.
//
// The 36-position channel contraction is done with OpenBLAS cblas_sgemm
// (wino_contract_op) when WINO_HAVE_CBLAS is defined -- ggml's own mul_mat does
// NOT use BLAS in the ggml_graph_compute_with_ctx path, and the contraction is
// ~the bulk of conv time. This brought the forward pass 1043 -> 811ms (~22%),
// matching PyTorch's ~800ms on this CPU. Falls back to ggml_mul_mat otherwise.
//
//   filter transform   U = G g Gᵀ   (3x3 g  -> 6x6)   [precomputed once]
//   input  transform   V = Bᵀ d B   (6x6 tile d -> 6x6)
//   channel contract   M = Σ_cin U ⊙ V  (per of 36 positions: a GEMM)
//   output transform   Y = Aᵀ M A   (6x6 -> 4x4 output tile)
//
// Channel-as-SIMD-lane AVX2; factored 6-point transforms.
//   U:[Cin,Cout,36]  V:[Cin,Ntiles,36]  M=mul_mat(U,V):[Cout,Ntiles,36]
//

#include "ggml.h"

#include <cstring>
#include <deque>
#include <unordered_map>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(WINO_HAVE_CBLAS)
#include <cblas.h>
extern "C" void openblas_set_num_threads(int); // each ggml thread calls 1-thread sgemm
#endif

namespace ggml_ext {

// Optional profiling (set WINO_PROF=1): accumulate per-thread time in each
// transform op; wall time per stage ~= accumulated / n_threads. Printed atexit.
inline std::atomic<long long> & wino_in_ns()  { static std::atomic<long long> v{0}; return v; }
inline std::atomic<long long> & wino_out_ns() { static std::atomic<long long> v{0}; return v; }
struct wino_prof_reporter {
    ~wino_prof_reporter() {
        if (getenv("WINO_PROF"))
            fprintf(stderr, "[wino_prof] input-transform total %.1f ms, output-transform total %.1f ms (sum over threads)\n",
                    wino_in_ns().load() / 1e6, wino_out_ns().load() / 1e6);
    }
};
inline wino_prof_reporter & wino_prof_init() { static wino_prof_reporter r; return r; }

static const float WINO_G[6][3] = {
    {  1.0f/4,   0.0f,      0.0f    },
    { -1.0f/6,  -1.0f/6,   -1.0f/6  },
    { -1.0f/6,   1.0f/6,   -1.0f/6  },
    {  1.0f/24,  1.0f/12,   1.0f/6  },
    {  1.0f/24, -1.0f/12,   1.0f/6  },
    {  0.0f,     0.0f,      1.0f    },
};
static const float WINO_BT[6][6] = {
    { 4.0f,  0.0f, -5.0f,  0.0f,  1.0f, 0.0f },
    { 0.0f, -4.0f, -4.0f,  1.0f,  1.0f, 0.0f },
    { 0.0f,  4.0f, -4.0f, -1.0f,  1.0f, 0.0f },
    { 0.0f, -2.0f, -1.0f,  2.0f,  1.0f, 0.0f },
    { 0.0f,  2.0f, -1.0f, -2.0f,  1.0f, 0.0f },
    { 0.0f,  4.0f,  0.0f, -5.0f,  0.0f, 1.0f },
};
static const float WINO_AT[4][6] = {
    { 1.0f, 1.0f,  1.0f, 1.0f,  1.0f, 0.0f },
    { 0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0.0f },
    { 0.0f, 1.0f,  1.0f, 4.0f,  4.0f, 0.0f },
    { 0.0f, 1.0f, -1.0f, 8.0f, -8.0f, 1.0f },
};

static const int WINO_TILE = 4;
static const int WINO_NPOS = 36;

struct wino_cfg {
    int W, H, Cin, Cout, N;
    int pad;
    int tiles_x, tiles_y;
    int ntiles;
};

inline std::deque<wino_cfg> & wino_cfg_store() {
    static std::deque<wino_cfg> store;
    return store;
}

inline void wino_filter_transform_one(const float gg[3][3], float U6[6][6]) {
    float Gg[6][3];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 3; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) acc += WINO_G[i][k] * gg[k][j];
            Gg[i][j] = acc;
        }
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) acc += Gg[i][k] * WINO_G[j][k];
            U6[i][j] = acc;
        }
}

inline ggml_tensor * wino_filter_cached(const ggml_tensor * g) {
    static std::unordered_map<const ggml_tensor *, ggml_tensor *> cache;
    auto it = cache.find(g);
    if (it != cache.end()) return it->second;

    const int Cin  = (int) g->ne[2];
    const int Cout = (int) g->ne[3];

    const size_t sz = (size_t) Cin * Cout * WINO_NPOS * sizeof(float)
                    + ggml_tensor_overhead() + 256;
    ggml_init_params p = { sz, nullptr, /*no_alloc=*/false };
    ggml_context * c = ggml_init(p);
    ggml_tensor * U = ggml_new_tensor_3d(c, GGML_TYPE_F32, Cin, Cout, WINO_NPOS);

    for (int co = 0; co < Cout; ++co)
        for (int ci = 0; ci < Cin; ++ci) {
            float gg[3][3];
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) {
                    const float * gp = (const float *)((const char *) g->data
                        + (size_t) s * g->nb[0] + (size_t) r * g->nb[1]
                        + (size_t) ci * g->nb[2] + (size_t) co * g->nb[3]);
                    gg[r][s] = *gp;
                }
            float U6[6][6];
            wino_filter_transform_one(gg, U6);
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) {
                    float * up = (float *)((char *) U->data
                        + (size_t) ci * U->nb[0] + (size_t) co * U->nb[1]
                        + (size_t)(i * 6 + j) * U->nb[2]);
                    *up = U6[i][j];
                }
        }

    cache[g] = U;
    return U;
}

inline void wino_bt6(const float x[6], float y[6]) {
    y[0] = 4.0f * x[0] - 5.0f * x[2] + x[4];
    y[1] = (x[3] + x[4]) - 4.0f * (x[1] + x[2]);
    y[2] = (x[4] - x[3]) + 4.0f * (x[1] - x[2]);
    y[3] = (x[4] - x[2]) + 2.0f * (x[3] - x[1]);
    y[4] = (x[4] - x[2]) + 2.0f * (x[1] - x[3]);
    y[5] = 4.0f * x[1] - 5.0f * x[3] + x[5];
}
inline void wino_at6(const float x[6], float y[4]) {
    const float e1 = x[1] - x[2], e2 = x[3] - x[4];
    const float e3 = x[1] + x[2], e4 = x[3] + x[4];
    y[0] = x[0] + x[1] + x[2] + x[3] + x[4];
    y[1] = e1 + 2.0f * e2;
    y[2] = e3 + 4.0f * e4;
    y[3] = e1 + 8.0f * e2 + x[5];
}

#if defined(__AVX2__)
static inline void wino_bt6_avx(const __m256 x[6], __m256 y[6]) {
    const __m256 c2 = _mm256_set1_ps(2.0f), c4 = _mm256_set1_ps(4.0f), c5 = _mm256_set1_ps(5.0f);
    const __m256 s12 = _mm256_add_ps(x[1], x[2]), d12 = _mm256_sub_ps(x[1], x[2]);
    const __m256 s34 = _mm256_add_ps(x[3], x[4]), d43 = _mm256_sub_ps(x[4], x[3]);
    const __m256 d42 = _mm256_sub_ps(x[4], x[2]);
    const __m256 d31 = _mm256_sub_ps(x[3], x[1]), d13 = _mm256_sub_ps(x[1], x[3]);
    y[0] = _mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(x[0], c4), _mm256_mul_ps(x[2], c5)), x[4]);
    y[1] = _mm256_sub_ps(s34, _mm256_mul_ps(s12, c4));
    y[2] = _mm256_add_ps(d43, _mm256_mul_ps(d12, c4));
    y[3] = _mm256_add_ps(d42, _mm256_mul_ps(d31, c2));
    y[4] = _mm256_add_ps(d42, _mm256_mul_ps(d13, c2));
    y[5] = _mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(x[1], c4), _mm256_mul_ps(x[3], c5)), x[5]);
}
static inline void wino_at6_avx(const __m256 x[6], __m256 y[4]) {
    const __m256 c2 = _mm256_set1_ps(2.0f), c4 = _mm256_set1_ps(4.0f), c8 = _mm256_set1_ps(8.0f);
    const __m256 e1 = _mm256_sub_ps(x[1], x[2]), e2 = _mm256_sub_ps(x[3], x[4]);
    const __m256 e3 = _mm256_add_ps(x[1], x[2]), e4 = _mm256_add_ps(x[3], x[4]);
    y[0] = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(x[0], x[1]), x[2]), x[3]), x[4]);
    y[1] = _mm256_add_ps(e1, _mm256_mul_ps(e2, c2));
    y[2] = _mm256_add_ps(e3, _mm256_mul_ps(e4, c4));
    y[3] = _mm256_add_ps(_mm256_add_ps(e1, _mm256_mul_ps(e2, c8)), x[5]);
}
static inline __m256 wino_gather8(const float * p, int64_t cs) {
    return _mm256_setr_ps(p[0], p[cs], p[2*cs], p[3*cs],
                          p[4*cs], p[5*cs], p[6*cs], p[7*cs]);
}
static inline void wino_scatter8(float * p, int64_t cs, __m256 v) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    for (int k = 0; k < 8; ++k) p[k * cs] = tmp[k];
}
#endif

inline void wino_input_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const auto _t0 = std::chrono::high_resolution_clock::now();
    wino_prof_init();
    const wino_cfg * c = (const wino_cfg *) ud;
    const ggml_tensor * a = dst->src[0];

    const int W = c->W, H = c->H, Cin = c->Cin, pad = c->pad;
    const int per_img = c->tiles_x * c->tiles_y;
    const int64_t cs   = a->nb[2]   / sizeof(float);
    const int64_t vstr = dst->nb[2] / sizeof(float);

    for (int t = ith; t < c->ntiles; t += nth) {
        const int n   = t / per_img;
        const int rem = t % per_img;
        const int ty  = rem / c->tiles_x;
        const int tx  = rem % c->tiles_x;
        const int base_x = tx * WINO_TILE - pad;
        const int base_y = ty * WINO_TILE - pad;

        bool          ok[6][6];
        const float * pp[6][6];
        for (int r = 0; r < 6; ++r) {
            const int sy = base_y + r;
            for (int s = 0; s < 6; ++s) {
                const int sx = base_x + s;
                ok[r][s] = (unsigned) sx < (unsigned) W && (unsigned) sy < (unsigned) H;
                pp[r][s] = ok[r][s] ? (const float *)((const char *) a->data
                              + (size_t) sx * a->nb[0] + (size_t) sy * a->nb[1]
                              + (size_t) n  * a->nb[3]) : nullptr;
            }
        }
        float * vb = (float *)((char *) dst->data + (size_t) t * dst->nb[1]);

        int ci = 0;
#if defined(__AVX2__)
        for (; ci + 8 <= Cin; ci += 8) {
            __m256 d[6][6];
            for (int r = 0; r < 6; ++r)
                for (int s = 0; s < 6; ++s)
                    d[r][s] = ok[r][s] ? wino_gather8(pp[r][s] + ci * cs, cs)
                                       : _mm256_setzero_ps();
            __m256 tcol[6][6];
            for (int s = 0; s < 6; ++s) {
                __m256 col[6] = { d[0][s], d[1][s], d[2][s], d[3][s], d[4][s], d[5][s] };
                __m256 out[6]; wino_bt6_avx(col, out);
                for (int r = 0; r < 6; ++r) tcol[r][s] = out[r];
            }
            for (int r = 0; r < 6; ++r) {
                __m256 out[6]; wino_bt6_avx(tcol[r], out);
                for (int j = 0; j < 6; ++j)
                    _mm256_storeu_ps(vb + (r*6+j)*vstr + ci, out[j]);
            }
        }
#endif
        for (; ci < Cin; ++ci) {
            float d[6][6];
            for (int r = 0; r < 6; ++r)
                for (int s = 0; s < 6; ++s)
                    d[r][s] = ok[r][s] ? pp[r][s][ci * cs] : 0.0f;
            float tcol[6][6];
            for (int s = 0; s < 6; ++s) {
                float col[6] = { d[0][s], d[1][s], d[2][s], d[3][s], d[4][s], d[5][s] };
                float out[6]; wino_bt6(col, out);
                for (int r = 0; r < 6; ++r) tcol[r][s] = out[r];
            }
            for (int r = 0; r < 6; ++r) {
                float out[6]; wino_bt6(tcol[r], out);
                for (int j = 0; j < 6; ++j) vb[(r*6+j)*vstr + ci] = out[j];
            }
        }
    }
    wino_in_ns() += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now() - _t0).count();
}

inline void wino_output_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const auto _t0 = std::chrono::high_resolution_clock::now();
    const wino_cfg * c = (const wino_cfg *) ud;
    const ggml_tensor * m = dst->src[0];

    const int Cout = c->Cout;
    const int per_img = c->tiles_x * c->tiles_y;
    const int OW = (int) dst->ne[0], OH = (int) dst->ne[1];
    const int64_t mstr = m->nb[2]   / sizeof(float);
    const int64_t ostr = dst->nb[2] / sizeof(float);
    const int64_t oxs  = dst->nb[0] / sizeof(float);
    const int64_t oys  = dst->nb[1] / sizeof(float);

    for (int t = ith; t < c->ntiles; t += nth) {
        const int n   = t / per_img;
        const int rem = t % per_img;
        const int ty  = rem / c->tiles_x;
        const int tx  = rem % c->tiles_x;
        const int ox = tx * WINO_TILE, oy = ty * WINO_TILE;

        const float * mb = (const float *)((const char *) m->data + (size_t) t * m->nb[1]);
        float * ob = (float *)((char *) dst->data + (size_t) n * dst->nb[3]);

        int co = 0;
#if defined(__AVX2__)
        for (; co + 8 <= Cout; co += 8) {
            __m256 M[6][6];
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    M[i][j] = _mm256_loadu_ps(mb + (i*6+j)*mstr + co);
            __m256 atm[4][6];
            for (int j = 0; j < 6; ++j) {
                __m256 col[6] = { M[0][j], M[1][j], M[2][j], M[3][j], M[4][j], M[5][j] };
                __m256 out[4]; wino_at6_avx(col, out);
                for (int i = 0; i < 4; ++i) atm[i][j] = out[i];
            }
            for (int i = 0; i < 4; ++i) {
                const int yy = oy + i;
                if (yy >= OH) continue;
                __m256 out[4]; wino_at6_avx(atm[i], out);
                for (int j = 0; j < 4; ++j) {
                    const int xx = ox + j;
                    if (xx >= OW) continue;
                    wino_scatter8(ob + (size_t) yy*oys + (size_t) xx*oxs + (size_t) co*ostr,
                                  ostr, out[j]);
                }
            }
        }
#endif
        for (; co < Cout; ++co) {
            float M4[6][6];
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) M4[i][j] = mb[(i*6+j)*mstr + co];
            float atm[4][6];
            for (int j = 0; j < 6; ++j) {
                float col[6] = { M4[0][j], M4[1][j], M4[2][j], M4[3][j], M4[4][j], M4[5][j] };
                float out[4]; wino_at6(col, out);
                for (int i = 0; i < 4; ++i) atm[i][j] = out[i];
            }
            float * oc = ob + (size_t) co * ostr;
            for (int i = 0; i < 4; ++i) {
                const int yy = oy + i;
                if (yy >= OH) continue;
                float out[4]; wino_at6(atm[i], out);
                for (int j = 0; j < 4; ++j) {
                    const int xx = ox + j;
                    if (xx >= OW) continue;
                    oc[(size_t) yy*oys + (size_t) xx*oxs] = out[j];
                }
            }
        }
    }
    wino_out_ns() += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now() - _t0).count();
}

#if defined(WINO_HAVE_CBLAS)
// ---- contraction via OpenBLAS: M[Cout,Ntiles,36] = Σ_cin U ⊙ V -------------
// ggml's CPU mul_mat does NOT use BLAS (it's a separate backend we don't run),
// and the contraction is ~the bulk of conv time, so do the 36 position-GEMMs
// with cblas_sgemm directly. Per position p (row-major, ne0 = innermost):
//   U_p stored [Cout,Cin], V_p stored [Ntiles,Cin], M_p stored [Ntiles,Cout]
//   M_p = V_p · U_pᵀ
// The 36 positions are split across ggml's threads; BLAS itself runs 1-thread
// to avoid oversubscription.
inline void wino_contract_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const wino_cfg * c = (const wino_cfg *) ud;
    const ggml_tensor * U = dst->src[0]; // [Cin,Cout,36]
    const ggml_tensor * V = dst->src[1]; // [Cin,Ntiles,36]
    const int Cin = c->Cin, Cout = c->Cout, Nt = c->ntiles;

    const float * Ud = (const float *) U->data;
    const float * Vd = (const float *) V->data;
    float       * Md = (float *)       dst->data;

    for (int p = ith; p < WINO_NPOS; p += nth) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    Nt, Cout, Cin, 1.0f,
                    Vd + (size_t) p * Cin * Nt,   Cin,   // V_p [Ntiles,Cin]
                    Ud + (size_t) p * Cin * Cout, Cin,   // U_p [Cout,Cin]
                    0.0f,
                    Md + (size_t) p * Cout * Nt,  Cout); // M_p [Ntiles,Cout]
    }
}
#endif

inline ggml_tensor * ggml_conv_2d_winograd(
        ggml_context * ctx, ggml_tensor * kernel, ggml_tensor * input,
        int stride, int pad) {
    if (kernel->ne[0] != 3 || kernel->ne[1] != 3 || stride != 1) {
        return ggml_conv_2d_direct(ctx, kernel, input, stride, stride, pad, pad, 1, 1);
    }
    GGML_ASSERT(input->ne[2] == kernel->ne[2]);

    const int Cin  = (int) kernel->ne[2];
    const int Cout = (int) kernel->ne[3];
    const int W = (int) input->ne[0], H = (int) input->ne[1], N = (int) input->ne[3];

    const int OW = W + 2 * pad - 2;
    const int OH = H + 2 * pad - 2;
    const int tiles_x = (OW + WINO_TILE - 1) / WINO_TILE;
    const int tiles_y = (OH + WINO_TILE - 1) / WINO_TILE;
    const int ntiles  = tiles_x * tiles_y * N;

    wino_cfg_store().push_back(wino_cfg{ W, H, Cin, Cout, N, pad, tiles_x, tiles_y, ntiles });
    wino_cfg * cfg = &wino_cfg_store().back();

    ggml_tensor * U = wino_filter_cached(kernel);

    ggml_tensor * iarg[1] = { input };
    ggml_tensor * V = ggml_custom_4d(ctx, GGML_TYPE_F32, Cin, ntiles, WINO_NPOS, 1,
                                     iarg, 1, wino_input_op, GGML_N_TASKS_MAX, cfg);

#if defined(WINO_HAVE_CBLAS)
    static bool blas_1thread = [] { openblas_set_num_threads(1); return true; }();
    (void) blas_1thread;
    ggml_tensor * cargs[2] = { U, V };
    ggml_tensor * M = ggml_custom_4d(ctx, GGML_TYPE_F32, Cout, ntiles, WINO_NPOS, 1,
                                     cargs, 2, wino_contract_op, GGML_N_TASKS_MAX, cfg);
#else
    ggml_tensor * M = ggml_mul_mat(ctx, U, V);
#endif

    ggml_tensor * marg[1] = { M };
    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, OW, OH, Cout, N,
                                       marg, 1, wino_output_op, GGML_N_TASKS_MAX, cfg);
    return out;
}

} // namespace ggml_ext
