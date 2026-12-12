// loki-scribe-tune P3b: input gradients through frozen (quantized) linears and the LoRA weight gradients.
//
// A frozen linear y = x W^T (W [N, K] as stored, GPU block layout of loki-scribe's kernels/quant.cu) has the input
// gradient dx = dy W. loki-scribe's tensor-core GEMM computes C = A B^T, so dx = dy (W^T)^T with B = W^T [K, N]:
// k_dequant_t_* dequantizes rows row0 .. row0+rows of W straight into W^T (bf16, out[k * ldo + col0 + j] =
// W[row0 + j, k]), exactly the bf16 values the forward's k_dequant_* produces (same decode, same rounding), so the
// backward sees the very weights the forward used. `ldo` / `col0` let two row ranges (an expert's gate and up rows)
// land side by side in one [K, 2F] operand.
//
// The decode (dequant8) is a copy of kernels/quant.cu's (that one lives in an anonymous namespace there); keep the two
// in step. Weight layouts: see quant.cu's header.
#include "common.cuh"
#include "iq_tables.cuh"
#include <mma.h>

namespace {

constexpr int Q4K = 0, Q5K = 1, Q6K = 2, Q80 = 3, IQ3S = 4, IQ4XS = 5, BF16W = 6;

template <int T> struct BlockInfo;
template <> struct BlockInfo<Q4K> { static constexpr int BYTES = 144, ELEMS = 256; };
template <> struct BlockInfo<Q5K> { static constexpr int BYTES = 176, ELEMS = 256; };
template <> struct BlockInfo<Q6K> { static constexpr int BYTES = 224, ELEMS = 256; };
template <> struct BlockInfo<Q80> { static constexpr int BYTES = 36, ELEMS = 32; };
template <> struct BlockInfo<IQ3S> { static constexpr int BYTES = 112, ELEMS = 256; };
template <> struct BlockInfo<IQ4XS> { static constexpr int BYTES = 136, ELEMS = 256; };
template <> struct BlockInfo<BF16W> { static constexpr int BYTES = 16, ELEMS = 8; };

DEVI float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

DEVI void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// 8 consecutive values (offset o within the block, o % 8 == 0) of one block; == quant.cu's dequant8.
template <int T>
DEVI void dequant8(const uint8_t* __restrict__ blk, int o, float* v) {
    if constexpr (T == Q4K || T == Q5K) {
        const int j = o >> 6, c = o & 63, hi = c >> 5, l = c & 31;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        const float d = h2f(dm & 0xFFFF), dmin = h2f(dm >> 16);
        int sc, mn;
        scale_min_k4(2 * j + hi, blk + 4, sc, mn);
        const float ds = d * sc, ms = dmin * mn;
        const uint8_t* qs = blk + (T == Q4K ? 16 : 48) + j * 32 + l;
        const uint2 q = *reinterpret_cast<const uint2*>(qs);
        const uint32_t qw[2] = {q.x, q.y};
        uint32_t hw[2] = {0, 0};
        if (T == Q5K) {
            const uint2 h = *reinterpret_cast<const uint2*>(blk + 16 + l);
            hw[0] = h.x; hw[1] = h.y;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qv = (qw[i >> 2] >> (8 * (i & 3) + 4 * hi)) & 0xF;
            if (T == Q5K) qv |= ((hw[i >> 2] >> (8 * (i & 3) + 2 * j + hi)) & 1) << 4;
            v[i] = ds * qv - ms;
        }
    } else if constexpr (T == Q6K) {
        const int n = o >> 7, r = o & 127, g = r >> 5, l = r & 31;
        const float d = h2f(*reinterpret_cast<const uint16_t*>(blk + 208));
        const float s = d * (float)reinterpret_cast<const int8_t*>(blk + 192)[n * 8 + l / 16 + 2 * g];
        const uint2 ql = *reinterpret_cast<const uint2*>(blk + n * 64 + (g & 1) * 32 + l);
        const uint2 qh = *reinterpret_cast<const uint2*>(blk + 128 + n * 32 + l);
        const uint32_t lw[2] = {ql.x, ql.y}, hw[2] = {qh.x, qh.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lo = (lw[i >> 2] >> (8 * (i & 3) + (g >= 2 ? 4 : 0))) & 0xF;
            const int h = (hw[i >> 2] >> (8 * (i & 3) + 2 * g)) & 3;
            v[i] = s * (float)((lo | (h << 4)) - 32);
        }
    } else if constexpr (T == IQ4XS) {
        const int ib = o >> 5, c = o & 31, hi = c >> 4, j = c & 15;
        const uint32_t hdr = *reinterpret_cast<const uint32_t*>(blk);
        const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | ((((hdr >> 16) >> (2 * ib)) & 3) << 4);
        const float dl = h2f(hdr & 0xFFFF) * (float)(ls - 32);
        const uint2 q = *reinterpret_cast<const uint2*>(blk + 8 + ib * 16 + j);
        const uint32_t qw[2] = {q.x, q.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = dl * (float)KVALUES_IQ4NL[(qw[i >> 2] >> (8 * (i & 3) + 4 * hi)) & 0xF];
    } else if constexpr (T == IQ3S) {
        const int ib = o >> 5, l = (o & 31) >> 3;
        const float d = h2f(*reinterpret_cast<const uint16_t*>(blk)) * (float)(1 + 2 * ((blk[108 + ib / 2] >> (4 * (ib & 1))) & 0xF));
        const uint32_t qh = blk[68 + ib];
        const uint8_t* qs = blk + 4 + ib * 8;
        const uint32_t g1 = IQ3S_GRID[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
        const uint32_t g2 = IQ3S_GRID[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
        const uint32_t s = blk[76 + ib * 4 + l];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = d * (float)((g1 >> (8 * i)) & 0xFF) * ((s >> i) & 1 ? -1.f : 1.f);
            v[4 + i] = d * (float)((g2 >> (8 * i)) & 0xFF) * ((s >> (4 + i)) & 1 ? -1.f : 1.f);
        }
    } else if constexpr (T == Q80) {
        const float d = h2f(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4 + o);
        const uint32_t qw[2] = {q[0], q[1]};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * (float)(int8_t)((qw[i >> 2] >> (8 * (i & 3))) & 0xFF);
    } else {  // BF16W: 8 bf16 values (one "block" of 16 bytes)
        const uint4 q = *reinterpret_cast<const uint4*>(blk);
        const bf162* p = reinterpret_cast<const bf162*>(&q);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __low2float(p[i]);
            v[2 * i + 1] = __high2float(p[i]);
        }
    }
}

constexpr int TN = 64, TK = 128, TLD = TN + 2;

// Tile of 64 weight rows x 128 columns: decode into shared memory (bf16, transposed), then write W^T rows (one k per
// warp pass, 64 consecutive n = 128 contiguous bytes). grid (K / 128, ceil(rows / 64)), block 256.
template <int T>
__device__ void dequant_t_kernel(const uint8_t* __restrict__ W, int rows, int K, bf16* __restrict__ out, int64_t ldo) {
    constexpr int BB = BlockInfo<T>::BYTES, BE = BlockInfo<T>::ELEMS;
    __shared__ bf16 s[TK][TLD];
    const int k0 = blockIdx.x * TK, n0 = blockIdx.y * TN;
    const int nb = K / BE;
    const int64_t rb = (int64_t)nb * BB;
    for (int u = threadIdx.x; u < TN * (TK / 8); u += blockDim.x) {
        const int r = u / (TK / 8), c = u % (TK / 8);
        const int n = n0 + r;
        const int k = k0 + c * 8;
        float v[8];
        if (n < rows) {
            dequant8<T>(W + n * rb + (int64_t)(k / BE) * BB, k % BE, v);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[c * 8 + i][r] = f2bf(v[i]);
    }
    __syncthreads();
    for (int p = threadIdx.x; p < TK * (TN / 2); p += blockDim.x) {
        const int kk = p / (TN / 2), j = (p % (TN / 2)) * 2;
        const int n = n0 + j;
        bf16* o = out + (int64_t)(k0 + kk) * ldo + n;
        if (n + 1 < rows) {
            bf162 v;
            v.x = s[kk][j];
            v.y = s[kk][j + 1];
            if (((uintptr_t)o & 3) == 0) *reinterpret_cast<bf162*>(o) = v;
            else { o[0] = v.x; o[1] = v.y; }
        } else if (n < rows) {
            o[0] = s[kk][j];
        }
    }
}

}  // namespace

extern "C" {

// out[k * ldo + j] = bf16(W[j, k]) for j < rows, k < K (K % 128 == 0); W points at the first row of the range
// (row0 * row_bytes already added). grid (K / 128, ceil(rows / 64)), block 256.
#define DEQ_T(NAME, T)                                                                                     \
    __global__ void __launch_bounds__(256) NAME(const uint8_t* W, int rows, int K, bf16* out, int64_t ldo) { \
        dequant_t_kernel<T>(W, rows, K, out, ldo);                                                         \
    }
DEQ_T(k_dequant_t_q4k, Q4K)
DEQ_T(k_dequant_t_q5k, Q5K)
DEQ_T(k_dequant_t_q6k, Q6K)
DEQ_T(k_dequant_t_q80, Q80)
DEQ_T(k_dequant_t_iq3s, IQ3S)
DEQ_T(k_dequant_t_iq4xs, IQ4XS)
DEQ_T(k_dequant_t_bf16, BF16W)

// LoRA weights for the GEMMs: out = bf16(src * s) as [R, C] (transpose == 0) or as its transpose [C, R] (port of
// loki-tune's k_lora_cast). src f32 [R, C]. Padding rows/columns of `out` (when the LoRA's rank or the linear's rows
// are padded) are written by the caller once (zeros) and never touched here.
__global__ void k_lora_cast(const float* __restrict__ src, bf16* __restrict__ out, int R, int C, float s, int transpose,
                            int ldo) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * C) return;
    const int r = i / C, c = i % C;
    const float v = src[i] * s;
    if (transpose) out[(int64_t)c * ldo + r] = f2bf(v);
    else out[(int64_t)r * ldo + c] = f2bf(v);
}

// C[P, Q] (f32, row stride ldc) += alpha * U^T V with U bf16 [M, P] (row stride ldu), V bf16 [M, Q] (row stride ldv):
// the LoRA gradients dB = s dy^T t and dA = dt^T x, contracted over the M tokens in f32 (port of loki-tune's
// k_gemm_tn). Tile 64x64, 4 warps of 32x32 (wmma 16x16x16), M in chunks of 32 staged through shared memory
// (zero-padded at every edge). grid (ceil(Q/64), ceil(P/64)), block 128.
__global__ void __launch_bounds__(128) k_lora_gemm_tn(const bf16* __restrict__ U, int64_t ldu, const bf16* __restrict__ V,
                                                      int64_t ldv, float* __restrict__ C, int64_t ldc, int M, int P, int Q,
                                                      float alpha) {
    using namespace nvcuda;
    constexpr int T = 64, KC = 32, LD = T + 8;
    __shared__ __align__(32) bf16 Us[KC][LD];
    __shared__ __align__(32) bf16 Vs[KC][LD];
    __shared__ __align__(32) float Cs[T][T + 4];
    const int p0 = blockIdx.y * T, q0 = blockIdx.x * T;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wp = (warp >> 1) * 32, wq = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int m0 = 0; m0 < M; m0 += KC) {
        for (int e = tid; e < KC * T; e += 128) {
            const int r = e / T, c = e % T;
            const int m = m0 + r;
            Us[r][c] = (m < M && p0 + c < P) ? U[(int64_t)m * ldu + p0 + c] : f2bf(0.f);
            Vs[r][c] = (m < M && q0 + c < Q) ? V[(int64_t)m * ldv + q0 + c] : f2bf(0.f);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &Us[kk][wp + i * 16], LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Vs[kk][wq + j * 16], LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(&Cs[wp + i * 16][wq + j * 16], acc[i][j], T + 4, wmma::mem_row_major);
    __syncthreads();
    for (int e = tid; e < T * T; e += 128) {
        const int r = e / T, c = e % T;
        if (p0 + r < P && q0 + c < Q) C[(int64_t)(p0 + r) * ldc + q0 + c] += alpha * Cs[r][c];
    }
}

}  // extern "C"
