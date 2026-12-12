// loki-scribe-tune: backward of Qwen4's gated full attention (16 q heads, 2 kv heads, head dim 256, causal).
//
// Forward (loki-scribe llm.cu, as run by fwd.rs), per row r:
//   qg = x . W_q^T [T, 16*512] (per head: q 256 | gate 256), k = x . W_k^T, v = x . W_v^T [T, 2*256]
//   q, k: per-head RMSNorm (weight) + M-RoPE on dims 0..63 as NEOX pairs (i, i+32); q f32, k / v rounded to bf16
//                                                                                        (k_qk_norm_rope)
//   o = softmax(q k^T / 16, causal) v   (f32 q, bf16 K/V, f32 accumulate)                (k_attn_prefill)
//   y = o * sigmoid(gate)                                                                (k_attn_gate)
//
// Kernels:
//   k_attn_prefill_lse   k_attn_prefill (same code, same result bit for bit) that also writes each row's
//                        log2-domain log-sum-exp lse2 = m + log2(l) of the scaled scores s * scale*log2(e)
//   k_attn_fwd_lse_tc    the same contract on bf16 tensor cores (optional, faster; bf16-level differences)
//   k_attn_gate_bwd      dy -> dO = dy * sigmoid(gate) (bf16, for the tensor cores), dgate (into dqg), the
//                        FlashAttention-2 row term Dsum = rowsum(dO * O) (f32), and q rounded to bf16
//   k_attn_bwd_dkdv      per (64 keys, q head): dK_h, dV_h partials (f32), looping over the causal query tiles
//   k_attn_bwd_kv_reduce sums the 8 q heads of each kv head (GQA) in a fixed order -> dK, dV [T, 2, 256] f32
//   k_attn_bwd_dq        per (64 queries, q head): dQ (f32), looping over the causal key tiles
//   k_qk_norm_rope_bwd   dQ, dK (post norm/rope) -> grads of the q half of qg and of k (pre-norm); norm weights frozen
// FlashAttention-2 recurrences: P = exp2(S scale_log2 - lse2), dP = dO V^T, dS = P (dP - Dsum), dV = P^T dO,
// dK = scale dS^T Q, dQ = scale dS K. Operands bf16 (q rounded from f32, dO, P, dS), accumulation f32, mma.m16n8k16.
// Deterministic: no atomics; every output element is written by exactly one thread, partial sums are reduced in a
// fixed order.
#include "common.cuh"

namespace {

constexpr int D = 256;
constexpr int ROWB = 512;   // bytes per 256-dim bf16 row
constexpr int CHUNKS = 32;  // 16-byte chunks per row
DEVI int off(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }

// rows [r0, r0 + rows) of a token-major bf16 view (element (i, d) at src[i * ts + head * 256 + d]) into a swizzled smem
// tile; rows past n are zero-filled
DEVI void load_rows(uint8_t* dst, const bf16* src, int64_t ts, int head, int r0, int rows, int n, int tid, int threads) {
    for (int c = tid; c < rows * CHUNKS; c += threads) {
        const int row = c / CHUNKS, ch = c % CHUNKS;
        const int i = r0 + row;
        const bool pred = i < n;
        const bf16* s = src + (int64_t)(pred ? i : 0) * ts + head * D + ch * 8;
        cp_async_16(smem_u32(dst + off(row, ch)), s, pred);
    }
}

DEVI float sigmoid_a(float x) { return 1.f / (1.f + __expf(-x)); }

}  // namespace

extern "C" {

// ------------------------------------------------------------------------------------------------ forward + LSE
// k_attn_prefill with an extra output: lse2 f32 [HQ][T] (log2 domain, scores pre-multiplied by scale_log2).
__global__ void __launch_bounds__(256) k_attn_prefill_lse(const float* __restrict__ q, const bf16* __restrict__ kc,
                                                          const bf16* __restrict__ vc, float* __restrict__ out,
                                                          float* __restrict__ lse2, int T, int p0, int HQ, int HK,
                                                          float scale_log2) {
    constexpr int DP = 32, TK = 32;
    extern __shared__ float smf[];
    float* Ks = smf;
    float* Vs = smf + TK * D;
    const int tid = threadIdx.x;
    const int qi = blockIdx.x * 32 + (tid >> 3);
    const int part = tid & 7;
    const int h = blockIdx.y;
    const int kh = h / (HQ / HK);
    const bool qok = qi < T;
    float qv[DP], o[DP];
#pragma unroll
    for (int d = 0; d < DP; ++d) {
        qv[d] = qok ? q[((int64_t)qi * HQ + h) * D + part * DP + d] * scale_log2 : 0.f;
        o[d] = 0.f;
    }
    float mrun = -INFINITY, lrun = 0.f;
    const int qlast = min(T - 1, blockIdx.x * 32 + 31);
    const int kend = p0 + qlast + 1;
    const int mylim = p0 + qi;
    for (int k0 = 0; k0 < kend; k0 += TK) {
        __syncthreads();
        for (int i = tid; i < TK * D / 2; i += blockDim.x) {
            const int j = (i * 2) / D, d = (i * 2) % D;
            const int key = k0 + j;
            float2 kk = make_float2(0.f, 0.f), vv = make_float2(0.f, 0.f);
            if (key < kend) {
                const int64_t o2 = ((int64_t)key * HK + kh) * D + d;
                const bf162 k2 = *reinterpret_cast<const bf162*>(kc + o2);
                const bf162 v2 = *reinterpret_cast<const bf162*>(vc + o2);
                kk = make_float2(__low2float(k2), __high2float(k2));
                vv = make_float2(__low2float(v2), __high2float(v2));
            }
            reinterpret_cast<float2*>(Ks)[i] = kk;
            reinterpret_cast<float2*>(Vs)[i] = vv;
        }
        __syncthreads();
        const int kn = min(TK, kend - k0);
        for (int j0 = 0; j0 < kn; j0 += 8) {
            float s[8];
            float cmax = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float* kr = Ks + (j0 + jj) * D + part * DP;
                float acc = 0.f;
#pragma unroll
                for (int d = 0; d < DP; ++d) acc = fmaf(qv[d], kr[d], acc);
                acc += __shfl_xor_sync(0xffffffff, acc, 1);
                acc += __shfl_xor_sync(0xffffffff, acc, 2);
                acc += __shfl_xor_sync(0xffffffff, acc, 4);
                const int key = k0 + j0 + jj;
                s[jj] = (j0 + jj < kn && key <= mylim) ? acc : -INFINITY;
                cmax = fmaxf(cmax, s[jj]);
            }
            const float mnew = fmaxf(mrun, cmax);
            if (mnew == -INFINITY) continue;
            const float corr = exp2f(mrun - mnew);
            lrun *= corr;
#pragma unroll
            for (int d = 0; d < DP; ++d) o[d] *= corr;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float p = exp2f(s[jj] - mnew);
                lrun += p;
                const float* vr = Vs + (j0 + jj) * D + part * DP;
#pragma unroll
                for (int d = 0; d < DP; ++d) o[d] = fmaf(p, vr[d], o[d]);
            }
            mrun = mnew;
        }
    }
    if (qok) {
        const float inv = 1.f / lrun;
        float* op = out + ((int64_t)qi * HQ + h) * D + part * DP;
#pragma unroll
        for (int d = 0; d < DP; ++d) op[d] = o[d] * inv;
        if (part == 0) lse2[(int64_t)h * T + qi] = mrun + log2f(lrun);
    }
}

// Tensor-core variant (optional, ~20x faster at T = 2048): same contract as k_attn_prefill_lse (p0 = 0). The scores
// use q split into two bf16 parts (q = hi + lo, two mma per fragment), so S and lse2 have f32-q accuracy against the
// bf16 K like the scalar kernel; P is rounded to bf16 for the P.V product (f32 accumulation, f32 online softmax).
// Output differs from k_attn_prefill at the bf16-rounding level of P (~3e-3 relative; see bwd_check_mix).
// grid (ceil(T/64), HQ), 256 threads = 8 warps: warp w owns queries q0 + (w&3)*16 .. +16 and output dims
// (w>>2)*128 .. +128 (both halves compute the same S, so their softmax statistics agree). smem: Q hi + lo 64 rows
// each + 2 stages x (K + V 16 rows) = 98,304 bytes.
__global__ void __launch_bounds__(256) k_attn_fwd_lse_tc(const float* __restrict__ q, const bf16* __restrict__ kc,
                                                         const bf16* __restrict__ vc, float* __restrict__ out,
                                                         float* __restrict__ lse2, int T, int HQ, int HK, float scale_log2) {
    constexpr int BQ = 64, BKV = 16, THREADS = 256;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem;
    uint8_t* Ql = Qs + BQ * ROWB;       // q - bf16(q), rounded to bf16
    uint8_t* Ks = Ql + BQ * ROWB;       // 2 stages
    uint8_t* Vs = Ks + 2 * BKV * ROWB;  // 2 stages
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qgp = warp & 3, half = warp >> 2;
    const int nqt = (T + BQ - 1) / BQ;
    const int q0 = (nqt - 1 - blockIdx.x) * BQ, h = blockIdx.y;
    const int kh = h / (HQ / HK);
    const int64_t kts = (int64_t)HK * D;
    const int ntk = (min(T, q0 + BQ) + BKV - 1) / BKV;
    auto load_kv = [&](int t, int stage) {
        load_rows(Ks + stage * BKV * ROWB, kc, kts, kh, t * BKV, BKV, T, tid, THREADS);
        load_rows(Vs + stage * BKV * ROWB, vc, kts, kh, t * BKV, BKV, T, tid, THREADS);
    };
    load_kv(0, 0);
    cp_async_commit();
    // Q: f32 -> bf16 into the swizzled tile
    for (int c = tid; c < BQ * CHUNKS; c += THREADS) {
        const int row = c / CHUNKS, ch = c % CHUNKS;
        const int i = q0 + row;
        uint4 v = make_uint4(0, 0, 0, 0), vl = make_uint4(0, 0, 0, 0);
        if (i < T) {
            const float4* src = reinterpret_cast<const float4*>(q + ((int64_t)i * HQ + h) * D + ch * 8);
            const float4 a = src[0], b = src[1];
            v = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
            vl = make_uint4(pack_bf16x2(a.x - round_bf16(a.x), a.y - round_bf16(a.y)), pack_bf16x2(a.z - round_bf16(a.z), a.w - round_bf16(a.w)),
                            pack_bf16x2(b.x - round_bf16(b.x), b.y - round_bf16(b.y)), pack_bf16x2(b.z - round_bf16(b.z), b.w - round_bf16(b.w)));
        }
        *reinterpret_cast<uint4*>(Qs + off(row, ch)) = v;
        *reinterpret_cast<uint4*>(Ql + off(row, ch)) = vl;
    }
    const int lidx = lane >> 3, lrow = lane & 7;
    const int g = lane >> 2, t4 = lane & 3;
    const int row_a = q0 + qgp * 16 + g, row_b = row_a + 8;
    const int arow = qgp * 16 + (lidx & 1) * 8 + lrow;
    float o_acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.f;
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
    for (int t = 0; t < ntk; ++t) {
        const int stage = t & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < ntk) load_kv(t + 1, stage ^ 1);
        cp_async_commit();
        const uint8_t* ks = Ks + stage * BKV * ROWB;
        const uint8_t* vs = Vs + stage * BKV * ROWB;
        float s[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t qa[4], ql[4];
            ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], smem_u32(Qs + off(arow, 2 * kk + (lidx >> 1))));
            ldmatrix_x4(ql[0], ql[1], ql[2], ql[3], smem_u32(Ql + off(arow, 2 * kk + (lidx >> 1))));
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(ks + off((lidx >> 1) * 8 + lrow, 2 * kk + (lidx & 1))));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(s[0], ql, bb0);
            mma_bf16_16816(s[1], ql, bb1);
            mma_bf16_16816(s[0], qa, bb0);
            mma_bf16_16816(s[1], qa, bb1);
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int key = t * BKV + j * 8 + t4 * 2;
            s[j][0] = key <= row_a && key < T ? s[j][0] * scale_log2 : -INFINITY;
            s[j][1] = key + 1 <= row_a && key + 1 < T ? s[j][1] * scale_log2 : -INFINITY;
            s[j][2] = key <= row_b && key < T ? s[j][2] * scale_log2 : -INFINITY;
            s[j][3] = key + 1 <= row_b && key + 1 < T ? s[j][3] * scale_log2 : -INFINITY;
            mx_a = fmaxf(mx_a, fmaxf(s[j][0], s[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[j][2], s[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffff, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffff, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffff, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffff, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        // rows with no visible key yet (only padded rows past T) keep m = -inf: guard the exponents
        const float ms_a = mn_a == -INFINITY ? 0.f : mn_a, ms_b = mn_b == -INFINITY ? 0.f : mn_b;
        const float al_a = exp2f(m_a - ms_a), al_b = exp2f(m_b - ms_b);
        float rs_a = 0.f, rs_b = 0.f;
        uint32_t pf[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float p0 = exp2f(s[j][0] - ms_a), p1 = exp2f(s[j][1] - ms_a);
            const float p2 = exp2f(s[j][2] - ms_b), p3 = exp2f(s[j][3] - ms_b);
            rs_a += p0 + p1;
            rs_b += p2 + p3;
            pf[j * 2 + 0] = pack_bf16x2(p0, p1);
            pf[j * 2 + 1] = pack_bf16x2(p2, p3);
        }
        rs_a += __shfl_xor_sync(0xffffffff, rs_a, 1);
        rs_a += __shfl_xor_sync(0xffffffff, rs_a, 2);
        rs_b += __shfl_xor_sync(0xffffffff, rs_b, 1);
        rs_b += __shfl_xor_sync(0xffffffff, rs_b, 2);
        l_a = l_a * al_a + rs_a;
        l_b = l_b * al_b + rs_b;
        m_a = mn_a;
        m_b = mn_b;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o_acc[j][0] *= al_a; o_acc[j][1] *= al_a;
            o_acc[j][2] *= al_b; o_acc[j][3] *= al_b;
        }
        const int krow = (lidx & 1) * 8 + lrow;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(vs + off(krow, half * 16 + j + (lidx >> 1))));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(o_acc[j], pf, bb0);
            mma_bf16_16816(o_acc[j + 1], pf, bb1);
        }
    }
    cp_async_wait<0>();
    const float inv_a = l_a > 0.f ? 1.f / l_a : 0.f, inv_b = l_b > 0.f ? 1.f / l_b : 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = half * 128 + j * 8 + t4 * 2;
        if (row_a < T) *reinterpret_cast<float2*>(out + ((int64_t)row_a * HQ + h) * D + d) = make_float2(o_acc[j][0] * inv_a, o_acc[j][1] * inv_a);
        if (row_b < T) *reinterpret_cast<float2*>(out + ((int64_t)row_b * HQ + h) * D + d) = make_float2(o_acc[j][2] * inv_b, o_acc[j][3] * inv_b);
    }
    if (half == 0 && t4 == 0) {
        if (row_a < T) lse2[(int64_t)h * T + row_a] = m_a + log2f(l_a);
        if (row_b < T) lse2[(int64_t)h * T + row_b] = m_b + log2f(l_b);
    }
}

// ------------------------------------------------------------------------------------------------ gate backward + prep
// One warp per (row, q head); lane owns dims lane*8 .. +8.
// dy f32 [T, HQ*256] (grad of the gated output), o f32 [T, HQ*256] (attention output before the gate),
// qg f32 [T, HQ*512] (gate at h*512 + 256), q f32 [T, HQ, 256] (post norm/rope)
// -> dob bf16 [T, HQ, 256] (grad of o), dqg f32 [T, HQ*512] (the gate half: h*512 + 256 + d), dsum f32 [HQ][T],
//    qb bf16 [T, HQ, 256].
__global__ void k_attn_gate_bwd(const float* __restrict__ dy, const float* __restrict__ o, const float* __restrict__ qg,
                                const float* __restrict__ q, bf16* __restrict__ dob, float* __restrict__ dqg,
                                float* __restrict__ dsum, bf16* __restrict__ qb, int T, int HQ) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)T * HQ) return;
    const int64_t r = wid / HQ;
    const int h = wid % HQ;
    const int64_t a = (r * HQ + h) * D + lane * 8;
    const int64_t gofs = r * HQ * 512 + h * 512 + 256 + lane * 8;
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float gt = qg[gofs + e];
        const float sg = sigmoid_a(gt);
        const float ov = o[a + e], d = dy[a + e];
        const float dov = d * sg;
        dqg[gofs + e] = d * ov * sg * (1.f - sg);
        dob[a + e] = f2bf(dov);
        qb[a + e] = f2bf(q[a + e]);
        s += dov * ov;
    }
    s = warp_sum(s);
    if (lane == 0) dsum[(int64_t)h * T + r] = s;
}

// ------------------------------------------------------------------------------------------------ dK, dV
// grid (ceil(T/64), HQ), 256 threads = 8 warps: warp w owns keys k0 + (w&3)*16 .. +16 and output dims
// (w>>2)*128 .. +128 (both halves recompute S^T and dP^T for their 16 keys). Loops over the query tiles of 16 that
// can see the block's keys (double-buffered cp.async).
// qb, dob bf16 [T, HQ, 256]; kc, vc bf16 [T, HK, 256]; lse2, dsum f32 [HQ][T];
// pdk, pdv f32 [HQ][T][256]: per-q-head partials (dK already scaled).
// smem: K 64 rows + V 64 rows + 2 stages x (Q 16 rows + dO 16 rows) + 2 x 2 x 16 floats = 98,560 bytes.
__global__ void __launch_bounds__(256) k_attn_bwd_dkdv(const bf16* __restrict__ qb, const bf16* __restrict__ kc,
                                                       const bf16* __restrict__ vc, const bf16* __restrict__ dob,
                                                       const float* __restrict__ lse2, const float* __restrict__ dsum,
                                                       float* __restrict__ pdk, float* __restrict__ pdv, int T, int HQ, int HK,
                                                       float scale_log2, float scale) {
    constexpr int BKV = 64, BQ = 16, THREADS = 256;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ks = smem;
    uint8_t* Vs = Ks + BKV * ROWB;
    uint8_t* Qs = Vs + BKV * ROWB;     // 2 stages
    uint8_t* Os = Qs + 2 * BQ * ROWB;  // 2 stages
    float* Ls = reinterpret_cast<float*>(Os + 2 * BQ * ROWB);
    float* Ds = Ls + 2 * BQ;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kg = warp & 3, half = warp >> 2;
    const int k0 = blockIdx.x * BKV, h = blockIdx.y;
    const int kh = h / (HQ / HK);
    const int64_t qts = (int64_t)HQ * D, kts = (int64_t)HK * D;
    const int tq0 = k0 / BQ, ntq = (T + BQ - 1) / BQ;
    load_rows(Ks, kc, kts, kh, k0, BKV, T, tid, THREADS);
    load_rows(Vs, vc, kts, kh, k0, BKV, T, tid, THREADS);
    auto load_q = [&](int t, int stage) {
        load_rows(Qs + stage * BQ * ROWB, qb, qts, h, t * BQ, BQ, T, tid, THREADS);
        load_rows(Os + stage * BQ * ROWB, dob, qts, h, t * BQ, BQ, T, tid, THREADS);
        if (tid < BQ) {
            const int i = t * BQ + tid;
            Ls[stage * BQ + tid] = i < T ? lse2[(int64_t)h * T + i] : 0.f;
            Ds[stage * BQ + tid] = i < T ? dsum[(int64_t)h * T + i] : 0.f;
        }
    };
    if (tq0 < ntq) load_q(tq0, 0);
    cp_async_commit();
    const int lidx = lane >> 3, lrow = lane & 7;
    const int g = lane >> 2, t4 = lane & 3;
    float dk_acc[16][4], dv_acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) dk_acc[j][r] = dv_acc[j][r] = 0.f;
    const int arow = kg * 16 + (lidx & 1) * 8 + lrow;
    const int key_a = k0 + kg * 16 + g, key_b = key_a + 8;
    for (int t = tq0; t < ntq; ++t) {
        const int stage = (t - tq0) & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < ntq) load_q(t + 1, stage ^ 1);
        cp_async_commit();
        const uint8_t* qs = Qs + stage * BQ * ROWB;
        const uint8_t* os = Os + stage * BQ * ROWB;
        const float* ls = Ls + stage * BQ;
        const float* dsm = Ds + stage * BQ;
        // S^T = K Q^T, dP^T = V dO^T: 16 keys x 16 queries per warp (2 n-tiles), k = 256 dims
        float s[2][4], dp[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) s[j][r] = dp[j][r] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t ka[4], va[4];
            ldmatrix_x4(ka[0], ka[1], ka[2], ka[3], smem_u32(Ks + off(arow, 2 * kk + (lidx >> 1))));
            ldmatrix_x4(va[0], va[1], va[2], va[3], smem_u32(Vs + off(arow, 2 * kk + (lidx >> 1))));
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(qs + off((lidx >> 1) * 8 + lrow, 2 * kk + (lidx & 1))));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(s[0], ka, bb0);
            mma_bf16_16816(s[1], ka, bb1);
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(os + off((lidx >> 1) * 8 + lrow, 2 * kk + (lidx & 1))));
            uint32_t cc0[2] = {b0, b1}, cc1[2] = {b2, b3};
            mma_bf16_16816(dp[0], va, cc0);
            mma_bf16_16816(dp[1], va, cc1);
        }
        // P^T, dS^T as A fragments (k = the 16 queries)
        uint32_t pf[4], sf[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = j * 8 + t4 * 2;
            const int qi = t * BQ + c;
            const bool a0 = qi < T && key_a <= qi, a1 = qi + 1 < T && key_a <= qi + 1;
            const bool b0v = qi < T && key_b <= qi, b1v = qi + 1 < T && key_b <= qi + 1;
            const float l0 = ls[c], l1 = ls[c + 1], d0 = dsm[c], d1 = dsm[c + 1];
            const float p0 = a0 ? fast_exp2(s[j][0] * scale_log2 - l0) : 0.f;
            const float p1 = a1 ? fast_exp2(s[j][1] * scale_log2 - l1) : 0.f;
            const float p2 = b0v ? fast_exp2(s[j][2] * scale_log2 - l0) : 0.f;
            const float p3 = b1v ? fast_exp2(s[j][3] * scale_log2 - l1) : 0.f;
            pf[j * 2 + 0] = pack_bf16x2(p0, p1);
            pf[j * 2 + 1] = pack_bf16x2(p2, p3);
            sf[j * 2 + 0] = pack_bf16x2(p0 * (dp[j][0] - d0), p1 * (dp[j][1] - d1));
            sf[j * 2 + 1] = pack_bf16x2(p2 * (dp[j][2] - d0), p3 * (dp[j][3] - d1));
        }
        // dV += P^T dO, dK += dS^T Q over this warp's 128 output dims (16 n-tiles), k = 16 queries
        const int qrow = (lidx & 1) * 8 + lrow;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const int ch = half * 16 + j + (lidx >> 1);
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(os + off(qrow, ch)));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(dv_acc[j], pf, bb0);
            mma_bf16_16816(dv_acc[j + 1], pf, bb1);
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(qs + off(qrow, ch)));
            uint32_t cc0[2] = {b0, b1}, cc1[2] = {b2, b3};
            mma_bf16_16816(dk_acc[j], sf, cc0);
            mma_bf16_16816(dk_acc[j + 1], sf, cc1);
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = half * 128 + j * 8 + t4 * 2;
        if (key_a < T) {
            const int64_t o2 = ((int64_t)h * T + key_a) * D + d;
            *reinterpret_cast<float2*>(pdk + o2) = make_float2(dk_acc[j][0] * scale, dk_acc[j][1] * scale);
            *reinterpret_cast<float2*>(pdv + o2) = make_float2(dv_acc[j][0], dv_acc[j][1]);
        }
        if (key_b < T) {
            const int64_t o2 = ((int64_t)h * T + key_b) * D + d;
            *reinterpret_cast<float2*>(pdk + o2) = make_float2(dk_acc[j][2] * scale, dk_acc[j][3] * scale);
            *reinterpret_cast<float2*>(pdv + o2) = make_float2(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// dk, dv f32 [T, HK, 256] = sum over the HQ/HK q heads of kv head kh (h = kh*G .. kh*G+G-1, in order) of pdk, pdv.
__global__ void k_attn_bwd_kv_reduce(const float* __restrict__ pdk, const float* __restrict__ pdv, float* __restrict__ dk,
                                     float* __restrict__ dv, int T, int HQ, int HK) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * HK * D) return;
    const int64_t t = i / (HK * D);
    const int rem = i % (HK * D);
    const int kh = rem / D, d = rem % D;
    const int G = HQ / HK;
    float sk = 0.f, sv = 0.f;
    for (int h = kh * G; h < kh * G + G; ++h) {
        const int64_t o2 = ((int64_t)h * T + t) * D + d;
        sk += pdk[o2];
        sv += pdv[o2];
    }
    dk[i] = sk;
    dv[i] = sv;
}

// ------------------------------------------------------------------------------------------------ dQ
// grid (ceil(T/64), HQ), 256 threads = 8 warps: warp w owns queries q0 + (w&3)*16 .. +16 and output dims
// (w>>2)*128 .. +128. Loops over the key tiles of 16 up to the block's last query (double-buffered cp.async).
// dq f32 [T, HQ, 256] (scaled). smem: Q 64 rows + dO 64 rows + 2 stages x (K 16 + V 16 rows) = 98,304 bytes.
__global__ void __launch_bounds__(256) k_attn_bwd_dq(const bf16* __restrict__ qb, const bf16* __restrict__ kc,
                                                     const bf16* __restrict__ vc, const bf16* __restrict__ dob,
                                                     const float* __restrict__ lse2, const float* __restrict__ dsum,
                                                     float* __restrict__ dq, int T, int HQ, int HK, float scale_log2,
                                                     float scale) {
    constexpr int BQ = 64, BKV = 16, THREADS = 256;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Qs = smem;
    uint8_t* Os = Qs + BQ * ROWB;
    uint8_t* Ks = Os + BQ * ROWB;       // 2 stages
    uint8_t* Vs = Ks + 2 * BKV * ROWB;  // 2 stages
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qgp = warp & 3, half = warp >> 2;
    const int nqt = (T + BQ - 1) / BQ;
    const int q0 = (nqt - 1 - blockIdx.x) * BQ, h = blockIdx.y;  // the longest rows first
    const int kh = h / (HQ / HK);
    const int64_t qts = (int64_t)HQ * D, kts = (int64_t)HK * D;
    const int ntk = (min(T, q0 + BQ) + BKV - 1) / BKV;
    load_rows(Qs, qb, qts, h, q0, BQ, T, tid, THREADS);
    load_rows(Os, dob, qts, h, q0, BQ, T, tid, THREADS);
    auto load_kv = [&](int t, int stage) {
        load_rows(Ks + stage * BKV * ROWB, kc, kts, kh, t * BKV, BKV, T, tid, THREADS);
        load_rows(Vs + stage * BKV * ROWB, vc, kts, kh, t * BKV, BKV, T, tid, THREADS);
    };
    load_kv(0, 0);
    cp_async_commit();
    const int lidx = lane >> 3, lrow = lane & 7;
    const int g = lane >> 2, t4 = lane & 3;
    const int row_a = q0 + qgp * 16 + g, row_b = row_a + 8;
    const float l_a = row_a < T ? lse2[(int64_t)h * T + row_a] : 0.f, l_b = row_b < T ? lse2[(int64_t)h * T + row_b] : 0.f;
    const float d_a = row_a < T ? dsum[(int64_t)h * T + row_a] : 0.f, d_b = row_b < T ? dsum[(int64_t)h * T + row_b] : 0.f;
    const int arow = qgp * 16 + (lidx & 1) * 8 + lrow;
    float dq_acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) dq_acc[j][0] = dq_acc[j][1] = dq_acc[j][2] = dq_acc[j][3] = 0.f;
    for (int t = 0; t < ntk; ++t) {
        const int stage = t & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < ntk) load_kv(t + 1, stage ^ 1);
        cp_async_commit();
        const uint8_t* ks = Ks + stage * BKV * ROWB;
        const uint8_t* vs = Vs + stage * BKV * ROWB;
        float s[2][4], dp[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) s[j][r] = dp[j][r] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t qa[4], oa[4];
            ldmatrix_x4(qa[0], qa[1], qa[2], qa[3], smem_u32(Qs + off(arow, 2 * kk + (lidx >> 1))));
            ldmatrix_x4(oa[0], oa[1], oa[2], oa[3], smem_u32(Os + off(arow, 2 * kk + (lidx >> 1))));
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(ks + off((lidx >> 1) * 8 + lrow, 2 * kk + (lidx & 1))));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(s[0], qa, bb0);
            mma_bf16_16816(s[1], qa, bb1);
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(vs + off((lidx >> 1) * 8 + lrow, 2 * kk + (lidx & 1))));
            uint32_t cc0[2] = {b0, b1}, cc1[2] = {b2, b3};
            mma_bf16_16816(dp[0], oa, cc0);
            mma_bf16_16816(dp[1], oa, cc1);
        }
        uint32_t sf[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int key = t * BKV + j * 8 + t4 * 2;
            const bool a0 = row_a < T && key <= row_a, a1 = row_a < T && key + 1 <= row_a;
            const bool b0v = row_b < T && key <= row_b, b1v = row_b < T && key + 1 <= row_b;
            const float p0 = a0 ? fast_exp2(s[j][0] * scale_log2 - l_a) : 0.f;
            const float p1 = a1 ? fast_exp2(s[j][1] * scale_log2 - l_a) : 0.f;
            const float p2 = b0v ? fast_exp2(s[j][2] * scale_log2 - l_b) : 0.f;
            const float p3 = b1v ? fast_exp2(s[j][3] * scale_log2 - l_b) : 0.f;
            sf[j * 2 + 0] = pack_bf16x2(p0 * (dp[j][0] - d_a), p1 * (dp[j][1] - d_a));
            sf[j * 2 + 1] = pack_bf16x2(p2 * (dp[j][2] - d_b), p3 * (dp[j][3] - d_b));
        }
        // dQ += dS K over this warp's 128 dims, k = 16 keys
        const int krow = (lidx & 1) * 8 + lrow;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(ks + off(krow, half * 16 + j + (lidx >> 1))));
            uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
            mma_bf16_16816(dq_acc[j], sf, bb0);
            mma_bf16_16816(dq_acc[j + 1], sf, bb1);
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = half * 128 + j * 8 + t4 * 2;
        if (row_a < T) *reinterpret_cast<float2*>(dq + ((int64_t)row_a * HQ + h) * D + d) = make_float2(dq_acc[j][0] * scale, dq_acc[j][1] * scale);
        if (row_b < T) *reinterpret_cast<float2*>(dq + ((int64_t)row_b * HQ + h) * D + d) = make_float2(dq_acc[j][2] * scale, dq_acc[j][3] * scale);
    }
}

// ------------------------------------------------------------------------------------------------ q/k norm + rope
// Backward of k_qk_norm_rope. One warp per (row, head) over HQ + HK heads; lane owns dims lane*8 .. +8.
// qg f32 [T, HQ*512] (pre-norm q at h*512), kin f32 [T, HK*256] (pre-norm k), wq / wk f32 [256], rope f32 [T, 32, 2];
// dq f32 [T, HQ, 256], dk f32 [T, HK, 256] (grads of the normed + roped q, k)
// -> dqg f32 [T, HQ*512] (the q half: h*512 + d; the gate half is k_attn_gate_bwd's), dkin f32 [T, HK*256].
// rope^-1 on pairs (a, b) = (i, i+32), i < 32: da = ga c + gb s, db = gb c - ga s; RMSNorm: u = dn * w,
// dx = r u - x r^3 sum(u x) / 256.
__global__ void k_qk_norm_rope_bwd(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ wq,
                                   const float* __restrict__ wk, const float* __restrict__ rope, const float* __restrict__ dq,
                                   const float* __restrict__ dk, float* __restrict__ dqg, float* __restrict__ dkin, int T,
                                   int HQ, int HK, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)T * (HQ + HK)) return;
    const int64_t r = wid / (HQ + HK);
    const int hh = wid % (HQ + HK);
    const bool isq = hh < HQ;
    const int h = isq ? hh : hh - HQ;
    const float* src = isq ? qg + r * HQ * 512 + h * 512 : kin + r * HK * 256 + h * 256;
    const float* gsrc = isq ? dq + (r * HQ + h) * 256 : dk + (r * HK + h) * 256;
    const float* w = isq ? wq : wk;
    float x[8], gr[8];
    {
        const float4 a = reinterpret_cast<const float4*>(src)[lane * 2];
        const float4 b = reinterpret_cast<const float4*>(src)[lane * 2 + 1];
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        const float4 c = reinterpret_cast<const float4*>(gsrc)[lane * 2];
        const float4 d = reinterpret_cast<const float4*>(gsrc)[lane * 2 + 1];
        gr[0] = c.x; gr[1] = c.y; gr[2] = c.z; gr[3] = c.w; gr[4] = d.x; gr[5] = d.y; gr[6] = d.z; gr[7] = d.w;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    const float rr = rsqrtf(warp_sum(ss) / 256.f + eps);
    // rope^-1: lanes 0..3 hold the first of each pair (dims 0..31), lanes 4..7 the second (32..63)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float p = __shfl_xor_sync(0xffffffff, gr[e], 4);
        if (lane < 8) {
            const int i = (lane & 3) * 8 + e;
            const float c = rope[(r * 32 + i) * 2], s = rope[(r * 32 + i) * 2 + 1];
            gr[e] = lane < 4 ? gr[e] * c + p * s : gr[e] * c - p * s;
        }
    }
    float u[8], su = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        u[e] = gr[e] * w[lane * 8 + e];
        su += u[e] * x[e];
    }
    su = warp_sum(su);
    const float c = rr * rr * rr * su / 256.f;
    float* o = isq ? dqg + r * HQ * 512 + h * 512 + lane * 8 : dkin + r * HK * 256 + h * 256 + lane * 8;
    *reinterpret_cast<float4*>(o) = make_float4(rr * u[0] - x[0] * c, rr * u[1] - x[1] * c, rr * u[2] - x[2] * c, rr * u[3] - x[3] * c);
    *reinterpret_cast<float4*>(o + 4) = make_float4(rr * u[4] - x[4] * c, rr * u[5] - x[5] * c, rr * u[6] - x[6] * c, rr * u[7] - x[7] * c);
}

}  // extern "C"
