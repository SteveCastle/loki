// Qwen4 ("qwen4exp" GGUF) decoder kernels, on top of the Qwen3.5 ones in llm.cu (DeltaNet conv / recurrence, q/k
// norm + M-RoPE into the bf16 KV cache, causal prefill attention), following llama.cpp src/models/qwen4exp.cpp:
//   * hyper-connections: the residual is hc (4) streams [R, hc, E]; before every block they are RMS-normed per
//     stream, a low-rank gate mixes them into the block input, and the block output is added back to each stream
//     scaled by its own 2*sigmoid(inject)
//   * mixture of experts: softmax router over 256 experts, top 8 renormalized, plus a sigmoid-gated shared expert
//   * PLE n-gram embedding (one layer): hashed bigram/trigram rows (gathered on the host) projected to a gated value
//     added to every stream, plus a dilated causal depthwise conv over its normalized form
//   * QSA sparse attention: indexer keys pooled per block of 4 cells; each query attends to its top 512 visible
//     blocks by indexer score plus its own incomplete block (dense attention while it sees <= 512 blocks)
#include "common.cuh"

namespace {
DEVI float sigmoid_f(float x) { return 1.f / (1.f + __expf(-x)); }
}  // namespace

extern "C" {

// ------------------------------------------------------------------------------------------------ hyper-connections

// res[r, s, :] = x[r, :] for every stream s.  x f32 [R, E], res f32 [R, hc, E].
__global__ void k_hc_init(const float* __restrict__ x, float* __restrict__ res, int R, int hc, int E) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * hc * E) return;
    const int64_t r = i / ((int64_t)hc * E);
    res[i] = x[r * E + i % E];
}

// Grouped RMSNorm: every E-wide group (stream) of a row normalized on its own, times w [G*E].
// x f32 [R, G*E] -> yf f32 and/or yb bf16 (either may be null). Block per (row, group).
__global__ void k_group_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ yf,
                                bf16* __restrict__ yb, int R, int G, int E, float eps) {
    __shared__ float red[32];
    const int64_t rg = blockIdx.x;
    if (rg >= (int64_t)R * G) return;
    const int g = rg % G;
    const float* xr = x + rg * E;
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ss += xr[i] * xr[i];
    const float rr = rsqrtf(block_sum(ss, red) / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = xr[i] * rr * w[g * E + i];
        if (yf) yf[rg * E + i] = v;
        if (yb) yb[rg * E + i] = f2bf(v);
    }
}

// The mixer's low-rank projection: lo[r, j] = silu(p[r, j] / hc) for j < nlo, inject[r, s] = p[r, nlo + s] / hc.
// p f32 [R, ld]; lo f32 [R, nlo]; inject f32 [R, hc] (null: no inject rows).
__global__ void k_hc_lo(const float* __restrict__ p, int ld, int nlo, int hc, float* __restrict__ lo,
                        float* __restrict__ inject, int R) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int w = nlo + (inject ? hc : 0);
    if (i >= (int64_t)R * w) return;
    const int64_t r = i / w;
    const int j = i % w;
    const float v = p[r * ld + j] / (float)hc;
    if (j < nlo) lo[r * nlo + j] = silu_f(v);
    else inject[r * hc + (j - nlo)] = v;
}

// mixed[r, i] = mean_s xn[r, s, i] * sigmoid(gate[r, s, i]).  xn, gate f32 [R, hc, E]; mixed f32 [R, E].
__global__ void k_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed, int R,
                         int hc, int E) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * E) return;
    const int64_t r = i / E;
    const int e = i % E;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        const int64_t o = (r * hc + s) * E + e;
        acc += xn[o] * sigmoid_f(gate[o]);
    }
    mixed[i] = acc / (float)hc;
}

// res[r, s, :] += 2 * sigmoid(inject[r, s]) * out[r, :].
__global__ void k_hc_combine(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject,
                             int R, int hc, int E) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * hc * E) return;
    const int64_t rs = i / E;
    const int64_t r = rs / hc;
    res[i] += 2.f * sigmoid_f(inject[rs]) * out[r * E + i % E];
}

// ------------------------------------------------------------------------------------------------ gated DeltaNet

// Split the joint [beta | alpha] projection: ba f32 [R, 2H] -> beta, alpha f32 [R, H].
__global__ void k_split_ba(const float* __restrict__ ba, float* __restrict__ beta, float* __restrict__ alpha, int R, int H) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * H) return;
    const int64_t r = i / H;
    const int h = i % H;
    beta[i] = ba[r * 2 * H + h];
    alpha[i] = ba[r * 2 * H + H + h];
}

// y = rmsnorm(o) * w * sigmoid(z) per 128-wide head (Qwen4's output gate; Qwen3.5 uses silu). o f32 [R, H*128],
// z row stride ldz; y f32 [R, H*128]. One warp per (row, head).
__global__ void k_gated_rmsnorm_sig(const float* __restrict__ o, const float* __restrict__ z, int ldz,
                                    const float* __restrict__ w, float* __restrict__ y, int R, int H, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)R * H) return;
    const int64_t r = wid / H;
    const int h = wid % H;
    const float4 v = reinterpret_cast<const float4*>(o + r * H * 128 + h * 128)[lane];
    const float4 g = reinterpret_cast<const float4*>(z + r * ldz + h * 128)[lane];
    const float4 ww = reinterpret_cast<const float4*>(w)[lane];
    const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float rr = rsqrtf(ss / 128.f + eps);
    *reinterpret_cast<float4*>(y + r * H * 128 + h * 128 + lane * 4) =
        make_float4(v.x * rr * ww.x * sigmoid_f(g.x), v.y * rr * ww.y * sigmoid_f(g.y), v.z * rr * ww.z * sigmoid_f(g.z),
                    v.w * rr * ww.w * sigmoid_f(g.w));
}

// ------------------------------------------------------------------------------------------------ mixture of experts

// Router for one row per block (256 threads = one per expert, NE == 256):
//   p = softmax(x . Wr), the top K of p (ties: lower expert), weights renormalized to sum 1;
//   shared-expert gate sigmoid(x . wsh).
// x f32 [R, E]; wt f32 [E, NE] (the router transposed so thread e reads column e); wsh f32 [E].
// ids i32 [R, K], wts f32 [R, K], shg f32 [R].
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ x, const float* __restrict__ wt,
                                                const float* __restrict__ wsh, int* __restrict__ ids,
                                                float* __restrict__ wts, float* __restrict__ shg, int E, int NE, int K) {
    extern __shared__ float xs[];  // E floats
    __shared__ float red[32];
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int r = blockIdx.x, t = threadIdx.x;
    const float* xr = x + (int64_t)r * E;
    float sh = 0.f;
    for (int i = t; i < E; i += blockDim.x) {
        xs[i] = xr[i];
        sh += xr[i] * wsh[i];
    }
    __syncthreads();
    sh = block_sum(sh, red);
    float logit = -INFINITY;
    if (t < NE) {
        float acc = 0.f;
        for (int k = 0; k < E; ++k) acc = fmaf(xs[k], wt[(int64_t)k * NE + t], acc);
        logit = acc;
    }
    const float mx = block_max(logit, red);
    const float p = t < NE ? __expf(logit - mx) : 0.f;
    const float z = block_sum(p, red);
    float prob = t < NE ? p / z : -1.f;
    // top K by repeated arg-max (K <= 8)
    float wsum = 0.f;
    for (int k = 0; k < K; ++k) {
        float v = prob;
        int id = t;
        // warp arg-max, then across warps
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, o);
            const int oi = __shfl_xor_sync(0xffffffff, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        __syncthreads();
        if ((t & 31) == 0) { bv[t >> 5] = v; bi[t >> 5] = id; }
        __syncthreads();
        if (t < 32) {
            v = t < (int)(blockDim.x >> 5) ? bv[t] : -2.f;
            id = t < (int)(blockDim.x >> 5) ? bi[t] : 1 << 30;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, v, o);
                const int oi = __shfl_xor_sync(0xffffffff, id, o);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (t == 0) { bv[0] = v; bi[0] = id; }
        }
        __syncthreads();
        const int win = bi[0];
        const float wv = bv[0];
        if (t == 0) {
            ids[(int64_t)r * K + k] = win;
            wts[(int64_t)r * K + k] = wv;
        }
        wsum += wv;
        if (t == win) prob = -1.f;
        __syncthreads();
    }
    if (t < K) wts[(int64_t)r * K + t] /= wsum;
    if (t == 0) shg[r] = sigmoid_f(sh);
}

// out[r, :] = sum_k wts[r, k] * y[r*K + k, :] + shg[r] * sh[r, :]   (y may be null: prefill scatters into out first,
// then add=1 keeps out). y f32 [R*K, E], sh f32 [R, E].
__global__ void k_moe_combine(const float* __restrict__ y, const float* __restrict__ wts, const float* __restrict__ sh,
                              const float* __restrict__ shg, float* __restrict__ out, int R, int K, int E, int add) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * E) return;
    const int64_t r = i / E;
    const int e = i % E;
    float acc = add ? out[i] : 0.f;
    if (y)
        for (int k = 0; k < K; ++k) acc += wts[r * K + k] * y[(r * K + k) * E + e];
    out[i] = acc + shg[r] * sh[i];
}

// Gather bf16 rows: dst[i, :] = src[idx[i], :]  (K columns, K % 8 == 0)
__global__ void k_gather_rows_bf16(const bf16* __restrict__ src, const int* __restrict__ idx, bf16* __restrict__ dst,
                                   int rows, int K) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int k8 = K / 8;
    if (i >= (int64_t)rows * k8) return;
    const int64_t r = i / k8;
    const int c = i % k8;
    reinterpret_cast<uint4*>(dst + r * K)[c] = reinterpret_cast<const uint4*>(src + (int64_t)idx[r] * K)[c];
}

// h[i, j] = silu(gu[i, j]) * gu[i, F + j]   (bf16; gu rows = [gate | up] of one expert's joint GEMM)
__global__ void k_silu_mul_split_bf16(const bf16* __restrict__ gu, bf16* __restrict__ h, int rows, int F) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * F) return;
    const int64_t r = i / F;
    const int j = i % F;
    h[i] = f2bf(silu_f(bf2f(gu[r * 2 * F + j])) * bf2f(gu[r * 2 * F + F + j]));
}

// out[rows[i], :] += w[i] * y[i, :]   (one expert's rows are distinct, so no two threads write one element)
__global__ void k_scatter_add_rows(const float* __restrict__ y, const int* __restrict__ rows, const float* __restrict__ w,
                                   float* __restrict__ out, int n, int E) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * E) return;
    const int64_t r = i / E;
    out[(int64_t)rows[r] * E + i % E] += w[r] * y[i];
}

// ------------------------------------------------------------------------------------------------ PLE n-gram block

// Per (row, stream): key and query RMS-normed per stream (weights [hc*E]), s = key . query / sqrt(E),
// gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))); gated[r, s, :] = value[r, :] * gate.
// key f32 [R, hc*E]; res (the query) f32 [R, hc*E]; value f32 [R, E]; gated f32 [R, hc*E]. Block per (row, stream).
__global__ void k_ple_gate(const float* __restrict__ key, const float* __restrict__ res, const float* __restrict__ wk,
                           const float* __restrict__ wq, const float* __restrict__ value, float* __restrict__ gated,
                           int R, int hc, int E, float eps) {
    __shared__ float red[32];
    const int64_t rs = blockIdx.x;
    if (rs >= (int64_t)R * hc) return;
    const int64_t r = rs / hc;
    const int s = rs % hc;
    const float* kr = key + rs * E;
    const float* qr = res + rs * E;
    float sk = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sq += qr[i] * qr[i];
    }
    const float rk = rsqrtf(block_sum(sk, red) / E + eps);
    const float rq = rsqrtf(block_sum(sq, red) / E + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dot += (kr[i] * rk * wk[s * E + i]) * (qr[i] * rq * wq[s * E + i]);
    const float sc = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = (float)((sc > 0.f) - (sc < 0.f));
    const float gate = sigmoid_f(sgn * mag);
    for (int i = threadIdx.x; i < E; i += blockDim.x) gated[rs * E + i] = value[r * E + i] * gate;
}

// Dilated causal depthwise conv over the normalized gated value, then res += gated + silu(conv).
//   conv[t, c] = sum_k w[c, k] * x[t - (KS-1-k)*DIL, c]   (KS = 4, DIL = 3: a 9-step history)
// xn, gated, res f32 [S*T, C]; hist[s] -> f32 [9][C] (oldest first), updated to the last 9 inputs; w f32 [C, 4].
// Thread per (sequence, channel).
__global__ void k_ple_conv(const float* __restrict__ xn, const float* __restrict__ gated, float* __restrict__ res,
                           float* const* __restrict__ hist, const float* __restrict__ w, int S, int T, int C,
                           float* const* __restrict__ snaps, int64_t sstride) {
    constexpr int H = 9;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)S * C) return;
    const int s = i / C, c = i % C;
    float* hs = hist[s];
    float h[H];
#pragma unroll
    for (int j = 0; j < H; ++j) h[j] = hs[(int64_t)j * C + c];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const int64_t r = (int64_t)s * T + t;
        const float v = xn[r * C + c];
        // h holds x[t-9 .. t-1]: x[t-9] = h[0], x[t-6] = h[3], x[t-3] = h[6]
        const float o = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * v;
        res[r * C + c] += gated[r * C + c] + silu_f(o);
#pragma unroll
        for (int j = 0; j < H - 1; ++j) h[j] = h[j + 1];
        h[H - 1] = v;
        if (snaps && t < T - 1) {
            float* sp = snaps[s] + t * sstride;
#pragma unroll
            for (int j = 0; j < H; ++j) sp[(int64_t)j * C + c] = h[j];
        }
    }
#pragma unroll
    for (int j = 0; j < H; ++j) hs[(int64_t)j * C + c] = h[j];
}

// ------------------------------------------------------------------------------------------------ QSA indexer

// Indexer queries: per (row, head) RMSNorm(128) * w, then M-RoPE on dims [0, 64) (NEOX pairs i, i+32), in place.
// q f32 [R, NH, 128]; rope f32 [R, 32, 2]. One warp per (row, head), lane owns dims lane*4 .. +4.
__global__ void k_idx_q(float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ rope, int R, int NH, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)R * NH) return;
    const int64_t r = wid / NH;
    float4* p = reinterpret_cast<float4*>(q + wid * 128) + lane;
    float4 v4 = *p;
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    const float rr = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / 128.f + eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] *= rr * w[lane * 4 + e];
    // lanes 0..7 hold dims 0..31, lanes 8..15 hold 32..63: partner = lane ^ 8
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float pv = __shfl_xor_sync(0xffffffff, v[e], 8);
        if (lane < 16) {
            const int f = (lane & 7) * 4 + e;
            const float c = rope[(r * 32 + f) * 2], s = rope[(r * 32 + f) * 2 + 1];
            v[e] = lane < 8 ? v[e] * c - pv * s : v[e] * c + pv * s;
        }
    }
    *p = make_float4(v[0], v[1], v[2], v[3]);
}

// Store raw indexer keys: raw[row_seq[r]][row_pos[r], :] = k[r, :]   (f32, 128 wide)
__global__ void k_idx_store(const float* __restrict__ k, float* const* __restrict__ raws, const int* __restrict__ row_seq,
                            const int* __restrict__ row_pos, int R) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * 128) return;
    const int64_t r = i / 128;
    raws[row_seq[r]][(int64_t)row_pos[r] * 128 + i % 128] = k[i];
}

// Pool newly completed blocks: pooled[b] = rope(rmsnorm(mean of the block's 4 raw keys) * w) at its first member's
// position. jobs i32 [n, 2] = (sequence, block); rope f32 [n, 32, 2]; raws[s] f32 [cap, 128], pools[s] f32 [cap/4, 128].
// One warp per job, lane owns dims lane*4 .. +4.
__global__ void k_idx_pool(float* const* __restrict__ raws, float* const* __restrict__ pools, const int* __restrict__ jobs,
                           const float* __restrict__ rope, const float* __restrict__ w, int n, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= n) return;
    const int s = jobs[wid * 2], b = jobs[wid * 2 + 1];
    const float* raw = raws[s] + (int64_t)b * 4 * 128;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < 4; ++m) {
        const float4 x = reinterpret_cast<const float4*>(raw + m * 128)[lane];
        v[0] += x.x; v[1] += x.y; v[2] += x.z; v[3] += x.w;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] *= 0.25f;
    const float rr = rsqrtf(warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / 128.f + eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] *= rr * w[lane * 4 + e];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float pv = __shfl_xor_sync(0xffffffff, v[e], 8);
        if (lane < 16) {
            const int f = (lane & 7) * 4 + e;
            const float c = rope[(wid * 32 + f) * 2], sn = rope[(wid * 32 + f) * 2 + 1];
            v[e] = lane < 8 ? v[e] * c - pv * sn : v[e] * c + pv * sn;
        }
    }
    reinterpret_cast<float4*>(pools[s] + (int64_t)b * 128)[lane] = make_float4(v[0], v[1], v[2], v[3]);
}

// Block scores of one query row: score[r, j] = sum_h relu(q[r, h] . pool[j]) / sqrt(128) for j < nv[r].
// q f32 [R, NH, 128]; pools[row_seq[r]] f32 [*, 128]; score f32 [R, ld]. Block (pool tile of 8 warps, row): one
// warp per pool.
__global__ void k_idx_score(const float* __restrict__ q, float* const* __restrict__ pools, const int* __restrict__ row_seq,
                            const int* __restrict__ nv, float* __restrict__ score, int ld, int NH) {
    const int r = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= nv[r]) return;
    const float4 k = reinterpret_cast<const float4*>(pools[row_seq[r]] + (int64_t)j * 128)[lane];
    float acc = 0.f;
    for (int h = 0; h < NH; ++h) {
        const float4 qq = reinterpret_cast<const float4*>(q + ((int64_t)r * NH + h) * 128)[lane];
        const float d = warp_sum(qq.x * k.x + qq.y * k.y + qq.z * k.z + qq.w * k.w);
        acc += fmaxf(d, 0.f);
    }
    if (lane == 0) score[(int64_t)r * ld + j] = acc * rsqrtf(128.f);
}

// The cells a QSA query attends to: its top `topn` visible blocks by score (all of them when nv <= topn) followed by
// its incomplete tail. Block per row, 1024 threads: a radix select (4 passes of 8 bits over the order-preserving
// uint32 of the score) finds the topn-th largest score, then the blocks above it (and enough equal ones) are emitted.
// nv / ntail / last i32 [R] (visible blocks, tail cells, the row's own cell); sel i32 [R, ldsel]; nsel i32 [R].
__global__ void __launch_bounds__(1024) k_qsa_select(const float* __restrict__ score, int ld, const int* __restrict__ nv,
                                                     const int* __restrict__ ntail, const int* __restrict__ last,
                                                     int topn, int* __restrict__ sel, int ldsel, int* __restrict__ nsel) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_prefix, s_need, s_cnt_gt, s_cnt_eq;
    const int r = blockIdx.x, t = threadIdx.x;
    const int n = nv[r];
    int* out = sel + (int64_t)r * ldsel;
    const float* sc = score + (int64_t)r * ld;
    auto key = [](float f) {
        const unsigned int u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    int nb;
    if (n <= topn) {
        for (int j = t; j < n; j += blockDim.x)
            for (int m = 0; m < 4; ++m) out[j * 4 + m] = j * 4 + m;
        nb = n;
    } else {
        // radix select of the topn-th largest key
        if (t == 0) { s_prefix = 0; s_need = topn; }
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            for (int b = t; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const unsigned int pre = s_prefix;
            const unsigned int mask = pass == 0 ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
            for (int j = t; j < n; j += blockDim.x) {
                const unsigned int k = key(sc[j]);
                if ((k & mask) == pre) atomicAdd(&hist[(k >> shift) & 0xFF], 1u);
            }
            __syncthreads();
            if (t == 0) {
                unsigned int need = s_need, acc = 0;
                int b = 255;
                for (; b > 0; --b) {
                    if (acc + hist[b] >= need) break;
                    acc += hist[b];
                }
                s_need = need - acc;
                s_prefix = pre | ((unsigned int)b << shift);
            }
            __syncthreads();
        }
        // s_prefix = the threshold key; take every key above it and s_need keys equal to it (lowest blocks first)
        // in block order (a ballot prefix scan per 1024 blocks), so the attention sums in the same order every run
        const unsigned int thr = s_prefix, need_eq = s_need;
        __shared__ unsigned int wsum[32];
        const int lane = t & 31, w = t >> 5;
        if (t == 0) { s_cnt_gt = 0; s_cnt_eq = 0; }
        __syncthreads();
        for (int j0 = 0; j0 < n; j0 += blockDim.x) {
            const int j = j0 + t;
            const bool f = j < n && key(sc[j]) > thr;
            const unsigned int bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wsum[w] = __popc(bal);
            __syncthreads();
            if (w == 0) {
                const unsigned int own = lane < (int)(blockDim.x >> 5) ? wsum[lane] : 0u;
                unsigned int inc = own;
                for (int o = 1; o < 32; o <<= 1) {
                    const unsigned int x = __shfl_up_sync(0xffffffffu, inc, o);
                    if (lane >= o) inc += x;
                }
                wsum[lane] = inc - own;
                if (lane == 31) s_cnt_eq = inc;  // this chunk's count (s_cnt_eq is free until the equal keys below)
            }
            __syncthreads();
            if (f) {
                const unsigned int at = s_cnt_gt + wsum[w] + __popc(bal & ((1u << lane) - 1u));
                for (int m = 0; m < 4; ++m) out[at * 4 + m] = j * 4 + m;
            }
            __syncthreads();
            if (t == 0) s_cnt_gt += s_cnt_eq;
            __syncthreads();
        }
        const unsigned int ngt = s_cnt_gt;
        // equal keys: a single thread keeps the choice deterministic (lowest block index first)
        if (t == 0) {
            unsigned int k = 0;
            for (int j = 0; j < n && k < need_eq; ++j)
                if (key(sc[j]) == thr) {
                    for (int m = 0; m < 4; ++m) out[(ngt + k) * 4 + m] = j * 4 + m;
                    ++k;
                }
        }
        nb = topn;
    }
    __syncthreads();
    if (t == 0) {
        const int nt = ntail[r], me = last[r];
        // ascending, so a row that sees every block lists exactly the cells 0 .. me, as the dense path reads them
        for (int k = 0; k < nt; ++k) out[nb * 4 + k] = me - nt + 1 + k;
        nsel[r] = nb * 4 + nt;
    }
}

// ------------------------------------------------------------------------------------------------ attention

// Split-K attention of one query row per (split, kv head, row), G = HQ/HK <= 8 query heads per kv head, over either
// the row's first len[r] cache cells (sel null) or the cells sel[r, 0 .. len[r]). 128 threads = 4 warps, each warp
// takes every 4th key; lane owns dims lane*8 .. +8. kcs/vcs[row_seq[r]] -> bf16 [pos][HK][256].
// Partials pm, pl [R][nsplit][HQ], po [R][nsplit][HQ][256].
#define Q4_G 8
__global__ void __launch_bounds__(128) k_attn_rows(const float* __restrict__ q, const bf16* const* __restrict__ kcs,
                                                   const bf16* const* __restrict__ vcs, const int* __restrict__ row_seq,
                                                   const int* __restrict__ len, const int* __restrict__ sel, int ldsel,
                                                   float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po,
                                                   int nsplit, int HQ, int HK, float scale_log2) {
    constexpr int D = 256, SPLIT = 256;
    const int sp = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = HQ / HK;
    const int L = len[r];
    const int k0 = sp * SPLIT, k1 = min(L, k0 + SPLIT);
    __shared__ float sm_m[4][Q4_G], sm_l[4][Q4_G];
    __shared__ float sm_o[4][Q4_G][D];
    float qv[Q4_G][8], o[Q4_G][8], m[Q4_G], l[Q4_G];
#pragma unroll
    for (int g = 0; g < Q4_G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            qv[g][e] = g < G ? q[((int64_t)r * HQ + kh * G + g) * D + lane * 8 + e] * scale_log2 : 0.f;
            o[g][e] = 0.f;
        }
    }
    const bf16* kbase = kcs[row_seq[r]];
    const bf16* vbase = vcs[row_seq[r]];
    const int* rsel = sel ? sel + (int64_t)r * ldsel : nullptr;
    for (int i = k0 + warp; i < k1; i += 4) {
        const int key = rsel ? rsel[i] : i;
        const int64_t off = ((int64_t)key * HK + kh) * D + lane * 8;
        const uint4 kr = *reinterpret_cast<const uint4*>(kbase + off);
        const uint4 vr = *reinterpret_cast<const uint4*>(vbase + off);
        const bf162* k2 = reinterpret_cast<const bf162*>(&kr);
        const bf162* v2 = reinterpret_cast<const bf162*>(&vr);
        float kf[8], vf[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[2 * e] = __low2float(k2[e]); kf[2 * e + 1] = __high2float(k2[e]);
            vf[2 * e] = __low2float(v2[e]); vf[2 * e + 1] = __high2float(v2[e]);
        }
#pragma unroll
        for (int g = 0; g < Q4_G; ++g) {
            if (g >= G) break;
            float sc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) sc = fmaf(qv[g][e], kf[e], sc);
            sc = warp_sum(sc);
            const float mn = fmaxf(m[g], sc);
            const float corr = exp2f(m[g] - mn);
            const float p = exp2f(sc - mn);
            l[g] = l[g] * corr + p;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[g][e] = fmaf(o[g][e], corr, p * vf[e]);
            m[g] = mn;
        }
    }
#pragma unroll
    for (int g = 0; g < Q4_G; ++g) {
        if (lane == 0) { sm_m[warp][g] = m[g]; sm_l[warp][g] = l[g]; }
#pragma unroll
        for (int e = 0; e < 8; ++e) sm_o[warp][g][lane * 8 + e] = o[g][e];
    }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        float mm = -INFINITY;
        for (int w = 0; w < 4; ++w) mm = fmaxf(mm, sm_m[w][g]);
        float ll = 0.f, o0 = 0.f, o1 = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float c = sm_m[w][g] == -INFINITY ? 0.f : exp2f(sm_m[w][g] - mm);
            ll += sm_l[w][g] * c;
            o0 += sm_o[w][g][threadIdx.x] * c;
            o1 += sm_o[w][g][threadIdx.x + 128] * c;
        }
        const int h = kh * G + g;
        const int64_t pi = ((int64_t)r * nsplit + sp) * HQ + h;
        if (threadIdx.x == 0) { pm[pi] = mm; pl[pi] = ll; }
        po[pi * D + threadIdx.x] = o0;
        po[pi * D + threadIdx.x + 128] = o1;
    }
}

// ------------------------------------------------------------------------------------------------ MTP head input

// The MTP block's input rows: per stream s, [rmsnorm(e) * enorm ; rmsnorm(h over all hc*E) * hnorm, stream s].
// e f32 [R, E] (token embeddings), h f32 [R, hc*E] (the trunk's residual one position back);
// out f32 [R*hc, 2E]. One block per row.
__global__ void k_mtp_in(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ enorm,
                         const float* __restrict__ hnorm, float* __restrict__ out, int R, int hc, int E, float eps) {
    __shared__ float red[32];
    const int64_t r = blockIdx.x;
    if (r >= R) return;
    const float* er = e + r * E;
    const float* hr = h + r * (int64_t)hc * E;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) se += er[i] * er[i];
    const float re = rsqrtf(block_sum(se, red) / E + eps);
    for (int i = threadIdx.x; i < hc * E; i += blockDim.x) sh += hr[i] * hr[i];
    const float rh = rsqrtf(block_sum(sh, red) / (hc * E) + eps);
    for (int s = 0; s < hc; ++s) {
        float* o = out + (r * hc + s) * 2 * (int64_t)E;
        for (int i = threadIdx.x; i < E; i += blockDim.x) {
            o[i] = er[i] * re * enorm[i];
            o[E + i] = hr[s * E + i] * rh * hnorm[s * E + i];
        }
    }
}
}  // extern "C"
