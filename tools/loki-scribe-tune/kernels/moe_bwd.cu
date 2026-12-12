// loki-scribe-tune P3b: backward of the Qwen4 MoE block (loki-scribe kernels/qwen4.cu k_router, the per-expert
// gather / GEMM / k_silu_mul_split_bf16 / GEMM / k_scatter_add_rows loop, the shared expert and k_moe_combine).
// Forward per row r (x = the MoE input, f32):
//   p = softmax(x Wr) (f32), ids = top-8 of p, w_k = p_ids[k] / sum_j p_ids[j]
//   expert e:   gu = bf16(bf16(x) Wgu_e^T) [2F]   h = bf16(silu(g) u)   y_e = h Wd_e^T (f32)
//   shared:     sg, su = bf16(x) Wsg^T, Wsu^T (f32)   hs = silu(sg) su   sh = bf16(hs) Wsd^T   shg = sigmoid(x . wsh)
//   out = sum_k w_k y_ids[k] + shg sh
// The top-8 selection is treated as fixed (piecewise constant); the router gradient flows through the softmax and
// the renormalization of the selected probabilities.
#include "common.cuh"

namespace {
DEVI float sigmoid_f(float x) { return 1.f / (1.f + __expf(-x)); }
}  // namespace

extern "C" {

// k_router with the expert choice given (P4's frozen-routing loss evaluations): ids i32 [R, K] in, the same
// p = softmax(x Wr) as k_router, wts = p[ids] / sum_k p[ids[k]] (summed in ids order: with k_router's own ids this is
// bitwise k_router's output), shg = sigmoid(x . wsh).
__global__ void __launch_bounds__(256) k_router_fixed(const float* __restrict__ x, const float* __restrict__ wt,
                                                      const float* __restrict__ wsh, const int* __restrict__ ids,
                                                      float* __restrict__ wts, float* __restrict__ shg, int E, int NE, int K) {
    extern __shared__ float xs[];  // E floats
    __shared__ float red[32];
    __shared__ float pr[256];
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
    if (t < NE) pr[t] = p / z;
    __syncthreads();
    if (t == 0) {
        float wsum = 0.f;
        for (int k = 0; k < K; ++k) wsum += pr[ids[(int64_t)r * K + k]];
        for (int k = 0; k < K; ++k) wts[(int64_t)r * K + k] = pr[ids[(int64_t)r * K + k]] / wsum;
        shg[r] = sigmoid_f(sh);
    }
}

// Router backward for one row per block (256 threads = one per expert, NE == 256):
//   recompute p = softmax(x Wr) exactly as k_router does; S = sum of the selected p; w_k = p_k / S
//   dp_k = (dw_k - sum_j dw_j w_j) / S  (selected k, else 0)    dlogit_i = p_i (dp_i - sum_j p_j dp_j)
//   dx += Wr dlogit  (+ dsl * wsh: the shared-expert gate's logit gradient, when dsl is given)
// x f32 [R, E]; wt f32 [E, NE] (router transposed, as loki-scribe keeps it); ids i32 [R, K]; dw f32 [R, K];
// dsl f32 [R] or null; wsh f32 [E]; dx f32 [R, E] accumulated.
__global__ void __launch_bounds__(256) k_router_bwd(const float* __restrict__ x, const float* __restrict__ wt,
                                                    const int* __restrict__ ids, const float* __restrict__ dw,
                                                    const float* __restrict__ dsl, const float* __restrict__ wsh,
                                                    float* __restrict__ dx, int E, int NE, int K) {
    extern __shared__ float xs[];  // E floats
    __shared__ float red[32];
    __shared__ float dl[256];
    __shared__ float dps[256];
    const int r = blockIdx.x, t = threadIdx.x;
    const float* xr = x + (int64_t)r * E;
    for (int i = t; i < E; i += blockDim.x) xs[i] = xr[i];
    __syncthreads();
    float logit = -INFINITY;
    if (t < NE) {
        float acc = 0.f;
        for (int k = 0; k < E; ++k) acc = fmaf(xs[k], wt[(int64_t)k * NE + t], acc);
        logit = acc;
    }
    const float mx = block_max(logit, red);
    const float pe = t < NE ? __expf(logit - mx) : 0.f;
    const float z = block_sum(pe, red);
    const float p = t < NE ? pe / z : 0.f;
    dps[t] = 0.f;
    dl[t] = p;  // p of every expert, for the selected lookups below
    __syncthreads();
    if (t == 0) {
        float S = 0.f, sdw = 0.f;
        for (int k = 0; k < K; ++k) S += dl[ids[(int64_t)r * K + k]];
        for (int k = 0; k < K; ++k) sdw += dw[(int64_t)r * K + k] * dl[ids[(int64_t)r * K + k]] / S;
        for (int k = 0; k < K; ++k) {
            const int id = ids[(int64_t)r * K + k];
            dps[id] = (dw[(int64_t)r * K + k] - sdw) / S;
        }
    }
    __syncthreads();
    const float dp = dps[t];
    const float spd = block_sum(p * dp, red);
    dl[t] = t < NE ? p * (dp - spd) : 0.f;
    __syncthreads();
    // dx[k] += sum_i wt[k, i] dl[i]: one warp per k, lanes over i (coalesced rows of wt)
    const int warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
    const float ds = dsl ? dsl[r] : 0.f;
    for (int k = warp; k < E; k += nw) {
        float acc = 0.f;
        for (int i = lane; i < NE; i += 32) acc = fmaf(wt[(int64_t)k * NE + i], dl[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) dx[(int64_t)r * E + k] += acc + (dsl ? ds * wsh[k] : 0.f);
    }
}

// Shared expert gate backward: dsl[r] = <dout[r], sh[r]> shg (1 - shg) (the gate logit's gradient) and the shared
// expert's output gradient dsh[r] = bf16(shg dout[r]). dout, sh f32 [R, E]; shg f32 [R] (post-sigmoid); dsl f32 [R];
// dsh bf16 [R, E]. Block per row.
__global__ void k_shgate_bwd(const float* __restrict__ dout, const float* __restrict__ sh, const float* __restrict__ shg,
                             float* __restrict__ dsl, bf16* __restrict__ dsh, int R, int E) {
    __shared__ float red[32];
    const int64_t r = blockIdx.x;
    if (r >= R) return;
    const float g = shg[r];
    float acc = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float d = dout[r * E + e];
        acc += d * sh[r * E + e];
        dsh[r * E + e] = f2bf(g * d);
    }
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) dsl[r] = acc * g * (1.f - g);
}

// silu(g) u backward (shared expert, f32 inputs): dg = dh u silu'(g), du = dh silu(g), as bf16 GEMM operands.
__global__ void k_silu_mul_bwd(const float* __restrict__ g, const float* __restrict__ u, const float* __restrict__ dh,
                               bf16* __restrict__ dg, bf16* __restrict__ du, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    const float s = sigmoid_f(x);
    const float d = dh[i];
    dg[i] = f2bf(d * u[i] * s * (1.f + x * (1.f - s)));
    du[i] = f2bf(d * x * s);
}

// One expert's backward after u = bf16(dout[rows]) Wd_e (f32 [n, F]), per gathered row i (block per row):
//   h = bf16(silu(g) u_gu) recomputed exactly as k_silu_mul_split_bf16 does from the bf16 gate|up GEMM output gu
//   dw[slot[i]] = <u[i], h>              (dL/dw_k: the routing weight's gradient, <dout, y_e>)
//   dh = w[i] u[i];  dg = dh u_gu silu'(g), du = dh silu(g)  -> dgu bf16 [n, 2F] (the gate|up GEMM's dY)
// gu bf16 [n, 2F]; u f32 [n, F]; w f32 [n]; slot i32 [n] (= row * K + k); dw f32 [R * K].
__global__ void k_moe_expert_bwd(const bf16* __restrict__ gu, const float* __restrict__ u, const float* __restrict__ w,
                                 const int* __restrict__ slot, float* __restrict__ dw, bf16* __restrict__ dgu, int n, int F) {
    __shared__ float red[32];
    const int64_t i = blockIdx.x;
    if (i >= n) return;
    const bf16* gr = gu + i * 2 * F;
    const float* ur = u + i * F;
    const float wi = w[i];
    float acc = 0.f;
    for (int j = threadIdx.x; j < F; j += blockDim.x) {
        const float g = bf2f(gr[j]), up = bf2f(gr[F + j]);
        const float h = round_bf16(silu_f(g) * up);
        const float uv = ur[j];
        acc += uv * h;
        const float s = sigmoid_f(g);
        const float dh = wi * uv;
        dgu[i * 2 * F + j] = f2bf(dh * up * s * (1.f + g * (1.f - s)));
        dgu[i * 2 * F + F + j] = f2bf(dh * g * s);
    }
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) dw[slot[i]] = acc;
}

// Gather f32 rows into bf16 (scaled): dst[i, :] = bf16(s * src[idx[i], :]). K % 2 == 0.
__global__ void k_gather_rows_f2b(const float* __restrict__ src, const int* __restrict__ idx, bf16* __restrict__ dst, int n,
                                  int K, float s) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * K) return;
    const int64_t r = i / K;
    dst[i] = f2bf(s * src[(int64_t)idx[r] * K + i % K]);
}

// out[idx[i], :] += y[i, :] (distinct idx within one call). y f32 [n, K].
__global__ void k_scatter_add_f32(const float* __restrict__ y, const int* __restrict__ idx, float* __restrict__ out, int n, int K) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * K) return;
    const int64_t r = i / K;
    out[(int64_t)idx[r] * K + i % K] += y[i];
}

}  // extern "C"
