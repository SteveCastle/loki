// loki-scribe-tune: the fused, chunked LM-head cross-entropy of the training forward.
//
// The LM head (`output`, [V, E], V = 248,320) runs in vocab chunks: for each chunk the selected rows' logits
// [R, C] (vocab ids v0 .. v0+C-1) come from one bf16 GEMM, then k_ce_chunk folds them into a running log-sum-exp
// per row (online softmax: running max m and sum s of exp(z - m)) and picks out the target logit. Only one chunk
// of logits ever exists; after the last chunk k_ce_final gives CE = m + log(s) - z[target], all in f32 (the
// reference computes CE in fp32 on fp32 logits). P3/P4's backward recomputes the chunk logits and uses
// softmax = exp(z - lse) with lse = m + log(s), which this pass leaves in `m`.
#include "common.cuh"

extern "C" {

// One block (256 threads) per row. lg f32 [R, C] (row stride C); m, s, zt f32 [R]; tgt i32 [R] (vocab id).
// first != 0: m, s start from this chunk (else they are merged); zt is written by the chunk holding the target.
__global__ void __launch_bounds__(256) k_ce_chunk(const float* __restrict__ lg, int R, int C, int v0,
                                                  float* __restrict__ m, float* __restrict__ s,
                                                  const int* __restrict__ tgt, float* __restrict__ zt, int first) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= R) return;
    const float* x = lg + (int64_t)r * C;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < C; i += blockDim.x) mx = fmaxf(mx, x[i]);
    mx = block_max(mx, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sum += expf(x[i] - mx);
    sum = block_sum(sum, red);
    if (threadIdx.x == 0) {
        if (first) {
            m[r] = mx;
            s[r] = sum;
        } else {
            const float mo = m[r], so = s[r];
            const float mn = fmaxf(mo, mx);
            s[r] = so * expf(mo - mn) + sum * expf(mx - mn);
            m[r] = mn;
        }
        const int t = tgt[r] - v0;
        if (t >= 0 && t < C) zt[r] = x[t];
    }
}

// ce[r] = lse - z[target], lse = m + log(s) (left in m for the backward).
__global__ void k_ce_final(float* __restrict__ m, const float* __restrict__ s, const float* __restrict__ zt,
                           float* __restrict__ ce, int R) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float lse = m[r] + logf(s[r]);
    m[r] = lse;
    ce[r] = lse - zt[r];
}

}  // extern "C"
