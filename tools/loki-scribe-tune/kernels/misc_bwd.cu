// loki-scribe-tune P3b: backward of the PLE n-gram block (loki-scribe kernels/qwen4.cu k_ple_gate, k_group_rmsnorm,
// k_ple_conv), the LM head's cross-entropy gradient (kernels/ce.cu), and the optimizer kernels (AdamW, sum of squares;
// ports of loki-tune's).
//
// PLE forward (layer 1, HF Qwen4ExpTextPLELayer), per row r and stream s (width E):
//   kn = rmsnorm(key[r,s]) wk[s]    qn = rmsnorm(res[r,s]) wq[s]    sc = <kn, qn> / sqrt(E)
//   z = sign(sc) sqrt(max(|sc|, 1e-6))   gate = sigmoid(z)    gated[r,s] = value[r] gate
//   xn = rmsnorm(gated[r,s]) wc[s]    o[t,c] = w0 xn[t-9,c] + w1 xn[t-6,c] + w2 xn[t-3,c] + w3 xn[t,c]
//   res[t,c] += gated[t,c] + silu(o[t,c])
// key / value come from the frozen table and projections: only the gradient into res is needed (the query path and
// the identity). dz/dsc = 0.5 / sqrt(|sc|) where |sc| > 1e-6, else 0 (the clamp, like torch's clamp_min backward).
#include "common.cuh"

namespace {
DEVI float sigmoid_f(float x) { return 1.f / (1.f + __expf(-x)); }
}  // namespace

extern "C" {

// Dilated causal depthwise conv backward (k = 4, dilation 3, one sequence of T rows starting from zero history):
//   o[t] recomputed from xn; do[t] = dres[t] silu'(o[t]); dxn[t] = w3 do[t] + w2 do[t+3] + w1 do[t+6] + w0 do[t+9]
// xn, dres, dxn f32 [T, C]; w f32 [C, 4]. Thread per channel, t descending.
__global__ void k_ple_conv_bwd(const float* __restrict__ xn, const float* __restrict__ dres, const float* __restrict__ w,
                               float* __restrict__ dxn, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float d[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) d[j] = 0.f;  // d[j] = do[t + 1 + j]
    for (int t = T - 1; t >= 0; --t) {
        const float x9 = t >= 9 ? xn[(int64_t)(t - 9) * C + c] : 0.f;
        const float x6 = t >= 6 ? xn[(int64_t)(t - 6) * C + c] : 0.f;
        const float x3 = t >= 3 ? xn[(int64_t)(t - 3) * C + c] : 0.f;
        const float o = w0 * x9 + w1 * x6 + w2 * x3 + w3 * xn[(int64_t)t * C + c];
        const float s = sigmoid_f(o);
        const float dot = dres[(int64_t)t * C + c] * s * (1.f + o * (1.f - s));
        dxn[(int64_t)t * C + c] = w3 * dot + w2 * d[2] + w1 * d[5] + w0 * d[8];
#pragma unroll
        for (int j = 8; j > 0; --j) d[j] = d[j - 1];
        d[0] = dot;
    }
}

// The PLE gate backward and the rest of the block's gradient into res, per (row, stream) (block per (r, s)):
//   dgated = dres + rmsnorm_bwd(gated; wc; dxn)             (the identity term plus the conv branch)
//   dgate = <dgated, value[r]>   dz = dgate g (1 - g)   dsc = dz 0.5 / sqrt(|sc|) (|sc| > 1e-6)
//   dqn = dsc kn / sqrt(E)       dres += rmsnorm_bwd(res; wq; dqn)
// key, res, gated, dxn, dres f32 [R, hc*E]; value f32 [R, E]; wk, wq, wc f32 [hc*E]. dres is read (the output's
// gradient) and updated in place to the input's gradient. gsc (optional, f32 [R*hc]) receives dsc (for checks).
__global__ void k_ple_gate_bwd(const float* __restrict__ key, const float* __restrict__ res, const float* __restrict__ wk,
                               const float* __restrict__ wq, const float* __restrict__ value, const float* __restrict__ gated,
                               const float* __restrict__ wc, const float* __restrict__ dxn, float* __restrict__ dres,
                               float* __restrict__ gsc, int R, int hc, int E, float eps) {
    __shared__ float red[32];
    const int64_t rs = blockIdx.x;
    if (rs >= (int64_t)R * hc) return;
    const int64_t r = rs / hc;
    const int s = rs % hc;
    const float* kr = key + rs * E;
    const float* qr = res + rs * E;
    const float* gr = gated + rs * E;
    const float* xr = dxn + rs * E;
    const float* vr = value + r * E;
    const float* wks = wk + (int64_t)s * E;
    const float* wqs = wq + (int64_t)s * E;
    const float* wcs = wc + (int64_t)s * E;
    float* dr = dres + rs * E;
    // forward scalars, as k_ple_gate computes them
    float sk = 0.f, sq = 0.f, sg = 0.f, dg = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sq += qr[i] * qr[i];
        sg += gr[i] * gr[i];
        dg += gr[i] * wcs[i] * xr[i];
    }
    const float rk = rsqrtf(block_sum(sk, red) / E + eps);
    const float rq = rsqrtf(block_sum(sq, red) / E + eps);
    const float rg = rsqrtf(block_sum(sg, red) / E + eps);
    dg = block_sum(dg, red);
    float dot = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dot += (kr[i] * rk * wks[i]) * (qr[i] * rq * wqs[i]);
    const float sc = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = (float)((sc > 0.f) - (sc < 0.f));
    const float gate = sigmoid_f(sgn * mag);
    // dgate = <dres + rg wc dxn - gated rg^3 dg / E, value>
    const float cg = rg * rg * rg * dg / E;
    float dgate = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dgate += (dr[i] + rg * wcs[i] * xr[i] - gr[i] * cg) * vr[i];
    dgate = block_sum(dgate, red);
    const float dz = dgate * gate * (1.f - gate);
    const float dsc = fabsf(sc) > 1e-6f ? dz * 0.5f / sqrtf(fabsf(sc)) : 0.f;
    if (gsc && threadIdx.x == 0) gsc[rs] = dsc;
    // query path: a_i = wq_i dqn_i = wq_i dsc kn_i / sqrt(E);  dres_i += rq a_i - res_i rq^3 mean(res a)
    const float f = dsc * rsqrtf((float)E);
    float ra = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ra += qr[i] * wqs[i] * f * kr[i] * rk * wks[i];
    ra = block_sum(ra, red);
    const float cq = rq * rq * rq * ra / E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) dr[i] += rq * wqs[i] * f * kr[i] * rk * wks[i] - qr[i] * cq;
}

// Gradient of the mean CE w.r.t. one vocab chunk's logits: g[r, v] = scale (softmax(z)[v] - [v0 + v == tgt[r]]),
// softmax from the row's saved log-sum-exp. lg f32 [R, C]; lse f32 [R]; tgt i32 [R]; g bf16 [R, C] (the LM head's
// input-gradient GEMM operand). Block per row.
__global__ void k_ce_grad(const float* __restrict__ lg, int R, int C, int v0, const float* __restrict__ lse,
                          const int* __restrict__ tgt, float scale, bf16* __restrict__ g) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const float l = lse[r];
    const int t = tgt[r] - v0;
    const float* x = lg + (int64_t)r * C;
    bf16* o = g + (int64_t)r * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float p = expf(x[i] - l);
        o[i] = f2bf(scale * (p - (i == t ? 1.f : 0.f)));
    }
}

// Per-block partial sums of squares (gradient norm for clipping), grid-stride.
__global__ void k_opt_sumsq(const float* __restrict__ x, float* __restrict__ partial, int64_t n) {
    __shared__ float red[32];
    float s = 0.f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// AdamW (decoupled weight decay, bias-corrected) on f32 params; g is scaled by gscale (accumulation average x
// clipping) and cleared. bc1 = 1 - b1^step, bc2 = 1 - b2^step.
__global__ void k_opt_adamw(float* __restrict__ p, float* __restrict__ g, float* __restrict__ m, float* __restrict__ v, int64_t n,
                            float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float gscale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i] * gscale;
    g[i] = 0.f;
    const float mi = b1 * m[i] + (1.f - b1) * gi;
    const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    p[i] = p[i] * (1.f - lr * wd) - lr * upd;
}

// y[i] += x[i] (f32)
__global__ void k_bwd_add_f32(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

}  // extern "C"
