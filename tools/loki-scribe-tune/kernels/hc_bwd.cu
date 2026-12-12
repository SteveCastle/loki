// loki-scribe-tune P3b: backward of the hyper-connection ops (loki-scribe kernels/qwen4.cu k_group_rmsnorm, k_hc_lo,
// k_hc_mix, k_hc_combine). Forward of one mixer (HF Qwen4ExpTextGatedResidual), per row, hc streams of width E:
//   xn = grouped_rmsnorm(res) * w          pd = bf16(xn) W_down^T        lo = silu(pd[:nlo] / hc)
//   inj = pd[nlo:nlo+hc] / hc              gate = bf16(lo) W_up^T         mix = mean_s xn[s] * sigmoid(gate[s])
//   (block)  res'[s] = res[s] + 2 sigmoid(inj[s]) * blk
// Gradients are f32 where they accumulate (streams) and bf16 where they feed a tensor-core GEMM (dgate, dpd); every
// forward bf16 rounding is treated as the identity.
#include "common.cuh"

namespace {
DEVI float sigmoid_f(float x) { return 1.f / (1.f + __expf(-x)); }
}  // namespace

extern "C" {

// Grouped RMSNorm backward: y = x r w per E-wide group, r = rsqrt(mean(x^2) + eps):
//   dx += r w dy - x r^3 mean(x w dy)
// x, dy f32 [R, G*E]; w f32 [G*E]; dx f32 [R, G*E] accumulated (in place allowed: dx may alias dy only if acc == 0).
// acc == 0: dx = ..., acc == 1: dx += .... Block per (row, group).
__global__ void k_group_rmsnorm_bwd(const float* __restrict__ x, const float* __restrict__ w, const float* dy, float* dx,
                                    int R, int G, int E, float eps, int acc) {
    __shared__ float red[32];
    const int64_t rg = blockIdx.x;
    if (rg >= (int64_t)R * G) return;
    const int g = rg % G;
    const float* xr = x + rg * E;
    const float* dr = dy + rg * E;
    const float* wr = w + (int64_t)g * E;
    float ss = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float xv = xr[i];
        ss += xv * xv;
        dot += xv * wr[i] * dr[i];
    }
    ss = block_sum(ss, red);
    dot = block_sum(dot, red);
    const float rr = rsqrtf(ss / E + eps);
    const float c = rr * rr * rr * dot / E;
    float* o = dx + rg * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = rr * wr[i] * dr[i] - xr[i] * c;
        o[i] = acc ? o[i] + v : v;
    }
}

// mix = mean_s xn[s] sigmoid(gate[s]) backward: dxn = dmix sigmoid(gate) / hc (written, f32),
// dgate = dmix xn sigmoid'(gate) / hc (bf16, the up GEMM's dY). xn, gate, dxn f32 [R, hc, E]; dmix f32 [R, E].
__global__ void k_hc_mix_bwd(const float* __restrict__ xn, const float* __restrict__ gate, const float* __restrict__ dmix,
                             float* __restrict__ dxn, bf16* __restrict__ dgate, int R, int hc, int E) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * hc * E) return;
    const int64_t r = i / ((int64_t)hc * E);
    const float dm = dmix[r * E + i % E] / (float)hc;
    const float s = sigmoid_f(gate[i]);
    dxn[i] = dm * s;
    dgate[i] = f2bf(dm * xn[i] * s * (1.f - s));
}

// k_hc_lo backward: dpd[r, j] = dlo[r, j] silu'(pd[r, j] / hc) / hc (j < nlo), dinj[r, j - nlo] / hc (nlo <= j <
// nlo + hc, when dinj is given), 0 for the padding columns up to ld. pd f32 [R, ld]; dlo f32 [R, nlo]; dinj f32 [R, hc]
// or null; dpd bf16 [R, ld] (the down GEMM's dY).
__global__ void k_hc_lo_bwd(const float* __restrict__ pd, int ld, int nlo, int hc, const float* __restrict__ dlo,
                            const float* __restrict__ dinj, bf16* __restrict__ dpd, int R) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * ld) return;
    const int64_t r = i / ld;
    const int j = i % ld;
    float g = 0.f;
    if (j < nlo) {
        const float v = pd[i] / (float)hc;
        const float s = sigmoid_f(v);
        g = dlo[r * nlo + j] * s * (1.f + v * (1.f - s)) / (float)hc;
    } else if (dinj && j < nlo + hc) {
        g = dinj[r * hc + (j - nlo)] / (float)hc;
    }
    dpd[i] = f2bf(g);
}

// k_hc_combine backward (res'[s] = res[s] + 2 sigmoid(inj[s]) blk; the res path is the identity, nothing to do):
//   dblk = sum_s 2 sigmoid(inj[s]) dres'[s]       dinj[s] = 2 sigmoid'(inj[s]) <dres'[s], blk>
// dres f32 [R, hc, E]; blk f32 [R, E]; inj f32 [R, hc] (pre-sigmoid, as k_hc_lo leaves it); dblk f32 [R, E] and
// dinj f32 [R, hc] written. hc <= 8. Block per row.
__global__ void k_hc_combine_bwd(const float* __restrict__ dres, const float* __restrict__ blk, const float* __restrict__ inj,
                                 float* __restrict__ dblk, float* __restrict__ dinj, int R, int hc, int E) {
    __shared__ float red[32];
    const int64_t r = blockIdx.x;
    if (r >= R) return;
    float sg[8], acc[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        sg[s] = s < hc ? sigmoid_f(inj[r * hc + s]) : 0.f;
        acc[s] = 0.f;
    }
    const float* br = blk + r * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float b = br[e];
        float d = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < hc) {
                const float g = dres[(r * hc + s) * E + e];
                d += 2.f * sg[s] * g;
                acc[s] += g * b;
            }
        }
        dblk[r * E + e] = d;
    }
    for (int s = 0; s < hc; ++s) {
        const float t = block_sum(acc[s], red);
        if (threadIdx.x == 0) dinj[r * hc + s] = 2.f * sg[s] * (1.f - sg[s]) * t;
    }
}

}  // extern "C"
