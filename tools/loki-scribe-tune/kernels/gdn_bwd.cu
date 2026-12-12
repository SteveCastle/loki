// loki-scribe-tune: backward of the Gated DeltaNet sequence mixer (Qwen4 "qwen4exp" linear-attention layers).
//
// Forward (loki-scribe llm.cu / qwen4.cu, as run by fwd.rs), per row t:
//   qkvz = x . W_qkvz^T                       [T, 12288] = q 2048 | k 2048 | v 4096 | z 4096   (conv input x = cols 0..8192)
//   ba   = x . W_ba^T                         [T, 64]    = beta_raw 32 | alpha_raw 32
//   cv   = silu(causal depthwise conv4(qkvz[:, :8192]))           k_conv_silu
//   q, k = cv[:, :2048], cv[:, 2048:4096] L2-normalized per 128-head (in place)   k_l2norm_heads
//   g    = softplus(alpha_raw + dt_bias) * A,  beta = sigmoid(beta_raw)        k_gdn_gates
//   per v-head h (32), k-head kh = h % 16, state S [128 x 128] (S[i][j], i = key dim, j = value dim), a = exp(g):
//       kv_j = sum_i S[i][j] k_i ; delta_j = (v_j - a kv_j) beta ; S = a S + k delta^T ; o_j = scale sum_i S[i][j] q_i
//   y    = rmsnorm(o) * w * sigmoid(z)  per 128-head                           k_gated_rmsnorm_sig
//
// Backward kernels, in the order P4 calls them:
//   k_gated_rmsnorm_sig_bwd   dy -> do (the recurrence's output grad), dz (into dqkvz cols 8192..)
//   k_gdn_bwd                 the recurrence: dv (into dcv), per-column-group partial dq / dk / dg / dbeta
//   k_gdn_bwd_reduce          sums the partials over column groups and the v-heads sharing a k-head -> dq, dk (into
//                             dcv), dg, dbeta
//   k_gdn_gates_bwd           dg, dbeta -> d ba (beta_raw | alpha_raw), the grad of the ssm_beta_alpha output
//   k_gdn_l2_bwd              q, k L2 norm backward in place on dcv (recomputes the pre-norm conv output from qkvz)
//   k_conv_silu_bwd           dcv -> d conv input (into dqkvz cols 0..8192); the conv weight is frozen
//
// The recurrence backward (k_gdn_bwd) is a reverse-time scan with state checkpoints (see the kernel's comment):
// every column j of S evolves independently of the others (kv_j, delta_j and S[:, j] only involve column j), so a
// block owns 64 columns of one v-head for the whole sequence; phase 1 runs the forward scan and stores the block's
// state slice every GDN_CH tokens, phase 2 walks the chunks backwards, recomputes the chunk's states from its
// checkpoint (into a per-block scratch that stays in L2) and runs the exact reverse-mode recurrence step by step.
// All f32, the same __expf / fmaf forms as k_gdn; deterministic (no atomics: per-step partial sums over the
// block's columns are written to fixed slots and reduced in a fixed order).
#include "common.cuh"

#define GDN_CH 16    // tokens per checkpoint chunk (16: the per-block chunk scratch, 32 MB in all, stays in L2)
#define GDN_NCG 2    // column groups per v-head (blocks per head); 64 columns per block
#define GDN_KP 144   // padded smem stride of a 128-vector: 4 quarters of 32 at offsets 0, 36, 72, 108

namespace {
DEVI float sigmoid_g(float x) { return 1.f / (1.f + __expf(-x)); }
}  // namespace

extern "C" {

// ------------------------------------------------------------------------------------------------ gated RMSNorm
// y = o * r * w * sigmoid(z), r = rsqrt(mean(o^2) + eps), per 128-head. One warp per (row, head).
// o f32 [R, H*128]; z at z + r*ldz + h*128; dy f32 [R, H*128] -> dout f32 [R, H*128], dz at dz + r*lddz + h*128.
__global__ void k_gated_rmsnorm_sig_bwd(const float* __restrict__ o, const float* __restrict__ z, int ldz,
                                        const float* __restrict__ w, const float* __restrict__ dy,
                                        float* __restrict__ dout, float* __restrict__ dz, int lddz, int R, int H, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)R * H) return;
    const int64_t r = wid / H;
    const int h = wid % H;
    const float4 v = reinterpret_cast<const float4*>(o + r * H * 128 + h * 128)[lane];
    const float4 g = reinterpret_cast<const float4*>(z + r * ldz + h * 128)[lane];
    const float4 ww = reinterpret_cast<const float4*>(w)[lane];
    const float4 d = reinterpret_cast<const float4*>(dy + r * H * 128 + h * 128)[lane];
    const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float rr = rsqrtf(ss / 128.f + eps);
    const float xs[4] = {v.x, v.y, v.z, v.w}, zs[4] = {g.x, g.y, g.z, g.w}, ws[4] = {ww.x, ww.y, ww.z, ww.w},
                ds[4] = {d.x, d.y, d.z, d.w};
    float u[4], dzv[4], su = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float s = sigmoid_g(zs[e]);
        dzv[e] = ds[e] * xs[e] * rr * ws[e] * s * (1.f - s);
        u[e] = ds[e] * ws[e] * s;
        su += u[e] * xs[e];
    }
    su = warp_sum(su);
    const float c = rr * rr * rr * su / 128.f;
    *reinterpret_cast<float4*>(dout + r * H * 128 + h * 128 + lane * 4) =
        make_float4(rr * u[0] - xs[0] * c, rr * u[1] - xs[1] * c, rr * u[2] - xs[2] * c, rr * u[3] - xs[3] * c);
    *reinterpret_cast<float4*>(dz + r * lddz + h * 128 + lane * 4) = make_float4(dzv[0], dzv[1], dzv[2], dzv[3]);
}

// ------------------------------------------------------------------------------------------------ recurrence
// Block (h, cg): v-head h, value columns j = cg*64 + jl, jl = warp*8 + (lane>>2); lane&3 = iq picks the key rows
// i = iq*32 + rr (rr < 32). Each thread holds its 32 entries of S (and of dS in phase 2) in registers.
//
// qkv: the forward's conv output after the L2 norm, f32 [T, ldq] (q at 0, k at nk*128, v at 2*nk*128);
// g (log decay, = the forward's alpha buffer after k_gdn_gates), beta (sigmoid'ed) f32 [T, H]; dout f32 [T, H*128]
// (grad of the recurrence output o).
// Outputs: dqkv f32 [T, ldq]: the v part (cols 2*nk*128 + h*128 + j) is written here; the q / k parts come from
// k_gdn_bwd_reduce. pqk f32 [NCG][T][H][2][128] (partial dq | dk of this block's columns), pgb f32 [NCG][T][H][2]
// (partial dg | dbeta).
// Scratch: ckpt f32 [H*NCG][nch][32][256], scr f32 [H*NCG][GDN_CH][32][256] (nch = ceil(T / GDN_CH)).
// Shared memory (dynamic): see GDN_BWD_SMEM in bwd_gdn.rs.
//
// Reverse step t (dS = dL/dS_t from the future, S_{t-1} from the scratch, kv_t / delta_t from the recompute):
//   dS += scale q do^T ;  dq_i = scale sum_j S_t[i][j] do_j  (S_t = a S_{t-1} + k delta^T)
//   ddelta_j = sum_i dS[i][j] k_i ;  dv_j = beta ddelta_j ;  dbeta = sum_j ddelta_j (v_j - a kv_j)
//   dkv_j = -a beta ddelta_j ;  dk_i = sum_j dS[i][j] delta_j + S_{t-1}[i][j] dkv_j
//   da = sum_ij dS[i][j] S_{t-1}[i][j] - beta sum_j ddelta_j kv_j ;  dg = a da ;  dS = a dS + k dkv^T
__global__ void __launch_bounds__(256, 1) k_gdn_bwd(const float* __restrict__ qkv, int ldq, const float* __restrict__ gl,
                                                    const float* __restrict__ beta, const float* __restrict__ dout,
                                                    float* __restrict__ dqkv, float* __restrict__ pqk, float* __restrict__ pgb,
                                                    float* __restrict__ ckpt, float* __restrict__ scr, int T, int H, int nk,
                                                    float scale) {
    extern __shared__ __align__(16) float sm[];
    float* qs = sm;                                // [CH][KP]
    float* ks = qs + GDN_CH * GDN_KP;              // [CH][KP]
    float* vs = ks + GDN_CH * GDN_KP;              // [CH][64]
    float* dos = vs + GDN_CH * 64;                 // [CH][64]
    float* kvs = dos + GDN_CH * 64;                // [CH][64]
    float* des = kvs + GDN_CH * 64;                // [CH][64]
    float* as = des + GDN_CH * 64;                 // [CH]
    float* bs = as + GDN_CH;                       // [CH]
    float* red = bs + GDN_CH;                      // [2][8 warps][2][128]
    float* reds = red + 2 * 8 * 256;               // [2][8][2]

    const int h = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, iq = lane & 3;
    const int jl = warp * 8 + (lane >> 2), j = cg * 64 + jl;
    const int kh = h % nk;
    const int nch = (T + GDN_CH - 1) / GDN_CH;
    const int64_t blk = (int64_t)h * GDN_NCG + cg;
    float* ck = ckpt + blk * (int64_t)nch * 32 * 256;
    float* sc = scr + blk * (int64_t)GDN_CH * 32 * 256;
    const int qoff = kh * 128, koff = nk * 128 + kh * 128, voff = 2 * nk * 128 + h * 128;
    const int kq = iq * 36;  // this thread's quarter in a padded 128-vector

    // loads chunk c's q (if wq), k, v, (do), a, beta into shared memory
    auto load_chunk = [&](int c, bool bwd) {
        const int t0 = c * GDN_CH, n = min(GDN_CH, T - t0);
        for (int e = tid; e < n * 128; e += 256) {
            const int tt = e >> 7, i = e & 127;
            const float* row = qkv + (int64_t)(t0 + tt) * ldq;
            const int pi = (i >> 5) * 36 + (i & 31);
            ks[tt * GDN_KP + pi] = row[koff + i];
            if (bwd) qs[tt * GDN_KP + pi] = row[qoff + i];
        }
        for (int e = tid; e < n * 64; e += 256) {
            const int tt = e >> 6, c2 = e & 63;
            vs[tt * 64 + c2] = qkv[(int64_t)(t0 + tt) * ldq + voff + cg * 64 + c2];
            if (bwd) dos[tt * 64 + c2] = dout[(int64_t)(t0 + tt) * H * 128 + h * 128 + cg * 64 + c2];
        }
        for (int e = tid; e < n; e += 256) {
            as[e] = __expf(gl[(int64_t)(t0 + e) * H + h]);
            bs[e] = beta[(int64_t)(t0 + e) * H + h];
        }
    };

    float S[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) S[r] = 0.f;

    // ---------------- phase 1: forward scan, checkpoint at every chunk start
    for (int c = 0; c < nch; ++c) {
        __syncthreads();
        load_chunk(c, false);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 32; ++r) ck[((int64_t)c * 32 + r) * 256 + tid] = S[r];
        const int n = min(GDN_CH, T - c * GDN_CH);
        for (int tt = 0; tt < n; ++tt) {
            const float* kk = ks + tt * GDN_KP + kq;
            float kv = 0.f;
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                kv = fmaf(S[r4 * 4 + 0], k4.x, kv);
                kv = fmaf(S[r4 * 4 + 1], k4.y, kv);
                kv = fmaf(S[r4 * 4 + 2], k4.z, kv);
                kv = fmaf(S[r4 * 4 + 3], k4.w, kv);
            }
            kv += __shfl_xor_sync(0xffffffff, kv, 1);
            kv += __shfl_xor_sync(0xffffffff, kv, 2);
            const float a = as[tt];
            const float delta = (vs[tt * 64 + jl] - a * kv) * bs[tt];
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                S[r4 * 4 + 0] = fmaf(a, S[r4 * 4 + 0], k4.x * delta);
                S[r4 * 4 + 1] = fmaf(a, S[r4 * 4 + 1], k4.y * delta);
                S[r4 * 4 + 2] = fmaf(a, S[r4 * 4 + 2], k4.z * delta);
                S[r4 * 4 + 3] = fmaf(a, S[r4 * 4 + 3], k4.w * delta);
            }
        }
    }

    // ---------------- phase 2: chunks in reverse
    float dS[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) dS[r] = 0.f;
    const int b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    const int rbase = b4 * 16 + b3 * 8 + b2 * 4;  // rows (within the quarter) this lane holds after the reduce-scatter
    for (int c = nch - 1; c >= 0; --c) {
        const int t0 = c * GDN_CH, n = min(GDN_CH, T - t0);
        __syncthreads();
        load_chunk(c, true);
        __syncthreads();
        // recompute the chunk's states: scratch slot tt = S_{t-1} (the state before row t0+tt)
#pragma unroll
        for (int r = 0; r < 32; ++r) S[r] = ck[((int64_t)c * 32 + r) * 256 + tid];
        for (int tt = 0; tt < n; ++tt) {
#pragma unroll
            for (int r = 0; r < 32; ++r) sc[((int64_t)tt * 32 + r) * 256 + tid] = S[r];
            const float* kk = ks + tt * GDN_KP + kq;
            float kv = 0.f;
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                kv = fmaf(S[r4 * 4 + 0], k4.x, kv);
                kv = fmaf(S[r4 * 4 + 1], k4.y, kv);
                kv = fmaf(S[r4 * 4 + 2], k4.z, kv);
                kv = fmaf(S[r4 * 4 + 3], k4.w, kv);
            }
            kv += __shfl_xor_sync(0xffffffff, kv, 1);
            kv += __shfl_xor_sync(0xffffffff, kv, 2);
            const float a = as[tt];
            const float delta = (vs[tt * 64 + jl] - a * kv) * bs[tt];
            if (iq == 0) {
                kvs[tt * 64 + jl] = kv;
                des[tt * 64 + jl] = delta;
            }
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                S[r4 * 4 + 0] = fmaf(a, S[r4 * 4 + 0], k4.x * delta);
                S[r4 * 4 + 1] = fmaf(a, S[r4 * 4 + 1], k4.y * delta);
                S[r4 * 4 + 2] = fmaf(a, S[r4 * 4 + 2], k4.z * delta);
                S[r4 * 4 + 3] = fmaf(a, S[r4 * 4 + 3], k4.w * delta);
            }
        }
        __syncthreads();  // kvs / des visible to every lane of the column (iq != 0 lanes read them)
        for (int tt = n - 1; tt >= 0; --tt) {
            const int t = t0 + tt;
            const int buf = tt & 1;
#pragma unroll
            for (int r = 0; r < 32; ++r) S[r] = sc[((int64_t)tt * 32 + r) * 256 + tid];  // S_{t-1}
            const float* kk = ks + tt * GDN_KP + kq;
            const float* qq = qs + tt * GDN_KP + kq;
            const float a = as[tt], b = bs[tt];
            const float kv = kvs[tt * 64 + jl], delta = des[tt * 64 + jl];
            const float dov = dos[tt * 64 + jl];
            const float sdo = scale * dov;
            float X[32], Y[32];
            float dd = 0.f;
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                const float4 q4 = reinterpret_cast<const float4*>(qq)[r4];
                const float kr[4] = {k4.x, k4.y, k4.z, k4.w}, qr[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = r4 * 4 + e;
                    dS[r] = fmaf(qr[e], sdo, dS[r]);
                    X[r] = fmaf(a, S[r], kr[e] * delta) * sdo;  // S_t[i][j] * scale * do_j
                    dd = fmaf(dS[r], kr[e], dd);
                }
            }
            dd += __shfl_xor_sync(0xffffffff, dd, 1);
            dd += __shfl_xor_sync(0xffffffff, dd, 2);
            const float dkv = -a * b * dd;
            float da = 0.f;
#pragma unroll
            for (int r4 = 0; r4 < 8; ++r4) {
                const float4 k4 = reinterpret_cast<const float4*>(kk)[r4];
                const float kr[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = r4 * 4 + e;
                    Y[r] = fmaf(dS[r], delta, S[r] * dkv);
                    da = fmaf(dS[r], S[r], da);
                    dS[r] = fmaf(a, dS[r], kr[e] * dkv);
                }
            }
            float dbeta = 0.f;
            if (iq == 0) {
                da -= b * dd * kv;
                dbeta = dd * (vs[tt * 64 + jl] - a * kv);
                dqkv[(int64_t)t * ldq + voff + j] = b * dd;
            }
            // reduce-scatter X, Y over the 8 columns of the warp sharing iq (lane bits 4, 3, 2): 32 -> 4 rows each
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float sx = b4 ? X[e] : X[e + 16], sy = b4 ? Y[e] : Y[e + 16];
                const float rx = __shfl_xor_sync(0xffffffff, sx, 16), ry = __shfl_xor_sync(0xffffffff, sy, 16);
                X[e] = (b4 ? X[e + 16] : X[e]) + rx;
                Y[e] = (b4 ? Y[e + 16] : Y[e]) + ry;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sx = b3 ? X[e] : X[e + 8], sy = b3 ? Y[e] : Y[e + 8];
                const float rx = __shfl_xor_sync(0xffffffff, sx, 8), ry = __shfl_xor_sync(0xffffffff, sy, 8);
                X[e] = (b3 ? X[e + 8] : X[e]) + rx;
                Y[e] = (b3 ? Y[e + 8] : Y[e]) + ry;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sx = b2 ? X[e] : X[e + 4], sy = b2 ? Y[e] : Y[e + 4];
                const float rx = __shfl_xor_sync(0xffffffff, sx, 4), ry = __shfl_xor_sync(0xffffffff, sy, 4);
                X[e] = (b2 ? X[e + 4] : X[e]) + rx;
                Y[e] = (b2 ? Y[e + 4] : Y[e]) + ry;
            }
            da = warp_sum(da);
            dbeta = warp_sum(dbeta);
            float* rb = red + (buf * 8 + warp) * 256;
            const int row = iq * 32 + rbase;
            *reinterpret_cast<float4*>(rb + row) = make_float4(X[0], X[1], X[2], X[3]);
            *reinterpret_cast<float4*>(rb + 128 + row) = make_float4(Y[0], Y[1], Y[2], Y[3]);
            if (lane == 0) {
                reds[(buf * 8 + warp) * 2 + 0] = da;
                reds[(buf * 8 + warp) * 2 + 1] = dbeta;
            }
            __syncthreads();
            // sum over the 8 warps (fixed order) -> this block's partial for row t (buffer reused two steps later,
            // after the next step's barrier, so one barrier per step is enough)
            {
                const float* rr = red + buf * 8 * 256 + tid;
                float s = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += rr[w * 256];
                pqk[(((int64_t)cg * T + t) * H + h) * 256 + tid] = s;
                if (tid < 2) {
                    float s2 = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s2 += reds[(buf * 8 + w) * 2 + tid];
                    pgb[(((int64_t)cg * T + t) * H + h) * 2 + tid] = tid == 0 ? a * s2 : s2;
                }
            }
        }
    }
}

// dq, dk [T, nk, 128] into dqkv (q at 0, k at nk*128; row stride ldq) = sum over column groups and the v-heads
// h = kh + m*nk of pqk; dg, dbeta f32 [T, H] = sum over column groups of pgb. One thread per (t, kh, i).
__global__ void k_gdn_bwd_reduce(const float* __restrict__ pqk, const float* __restrict__ pgb, float* __restrict__ dqkv,
                                 int ldq, float* __restrict__ dg, float* __restrict__ dbeta, int T, int H, int nk) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * nk * 256) return;
    const int64_t t = idx / (nk * 256);
    const int rem = idx % (nk * 256);
    const int kh = rem / 256, e = rem % 256;  // e < 128: dq, else dk
    float s = 0.f;
    for (int cg = 0; cg < GDN_NCG; ++cg)
        for (int h = kh; h < H; h += nk) s += pqk[(((int64_t)cg * T + t) * H + h) * 256 + e];
    dqkv[t * ldq + (e < 128 ? kh * 128 + e : nk * 128 + kh * 128 + e - 128)] = s;
    if (rem < H * 2) {
        const int h = rem >> 1, which = rem & 1;
        float s2 = 0.f;
        for (int cg = 0; cg < GDN_NCG; ++cg) s2 += pgb[(((int64_t)cg * T + t) * H + h) * 2 + which];
        (which ? dbeta : dg)[t * H + h] = s2;
    }
}

// ------------------------------------------------------------------------------------------------ gates
// ba f32 [R, 2H] = beta_raw | alpha_raw (the ssm_beta_alpha output); g = softplus(alpha_raw + dt) * A,
// beta = sigmoid(beta_raw). dg, dbeta f32 [R, H] -> dba f32 [R, 2H].
__global__ void k_gdn_gates_bwd(const float* __restrict__ ba, const float* __restrict__ dt_bias, const float* __restrict__ A,
                                const float* __restrict__ dg, const float* __restrict__ dbeta, float* __restrict__ dba, int R, int H) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)R * H) return;
    const int64_t r = i / H;
    const int h = i % H;
    const float sb = sigmoid_g(ba[r * 2 * H + h]);
    const float x = ba[r * 2 * H + H + h] + dt_bias[h];
    const float dsp = x > 20.f ? 1.f : 1.f / (1.f + expf(-x));  // softplus' (the forward is the identity past 20)
    dba[r * 2 * H + h] = dbeta[i] * sb * (1.f - sb);
    dba[r * 2 * H + H + h] = dg[i] * A[h] * dsp;
}

// ------------------------------------------------------------------------------------------------ conv + L2 norm
namespace {
// the forward's conv + SiLU pre-activation for channel c at row t (zero history before row 0), same expression as
// k_conv_silu: w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t]
DEVI float conv_pre(const float* __restrict__ x, int ldx, const float* __restrict__ w, int c, int t) {
    const float a = t >= 3 ? x[(int64_t)(t - 3) * ldx + c] : 0.f;
    const float b = t >= 2 ? x[(int64_t)(t - 2) * ldx + c] : 0.f;
    const float d = t >= 1 ? x[(int64_t)(t - 1) * ldx + c] : 0.f;
    const float v = x[(int64_t)t * ldx + c];
    return w[c * 4 + 0] * a + w[c * 4 + 1] * b + w[c * 4 + 2] * d + w[c * 4 + 3] * v;
}
}  // namespace

// In place on dcv (row stride ldd): for the first `heads` 128-heads (q and k), the grad w.r.t. the L2-normalized
// value -> the grad w.r.t. the conv + SiLU output. y = u / sqrt(sum u^2 + eps), du = (dy - y (y.dy)) / sqrt(..).
// u is recomputed from the conv input x (row stride ldx) and the conv weight w [C, 4]. One warp per (row, head).
__global__ void k_gdn_l2_bwd(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ dcv,
                             int ldd, int R, int heads, float eps) {
    const int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= (int64_t)R * heads) return;
    const int t = wid / heads;
    const int hh = wid % heads;
    float u[4], ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        u[e] = silu_f(conv_pre(x, ldx, w, hh * 128 + lane * 4 + e, t));
        ss += u[e] * u[e];
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss + eps);
    float* d = dcv + (int64_t)t * ldd + hh * 128 + lane * 4;
    float dy[4], yd = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        dy[e] = d[e];
        yd += u[e] * inv * dy[e];
    }
    yd = warp_sum(yd);
#pragma unroll
    for (int e = 0; e < 4; ++e) d[e] = (dy[e] - u[e] * inv * yd) * inv;
}

// Causal depthwise conv (k = 4) + SiLU backward: dx[t, c] = sum_k w[c, 3-k] * dpre[t+k, c] with
// dpre = dcv * silu'(pre). x f32 (row stride ldx), w [C, 4], dcv (row stride ldd) -> dx (row stride ldo).
// Thread per (channel, 64-row segment).
__global__ void k_conv_silu_bwd(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ dcv,
                                int ldd, float* __restrict__ dx, int ldo, int R, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t0 = blockIdx.y * 64, t1 = min(R, t0 + 64);
    if (t0 >= R) return;
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    auto dpre = [&](int t) -> float {
        if (t >= R) return 0.f;
        const float p = conv_pre(x, ldx, w, c, t);
        const float s = 1.f / (1.f + __expf(-p));
        return dcv[(int64_t)t * ldd + c] * s * (1.f + p * (1.f - s));
    };
    float d1 = dpre(t1), d2 = dpre(t1 + 1), d3 = dpre(t1 + 2);  // dpre[t+1], dpre[t+2], dpre[t+3]
    for (int t = t1 - 1; t >= t0; --t) {
        const float d0 = dpre(t);
        dx[(int64_t)t * ldo + c] = w3 * d0 + w2 * d1 + w1 * d2 + w0 * d3;
        d3 = d2; d2 = d1; d1 = d0;
    }
}

}  // extern "C"
