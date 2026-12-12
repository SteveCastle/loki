// LoRA on the decode (GEMV) path, M <= 8 rows, one launch for up to 4 projections that read the same input x:
//   t = x . A_p^T [M, R_p], then out_p[m, :] += t[m, :] . B_p^T
// A_p [R_p, K] and B_p [N_p, R_p] are the stacked matrices (bf16, scale folded into B, R_p and K multiples of 8).
// Decode is launch-bound, so both products run in one kernel: blockIdx.y picks the projection, every block first
// computes the whole (tiny) t into shared memory (warp per rank row, 16-byte loads; A and x stay in L2), then adds
// its OPB outputs. Block 256 threads, dynamic smem M * max R_p floats.
#include "common.cuh"

namespace {
DEVI void unpack8(const uint4 v, float* w) {
    const bf162* p = reinterpret_cast<const bf162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[2 * i] = __low2float(p[i]);
        w[2 * i + 1] = __high2float(p[i]);
    }
}
}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) k_lora_gemv(const float* __restrict__ x, int K, int M, int OPB,
                                                   const bf16* A0, const bf16* B0, float* o0, int N0, int R0,
                                                   const bf16* A1, const bf16* B1, float* o1, int N1, int R1,
                                                   const bf16* A2, const bf16* B2, float* o2, int N2, int R2,
                                                   const bf16* A3, const bf16* B3, float* o3, int N3, int R3) {
    extern __shared__ float ts[];  // [M, R]
    const int p = blockIdx.y;
    const bf16* A = p == 0 ? A0 : p == 1 ? A1 : p == 2 ? A2 : A3;
    const bf16* B = p == 0 ? B0 : p == 1 ? B1 : p == 2 ? B2 : B3;
    float* out = p == 0 ? o0 : p == 1 ? o1 : p == 2 ? o2 : o3;
    const int N = p == 0 ? N0 : p == 1 ? N1 : p == 2 ? N2 : N3;
    const int R = p == 0 ? R0 : p == 1 ? R1 : p == 2 ? R2 : R3;
    const int n0 = blockIdx.x * OPB;
    if (n0 >= N) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // t = x A^T: warp per rank row
    for (int r = warp; r < R; r += 8) {
        const bf16* a = A + (size_t)r * K;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
        for (int k = lane * 8; k < K; k += 256) {
            float w[8];
            unpack8(*reinterpret_cast<const uint4*>(a + k), w);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= M) break;
                const float4 x0 = *reinterpret_cast<const float4*>(x + (size_t)m * K + k);
                const float4 x1 = *reinterpret_cast<const float4*>(x + (size_t)m * K + k + 4);
                acc[m] += w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w + w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w;
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float v = warp_sum(acc[m]);
            if (lane == 0 && m < M) ts[m * R + r] = v;
        }
    }
    __syncthreads();
    // out += t B^T: thread per output
    const int n1 = min(N, n0 + OPB);
    for (int n = n0 + threadIdx.x; n < n1; n += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bf16* row = B + (size_t)n * R;
        for (int r = 0; r < R; r += 8) {
            float w[8];
            unpack8(*reinterpret_cast<const uint4*>(row + r), w);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= M) break;
                const float* tm = ts + m * R + r;
                acc[m] += w[0] * tm[0] + w[1] * tm[1] + w[2] * tm[2] + w[3] * tm[3] + w[4] * tm[4] + w[5] * tm[5] + w[6] * tm[6] + w[7] * tm[7];
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) break;
            out[(size_t)m * N + n] += acc[m];
        }
    }
}

}  // extern "C"
