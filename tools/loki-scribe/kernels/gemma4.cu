// Dense Gemma 4. K and V are packed in groups of 32 with independent scales.
// Each window ring has room for the entire current prefill tile in addition
// to the history: concurrent cache writes cannot evict an earlier query's keys.
#include "common.cuh"

struct Cache {
    int8_t* base;
    int cap;
    int start;
};

template<int D>
DEVI int8_t* cell(Cache c, int pos, int h, int nk) {
    return c.base + ((int64_t)(pos % c.cap) * nk + h) * (2 * D + 2 * (D / 32) * sizeof(float));
}

// A warp owns a head. One packed word per lane covers 128 dimensions.
template<int D>
DEVI void store_q8(int8_t* dst, float* scales, int offset, float4 x) {
    int lane = threadIdx.x & 31;
    float m = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    #pragma unroll
    for (int j=4; j; j>>=1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, j));
    const float r = m > 0 ? 127.f / m : 0.f;
    if ((lane & 7) == 0) scales[offset/32] = m * (1.f / 127.f);
    *reinterpret_cast<char4*>(dst + offset) = make_char4(__float2int_rn(x.x*r), __float2int_rn(x.y*r),
                                                       __float2int_rn(x.z*r), __float2int_rn(x.w*r));
}

template<int D>
DEVI void qkv(float* q, const float* k, const float* v, const float* qw, const float* kw,
              const float* inv, const Cache* cache, int rows, int nq, int nk, int prefill, float eps) {
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = id / (nq + nk);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int h = id % (nq + nk);
    const bool query = h < nq;
    const int idx = query ? row*nq+h : row*nk+h-nq;
    const Cache c = cache[prefill ? 0 : row];
    const int pos = c.start + (prefill ? row : 0);
    const float* src = (query ? q : k) + idx*D;
    const float* w = query ? qw : kw;
    float x[D/32], y[D/32];
    float sx = 0, sy = 0;
    #pragma unroll
    for (int i=0; i<D/32; ++i) {
        int j = 4*lane + (i/4)*128 + (i%4);
        x[i] = src[j];
        sx += x[i]*x[i];
        if (!query) {
            y[i] = v[idx*D+j];
            sy += y[i]*y[i];
        }
    }
    float rx = rsqrtf(warp_sum(sx)/D + eps);
    if (!query) sy = rsqrtf(warp_sum(sy)/D + eps);
    // NEOX pairs, with proportional RoPE factors on the global layers.
    #pragma unroll
    for (int i=0; i<D/64; ++i) {
        int j = 4*lane + (i/4)*128 + (i%4);
        float a = x[i]*rx*w[j], b = x[i+D/64]*rx*w[j+D/2], sn, cs;
        sincosf(pos * inv[j], &sn, &cs);
        x[i] = a*cs - b*sn;
        x[i+D/64] = a*sn + b*cs;
    }
    int8_t* dst = query ? nullptr : cell<D>(c, pos, h-nq, nk);
    #pragma unroll
    for (int i=0; i<D/32; i+=4) {
        int j = 4*lane + (i/4)*128;
        float4 a = make_float4(x[i], x[i+1], x[i+2], x[i+3]);
        if (query) {
            *reinterpret_cast<float4*>(q + idx*D + j) = a;
        } else {
            float* scales = reinterpret_cast<float*>(dst + 2*D);
            store_q8<D>(dst, scales, j, a);
            store_q8<D>(dst+D, scales+D/32, j, make_float4(y[i]*sy, y[i+1]*sy, y[i+2]*sy, y[i+3]*sy));
        }
    }
}

// Online softmax, no score matrix. The 31B model has unit attention scale.
// Split the key range at decode to fill the GPU even with just one query.
template<int D>
DEVI void attention(const float* q, const Cache* cache, float* out, float* partial,
                    int rows, int nq, int nk, int window, int prefill, int ns, const int* image_end) {
    int lane = threadIdx.x & 31;
    int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int split = id % ns, head = id / ns, row = head / nq;
    if (row >= rows) return;
    Cache c = cache[prefill ? 0 : row];
    int pos = c.start + (prefill ? row : 0);
    int lo = window ? max(0, pos+1-window) : 0;
    int hi = window && image_end ? max(pos+1, image_end[row]) : pos+1;
    int span = (hi-lo+ns-1)/ns;
    lo += split*span;
    hi = min(hi, lo+span);
    const int kh = (head % nq)/(nq/nk);
    float4 a[D/128], acc[D/128];
    #pragma unroll
    for (int i=0; i<D/128; ++i) {
        a[i] = reinterpret_cast<const float4*>(q + head*D)[i*32+lane];
        acc[i] = make_float4(0,0,0,0);
    }
    float mx = -INFINITY, denom = 0;
    for (int t=lo; t<hi; ++t) {
        const int8_t* p = cell<D>(c, t, kh, nk);
        const float* scales = reinterpret_cast<const float*>(p + 2*D);
        float dot = 0;
        char4 val[D/128];
        float vs[D/128];
        #pragma unroll
        for (int i=0; i<D/128; ++i) {
            char4 k = reinterpret_cast<const char4*>(p)[i*32+lane];
            val[i] = reinterpret_cast<const char4*>(p+D)[i*32+lane];
            vs[i] = scales[D/32 + i*4 + lane/8];
            dot += (a[i].x*k.x + a[i].y*k.y + a[i].z*k.z + a[i].w*k.w) * scales[i*4 + lane/8];
        }
        float score = warp_sum(dot) * 1.44269504089f;
        float m = fmaxf(mx, score);
        float old = exp2f(mx-m), wt = exp2f(score-m);
        denom = old*denom + wt;
        mx = m;
        #pragma unroll
        for (int i=0; i<D/128; ++i) {
            float s = wt * vs[i];
            acc[i].x = old*acc[i].x + s*val[i].x;
            acc[i].y = old*acc[i].y + s*val[i].y;
            acc[i].z = old*acc[i].z + s*val[i].z;
            acc[i].w = old*acc[i].w + s*val[i].w;
        }
    }
    float* dest = ns == 1 ? out+head*D : partial+id*(D+4);
    if (ns != 1 && !lane) { dest[D] = mx; dest[D+1] = denom; }
    float scale = ns == 1 ? 1.f/denom : 1.f;
    #pragma unroll
    for (int i=0; i<D/128; ++i) {
        float4 v = acc[i];
        reinterpret_cast<float4*>(dest)[i*32+lane] = make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale);
    }
}

extern "C" {
#define G4_HEAD(D) \
__global__ void k_g4_qkv_##D(float* q, const float* k, const float* v, const float* qw, const float* kw, \
    const float* inv, const Cache* c, int rows, int nq, int nk, int prefill, float eps) { \
    qkv<D>(q,k,v,qw,kw,inv,c,rows,nq,nk,prefill,eps); } \
__global__ void k_g4_attn_##D(const float* q, const Cache* c, float* out, float* partial, int rows, \
    int nq, int nk, int window, int prefill, int ns, const int* image_end) { \
    attention<D>(q,c,out,partial,rows,nq,nk,window,prefill,ns,image_end); }
G4_HEAD(256)
G4_HEAD(512)

__global__ void k_g4_combine(const float* partial, float* out, int ns, int d) {
    int head = blockIdx.x;
    const float* base = partial + head*ns*(d+4);
    float mx = -INFINITY;
    for (int i=0; i<ns; ++i) mx = fmaxf(mx, base[i*(d+4)+d]);
    float num = 0, denom = 0;
    for (int i=0; i<ns; ++i) {
        const float* p = base+i*(d+4);
        float s = exp2f(p[d]-mx);
        num += s*p[threadIdx.x];
        denom += s*p[d+1];
    }
    out[head*d+threadIdx.x] = num/denom;
}

__global__ void k_g4_post(float* x, const float* y, const float* w, int n, float eps, float scale) {
    __shared__ float red[32];
    x += blockIdx.x*n; y += blockIdx.x*n;
    float ss=0;
    for (int i=threadIdx.x; i<n; i+=blockDim.x) ss += y[i]*y[i];
    float r = rsqrtf(block_sum(ss,red)/n+eps);
    for (int i=threadIdx.x; i<n; i+=blockDim.x) x[i] = (x[i]+y[i]*r*w[i])*scale;
}

__global__ void k_g4_geglu(const float* gate, const float* up, float* f, bf16* b, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) {
        float v = gelu_tanh_f(gate[i])*up[i];
        if (b) b[i]=f2bf(v); else f[i]=v;
    }
}

__global__ void k_g4_softcap(float* x, float cap, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) x[i]=cap*tanhf(x[i]/cap);
}

// Vision patches are row-major. Position embeddings have independent X and Y tables.
__global__ void k_g4_pos(float* x, const float* pos, int n, int w, int c, int len) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*c) return;
    int t=i/c, j=i%c;
    x[i] += pos[(t%w)*c+j] + pos[(len+t/w)*c+j];
}

// 72-wide ViT heads, first 36 dims rotate by X, remaining 36 by Y.
__global__ void k_g4_vision_qkv(float* qkv, const float* qw, const float* kw,
                                 int n, int w, int heads, float eps) {
    int id = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (id>=n*3*heads) return;
    int t=id/(heads*3), kind=id/heads%3, lane=threadIdx.x&31;
    float* p=qkv+id*72;
    float ss=0;
    for (int j=lane; j<72; j+=32) ss+=p[j]*p[j];
    float r=rsqrtf(warp_sum(ss)/72.f+eps);
    if (kind==2) {
        for (int j=lane; j<72; j+=32) p[j]*=r;
    } else {
        const float* norm=kind==0 ? qw : kw;
        for (int i=lane; i<36; i+=32) {
            int j=i%18+36*(i/18);
            float angle=(i<18 ? t%w : t/w)*powf(100.f,-(i%18)/18.f);
            float cs, sn;
            sincosf(angle,&sn,&cs);
            float a=p[j]*norm[j]*r,b=p[j+18]*norm[j+18]*r;
            p[j]=a*cs-b*sn;
            p[j+18]=a*sn+b*cs;
        }
    }
}

__global__ void k_g4_pool(const float* x, const float* bias, const float* scale,
                           float* out, int w, int c, float eps) {
    __shared__ float red[32];
    int t=blockIdx.x;
    int start=3*((t/(w/3))*w + t%(w/3));
    float ss=0;
    for (int j=threadIdx.x; j<c; j+=blockDim.x) {
        float a=0;
        #pragma unroll
        for (int k=0; k<9; k++) a+=x[(start+(k/3)*w+k%3)*c+j];
        float y=(a*(sqrtf((float)c)/9.f)-bias[j])*scale[j];
        out[t*c+j]=y;
        ss+=y*y;
    }
    float r=rsqrtf(block_sum(ss,red)/c+eps);
    for (int j=threadIdx.x; j<c; j+=blockDim.x) out[t*c+j]*=r;
}
}
