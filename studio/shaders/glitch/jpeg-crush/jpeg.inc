// Four separable passes. The two forward transforms carry signed, centered
// YCbCr coefficients in floating point until quantization. At larger scales
// the coded image occupies the top left of each intermediate texture.
layout(push_constant) uniform Push
{
    vec4 SourceSize;
    float Time;
    float amount;
    float quality;
    float pixel_size;
    float subsample;
    float chroma_loss;
    float damage;
    float restart;
    float rate;
    float seed;
} params;

#pragma parameter amount      "JPEG: mix"                 1.0   0.0   1.0  0.01
#pragma parameter quality     "JPEG: quality"             7.0   1.0 100.0  1.0
#pragma parameter pixel_size  "JPEG: pixel size"          2.0   1.0   8.0  1.0
#pragma parameter subsample   "JPEG: chroma subsampling"  1.0   0.0   1.0  0.01
#pragma parameter chroma_loss "JPEG: chroma loss"         1.2   0.1   4.0  0.05
#pragma parameter damage      "JPEG: DC corruption"       0.0   0.0   1.0  0.01
#pragma parameter restart     "JPEG: restart (blocks)"   32.0   1.0 256.0  1.0
#pragma parameter rate        "JPEG: errors/sec"          3.0   0.0  30.0  0.5
#pragma parameter seed        "JPEG: seed"               17.0   0.0 999.0  1.0

// Colour and coefficient errors should never punch holes in clip coverage.
#pragma matte_ignore amount

layout(std140, set = 0, binding = 0) uniform UBO { mat4 MVP; } global;

#pragma stage vertex
layout(location = 0) in vec4 Position;
layout(location = 1) in vec2 TexCoord;
layout(location = 0) out vec2 vTexCoord;
void main() { gl_Position = global.MVP * Position; vTexCoord = TexCoord; }

#pragma stage fragment
layout(location = 0) in vec2 vTexCoord;
layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 2) uniform sampler2D Source;

vec2 codedSize() { return ceil(params.SourceSize.xy / round(params.pixel_size)); }

// Skip the transforms on the matte chain and outside the coded image.
bool skipTransform(vec2 p)
{
    return params.amount == 0.0 || any(greaterThanEqual(p, codedSize()));
}

// Orthonormal DCT-II. Shorten the basis at a partial right/bottom block
// so even images smaller than eight pixels round-trip without missing taps.
float basis(float x, float k, float n)
{
    return sqrt((k == 0.0 ? 1.0 : 2.0) / n) * cos(3.14159265 * (x + 0.5) * k / n);
}

vec3 readAt(vec2 p)
{
    return texelFetch(Source, ivec2(p), 0).rgb;
}
