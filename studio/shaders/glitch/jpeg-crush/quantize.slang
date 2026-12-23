#version 450
#include "jpeg.inc"
#include "../random.inc"

// JPEG example quantizers in raster frequency order. The chroma table
// saturates at 99 outside the first four rows and columns.
const float lumaQ[64] = float[](
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68,109,103, 77,
    24, 35, 55, 64, 81,104,113, 92,
    49, 64, 78, 87,103,121,120,101,
    72, 92, 95, 98,112,100,103, 99
);
const float chromaQ[16] = float[](
    17, 18, 24, 47,
    18, 21, 26, 66,
    24, 26, 56, 99,
    47, 66, 99, 99
);

vec3 quantizer(ivec2 k)
{
    float q = params.quality;
    float scale = q < 50.0 ? 50.0 / q : 2.0 - q * 0.02;
    float y = lumaQ[k.y * 8 + k.x];
    float c = k.x < 4 && k.y < 4 ? chromaQ[k.y * 4 + k.x] : 99.0;
    return clamp(round(vec3(y, vec2(c * params.chroma_loss)) * scale), 1.0, 255.0);
}

// DC values are differential. A bad delta biases all following blocks
// in raster order until a restart marker resets the predictor.
vec3 dcError(vec2 block)
{
    float index = block.y * ceil(codedSize().x / 8.0) + block.x;
    float span = round(params.restart);
    uint key = uint(floor(index / span)) * 5u + uint(round(params.seed)) * 2654435761u
             + uint(floor(params.Time * params.rate)) * 65537u;
    if (random01(key) >= params.damage || mod(index, span) < floor(random01(key + 1u) * span))
        return vec3(0.0);
    vec3 delta = vec3(random01(key + 2u), random01(key + 3u), random01(key + 4u)) - 0.5;
    return delta * vec3(1450.0, 1150.0, 1150.0);
}

void main()
{
    vec2 p = floor(vTexCoord * params.SourceSize.xy);
    if (skipTransform(p)) { FragColor = vec4(0.0); return; }
    vec2 block = floor(p / 8.0);
    vec2 k = p - block * 8.0;
    float y = block.y * 8.0;
    float n = min(8.0, codedSize().y - y);
    vec3 sum = vec3(0.0);
    for (float i = 0.0; i < n; i++)
        sum += readAt(vec2(p.x, y + i)) * basis(i, k.y, n);
    vec3 q = quantizer(ivec2(k));
    vec3 coeff = round(sum / q) * q;
    if (k == vec2(0.0) && params.damage > 0.0) coeff += dcError(block);
    FragColor = vec4(coeff, 1.0);
}
