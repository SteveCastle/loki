#version 450

// Model a raw RGB888 link losing word alignment. Sample the actual bits of
// neighbouring pixels, MSB first. An eight-bit slip takes G, B and the next
// pixel's R. Clock drift keeps inserting or losing bits until lock returns.
layout(push_constant) uniform Push
{
    vec4 SourceSize;
    float Time;
    float amount;
    float density;
    float band_height;
    float duration;
    float slip_bits;
    float drift;
    float lane_fault;
    float bad_bit;
    float rate;
    float seed;
} params;

#pragma parameter amount      "BitSlip: mix"                 1.0   0.0   1.0  0.01
#pragma parameter density     "BitSlip: dropout chance"      0.45  0.0   1.0  0.01
#pragma parameter band_height "BitSlip: band height (px)"    9.0   1.0 128.0  1.0
#pragma parameter duration    "BitSlip: fraction of line"    0.65  0.0   1.0  0.01
#pragma parameter slip_bits   "BitSlip: offset (bits)"       3.0 -23.0  23.0  1.0
#pragma parameter drift       "BitSlip: drift (bits/100 px)" 2.0 -24.0  24.0  0.1
#pragma parameter lane_fault  "BitSlip: stuck bit chance"    0.35  0.0   1.0  0.01
#pragma parameter bad_bit     "BitSlip: bit index (7 = MSB)" 6.0   0.0   7.0  1.0
#pragma parameter rate        "BitSlip: changes/sec"         5.0   0.0  60.0  0.5
#pragma parameter seed        "BitSlip: seed"               13.0   0.0 999.0  1.0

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
#include "../random.inc"

uint packRGB(vec3 rgb)
{
    uvec3 bytes = uvec3(round(clamp(rgb, 0.0, 1.0) * 255.0));
    return (bytes.r << 16u) | (bytes.g << 8u) | bytes.b;
}

void main()
{
    vec2 uv = vTexCoord;
    vec3 src = texture(Source, uv).rgb;
    uint band = uint(uv.y * params.SourceSize.y / round(params.band_height));
    uint key = band * 5u + uint(round(params.seed)) * 2654435761u
             + uint(floor(params.Time * params.rate)) * 65537u;
    float x = uv.x - random01(key + 1u) * (1.0 - params.duration);
    if (params.amount == 0.0 || random01(key) >= params.density || x < 0.0 || x >= params.duration)
    {
        FragColor = vec4(src, 1.0);
        return;
    }

    // Floor division also handles a clock that's behind the transmitter.
    float bits = round(params.slip_bits) + round(x * params.SourceSize.x * params.drift * 0.01);
    float offset = floor(bits / 24.0);
    uint n = uint(bits - offset * 24.0);
    vec2 dx = vec2(params.SourceSize.z, 0.0);
    uint a = packRGB(textureLod(Source, uv + offset * dx, 0.0).rgb);
    uint b = packRGB(textureLod(Source, uv + (offset + 1.0) * dx, 0.0).rgb);
    uint word = (a << n) | (b >> (24u - n));

    // A stuck data line forces one bit in one colour byte high or low
    // for the entire burst, even over a constant black or white field.
    if (random01(key + 2u) < params.lane_fault)
    {
        uint channel = uint(random01(key + 3u) * 3.0);
        uint mask = 1u << (8u * channel + uint(round(params.bad_bit)));
        word = random01(key + 4u) < 0.5 ? (word | mask) : (word & ~mask);
    }
    uvec3 bytes = uvec3(word >> 16u, word >> 8u, word) & uvec3(255u);
    FragColor = vec4(mix(src, vec3(bytes) / 255.0, params.amount), 1.0);
}
