#version 450
#include "jpeg.inc"
layout(set = 0, binding = 3) uniform sampler2D Original;

void main()
{
    vec3 clean = texture(Original, vTexCoord).rgb;
    if (params.amount == 0.0) { FragColor = vec4(clean, 1.0); return; }
    vec2 p = floor(vTexCoord * params.SourceSize.xy / round(params.pixel_size));
    float x = floor(p.x / 8.0) * 8.0;
    float n = min(8.0, codedSize().x - x);
    vec3 sum = vec3(0.0);
    for (float k = 0.0; k < n; k++)
        sum += readAt(vec2(x + k, p.y)) * basis(p.x - x, k, n);
    vec3 rgb = (sum.x + 128.0 + vec3(1.402 * sum.z,
                -0.344136 * sum.y - 0.714136 * sum.z, 1.772 * sum.y)) / 255.0;
    FragColor = vec4(mix(clean, clamp(rgb, 0.0, 1.0), params.amount), 1.0);
}
