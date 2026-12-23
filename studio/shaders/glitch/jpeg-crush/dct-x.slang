#version 450
#include "jpeg.inc"

vec3 encode(vec2 p)
{
    vec2 pixel = round(params.pixel_size) * params.SourceSize.zw;
    vec3 rgb = textureLod(Source, (p + 0.5) * pixel, 0.0).rgb;
    // Reuse one bilinearly sampled chroma value over a 2x2 cell.
    vec3 avg = textureLod(Source, (floor(p * 0.5) * 2.0 + 1.0) * pixel, 0.0).rgb;
    vec3 c = mix(rgb, avg, params.subsample);
    return vec3(dot(rgb, vec3(0.299, 0.587, 0.114)) * 255.0 - 128.0,
                dot(c, vec3(-0.168736, -0.331264, 0.5)) * 255.0,
                dot(c, vec3(0.5, -0.418688, -0.081312)) * 255.0);
}

void main()
{
    vec2 p = floor(vTexCoord * params.SourceSize.xy);
    if (skipTransform(p)) { FragColor = vec4(0.0); return; }
    float x = floor(p.x / 8.0) * 8.0;
    float n = min(8.0, codedSize().x - x);
    vec3 sum = vec3(0.0);
    for (float i = 0.0; i < n; i++)
        sum += encode(vec2(x + i, p.y)) * basis(i, p.x - x, n);
    FragColor = vec4(sum, 1.0);
}
