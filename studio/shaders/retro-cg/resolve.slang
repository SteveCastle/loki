#version 450
#include "grid.inc"
layout(set = 0, binding = 3) uniform sampler2D Original;

void main()
{
    vec2 pixel = floor(vTexCoord * rasterSize());
    vec3 effect = textureLod(Source, (pixel + 0.5) * params.SourceSize.zw, 0.0).rgb;
    vec3 original = textureLod(Original, vTexCoord, 0.0).rgb;
    FragColor = vec4(mix(original, effect, amount), 1.0);
}
