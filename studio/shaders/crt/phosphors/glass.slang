#version 450
#include "screen.inc"
layout(set = 0, binding = 3) uniform sampler2D Original;

void main()
{
    vec3 original = textureLod(Original, vTexCoord, 0.0).rgb;
    if (params.amount == 0.0) { FragColor = vec4(original, 1.0); return; }

    // Scatter the actual emitted light. The short halo joins adjacent
    // marks along a scanline, the wide halo spills past bright contours.
    float level = log2(params.pitch);
    vec2 dx = vec2(params.pitch * params.SourceSize.z, 0.0);
    vec2 shift = 0.22 * params.convergence * dx;
    vec3 light = textureLod(Source, vTexCoord, 0.0).rgb;
    light.r = textureLod(Source, vTexCoord + shift, 0.0).r;
    light.b = textureLod(Source, vTexCoord - shift, 0.0).b;
    vec3 nearGlow = 0.5 * (textureLod(Source, vTexCoord + 0.34 * dx, level - 1.4).rgb
                         + textureLod(Source, vTexCoord - 0.34 * dx, level - 1.4).rgb);
    vec3 farGlow = textureLod(Source, vTexCoord, level + 1.2).rgb;
    light += params.glow * (0.84 * nearGlow + 0.16 * farGlow);
    vec2 p = vTexCoord * 2.0 - 1.0;
    light *= 1.0 - params.vignette * 0.5 * dot(p, p);
    // Roll off hot spots so the seams in a white patch stay visible.
    vec3 excess = max(light - 0.62, vec3(0.0));
    light = min(light, vec3(0.62)) + 0.38 * (1.0 - exp(-excess / 0.38));
    light *= 1.0 + 0.60 * params.grain * noiseAt(floor(gl_FragCoord.xy));
    FragColor = vec4(mix(original, clamp(light, 0.0, 1.0), params.amount), 1.0);
}
