#version 450
#include "tube.inc"
layout(set = 0, binding = 3) uniform sampler2D Original;

// Mips average emitted energy in linear light. Filter four overlapping
// footprints for a wider, softer tail from internal glass reflections.
vec3 halo(vec2 uv, float radius)
{
    float level = log2(radius);
    vec2 d = 0.6 * radius * params.SourceSize.zw;
    return 0.25 * (textureLod(Source, uv + d, level).rgb
                 + textureLod(Source, uv - d, level).rgb
                 + textureLod(Source, uv + vec2(d.x, -d.y), level).rgb
                 + textureLod(Source, uv + vec2(-d.x, d.y), level).rgb);
}

void main()
{
    vec2 uv = vTexCoord;
    vec3 original = textureLod(Original, uv, 0.0).rgb;
    if (params.amount == 0.0) { FragColor = vec4(original, 1.0); return; }
    vec4 screen = textureLod(Source, uv, 0.0);
    float spacing = params.SourceSize.y / lineCount();
    vec3 diffuse = textureLod(Source, uv, log2(max(spacing, 2.0))).rgb;
    vec3 wide = halo(uv, max(3.0, params.SourceSize.y * 0.013));
    vec3 light = mix(screen.rgb, diffuse, params.scatter);
    light = mix(light, wide, params.halation);
    light *= vec3(1.0, 0.97, 0.99) + params.warmth * vec3(0.28, 0.015, -0.32);

    // A dark faceplate still picks up room light. Reflection grows towards
    // grazing angles, with a broad highlight near the top of the glass.
    vec2 p = uv * 2.0 - 1.0;
    float rim = pow(0.5 * dot(p, p), 3.0);
    float sky = exp(-7.0 * (p.y + 0.88) * (p.y + 0.88) - 1.2 * p.x * p.x);
    light += params.ambient * vec3(0.78, 0.89, 1.0) * (0.008 + 0.06 * rim + 0.08 * sky);
    // Gentle shoulder for bright phosphor peaks, followed by display gamma.
    light = 1.25 * light / (1.0 + 0.25 * light);
    vec3 displayed = pow(clamp(light, 0.0, 1.0), vec3(1.0 / 2.2)) * screen.a;
    FragColor = vec4(mix(original, displayed, params.amount), 1.0);
}
