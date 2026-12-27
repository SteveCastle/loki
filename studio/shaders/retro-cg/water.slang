#version 450
#include "raster.inc"

//@param scale      "Water: cells per height"  7.0  2.0  24.0  0.1
//@param tilt       "Water: perspective"       0.32 0.0   1.0  0.01
//@param refraction "Water: refraction"        0.65 0.0   2.0  0.01
//@param caustics   "Water: caustics"          0.75 0.0   1.5  0.01
//@param tint       "Water: blue tint"         0.58 0.0   1.0  0.01
//@param speed      "Water: speed"             1.0 -3.0   3.0  0.05
#pragma matte_ignore caustics tint

// The gap between the nearest two moving sites draws a bright network.
// Warp the coordinates first to turn straight cell walls into ripples.
float ripple(vec2 p, float t)
{
    vec2 cell = floor(p);
    vec2 dist = vec2(8.0);
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 id = cell + vec2(x, y);
            vec2 phase = mat2(13.73, 35.31, 41.37, 23.57) * id;
            vec2 d = id + 0.5 + 0.32 * sin(phase + t) - p;
            float r = dot(d, d);
            dist = vec2(min(dist.x, r), min(dist.y, max(dist.x, r)));
        }
    }
    vec2 radii = sqrt(dist);
    return radii.y - radii.x;
}

vec3 shade(vec2 uv)
{
    float t = params.Time * speed;
    float depth = 1.0 + tilt * 1.4 * (uv.y - 0.5);
    vec2 p = (uv - 0.5) * aspect() * scale / depth;
    vec2 wave = sin(p.yx * 4.4 + vec2(t, -t) + 0.8 * sin(p * 3.0 - t))
              + 0.45 * sin(p * 8.0 + p.yx * 2.2 + 1.4 * t);
    float gap = ripple(p + wave * 0.16, t);
    float crest = 1.0 - smoothstep(0.01, 0.22, gap);
    vec2 offset = wave * (0.008 * depth * refraction) / aspect();
    vec2 texel = floor((uv + offset) * rasterSize());
    vec3 tex = picture((texel + 0.5) / rasterSize());
    vec3 blue = tex * vec3(0.24, 0.73, 0.92) + vec3(0.0, 0.09, 0.18);
    vec3 base = mix(tex, blue, tint);
    vec3 glint = vec3(0.27, 0.75, 1.0) * (crest * 0.48 + 0.15 * exp(-4.0 * gap));
    return base + caustics * (glint - base * min(0.35, gap * 0.6));
}
