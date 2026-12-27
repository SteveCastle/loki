#include "grid.inc"

//@param levels "VDP2: levels per channel" 32   4  32  1
//@param dither "VDP2: ordered dither"     0.35 0  1   0.01

vec3 picture(vec2 uv) { return textureLod(Source, uv, 0.0).rgb; }
float luma(vec3 rgb) { return dot(rgb, vec3(0.299, 0.587, 0.114)); }
vec2 aspect() { return vec2(params.SourceSize.x * params.SourceSize.w, 1.0); }

// Shade only once per virtual pixel, independent of preview/export size.
vec3 shade(vec2 uv);
void main()
{
    vec2 pixel = floor(vTexCoord * params.OutputSize.xy);
    vec2 grid = rasterSize();
    if (any(greaterThanEqual(pixel, grid))) {
        FragColor = vec4(0.0);
        return;
    }
    vec3 rgb = shade((pixel + 0.5) / grid);
    // 2x2 Bayer thresholds locked to the virtual raster. 32 levels
    // give five bits per colour channel (RGB555).
    float bias = fract(dot(mod(pixel, 2.0), vec2(0.5, 0.75))) - 0.375;
    float steps = round(levels) - 1.0;
    rgb = floor(clamp(rgb, 0.0, 1.0) * steps + 0.5 + bias * dither) / steps;
    FragColor = vec4(rgb, 1.0);
}
