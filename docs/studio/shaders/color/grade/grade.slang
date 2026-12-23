#version 450

// grade — a track's colour correction, one pass. Applied by studio to every
// clip on a graded track (first in the clip's chain); see color-grade.js for
// how the panel's wheels and sliders become these parameters.
//
// Order, as a colourist would run it:
//   LUT (when used as an input / log conversion)
//   exposure + white balance        linear light
//   lift / gamma / gain / offset    the colour wheels, per channel
//   contrast around a pivot
//   shadows / highlights
//   hue, saturation, vibrance
//   LUT (when used as a creative look)
// A neutral grade is an exact passthrough.

layout(push_constant) uniform Push
{
    vec4 SourceSize;
    vec4 OriginalSize;
    vec4 OutputSize;
    uint FrameCount;
    vec4 LUTSize;
    float exposure;
    float contrast;
    float pivot;
    float highlights;
    float shadows;
    float temperature;
    float tint;
    float hue;
    float saturation;
    float vibrance;
    float lift_r;
    float lift_g;
    float lift_b;
    float gamma_r;
    float gamma_g;
    float gamma_b;
    float gain_r;
    float gain_g;
    float gain_b;
    float offset_r;
    float offset_g;
    float offset_b;
    float lut_mix;
    float lut_pre;
} params;

#pragma parameter exposure    "Grade: exposure"     0.0   -4.0 4.0  0.01
#pragma parameter contrast    "Grade: contrast"     1.0    0.0 2.0  0.01
#pragma parameter pivot       "Grade: pivot"        0.435  0.1 0.9  0.005
#pragma parameter highlights  "Grade: highlights"   0.0   -1.0 1.0  0.01
#pragma parameter shadows     "Grade: shadows"      0.0   -1.0 1.0  0.01
#pragma parameter temperature "Grade: temperature"  0.0   -1.0 1.0  0.01
#pragma parameter tint        "Grade: tint"         0.0   -1.0 1.0  0.01
#pragma parameter hue         "Grade: hue"          0.0 -180.0 180.0 0.5
#pragma parameter saturation  "Grade: saturation"   1.0    0.0 2.0  0.01
#pragma parameter vibrance    "Grade: vibrance"     0.0   -1.0 1.0  0.01
#pragma parameter lift_r      "Grade: lift R"       0.0   -1.0 1.0  0.001
#pragma parameter lift_g      "Grade: lift G"       0.0   -1.0 1.0  0.001
#pragma parameter lift_b      "Grade: lift B"       0.0   -1.0 1.0  0.001
#pragma parameter gamma_r     "Grade: gamma R"      1.0   0.05 4.0  0.001
#pragma parameter gamma_g     "Grade: gamma G"      1.0   0.05 4.0  0.001
#pragma parameter gamma_b     "Grade: gamma B"      1.0   0.05 4.0  0.001
#pragma parameter gain_r      "Grade: gain R"       1.0    0.0 4.0  0.001
#pragma parameter gain_g      "Grade: gain G"       1.0    0.0 4.0  0.001
#pragma parameter gain_b      "Grade: gain B"       1.0    0.0 4.0  0.001
#pragma parameter offset_r    "Grade: offset R"     0.0   -1.0 1.0  0.001
#pragma parameter offset_g    "Grade: offset G"     0.0   -1.0 1.0  0.001
#pragma parameter offset_b    "Grade: offset B"     0.0   -1.0 1.0  0.001
#pragma parameter lut_mix     "Grade: LUT mix"      0.0    0.0 1.0  0.01
#pragma parameter lut_pre     "Grade: LUT first"    0.0    0.0 1.0  1.0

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
layout(set = 0, binding = 3) uniform sampler2D LUT;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);   // Rec.709

vec3 toLinear(vec3 c)
{
    c = max(c, 0.0);
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}

vec3 toDisplay(vec3 c)
{
    c = max(c, 0.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

/* The 3D LUT, stored as a strip of N tiles (N×N each): red across a tile,
 * green down it, blue choosing the tile. The sampler interpolates red and
 * green inside a tile (sampling at texel centres); blue is blended here
 * between the two tiles it falls between — trilinear overall. */
vec3 applyLut(vec3 c)
{
    float n = max(params.LUTSize.y, 2.0);
    c = clamp(c, 0.0, 1.0);
    float bz = c.b * (n - 1.0);
    float b0 = min(floor(bz), n - 2.0);
    float f = bz - b0;
    float x = c.r * (n - 1.0) + 0.5;
    float y = (c.g * (n - 1.0) + 0.5) / n;
    vec3 s0 = textureLod(LUT, vec2((b0 * n + x) / (n * n), y), 0.0).rgb;
    vec3 s1 = textureLod(LUT, vec2(((b0 + 1.0) * n + x) / (n * n), y), 0.0).rgb;
    return mix(s0, s1, f);
}

/* Rotate a colour around the grey axis (Rodrigues). */
vec3 hueRotate(vec3 c, float deg)
{
    float a = radians(deg);
    vec3 k = vec3(0.57735026919);
    float ca = cos(a), sa = sin(a);
    return c * ca + cross(k, c) * sa + k * dot(k, c) * (1.0 - ca);
}

void main()
{
    vec3 c = texture(Source, vTexCoord).rgb;

    // LUT as an input transform (log → display), before the grade.
    vec3 lutIn = applyLut(c);
    c = mix(c, lutIn, params.lut_mix * params.lut_pre);

    // Exposure and white balance act on light, so they work in linear.
    vec3 l = toLinear(c) * exp2(params.exposure);
    vec3 wb = vec3(1.0 + 0.30 * params.temperature,
                   1.0 - 0.20 * params.tint,
                   1.0 - 0.30 * params.temperature);
    wb /= max(dot(wb, LUMA), 1e-4);                    // balance without a brightness jump
    c = toDisplay(l * wb);

    // The wheels: lift raises the blacks (white fixed), gain scales the
    // whites (black fixed), gamma bends the mids (ends fixed), offset moves
    // everything.
    vec3 lift = vec3(params.lift_r, params.lift_g, params.lift_b);
    vec3 gain = vec3(params.gain_r, params.gain_g, params.gain_b);
    vec3 gam  = max(vec3(params.gamma_r, params.gamma_g, params.gamma_b), vec3(0.05));
    c = gain * (c + lift * (1.0 - c));
    c = sign(c) * pow(abs(c), 1.0 / gam);
    c += vec3(params.offset_r, params.offset_g, params.offset_b);

    // Contrast around the pivot.
    c = (c - params.pivot) * params.contrast + params.pivot;

    // Shadows / highlights: push only their end of the tonal range.
    float Y = dot(c, LUMA);
    float wS = 1.0 - smoothstep(0.0, 0.55, Y);
    float wH = smoothstep(0.45, 1.0, Y);
    c += vec3(params.shadows * 0.3 * wS * (1.0 - Y) + params.highlights * 0.3 * wH * Y);

    // Hue, then saturation and vibrance around luma.
    c = hueRotate(c, params.hue);
    Y = dot(c, LUMA);
    vec3 chroma = c - Y;
    float sat = max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
    float vib = 1.0 + params.vibrance * (1.0 - clamp(sat * 1.5, 0.0, 1.0));
    c = Y + chroma * params.saturation * vib;

    // LUT as a creative look, after the grade.
    vec3 lutOut = applyLut(c);
    c = mix(c, lutOut, params.lut_mix * (1.0 - params.lut_pre));

    FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
