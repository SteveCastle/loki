#version 450

// Composite video at four samples per colour cycle. Encode luma and two
// quadrature colour components onto one wire, then let an imperfect decoder
// try to separate them. Fine monochrome detail comes back as rainbows.
layout(push_constant) uniform Push
{
    vec4 SourceSize;
    float Time;
    float amount;
    float pitch;
    float line_height;
    float comb;
    float dot_leak;
    float chroma_gain;
    float phase_error;
    float phase_drift;
    float rate;
} params;

#pragma parameter amount      "Composite: mix"                 1.0    0.0   1.0  0.01
#pragma parameter pitch       "Composite: sample width (px)"   2.0    1.0   8.0  0.1
#pragma parameter line_height "Composite: line height (px)"    2.0    1.0  12.0  1.0
#pragma parameter comb        "Composite: line comb filter"    0.15   0.0   1.0  0.01
#pragma parameter dot_leak    "Composite: dot crawl"           0.4    0.0   1.0  0.01
#pragma parameter chroma_gain "Composite: color gain"          1.3    0.0   3.0  0.01
#pragma parameter phase_error "Composite: hue error (deg)"     0.0 -180.0 180.0  1.0
#pragma parameter phase_drift "Composite: phase drift (deg)"  12.0    0.0 180.0  1.0
#pragma parameter rate        "Composite: crawl (cycles/sec)"  2.0  -15.0  15.0  0.1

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

float composite(vec3 rgb, vec2 carrier)
{
    float y = dot(rgb, vec3(0.299, 0.587, 0.114));
    float i = dot(rgb, vec3(0.596, -0.274, -0.322));
    float q = dot(rgb, vec3(0.211, -0.523, 0.312));
    return y + dot(vec2(i, q), carrier);
}

void main()
{
    vec2 uv = vTexCoord;
    vec3 src = texture(Source, uv).rgb;
    if (params.amount == 0.0) { FragColor = vec4(src, 1.0); return; }
    vec2 pixel = uv * params.SourceSize.xy;
    float line = floor(pixel.y / round(params.line_height));
    float t = params.Time * params.rate;
    float phase = 6.2831853 * fract(pixel.x / (4.0 * params.pitch) + 0.5 * line + t);
    vec2 a = vec2(cos(phase), sin(phase));
    vec2 b = vec2(-a.y, a.x);
    vec2 dx = vec2(params.pitch * params.SourceSize.z, 0.0);
    vec2 dy = vec2(0.0, round(params.line_height) * params.SourceSize.w);
    if (line > 0.0) dy = -dy;

    float s = composite(src, a);
    float left = composite(texture(Source, uv - dx).rgb, -b);
    float right = composite(texture(Source, uv + dx).rgb, b);
    float opposite = 0.5 * (composite(texture(Source, uv - 2.0 * dx).rgb, -a)
                          + composite(texture(Source, uv + 2.0 * dx).rgb, -a));

    // A horizontal notch confuses sharp edges with chroma. The comb
    // instead cancels the carrier against the opposite phase one line away.
    float adjacent = composite(texture(Source, uv + dy).rgb, -a);
    float prevLeft = composite(texture(Source, uv + dy - dx).rgb, b);
    float prevRight = composite(texture(Source, uv + dy + dx).rgb, -b);
    float c = mix(0.5 * (s - opposite), 0.5 * (s - adjacent), params.comb);
    float q = mix(0.5 * (right - left), 0.25 * (right - left - prevRight + prevLeft), params.comb);
    float y = s - c * (1.0 - params.dot_leak);

    // Detuning the receiver's colour reference rotates the decoded I/Q.
    float drift = sin(uv.y * 9.0 + t * 1.7);
    float angle = phase + radians(params.phase_error + params.phase_drift * drift);
    vec2 refIQ = vec2(cos(angle), sin(angle));
    vec2 iq = (c * refIQ + q * vec2(-refIQ.y, refIQ.x)) * params.chroma_gain;
    vec3 rgb = y + vec3(dot(iq, vec2(0.956, 0.621)),
                        dot(iq, vec2(-0.272, -0.647)),
                        dot(iq, vec2(-1.106, 1.703)));
    FragColor = vec4(mix(src, clamp(rgb, 0.0, 1.0), params.amount), 1.0);
}
