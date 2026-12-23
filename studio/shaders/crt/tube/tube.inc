// Shared by the video amplifier, scanning beam and faceplate.
// Keep light linear between passes.
layout(push_constant) uniform Push
{
    vec4 SourceSize;
    vec4 OutputSize;
    vec4 OriginalSize;
    uint FrameCount;
    float amount;
    float lines;
    float interlace;
    float persistence;
    float video_blur;
    float chroma_blur;
    float drive;
    float gun_gamma;
    float focus;
    float bloom;
    float edge_focus;
    float convergence;
    float regulation;
    float curvature;
    float overscan;
    float corners;
    float pitch;
    float mask_strength;
    float scatter;
    float halation;
    float ambient;
    float warmth;
} params;

#pragma parameter amount        "CRT: mix"                      1.0    0.0   1.0   0.01
#pragma parameter lines         "CRT: raster lines"           240.0   64.0 768.0   1.0
#pragma parameter interlace     "CRT: interlace"                0.0    0.0   1.0   0.01
#pragma parameter persistence   "CRT: half-life (frames)"       0.35   0.0   6.0   0.05
#pragma parameter video_blur    "CRT: video blur (lines)"       0.24   0.0   1.5   0.01
#pragma parameter chroma_blur   "CRT: color bleed (lines)"      0.0    0.0   3.0   0.05
#pragma parameter drive         "CRT: beam current"             1.25   0.2   3.0   0.01
#pragma parameter gun_gamma     "CRT: gun gamma"                2.35   1.5   3.2   0.05
#pragma parameter focus         "CRT: spot width (lines)"       0.20   0.08  0.6   0.01
#pragma parameter bloom         "CRT: spot growth"              0.18   0.0   0.4   0.01
#pragma parameter edge_focus    "CRT: corner defocus"           0.08   0.0   0.3   0.01
#pragma parameter convergence   "CRT: gun offset (lines)"       0.32  -2.0   2.0   0.01
#pragma parameter regulation    "CRT: voltage sag"              0.25   0.0   1.0   0.01
#pragma parameter curvature     "CRT: glass curvature"          0.35   0.0   1.0   0.01
#pragma parameter overscan      "CRT: overscan (%)"             3.0    0.0  15.0   0.1
#pragma parameter corners       "CRT: corner radius (%)"        5.0    0.0  25.0   0.5
#pragma parameter pitch         "CRT: triad pitch (px)"         4.0    1.0  16.0   0.1
#pragma parameter mask_strength "CRT: mask contrast"            0.55   0.0   1.0   0.01
#pragma parameter scatter       "CRT: phosphor diffusion"       0.12   0.0   0.6   0.01
#pragma parameter halation      "CRT: glass halation"           0.07   0.0   0.4   0.01
#pragma parameter ambient       "CRT: room reflection"          0.12   0.0   1.0   0.01
#pragma parameter warmth        "CRT: white point warmth"       0.0   -1.0   1.0   0.01

// Keep the clip's original coverage. Neither the shadow mask nor the dark
// spaces between scanlines should reveal the layer underneath.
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

float lineCount() { return min(round(params.lines), params.OriginalSize.y); }
float bank() { return 0.5 * float(params.FrameCount % 2u); }
float luminance(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
