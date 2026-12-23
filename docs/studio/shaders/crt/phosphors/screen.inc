layout(push_constant) uniform Push
{
    vec4 SourceSize;
    vec4 OriginalSize;
    vec4 OutputSize;
    float amount;
    float pitch;
    float row_height;
    float width;
    float height;
    float growth;
    float drive;
    float black;
    float saturation;
    float convergence;
    float glow;
    float curvature;
    float vignette;
    float grain;
} params;

#pragma parameter amount      "CRT: mix"               1.0   0.0  1.0  0.01
#pragma parameter pitch       "CRT: pixel pitch (px)"  8.8   3.0 32.0  0.1
#pragma parameter row_height  "CRT: row spacing"       2.44  0.7  3.5  0.01
#pragma parameter width       "CRT: mark width"        0.55  0.2  1.0  0.01
#pragma parameter height      "CRT: mark height"       0.48  0.2  1.0  0.01
#pragma parameter growth      "CRT: spot growth"       0.65  0.0  1.0  0.01
#pragma parameter drive       "CRT: beam current"      1.74  0.2  3.0  0.01
#pragma parameter black       "CRT: black level"       0.13  0.0  0.5  0.01
#pragma parameter saturation  "CRT: saturation"        1.4   0.0  2.5  0.01
#pragma parameter convergence "CRT: RGB separation"    0.22  0.0  1.5  0.01
#pragma parameter glow        "CRT: glass glow"        0.54  0.0  1.5  0.01
#pragma parameter curvature   "CRT: curvature"         0.10  0.0  1.0  0.01
#pragma parameter vignette    "CRT: vignette"         0.20  0.0  1.0  0.01
#pragma parameter grain       "CRT: grain"             0.48  0.0  1.0  0.01

// Black gaps are part of the image, not holes in the clip.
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

// Fixed to the glass so paused previews and exports agree.
float noiseAt(vec2 p)
{
    vec3 v = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    v += dot(v, v.yzx + 33.33);
    return fract((v.x + v.y) * v.z) - 0.5;
}
