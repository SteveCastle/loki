// The active raster occupies the top left of a 512 x 288 target. Both
// passes round the same way during keyframed resolution changes.
layout(push_constant) uniform Push
{
    vec4 SourceSize;
    vec4 OutputSize;
    float Time;
} params;

//@param amount  "VDP2: mix"     1.0  0.0  1.0  0.01
//@param columns "VDP2: columns" 352  64   512  1
//@param rows    "VDP2: lines"   224  48   288  1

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

vec2 rasterSize() { return round(vec2(columns, rows)); }
