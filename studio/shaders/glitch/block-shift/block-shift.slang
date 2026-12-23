#version 450

// Hard cuts with misregistered colour plates. One column keeps the steps
// aligned across a title. More columns break each strip into separate tiles.
layout(push_constant) uniform Push
{
    vec4 OutputSize;
    float Time;
    float amount;
    float rows;
    float columns;
    float irregularity;
    float density;
    float shift_x;
    float shift_y;
    float split_x;
    float split_y;
    float fringe_color;
    float rate;
    float seed;
} params;

#pragma parameter amount       "BlockShift: amount"            1.0  0.0   1.0   0.01
#pragma parameter rows         "BlockShift: rows"             18.0  1.0 240.0   1.0
#pragma parameter columns      "BlockShift: columns"           1.0  1.0 160.0   1.0
#pragma parameter irregularity "BlockShift: row height jitter" 0.8  0.0   1.0   0.01
#pragma parameter density      "BlockShift: block density"     1.0  0.0   1.0   0.01
#pragma parameter shift_x      "BlockShift: X shift (% of h)"  1.6  0.0  30.0   0.1
#pragma parameter shift_y      "BlockShift: Y shift (% of h)"  0.0  0.0  30.0   0.1
#pragma parameter split_x      "BlockShift: X split (% of h)"  1.1 -8.0   8.0   0.05
#pragma parameter split_y      "BlockShift: Y split (% of h)"  0.7 -8.0   8.0   0.05
#pragma parameter fringe_color "BlockShift: fringe color"      1.0  0.0   1.0   0.01
#pragma parameter rate         "BlockShift: changes/sec"       6.0  0.0  60.0   0.5
#pragma parameter seed         "BlockShift: seed"            323.0  0.0 999.0   1.0

// The matte needs the union of all three displaced silhouettes.
#pragma matte_ignore fringe_color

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

#include "../random.inc"

void main()
{
    vec2 uv = vTexCoord;
    uint pattern = uint(floor(params.Time * params.rate)) * 65537u
                 + uint(round(params.seed)) * 2654435761u;

    // Only the nearest nominal cut can cross this pixel. Move that boundary
    // once for both neighbouring rows, keeping the first and last edges fixed.
    float rows = round(params.rows);
    float y = uv.y * rows;
    float cut = floor(y + 0.5);
    float jitter = (random01(pattern + uint(cut)) - 0.5) * params.irregularity;
    float row = clamp(cut - 1.0 + step(cut + jitter, y), 0.0, rows - 1.0);
    uint tile = pattern + 256u * (uint(row) + 1u) + uint(uv.x * round(params.columns));
    float hit = 1.0 - step(params.density, random01(tile));
    vec2 unit = vec2(params.OutputSize.y * params.OutputSize.z, 1.0) * (0.01 * hit * params.amount);
    vec2 delta = 2.0 * vec2(random01(tile + 104729u), random01(tile + 209759u)) - 1.0;
    vec2 base = uv + delta * vec2(params.shift_x, params.shift_y) * unit;

    // Green/magenta on vertical edges, yellow/cyan on horizontal edges.
    vec2 d = 0.5 * vec2(params.split_x, params.split_y) * unit;
    vec3 r = texture(Source, base + vec2(-d.x, d.y)).rgb;
    vec3 g = max(texture(Source, base + d).rgb,
                 texture(Source, base + vec2(d.x, -d.y)).rgb);
    vec3 b = texture(Source, base - d).rgb;
    vec3 plates = vec3(r.r, g.g, b.b);
    FragColor = vec4(mix(max(max(r, g), b), plates, params.fringe_color), 1.0);
}
