#version 450
#include "tube.inc"
#include "stripes.inc"

//@param wires "CRT: damper wire shadow" 0.16 0.0 0.8 0.01

// Cylindrical glass curves horizontally. Two horizontal damper wires
// cross the otherwise continuous vertical phosphor stripes.
vec2 face(vec2 p)
{
    float depth = 1.0 - sqrt(1.0 - 0.6 * p.x * p.x);
    return p * (1.0 + vec2(0.16, 0.42) * params.curvature * depth);
}
vec2 gunAxis(vec2 p) { return vec2(p.x, 0.0); }

vec3 phosphors(vec2 pos)
{
    float distancePx = abs(abs(pos.y * params.pitch) - params.OutputSize.y / 6.0);
    float shadow = 1.0 - smoothstep(0.1, 1.0, distancePx);
    return stripes(pos) * (1.0 - wires * shadow);
}
#include "raster.inc"
