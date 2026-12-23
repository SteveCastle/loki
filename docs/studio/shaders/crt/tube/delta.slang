#version 450
#include "tube.inc"

// Spherical face and three guns in a triangle. The outer guns diverge
// along a different axis from an in-line tube.
vec2 face(vec2 p)
{
    float depth = 1.0 - sqrt(1.0 - 0.35 * dot(p, p));
    return p * (1.0 + 0.38 * params.curvature * depth);
}
vec2 gunAxis(vec2 p) { return vec2(0.87, 0.5 * p.y); }

// A triangular lattice is two interleaved rectangular lattices. Sum the
// two nearest staggered rows and normalize by the area per phosphor.
// Include pixel footprint in the Gaussian to suppress subpixel moire.
float dots(vec2 p, float variance)
{
    vec2 period = vec2(1.0, 1.7320508);
    vec2 a = mod(p + 0.5 * period, period) - 0.5 * period;
    vec2 b = mod(p, period) - 0.5 * period;
    vec2 power = exp(-0.5 * vec2(dot(a, a), dot(b, b)) / variance);
    return (power.x + power.y) * 0.8660254 / (6.2831853 * variance);
}

vec3 phosphors(vec2 pos)
{
    float pixel = max(length(dFdx(pos)), length(dFdy(pos)));
    float variance = 0.0225 + pixel * pixel / 12.0;
    vec3 triad = vec3(dots(pos, variance),
                      dots(pos - vec2(0.5, 0.2886751), variance),
                      dots(pos - vec2(0.0, 0.5773503), variance));
    return mix(triad, vec3(1.0), smoothstep(0.32, 0.55, pixel));
}
#include "raster.inc"
