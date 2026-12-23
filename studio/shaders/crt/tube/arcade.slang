#version 450
#include "tube.inc"
#include "stripes.inc"

// Rounded rectangular arcade tube with a staggered slot mask.
vec2 face(vec2 p)
{
    return p * (1.0 + params.curvature * (0.14 * p.yx * p.yx + 0.035 * p * p));
}
vec2 gunAxis(vec2 p) { return vec2(1.0, 0.22 * p.y); }

vec3 phosphors(vec2 pos)
{
    // The supporting bridges alternate by half a slot on adjacent triads.
    float y = pos.y / 0.82;
    float offset = 0.5 * mod(floor(pos.x), 2.0);
    float slots = openings(vec3(y + offset), fwidth(y), 0.78).r;
    return stripes(pos) * mix(slots, 1.0, smoothstep(0.4, 0.75, fwidth(y)));
}
#include "raster.inc"
