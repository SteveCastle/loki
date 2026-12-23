#version 450
#include "screen.inc"

// Pick the nearer of two interleaved lattices. A mark can extend over
// the nominal row boundary without being clipped at its top and bottom.
vec2 cellOffset(vec2 grid)
{
    vec2 p = grid * vec2(1.0, 0.5);
    vec2 a = fract(p + 0.5) - 0.5;
    vec2 b = fract(p) - 0.5;
    vec2 metric = vec2(1.0, 3.0);
    return (dot(a * a, metric) < dot(b * b, metric) ? a : b) * vec2(1.0, 2.0);
}

float spot(vec2 local, vec2 size)
{
    vec2 p = 2.0 * abs(local) / size;
    float d = max(p.x, 0.5 * p.x + 0.75 * p.y);
    return d * d * d * d;
}
#include "emit.inc"
