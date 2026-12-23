#version 450
#include "screen.inc"

vec2 cellOffset(vec2 grid) { return fract(grid + 0.5) - 0.5; }

// Tall, slightly leaning sparks. A fuller shoulder and a tapered foot
// keep the highlights from turning into a grid of rectangular tiles.
float spot(vec2 local, vec2 size)
{
    vec2 q = 2.0 * local / size;
    q.x -= 0.18 * q.y;
    q.x *= 1.0 + 0.16 * clamp(q.y, -1.0, 1.0);
    return dot(q, q) + 0.23 * abs(q.x * q.y) + 0.25 * q.y * q.y * (abs(q.y) - 1.0);
}
#include "emit.inc"
