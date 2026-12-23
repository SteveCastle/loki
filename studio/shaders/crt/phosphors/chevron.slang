#version 450
#include "screen.inc"

// Fold the column coordinate about the middle of each row. Moving the
// cell boundary too keeps both arms of each chevron continuous.
float bend(float y) { return 1.1 * (0.25 - abs(y)); }

vec2 cellOffset(vec2 grid)
{
    float y = fract(grid.y + 0.5) - 0.5;
    float x = grid.x - bend(y);
    return vec2(fract(x + 0.5) - 0.5 + bend(y), y);
}

float spot(vec2 local, vec2 size)
{
    local.x -= bend(local.y);
    vec2 q = 2.0 * local / size;
    return q.x * q.x + pow(abs(q.y), 4.0);
}
#include "emit.inc"
