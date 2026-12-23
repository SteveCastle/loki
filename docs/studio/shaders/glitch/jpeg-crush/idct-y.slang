#version 450
#include "jpeg.inc"

void main()
{
    vec2 p = floor(vTexCoord * params.SourceSize.xy);
    if (skipTransform(p)) { FragColor = vec4(0.0); return; }
    float y = floor(p.y / 8.0) * 8.0;
    float n = min(8.0, codedSize().y - y);
    vec3 sum = vec3(0.0);
    for (float k = 0.0; k < n; k++)
        sum += readAt(vec2(p.x, y + k)) * basis(p.y - y, k, n);
    FragColor = vec4(sum, 1.0);
}
