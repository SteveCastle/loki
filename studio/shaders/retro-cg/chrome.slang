#version 450
#include "mesh.inc"

//@param relief "Chrome: relief"            2.2  0.0  8.0  0.05
//@param metal  "Chrome: reflection"        0.48 0.0  1.0  0.01
//@param tint   "Chrome: blue steel"        0.70 0.0  1.0  0.01
//@param angle  "Chrome: angle (degrees)"   0   -180  180  1
//@param spin   "Chrome: spin (degrees/s)" 18    -90   90  1
#pragma matte_ignore metal

vec3 shade(vec2 uv)
{
    Facet tri = facetAt(uv);
    vec2 slope = vec2(luma(tri.b - tri.a), luma(tri.c - tri.a)) * sign(tri.span);
    vec3 normal = normalize(vec3(-slope * relief, 1.0));
    vec3 view = normalize(vec3((uv - 0.5) * aspect(), -1.0));
    vec3 ray = reflect(view, normal);
    float a = radians(angle + spin * params.Time);
    ray.xz = mat2(cos(a), sin(a), -sin(a), cos(a)) * ray.xz;

    // Project onto the dominant face of a cube map. Reuse the input
    // as all six faces, with coarse texels like the demo's reflections.
    vec3 axis = abs(ray);
    vec2 face;
    if (axis.y > max(axis.x, axis.z))
        face = vec2(ray.x, -ray.z * sign(ray.y)) / axis.y;
    else if (axis.x > axis.z)
        face = vec2(-ray.z * sign(ray.x), ray.y) / axis.x;
    else
        face = vec2(ray.x * sign(ray.z), ray.y) / axis.z;
    vec2 size = max(floor(rasterSize() / 4.0), vec2(1.0));
    vec2 tap = (floor((0.5 + 0.5 * face) * size) + 0.5) / size;
    vec3 env = picture(tap);

    // Banded sky and ground colours accent the change in face direction.
    float y = floor(ray.y * 14.0) / 14.0;
    vec3 steel = y < 0.0
        ? mix(vec3(0.78, 0.91, 1.0), vec3(0.12, 0.32, 0.76), -y)
        : mix(vec3(0.05, 0.11, 0.19), vec3(0.19, 0.76, 0.93), y);
    vec3 reflection = mix(env, steel * (0.45 + luma(env)), tint);
    vec3 base = picture(uv);
    return mix(base, reflection * (0.42 + luma(base)), metal);
}
