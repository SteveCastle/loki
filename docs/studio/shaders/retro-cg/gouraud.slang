#version 450
#include "mesh.inc"

//@param relief  "Gouraud: relief"            3.0  0.0  8.0  0.05
//@param light   "Gouraud: lamp"              0.9  0.0  2.0  0.01
//@param shadow  "Gouraud: shadow"            0.45 0.0  1.0  0.01
//@param unlit   "Gouraud: remove texture"    0.0  0.0  1.0  0.01
//@param angle   "Gouraud: angle (degrees)" -55   -180  180  1
//@param spin    "Gouraud: orbit (degrees/s)" 30   -90   90  1
#pragma matte_ignore light shadow unlit

// Evaluate the lamp at shared vertices, then interpolate the light,
// including specular highlights, across each triangle.
vec2 illuminate(vec2 uv, vec3 lamp)
{
    vec2 h = 1.0 / (facets * aspect());
    vec2 dx = vec2(h.x, 0.0);
    vec2 dy = vec2(0.0, h.y);
    vec2 slope = vec2(luma(vertexColour(uv + dx) - vertexColour(uv - dx)),
                      luma(vertexColour(uv + dy) - vertexColour(uv - dy)));
    vec3 normal = normalize(vec3(-0.5 * slope * relief, 1.0));
    vec3 toLight = normalize(lamp - vec3((uv - 0.5) * aspect(), 0.0));
    vec3 halfway = normalize(toLight + vec3(0.0, 0.0, 1.0));
    return vec2(max(dot(normal, toLight), 0.0), pow(max(dot(normal, halfway), 0.0), 24.0));
}

vec3 shade(vec2 uv)
{
    Facet tri = facetAt(uv);
    float a = radians(angle + spin * params.Time);
    vec3 lamp = vec3(0.55 * vec2(cos(a), sin(a)), 0.45);
    vec2 lit = tri.weights.x * illuminate(tri.origin, lamp)
             + tri.weights.y * illuminate(tri.origin + vec2(tri.span.x, 0.0), lamp)
             + tri.weights.z * illuminate(tri.origin + vec2(0.0, tri.span.y), lamp);

    // Trace towards the lamp across the same brightness relief. Taller
    // parts of the image cast a short stepped shadow on the darker side.
    vec3 tex = picture(uv);
    vec2 delta = lamp.xy - (uv - 0.5) * aspect();
    vec2 stride = delta / max(length(delta), 0.1) / aspect() * 0.009;
    float occlusion = 0.0;
    for (int i = 1; i <= 6; i++) {
        float rise = luma(picture(uv + float(i) * stride) - tex);
        occlusion = max(occlusion, rise * relief - float(i) * 0.16);
    }
    float visibility = 1.0 - shadow * smoothstep(0.0, 0.8, occlusion);
    vec3 base = mix(tex, vec3(0.55), unlit);
    vec3 diffuse = base * (0.38 + 0.94 * lit.x);
    vec3 specular = vec3(1.0, 0.89, 0.68) * lit.y * 0.42;
    return mix(base, diffuse + specular, light) * visibility;
}
