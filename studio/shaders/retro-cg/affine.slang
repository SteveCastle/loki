#version 450
#include "mesh.inc"

//@param warp     "Affine: texture warp"  0.80  0.0  1.0  0.01
//@param flatness "Affine: vertex colour" 0.50  0.0  1.0  0.01
//@param contrast "Affine: contrast"     1.12  1.0  1.8  0.01

vec3 shade(vec2 uv)
{
    Facet tri = facetAt(uv);
    // Approximate the error between perspective-correct and affine UVs.
    // Brightness stands in for inverse depth at each shared vertex.
    vec3 z = vec3(luma(tri.a), luma(tri.b), luma(tri.c));
    vec3 w = tri.weights * (0.2 + z);
    vec2 perspective = w.yz / (w.x + w.y + w.z);
    vec2 error = (tri.weights.yz - perspective) * tri.span;
    vec2 texel = floor((uv + warp * error) * rasterSize());
    vec3 tex = picture((texel + 0.5) / rasterSize());
    // Keep strong silhouettes intact while simplifying interior texture.
    vec3 smoothColour = vertexMix(tri);
    float edge = smoothstep(0.12, 0.36, abs(luma(tex - smoothColour)));
    vec3 rgb = mix(tex, smoothColour, flatness * (1.0 - edge));
    return (rgb - 0.5) * contrast + 0.5;
}
