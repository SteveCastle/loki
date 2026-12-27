#include "raster.inc"
//@param facets "VDP2: facets per height" 24  4  96  1

// Use the image as a relief map. Pick the diagonal with the smaller
// brightness jump, so the triangles follow edges in the footage.
struct Facet {
    vec2 origin;
    vec2 span;
    vec3 weights;
    vec3 a;
    vec3 b;
    vec3 c;
};

vec3 vertexColour(vec2 uv)
{
    vec2 d = 0.12 / (facets * aspect());
    return 0.25 * (picture(uv - d) + picture(uv + d)
                 + picture(uv + vec2(d.x, -d.y)) + picture(uv + vec2(-d.x, d.y)));
}

Facet facetAt(vec2 uv)
{
    vec2 count = aspect() * facets;
    vec2 cell = floor(uv * count);
    vec2 f = fract(uv * count);
    vec2 h = 1.0 / count;
    vec2 p = cell * h;
    vec3 tl = vertexColour(p);
    vec3 tr = vertexColour(p + vec2(h.x, 0.0));
    vec3 bl = vertexColour(p + vec2(0.0, h.y));
    vec3 br = vertexColour(p + h);

    // Express every triangle from its right-angle corner, with signed
    // horizontal and vertical legs. The weights also interpolate lighting.
    if (abs(luma(tl - br)) < abs(luma(tr - bl))) {
        f.x = 1.0 - f.x;
        p.x += h.x;
        h.x = -h.x;
        vec3 tmp = tl; tl = tr; tr = tmp;
        tmp = bl; bl = br; br = tmp;
    }
    if (f.x + f.y > 1.0) {
        f = 1.0 - f;
        p += h;
        h = -h;
        tl = br;
        vec3 tmp = tr; tr = bl; bl = tmp;
    }
    return Facet(p, h, vec3(1.0 - f.x - f.y, f), tl, tr, bl);
}

vec3 vertexMix(Facet tri)
{
    return tri.a * tri.weights.x + tri.b * tri.weights.y + tri.c * tri.weights.z;
}
