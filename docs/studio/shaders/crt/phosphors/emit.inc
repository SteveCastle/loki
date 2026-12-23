// Each cell gets a single video sample. Bend the grid and image together
// by mapping the mark centre back to the input in glass coordinates.
void main()
{
    if (params.amount == 0.0) { FragColor = vec4(0.0); return; }
    vec2 p = 2.0 * vTexCoord - 1.0;
    vec2 glass = p * (1.0 + 0.10 * params.curvature * (p.yx * p.yx - 0.5));
    vec2 period = params.pitch * vec2(1.0, params.row_height);
    vec2 stepUV = period * params.OutputSize.zw;
    vec2 grid = 0.5 * glass / stepUV;
    vec2 local = cellOffset(grid);
    vec2 cell = grid - local;
    vec2 uv = 0.5 + cell * stepUV;

    // Sample twice along the taller axis. Offset the red and blue guns
    // horizontally at colour transitions, more so near the rim.
    float lod = log2(max(1.0, 0.66 * stepUV.x * params.SourceSize.x));
    vec2 dy = vec2(0.0, 0.18 * stepUV.y);
    vec2 dx = vec2(params.convergence * stepUV.x * (0.8 + 1.6 * dot(uv - 0.5, uv - 0.5)), 0.0);
    vec3 c;
    c.g = 0.5 * (textureLod(Source, uv + dy, lod).g
               + textureLod(Source, uv - dy, lod).g);
    c.r = 0.5 * (textureLod(Source, uv + dy + dx, lod).r
               + textureLod(Source, uv - dy + dx, lod).r);
    c.b = 0.5 * (textureLod(Source, uv + dy - dx, lod).b
               + textureLod(Source, uv - dy - dx, lod).b);

    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(luma), c, params.saturation);
    c = clamp((c - params.black) / (1.0 - params.black), 0.0, 1.0);
    float speckle = noiseAt(round(2.0 * cell)) * params.grain;
    float exposure = 0.55 * luma + 0.45 * max(c.r, max(c.g, c.b));
    float swell = params.growth * (exposure - 0.48) + 0.25 * speckle;
    vec2 size = vec2(params.width, params.height) * (1.0 + vec2(0.48, 1.0) * swell);

    // Widen subpixel marks by the pixel footprint and conserve their energy.
    vec2 footprint = fwidth(grid);
    vec2 filtered = sqrt(size * size + 0.46 * footprint * footprint);
    vec2 weight = size / filtered;
    float d = spot(local, filtered);
    float core = exp2(-d);
    float current = params.drive * (1.0 + 0.5 * speckle) * weight.x * weight.y;
    // A narrow, hot centre sits inside the broader coloured footprint.
    float hot = core * core * exposure;
    vec3 light = current * (core * c + 0.42 * hot * hot);
    FragColor = vec4(light, 1.0);
}
