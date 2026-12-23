// Pass 1. Each tube supplies a glass profile, a gun alignment direction
// and its own mask transmission. The voltage changes the raster size but
// the physical mask stays attached to the glass.
vec3 scan(float row, float count, float x, float offset)
{
    // The drive pass stores a whole line across one or more texel rows.
    // Snap to one of those texel centres, especially for noninteger ratios.
    float t = (clamp(row, 0.0, count - 1.0) + 0.5) / count;
    float y = bank() + (floor(t * 0.5 * params.SourceSize.y) + 0.5) * params.SourceSize.w;
    vec2 uv = vec2(x, y);
    vec3 c = textureLod(Source, uv, 0.0).rgb;
    c.r = textureLod(Source, uv + vec2(offset, 0.0), 0.0).r;
    c.b = textureLod(Source, uv - vec2(offset, 0.0), 0.0).b;
    return c;
}

// At mip 8 the two 768-line banks occupy three texel rows each. Sampling
// their centres keeps the previous field out of the voltage estimate.
float screenLoad()
{
    vec3 sum = vec3(0.0);
    for (int j = 0; j < 3; j++)
    {
        float y = bank() + (float(j) + 0.5) / 6.0;
        sum += textureLod(Source, vec2(1.0 / 6.0, y), 8.0).rgb;
        sum += textureLod(Source, vec2(0.5, y), 8.0).rgb;
        sum += textureLod(Source, vec2(5.0 / 6.0, y), 8.0).rgb;
    }
    return clamp(luminance(sum) / 9.0, 0.0, 1.0);
}

void main()
{
    if (params.amount == 0.0) { FragColor = vec4(0.0); return; }
    vec2 p = vTexCoord * 2.0 - 1.0;
    float aspect = params.OutputSize.x * params.OutputSize.w;
    vec2 glass = face(p);
    vec2 axes = vec2(aspect, 1.0);
    float radius = params.corners * 0.02;
    vec2 edge = (abs(glass) - 1.0) * axes + radius;
    float dist = length(max(edge, 0.0)) + min(max(edge.x, edge.y), 0.0) - radius;
    float aperture = 1.0 - smoothstep(-params.OutputSize.w, params.OutputSize.w, dist);

    // Poor regulation enlarges the raster and dims bright scenes.
    float sag = params.regulation * screenLoad();
    vec2 uv = 0.5 + 0.5 * glass / (1.0 + params.overscan * 0.01 + 0.075 * sag);
    float count = lineCount();
    float line = uv.y * count - 0.5;
    float r2 = dot(p, p) * 0.5;
    vec2 offset = gunAxis(p) * params.convergence * r2;
    offset.x /= count * aspect;

    // Convolve each Gaussian beam with the pixel footprint (variance
    // width^2 / 12). Preserve deposited energy as bright spots widen.
    float footprint = fwidth(line);
    float variance = footprint * footprint / 12.0;
    vec3 light = vec3(0.0);
    for (int j = -2; j <= 2; j++)
    {
        float row = floor(line + 0.5) + float(j);
        vec3 c = scan(row, count, uv.x, offset.x);
        vec3 width = params.focus + params.edge_focus * r2
                   + params.bloom * sqrt(min(c, vec3(1.0)));
        vec3 sigma2 = width * width + variance;
        vec3 d = (line - row) + vec3(offset.y, 0.0, -offset.y);
        light += c * exp(-0.5 * d * d / sigma2) * inversesqrt(6.2831853 * sigma2);
    }

    vec2 pos = 0.5 * glass * params.OutputSize.xy / params.pitch;
    vec3 mask = phosphors(pos);
    light *= mix(vec3(1.0), mask, params.mask_strength);
    light *= (1.0 - 0.30 * sag) * (1.0 - 0.27 * r2);
    FragColor = vec4(light * aperture, aperture);
}
