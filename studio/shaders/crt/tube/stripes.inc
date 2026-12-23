// Integral of a periodic rectangular opening with unit mean. Differencing
// at the pixel edges filters even fractional pitches and narrow dark gaps.
vec3 pulseIntegral(vec3 p, float duty)
{
    return floor(p) + clamp(fract(p) / duty, 0.0, 1.0);
}

vec3 openings(vec3 p, float footprint, float duty)
{
    float w = max(footprint, 0.0001);
    return (pulseIntegral(p + 0.5 * w, duty) - pulseIntegral(p - 0.5 * w, duty)) / w;
}

vec3 stripes(vec2 pos)
{
    vec3 phase = pos.x - vec3(0.0, 1.0, 2.0) / 3.0;
    float pixel = fwidth(pos.x);
    vec3 rgb = openings(phase, pixel, 0.28);
    return mix(rgb, vec3(1.0), smoothstep(0.33, 0.55, pixel));
}
