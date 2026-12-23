#version 450
#include "tube.inc"
layout(set = 0, binding = 3) uniform sampler2D PassFeedback0;

// Approximate the amplifier's horizontal low-pass response before the gun's
// nonlinear transfer. Colour difference can have a lower bandwidth than Y.
vec3 lowPass(vec2 uv, vec2 dx, vec3 center)
{
    vec3 nearPair = textureLod(Source, uv - dx, 0.0).rgb
                  + textureLod(Source, uv + dx, 0.0).rgb;
    vec3 farPair = textureLod(Source, uv - 2.0 * dx, 0.0).rgb
                 + textureLod(Source, uv + 2.0 * dx, 0.0).rgb;
    return (6.0 * center + 4.0 * nearPair + farPair) / 16.0;
}

vec3 video(vec2 uv, vec2 dx)
{
    vec3 center = textureLod(Source, uv, 0.0).rgb;
    vec3 v = lowPass(uv, dx * params.video_blur, center);
    if (params.chroma_blur > 0.0)
    {
        vec3 c = lowPass(uv, dx * (params.video_blur + params.chroma_blur), center);
        v = c + (luminance(v) - luminance(c));
    }
    return v;
}

void main()
{
    if (params.amount == 0.0) { FragColor = vec4(0.0); return; }

    // The engine copies feedback after the first render of a comp frame.
    // Update only this frame's bank so subsequent renders (including live
    // parameter edits) still see exactly the previous frame as history.
    ivec2 pixel = ivec2(vTexCoord * params.OutputSize.xy);
    if (vTexCoord.y < bank() || vTexCoord.y >= bank() + 0.5)
    {
        FragColor = texelFetch(PassFeedback0, pixel, 0);
        return;
    }
    float count = lineCount();
    float row = floor((vTexCoord.y - bank()) * 2.0 * count);
    vec2 uv = vec2(vTexCoord.x, (row + 0.5) / count);
    vec2 dx = vec2(params.SourceSize.y * params.SourceSize.z / count, 0.0);
    // Prefilter fine vertical detail before resampling to the tube raster.
    vec2 dy = vec2(0.0, 0.25 / count);
    vec3 v = count * 2.0 < params.SourceSize.y
           ? 0.5 * (video(uv - dy, dx) + video(uv + dy, dx)) : video(uv, dx);
    vec3 current = params.drive * pow(clamp(v, 0.0, 1.0), vec3(params.gun_gamma));

    // Half-float alpha holds a small exact frame tag. Ignore the cleared
    // buffer (alpha 1) and stale history after a seek. A redraw of the
    // same comp frame must not advance decay or swap field parity.
    pixel.y += int((0.5 - 2.0 * bank()) * params.OutputSize.y);
    vec4 prev = texelFetch(PassFeedback0, pixel, 0);
    float tag = float(params.FrameCount % 1024u) + 2.0;
    float last = float((params.FrameCount + 1023u) % 1024u) + 2.0;
    if (prev.a == last)
    {
        // Different phosphor decay rates leave a coloured tail on motion.
        vec3 retention = exp2(-vec3(1.25, 0.82, 1.5) / max(params.persistence, 0.001));
        if (params.persistence > 0.0) current = max(current, prev.rgb * retention);
        // Hold the other field for one comp frame, as seen by a camera
        // integrating a pair of fields. Progressive mode rewrites every line.
        float held = mod(row + float(params.FrameCount % 2u), 2.0);
        current = mix(current, prev.rgb, held * params.interlace);
    }
    FragColor = vec4(current, tag);
}
