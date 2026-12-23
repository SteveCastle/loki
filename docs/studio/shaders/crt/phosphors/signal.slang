#version 450
#include "screen.inc"

// A half-size copy gives the next pass a mip chain for sampling the
// footprint of each mark, even when the original is a full-resolution clip.
void main()
{
    FragColor = texture(Source, vTexCoord);
}
