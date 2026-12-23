// PCG hash. Integer keys keep cuts repeatable when scrubbing or exporting.
float random01(uint key)
{
    uint s = key * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}
