#!/usr/bin/env python3
"""Generates the macOS icons from assets/icon.png (needs Pillow).

    python scripts/make-mac-icons.py

assets/icon.icns            Dock / Finder icon of the viewer and server apps.
                            Apple's icon grid: an 824 px continuous-corner tile
                            centred on a 1024 px canvas. macOS 26 shrinks any
                            other shape into a grey rounded frame of its own.
media-server/assets/logo.png  The server's menu-bar template image: the key
                            alone, edge to edge (systray draws it at 16x16 pt,
                            so padding in the file only makes the key smaller).
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
CANVAS, TILE, RADIUS = 1024, 824, 185.4
SS = 4  # supersampling


def bezier(p0, p1, p2, p3, n=48):
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        yield tuple(
            u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d
            for a, b, c, d in zip(p0, p1, p2, p3)
        )


def tile_mask(size, r):
    """Apple's continuous-corner rounded square (UIBezierPath's curve)."""
    # Top-right corner, as (distance from the right edge, from the top) / r.
    start, a, b, end = (1.52866, 0), (0.66993, 0.06550), (0.07491, 0.63149), (0, 1.52866)
    line = (0.63149, 0.07491)
    corner = [start, *bezier(start, (1.08849, 0), (0.86841, 0), a), line]
    corner += bezier(line, (0.37282, 0.16906), (0.16906, 0.37282), b)
    corner += bezier(b, (0, 0.86841), (0, 1.08849), end)
    corner = [(x * r, y * r) for x, y in corner]
    pts = [(size - x, y) for x, y in corner]
    pts += [(size - x, size - y) for x, y in reversed(corner)]
    pts += [(x, size - y) for x, y in corner]
    pts += [(x, y) for x, y in reversed(corner)]
    mask = Image.new("L", (size, size))
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    return mask


def app_icon():
    art = Image.open(ROOT / "assets/icon.png").convert("RGBA")
    w, h = art.size
    # Drop the antialiased outer edge; the art's own small corner rounding
    # falls outside the tile's larger one.
    art = art.crop((3, 3, w - 3, h - 3)).resize((TILE, TILE), Image.LANCZOS)
    mask = tile_mask(TILE * SS, RADIUS * SS).resize((TILE, TILE), Image.LANCZOS)
    art.putalpha(ImageChops.multiply(art.getchannel("A"), mask))
    icon = Image.new("RGBA", (CANVAS, CANVAS))
    icon.paste(art, ((CANVAS - TILE) // 2,) * 2)
    icon.save(ROOT / "assets/icon.icns")


def menu_bar_icon(size=64):
    # The key's outline in assets/icon.png pixels.
    left, right, cy = 141, 1709, 925
    k = size * 16 / (right - left)
    at = lambda x, y: ((x - left) * k, (y - cy) * k + size * 8)
    mask = Image.new("L", (size * 16, size * 16))
    d = ImageDraw.Draw(mask)
    d.polygon([at(*p) for p in [
        (700, 812), (1709, 812), (1709, 1037), (1627, 1037), (1627, 1192),
        (1545, 1192), (1487, 1107), (1424, 1192), (1343, 1192), (1343, 1037),
        (700, 1037)]], fill=255)
    d.ellipse([*at(485 - 344, cy - 344), *at(485 + 344, cy + 344)], fill=255)
    d.ellipse([*at(485 - 166, cy - 166), *at(485 + 166, cy + 166)], fill=0)
    mask = mask.resize((size, size), Image.LANCZOS)
    out = Image.new("LA", (size, size))
    out.putalpha(mask)
    out.save(ROOT / "media-server/assets/logo.png", optimize=True)


app_icon()
menu_bar_icon()
