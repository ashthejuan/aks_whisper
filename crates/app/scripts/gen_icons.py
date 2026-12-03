#!/usr/bin/env python3
"""Generate the app and tray icons for aks_whisper without any third-party packages.

Shapes are drawn as signed distance fields (one sample per pixel, anti-aliased by the
distance), written as PNG with zlib/struct. The .ico embeds PNG entries; the .icns is
built with macOS `iconutil` when available.

Usage: python3 crates/app/scripts/gen_icons.py   (writes into crates/app/icons/)
"""

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "icons"))

INK_DARK = (10, 10, 10)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# --- signed distance primitives (unit square, y down) ------------------------------------

def sd_circle(x, y, cx, cy, r):
    return math.hypot(x - cx, y - cy) - r


def sd_segment(x, y, ax, ay, bx, by, r):
    """Distance to a capsule: segment a-b thickened by r."""
    pax, pay = x - ax, y - ay
    bax, bay = bx - ax, by - ay
    h = max(0.0, min(1.0, (pax * bax + pay * bay) / (bax * bax + bay * bay)))
    return math.hypot(pax - bax * h, pay - bay * h) - r


def sd_lower_arc(x, y, cx, cy, r, t):
    """Lower half of a ring of radius r and half-thickness t, with round ends."""
    if y >= cy:
        return abs(math.hypot(x - cx, y - cy) - r) - t
    return min(math.hypot(x - (cx - r), y - cy), math.hypot(x - (cx + r), y - cy)) - t


def sd_round_rect(x, y, x0, y0, x1, y1, rad):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - rad, (y1 - y0) / 2 - rad
    qx, qy = abs(x - cx) - hx, abs(y - cy) - hy
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside - rad


# --- glyphs (unit square) -----------------------------------------------------------------

STROKE = 0.05


def glyph_mic(x, y):
    body = sd_segment(x, y, 0.5, 0.30, 0.5, 0.44, 0.13)
    arc = sd_lower_arc(x, y, 0.5, 0.44, 0.225, STROKE / 2 + 0.003)
    stem = sd_segment(x, y, 0.5, 0.67, 0.5, 0.80, STROKE / 2 + 0.003)
    base = sd_segment(x, y, 0.37, 0.80, 0.63, 0.80, STROKE / 2 + 0.003)
    return min(body, arc, stem, base)


def glyph_mic_off(x, y):
    """The mic with a diagonal slash (dictation unavailable)."""
    slash = sd_segment(x, y, 0.2, 0.14, 0.8, 0.86, STROKE / 2 + 0.003)
    gap = sd_segment(x, y, 0.2, 0.14, 0.8, 0.86, STROKE / 2 + 0.05)
    return min(max(glyph_mic(x, y), -gap), slash)


def glyph_dot(x, y):
    return sd_circle(x, y, 0.5, 0.5, 0.27)


def glyph_dots(x, y):
    return min(sd_circle(x, y, cx, 0.5, 0.095) for cx in (0.2, 0.5, 0.8))


# --- rasteriser -----------------------------------------------------------------------------

def render(size, layers):
    """layers: list of (sdf(x, y) in unit coords, (r, g, b)). Later layers paint over."""
    px = 1.0 / size
    rows = []
    for j in range(size):
        row = bytearray()
        y = (j + 0.5) * px
        for i in range(size):
            x = (i + 0.5) * px
            r = g = b = 0.0
            a = 0.0
            for sdf, col in layers:
                cov = max(0.0, min(1.0, 0.5 - sdf(x, y) / px))
                if cov <= 0.0:
                    continue
                # "over" compositing with premultiplied accumulation
                r = col[0] * cov + r * (1 - cov)
                g = col[1] * cov + g * (1 - cov)
                b = col[2] * cov + b * (1 - cov)
                a = cov + a * (1 - cov)
            if a > 0:
                row += bytes((round(r / a), round(g / a), round(b / a), round(a * 255)))
            else:
                row += b"\0\0\0\0"
        rows.append(bytes(row))
    return rows


def png_bytes(size, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\0" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def scaled(glyph, scale):
    """Shrink a unit-square glyph around the centre by `scale`."""
    def f(x, y):
        return glyph((x - 0.5) / scale + 0.5, (y - 0.5) / scale + 0.5) * scale
    return f


def app_icon_layers(glyph, margin=0.09, glyph_scale=0.62):
    tile = lambda x, y: sd_round_rect(x, y, margin, margin, 1 - margin, 1 - margin, 0.2)
    return [(tile, INK_DARK), (scaled(glyph, glyph_scale * (1 - 2 * margin)), WHITE)]


def write(name, data):
    path = os.path.join(OUT, name)
    with open(path, "wb") as f:
        f.write(data)
    print("wrote", os.path.relpath(path))


def app_png(size):
    return png_bytes(size, render(size, app_icon_layers(glyph_mic)))


def ico_bytes(entries):
    """entries: list of (size, png_bytes). PNG-compressed ICO (Vista+)."""
    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    dirs, blobs = b"", b""
    for size, data in entries:
        dim = 0 if size >= 256 else size
        dirs += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    return header + dirs + blobs


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = {}

    def app(size):
        if size not in cache:
            cache[size] = app_png(size)
        return cache[size]

    write("32x32.png", app(32))
    write("128x128.png", app(128))
    write("128x128@2x.png", app(256))
    write("icon.png", app(512))
    write("icon.ico", ico_bytes([(s, app(s)) for s in (16, 24, 32, 48, 64, 256)]))

    # Tray icons. macOS: black glyph on transparent, used as a template image.
    # Windows: white glyph on a dark tile so it reads on light and dark taskbars.
    for state, glyph in (("idle", glyph_mic), ("recording", glyph_dot), ("busy", glyph_dots), ("error", glyph_mic_off)):
        write(f"tray-{state}.png", png_bytes(64, render(64, [(scaled(glyph, 1.1), BLACK)])))
        write(f"tray-{state}-win.png", png_bytes(32, render(32, app_icon_layers(glyph, 0.02, 0.7))))

    if shutil.which("iconutil"):
        with tempfile.TemporaryDirectory() as tmp:
            iconset = os.path.join(tmp, "icon.iconset")
            os.makedirs(iconset)
            for base in (16, 32, 128, 256, 512):
                for mult, suffix in ((1, ""), (2, "@2x")):
                    with open(os.path.join(iconset, f"icon_{base}x{base}{suffix}.png"), "wb") as f:
                        f.write(app(base * mult))
            subprocess.run(
                ["iconutil", "-c", "icns", iconset, "-o", os.path.join(OUT, "icon.icns")],
                check=True,
            )
            print("wrote", os.path.relpath(os.path.join(OUT, "icon.icns")))
    else:
        print("iconutil not found (not macOS): icon.icns not regenerated", file=sys.stderr)


if __name__ == "__main__":
    main()
