#!/usr/bin/env python3
"""Generate the app and tray icons for aks_whisper without any third-party packages.

The brand mark (a pulse/waveform polygon, see assets/brand/logo.svg) and every other shape
are drawn as signed distance fields (one sample per pixel, anti-aliased by the distance),
written as PNG with zlib/struct. The .ico embeds PNG entries; the .icns is built with macOS
`iconutil` when available.

Outputs (crates/app/icons/):
  * app icon: 32x32.png, 128x128.png, 128x128@2x.png, icon.png (512), icon-1024.png,
    icon.ico (16/24/32 full-bleed, 48/64/256 on the macOS grid), icon.icns. The icon is a
    riso print: a paper rounded square (macOS Big Sur grid: 824 px body in a 1024 canvas),
    the mark in blue ink over an offset pink plate (purple where they overprint) and grain
    knocked out of the inks (skipped below 128 px).
  * macOS tray (tray-{idle,recording,busy,error}.png): black + alpha template images on a
    constant 128x44 canvas. The mark is centred and the state badge sits in the right
    margin, so the item never moves.
  * Windows tray (tray-*-win.png): 32x32 colour, paper tile + two-ink mark + state dot.

`gen_brand_extras.py` imports this module for the website icons. Usage:
    python3 crates/app/scripts/gen_icons.py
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

# Riso palette, same hex values as the website (context/website-style-guide.md).
PAPER = (0xF7, 0xF6, 0xF2)
BLUE = (0x32, 0x55, 0xA4)
PINK = (0xFF, 0x48, 0xB0)
OVERPRINT = (0x32, 0x18, 0x71)  # BLUE x PINK, multiplied
GOLD = (0xD6, 0xA0, 0x31)
RED = (0xD6, 0x45, 0x3A)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# The mark, in source-image pixels translated so the bounding box starts at (0, 0)
# (same coordinates as assets/brand/logo.svg). Width 911, height 439.
MARK_W, MARK_H = 911.0, 439.0
MARK_VERTS = [
    (0, 183), (213, 183), (281, 322), (428, 0), (592, 0), (697, 230), (720, 183),
    (911, 183), (863, 287), (585, 287), (517, 136), (379, 439), (202, 439), (134, 289),
    (49, 289),
]


# --- signed distance primitives (distances in the layer's own units, y down) -------------

def sd_circle(x, y, cx, cy, r):
    return math.hypot(x - cx, y - cy) - r


def sd_segment(x, y, ax, ay, bx, by, r):
    """Distance to a capsule: segment a-b thickened by r."""
    pax, pay = x - ax, y - ay
    bax, bay = bx - ax, by - ay
    h = max(0.0, min(1.0, (pax * bax + pay * bay) / (bax * bax + bay * bay)))
    return math.hypot(pax - bax * h, pay - bay * h) - r


def sd_round_rect(x, y, x0, y0, x1, y1, rad):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - rad, (y1 - y0) / 2 - rad
    qx, qy = abs(x - cx) - hx, abs(y - cy) - hy
    outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return outside + inside - rad


def make_polygon_sdf(verts):
    """Exact signed distance to a simple polygon (negative inside): nearest-edge distance,
    sign from the even-odd crossing test."""
    n = len(verts)
    edges = []
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        ex, ey = xj - xi, yj - yi
        edges.append((xi, yi, yj, ex, ey, ex * ex + ey * ey))
        j = i

    def sdf(x, y):
        d = 1e30
        inside = False
        for xi, yi, yj, ex, ey, ee in edges:
            wx, wy = x - xi, y - yi
            h = (wx * ex + wy * ey) / ee
            h = 0.0 if h < 0.0 else (1.0 if h > 1.0 else h)
            bx, by = wx - ex * h, wy - ey * h
            dd = bx * bx + by * by
            if dd < d:
                d = dd
            c1, c2, c3 = y >= yi, y < yj, ex * wy > ey * wx
            if c1 == c2 == c3:
                inside = not inside
        d = math.sqrt(d)
        return -d if inside else d

    return sdf


def mark_polygon(cx, cy, width):
    """Mark vertices scaled to `width`, centred on (cx, cy)."""
    k = width / MARK_W
    ox, oy = cx - width / 2, cy - MARK_H * k / 2
    return [(ox + vx * k, oy + vy * k) for vx, vy in MARK_VERTS]


def mark_layer(cx, cy, width, color, opacity=1.0):
    verts = mark_polygon(cx, cy, width)
    xs, ys = [v[0] for v in verts], [v[1] for v in verts]
    return (make_polygon_sdf(verts), color, opacity, (min(xs), min(ys), max(xs), max(ys)))


def plate_layers(cx, cy, width, offset):
    """The two-ink mark: a pink plate offset down-right under a blue plate, with the overlap
    painted as the overprint colour. The pair is centred on (cx, cy)."""
    dx, dy = offset, offset * 0.8
    blue = mark_layer(cx - dx / 2, cy - dy / 2, width, BLUE)
    pink = mark_layer(cx + dx / 2, cy + dy / 2, width, PINK)
    b, p = blue[3], pink[3]
    overlap = (
        lambda x, y: max(blue[0](x, y), pink[0](x, y)),
        OVERPRINT, 1.0, (p[0], p[1], b[2], b[3]),
    )
    return [pink, blue, overlap]


# --- rasteriser -------------------------------------------------------------------------------

def render(w, h, layers, scale=1.0):
    """layers: list of (sdf(x, y), (r, g, b), opacity, bbox or None). Coordinates passed to
    the sdf are `pixel / scale`, so shapes are authored at a fixed design size. The bbox
    (same units, may be None) culls pixels; later layers paint over earlier ones."""
    inv = 1.0 / scale
    prepared = []
    for sdf, col, op, bbox in layers:
        if bbox is None:
            i0, j0, i1, j1 = 0, 0, w, h
        else:
            m = 2  # anti-alias margin in px
            i0 = max(0, int(math.floor(bbox[0] * scale)) - m)
            j0 = max(0, int(math.floor(bbox[1] * scale)) - m)
            i1 = min(w, int(math.ceil(bbox[2] * scale)) + m)
            j1 = min(h, int(math.ceil(bbox[3] * scale)) + m)
        prepared.append((sdf, col, op, i0, j0, i1, j1))

    rows = []
    for j in range(h):
        y = (j + 0.5) * inv
        active = [p for p in prepared if p[4] <= j < p[6]]
        row = bytearray()
        for i in range(w):
            x = (i + 0.5) * inv
            r = g = b = a = 0.0
            for sdf, col, op, i0, _j0, i1, _j1 in active:
                if i < i0 or i >= i1:
                    continue
                cov = 0.5 - sdf(x, y) * scale
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                cov *= op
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


def png_bytes(w, h, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\0" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


# --- app icon (designed on a 1024 canvas) ----------------------------------------------------

DESIGN = 1024.0
BODY = (100.0, 100.0, 924.0, 924.0)  # macOS Big Sur grid
BODY_RADIUS = 185.0
BLEED = (0.0, 0.0, 1024.0, 1024.0)
BLEED_RADIUS = 120.0
GRAIN_CELL = 6.0  # design units
GRAIN_DENSITY = 0.05
GRAIN_MIN_SIZE = 128


def grain_layer(plates):
    """Small paper specks knocked out of the inks, from a fixed hash so output is stable."""
    pink, blue = plates[0], plates[1]
    bbox = (blue[3][0], blue[3][1], pink[3][2], pink[3][3])

    def sdf(x, y):
        i, j = int(x // GRAIN_CELL), int(y // GRAIN_CELL)
        h = zlib.crc32(struct.pack("<ii", i, j)) / 0xFFFFFFFF
        if h >= GRAIN_DENSITY or min(pink[0](x, y), blue[0](x, y)) > -1.0:
            return 100.0
        return -100.0

    return (sdf, PAPER, 0.75, bbox)


def smoothstep(t):
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def app_layers(size, kind="standard"):
    """kind: 'standard' (macOS grid, transparent margin), 'bleed' (fills the canvas, small
    corner radius), 'square' (fills the canvas, no rounding; iOS/maskable)."""
    if kind == "standard":
        body, radius, mark_w, offset = BODY, BODY_RADIUS, 600.0, 34.0
    elif kind == "bleed":
        body, radius, mark_w, offset = BLEED, BLEED_RADIUS, 800.0, 52.0
    else:
        body, radius, mark_w, offset = BLEED, 0.0, 700.0, 40.0
    x0, y0, x1, y1 = body
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    layers = [(lambda x, y: sd_round_rect(x, y, x0, y0, x1, y1, radius), PAPER, 1.0, body)]
    if kind == "standard" and size >= 64:
        layers.append(
            (lambda x, y: abs(sd_round_rect(x, y, x0, y0, x1, y1, radius) + 6.0) - 1.5, BLUE, 0.12, body)
        )
    plates = plate_layers(cx, cy, mark_w, offset)
    layers += plates
    if size >= GRAIN_MIN_SIZE:
        layers.append(grain_layer(plates))
    return layers


def app_png(size, kind="standard"):
    return png_bytes(size, size, render(size, size, app_layers(size, kind), size / DESIGN))


# --- macOS tray (template: black + alpha), constant 128x44 canvas --------------------------

TRAY_W, TRAY_H = 128, 44
TRAY_MARK_BOX = (84.0, 36.0)
BADGE_CX, BADGE_CY = 115.0, 22.0


def badge_recording(x, y):
    return sd_circle(x, y, BADGE_CX, BADGE_CY, 8.0)


def badge_busy(x, y):
    """Static 3/4 ring (stroke 4, outer diameter 18); the gap is the top-right quadrant."""
    rc, half = 7.0, 2.0
    ang = math.atan2(y - BADGE_CY, x - BADGE_CX)  # y down: top-right is -90..0 deg
    ring = abs(math.hypot(x - BADGE_CX, y - BADGE_CY) - rc) - half
    if -math.pi / 2 < ang < 0:
        ring = 1e9
    cap1 = sd_circle(x, y, BADGE_CX, BADGE_CY - rc, half)
    cap2 = sd_circle(x, y, BADGE_CX + rc, BADGE_CY, half)
    return min(ring, cap1, cap2)


def badge_error(x, y):
    """Exclamation mark, 24 px tall: rounded bar above a dot."""
    top = BADGE_CY - 12.0
    bar = sd_segment(x, y, BADGE_CX, top + 2.4, BADGE_CX, top + 14.0, 2.4)
    dot = sd_circle(x, y, BADGE_CX, top + 24.0 - 2.7, 2.7)
    return min(bar, dot)


BADGES = {"idle": None, "recording": badge_recording, "busy": badge_busy, "error": badge_error}


def tray_template(state):
    bw, bh = TRAY_MARK_BOX
    width = min(bw, bh * MARK_W / MARK_H)
    layers = [mark_layer(TRAY_W / 2, TRAY_H / 2, width, BLACK)]
    badge = BADGES[state]
    if badge:
        layers.append((badge, BLACK, 1.0, (BADGE_CX - 12, BADGE_CY - 14, BADGE_CX + 12, BADGE_CY + 14)))
    return png_bytes(TRAY_W, TRAY_H, render(TRAY_W, TRAY_H, layers))


# --- Windows tray (32x32 colour) ---------------------------------------------------------------

def tray_win(state):
    n = 32
    layers = [
        (lambda x, y: sd_round_rect(x, y, 0, 0, n, n, 6.0), PAPER, 1.0, (0, 0, n, n)),
        *plate_layers(16.0, 13.0, 27.0, 2.0),
    ]
    color = {"recording": RED, "busy": GOLD, "error": RED}.get(state)
    if color:
        cx, cy = 25.5, 25.5
        layers.append((lambda x, y: sd_circle(x, y, cx, cy, 6.0), PAPER, 1.0, (cx - 7, cy - 7, cx + 7, cy + 7)))
        layers.append((lambda x, y: sd_circle(x, y, cx, cy, 4.5), color, 1.0, (cx - 5, cy - 5, cx + 5, cy + 5)))
        if state == "error":
            layers.append(
                (lambda x, y: sd_round_rect(x, y, cx - 1.0, cy - 2.5, cx + 1.0, cy + 2.5, 0.5),
                 WHITE, 1.0, (cx - 2, cy - 3, cx + 2, cy + 3))
            )
    return png_bytes(n, n, render(n, n, layers))


# --- containers --------------------------------------------------------------------------------

def write(name, data):
    path = os.path.join(OUT, name)
    with open(path, "wb") as f:
        f.write(data)
    print("wrote", os.path.relpath(path))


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

    def app(size, kind="standard"):
        if (size, kind) not in cache:
            cache[(size, kind)] = app_png(size, kind)
        return cache[(size, kind)]

    write("32x32.png", app(32))
    write("128x128.png", app(128))
    write("128x128@2x.png", app(256))
    write("icon.png", app(512))
    write("icon-1024.png", app(1024))
    ico = [(s, app(s, "bleed")) for s in (16, 24, 32)] + [(s, app(s)) for s in (48, 64, 256)]
    write("icon.ico", ico_bytes(ico))

    for state in BADGES:
        write(f"tray-{state}.png", tray_template(state))
        write(f"tray-{state}-win.png", tray_win(state))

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
