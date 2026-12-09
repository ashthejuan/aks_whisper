#!/usr/bin/env python3
"""Generate the branded extras that gen_icons.py does not cover (needs Pillow):

  * DMG background   -> crates/app/dmg/background{,@2x}.png + background.tiff (tiffutil, macOS)
  * NSIS installer   -> crates/app/icons/nsis-header.bmp (150x57), nsis-sidebar.bmp (164x314)
  * Website icons    -> website/public/ (favicon.svg/.ico, apple-touch-icon, icon-192/512,
                        site.webmanifest); the social card is website/scripts/gen_og.py

Reads the committed fonts (assets/brand/fonts/, Alegreya Sans) and the mark and palette from
gen_icons.py; it never downloads anything. website/ is gitignored.

Usage: python3 crates/app/scripts/gen_brand_extras.py
"""

import math
import os
import random
import shutil
import subprocess
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFont

import gen_icons as gi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ICONS = os.path.join(ROOT, "crates", "app", "icons")
DMG = os.path.join(ROOT, "crates", "app", "dmg")
SITE = os.path.join(ROOT, "website", "public")
FONTS = os.path.join(ROOT, "assets", "brand", "fonts")

PAPER, BLUE, PINK = gi.PAPER, gi.BLUE, gi.PINK
SQ2 = math.sqrt(2.0)


# --- helpers ---------------------------------------------------------------------------------

def font(weight, size):
    """weight: 'Regular', 'Medium' or 'Black'."""
    return ImageFont.truetype(os.path.join(FONTS, f"AlegreyaSans-{weight}.ttf"), size)


def mix(a, b, t):
    """a*(1-t) + b*t for colours."""
    return tuple(round(a[i] * (1 - t) + b[i] * t) for i in range(3))


def mark_image(width, color, opacity=1.0, ss=4):
    """RGBA image of the mark, `width` px wide, supersampled for smooth edges."""
    k = width / gi.MARK_W
    w, h = max(1, round(width)), max(1, round(gi.MARK_H * k))
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).polygon([(x * k * ss, y * k * ss) for x, y in gi.MARK_VERTS], fill=255)
    m = m.resize((w, h), Image.LANCZOS)
    if opacity < 1:
        m = m.point(lambda v: round(v * opacity))
    img = Image.new("RGBA", (w, h), color + (0,))
    img.putalpha(m)
    return img


def paste_plates(img, width, cx, cy):
    """The two-ink mark centred on (cx, cy): blue multiplied over an offset pink plate."""
    off = max(1, round(width * 0.055))
    blue, pink = mark_image(width, BLUE), mark_image(width, PINK)
    x, y = round(cx - (blue.width + off) / 2), round(cy - (blue.height + off) / 2)
    img.alpha_composite(pink, (x + off, y + off))
    multiply_ink(img, blue.getchannel("A"), BLUE, (x, y))


def multiply_ink(img, mask, color, at=(0, 0)):
    """Overprint `color` through `mask` onto the opaque RGBA `img`."""
    full = Image.new("L", img.size, 0)
    full.paste(mask, at)
    layer = Image.new("RGB", img.size, (255, 255, 255))
    layer.paste(color, (0, 0), full)
    img.paste(ImageChops.multiply(img.convert("RGB"), layer).convert("RGBA"))


def halftone_mask(size, pitch, radius_fn, ss=3, skip=None):
    """L mask of a 45-degree dot screen. radius_fn(x, y) -> dot radius in px (<=0 = none);
    skip(x, y) -> True drops the dot. Dots are drawn at ss x resolution."""
    w, h = size
    m = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(m)
    n = int((w + h) / pitch) + 4
    for iu in range(-n, n):
        for iv in range(-n, n):
            u, v = iu * pitch, iv * pitch
            x = (u + v) / SQ2
            y = (u - v) / SQ2
            if not (-pitch < x < w + pitch and -pitch < y < h + pitch):
                continue
            r = radius_fn(x, y)
            if r <= 0.05 or (skip and skip(x, y)):
                continue
            d.ellipse([(x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss], fill=255)
    return m.resize((w, h), Image.LANCZOS)


def apply_ink(img, mask, opacity, color=BLUE):
    mask = mask.point(lambda v: round(v * opacity))
    layer = Image.new("RGBA", img.size, color + (0,))
    layer.putalpha(mask)
    img.alpha_composite(layer)


def smooth(t):
    return gi.smoothstep(t)


def draw_text_centered(img, cx, cy, text, fnt, color):
    d = ImageDraw.Draw(img)
    d.text((cx, cy), text, font=fnt, fill=color + (255,), anchor="mm")
    return d.textbbox((cx, cy), text, font=fnt, anchor="mm")


def save(img, path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, **kw)
    print("wrote", os.path.relpath(path, ROOT), f"({os.path.getsize(path):,} B)")


# --- DMG background ---------------------------------------------------------------------------

def bezier(p0, p1, p2, t):
    a, b = (1 - t) ** 2, 2 * (1 - t) * t
    c = t * t
    return (a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1])


def seeded_grain(w, h, sigma, seed):
    """Gaussian paper grain around 128 as an L image; seeded so outputs are reproducible."""
    rng = random.Random(seed)
    data = bytes(max(0, min(255, round(rng.gauss(128.0, sigma)))) for _ in range(w * h))
    return Image.frombytes("L", (w, h), data)


def dmg_background(sc):
    """Render the 660x400 layout at `sc` x scale (sc = 2 for the retina image)."""
    W, H = 660 * sc, 400 * sc
    base = Image.new("RGB", (W, H), PAPER)
    grain = seeded_grain(W, H, sigma=5.0, seed=7)
    base = ImageChops.add(base, Image.merge("RGB", (grain, grain, grain)), 1.0, -128)
    img = base.convert("RGBA")

    # title: blue over a misregistered pink plate, like the website headlines
    title = font("Black", 28 * sc)
    draw_text_centered(img, W / 2 + 2 * sc, 52 * sc, "Drag aks_whisper into Applications", title, PINK)
    draw_text_centered(img, W / 2, 50 * sc, "Drag aks_whisper into Applications", title, BLUE)
    draw_text_centered(
        img, W / 2, 366 * sc,
        "First launch: System Settings → Privacy & Security → Open Anyway",
        font("Medium", 14 * sc), BLUE,
    )

    # halftone arrow: dotted arc plus a two-stroke dotted head
    p0, p1, p2 = (262 * sc, 236 * sc), (336 * sc, 206 * sc), (398 * sc, 222 * sc)
    arrow = Image.new("L", (W * 3, H * 3), 0)
    ad = ImageDraw.Draw(arrow)

    def dot(x, y, r):
        x, y, r = x * 3, y * 3, r * 3
        ad.ellipse([x - r, y - r, x + r, y + r], fill=255)

    # shaft: dots evenly spaced by arc length, radius growing smoothly toward the head
    pts = [bezier(p0, p1, p2, i / 600) for i in range(601)]
    cum = [0.0]
    for q0, q1 in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(q1[0] - q0[0], q1[1] - q0[1]))
    n = round(cum[-1] / (11 * sc))
    r_head = 3.4 * sc
    j = 0
    for k in range(n + 1):
        target = cum[-1] * k / n
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        f = (target - cum[j]) / max(1e-9, cum[j + 1] - cum[j])
        x = pts[j][0] + (pts[j + 1][0] - pts[j][0]) * f
        y = pts[j][1] + (pts[j + 1][1] - pts[j][1]) * f
        dot(x, y, (2.0 + 1.4 * smooth(k / n)) * sc)
    # head: two straight dotted strokes, 35 degrees off the shaft, starting at the tip dot
    tip = p2
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0]) + math.pi
    for sign in (-1, 1):
        a = ang + sign * math.radians(35)
        for m in range(1, 5):
            dot(tip[0] + math.cos(a) * m * 9.5 * sc, tip[1] + math.sin(a) * m * 9.5 * sc, r_head)
    apply_ink(img, arrow.resize((W, H), Image.LANCZOS), 1.0, PINK)
    return img.convert("RGB")


def make_dmg():
    os.makedirs(DMG, exist_ok=True)
    big = dmg_background(2)
    small = big.resize((660, 400), Image.LANCZOS)
    save(small, os.path.join(DMG, "background.png"), optimize=True)
    save(big, os.path.join(DMG, "background@2x.png"), optimize=True)
    if shutil.which("tiffutil"):
        out = os.path.join(DMG, "background.tiff")
        subprocess.run(
            ["tiffutil", "-cathidpicheck", os.path.join(DMG, "background.png"),
             os.path.join(DMG, "background@2x.png"), "-out", out],
            check=True, capture_output=True,
        )
        print("wrote", os.path.relpath(out, ROOT), f"({os.path.getsize(out):,} B)")
    else:
        print("tiffutil not found (not macOS): background.tiff skipped", file=sys.stderr)


# --- NSIS art -----------------------------------------------------------------------------------

def make_nsis():
    # header 150x57
    w, h = 150, 57
    img = Image.new("RGBA", (w, h), PAPER + (255,))
    paste_plates(img, 56, w - 12 - 28, h / 2)
    save(img.convert("RGB"), os.path.join(ICONS, "nsis-header.bmp"))

    # sidebar 164x314
    w, h = 164, 314
    img = Image.new("RGBA", (w, h), PAPER + (255,))
    apply_ink(
        img,
        halftone_mask((w, h), 8, lambda x, y: 3.4 * smooth((y - 170) / (h - 170)), ss=4),
        0.7,
        PINK,
    )
    paste_plates(img, 112, w / 2, 100)
    name = font("Black", 28)
    draw_text_centered(img, w / 2 + 2, 154, "aks_whisper", name, PINK)
    draw_text_centered(img, w / 2, 152, "aks_whisper", name, BLUE)
    save(img.convert("RGB"), os.path.join(ICONS, "nsis-sidebar.bmp"))


# --- website ----------------------------------------------------------------------------------

def favicon_svg():
    d = "M" + " L".join(f"{x} {y}" for x, y in gi.MARK_VERTS) + " Z"
    width, off = 52.0, 3.2
    k = width / gi.MARK_W
    tx, ty = 32 - (width + off) / 2, 32 - (gi.MARK_H * k + off * 0.8) / 2

    def plate(cls, dx, dy):
        return f'<path class="{cls}" transform="translate({tx + dx:.3f} {ty + dy:.3f}) scale({k:.6f})" d="{d}"/>\n'

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">\n'
        "<style>.bg{fill:#f7f6f2}.pink{fill:#ff48b0}.blue{fill:#3255a4;mix-blend-mode:multiply}"
        "@media (prefers-color-scheme: dark){.bg{fill:#2b221d}.pink{fill:#ff5dbb}"
        ".blue{fill:#7e9bff;mix-blend-mode:screen}}</style>\n"
        '<rect class="bg" width="64" height="64" rx="14"/>\n'
        + plate("pink", off, off * 0.8)
        + plate("blue", 0, 0)
        + "</svg>\n"
    )


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print("wrote", os.path.relpath(path, ROOT), f"({os.path.getsize(path):,} B)")


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    print("wrote", os.path.relpath(path, ROOT), f"({os.path.getsize(path):,} B)")


def make_site():
    write_text(os.path.join(SITE, "favicon.svg"), favicon_svg())
    ico = [(s, gi.app_png(s, "bleed")) for s in (16, 32, 48)]
    write_bytes(os.path.join(SITE, "favicon.ico"), gi.ico_bytes(ico))
    write_bytes(os.path.join(SITE, "apple-touch-icon.png"), gi.app_png(180, "square"))
    write_bytes(os.path.join(SITE, "icon-192.png"), gi.app_png(192, "bleed"))
    write_bytes(os.path.join(SITE, "icon-512.png"), gi.app_png(512, "bleed"))
    write_text(
        os.path.join(SITE, "site.webmanifest"),
        '{\n  "name": "aks_whisper",\n  "short_name": "aks_whisper",\n'
        '  "description": "Speak. It types. Nothing leaves your machine.",\n'
        '  "start_url": "/",\n  "display": "standalone",\n'
        '  "theme_color": "#F7F6F2",\n  "background_color": "#F7F6F2",\n'
        '  "icons": [\n'
        '    {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},\n'
        '    {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"}\n'
        "  ]\n}\n",
    )


def main():
    make_dmg()
    make_nsis()
    make_site()


if __name__ == "__main__":
    main()
