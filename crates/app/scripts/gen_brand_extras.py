#!/usr/bin/env python3
"""Generate the branded extras that gen_icons.py does not cover (needs Pillow):

  * DMG background   -> crates/app/dmg/background{,@2x}.png + background.tiff (tiffutil, macOS)
  * NSIS installer   -> crates/app/icons/nsis-header.bmp (150x57), nsis-sidebar.bmp (164x314)
  * Website assets   -> website/public/ (favicon.svg/.ico, apple-touch-icon, icon-192/512,
                        site.webmanifest, og.jpg, img/bg-peacock-*.{webp,jpg,avif})

Reads the committed fonts (assets/brand/fonts/) and the mark polygon from gen_icons.py; it
never downloads anything. og.jpg and the img/ backgrounds also need the peacock original in
backgrounds/ (gitignored, local only); without it they are skipped. website/ is gitignored.

Usage: python3 crates/app/scripts/gen_brand_extras.py
"""

import math
import os
import random
import shutil
import subprocess
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFont, features

import gen_icons as gi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ICONS = os.path.join(ROOT, "crates", "app", "icons")
DMG = os.path.join(ROOT, "crates", "app", "dmg")
SITE = os.path.join(ROOT, "website", "public")
FONTS = os.path.join(ROOT, "assets", "brand", "fonts")
BG_SRC = os.path.join(ROOT, "backgrounds", "HYb3fiIaEAABDi-.jpeg")

PAPER, INK = gi.PAPER, gi.INK
SQ2 = math.sqrt(2.0)


# --- helpers ---------------------------------------------------------------------------------

def font(italic, size, weight=400):
    name = "EBGaramond-Italic[wght].ttf" if italic else "EBGaramond[wght].ttf"
    f = ImageFont.truetype(os.path.join(FONTS, name), size)
    f.set_variation_by_axes([weight])
    return f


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


def paste_centered(img, mark, cx, cy):
    img.alpha_composite(mark, (round(cx - mark.width / 2), round(cy - mark.height / 2)))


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


def apply_ink(img, mask, opacity, color=INK):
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

    # text first, to keep the dot screen away from it
    title = font(False, 26 * sc, 500)
    cap = font(True, 13 * sc, 400)
    boxes = []
    boxes.append(draw_text_centered(img, W / 2, 50 * sc, "Drag aks_whisper into Applications", title, INK))
    boxes.append(
        draw_text_centered(
            img, W / 2, 366 * sc,
            "First launch: System Settings → Privacy & Security → Open Anyway",
            cap, mix(PAPER, INK, 0.7),
        )
    )
    pad = 14 * sc

    def in_text(x, y):
        return any(b[0] - pad < x < b[2] + pad and b[1] - pad < y < b[3] + pad for b in boxes)

    def edge_radius(x, y):
        tx = 1 - min(x, W - x) / (110.0 * sc)
        ty = 1 - min(y, H - y) / (70.0 * sc)
        t = max(tx, ty, 0.0)
        return 3.0 * sc * smooth(t)

    apply_ink(img, halftone_mask((W, H), 12 * sc, edge_radius, ss=3, skip=in_text), 0.11)

    # halftone arrow: dotted arc plus a two-stroke dotted head
    p0, p1, p2 = (262 * sc, 226 * sc), (336 * sc, 196 * sc), (398 * sc, 212 * sc)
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
    apply_ink(img, arrow.resize((W, H), Image.LANCZOS), 0.45)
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
    apply_ink(
        img,
        halftone_mask((w, h), 6, lambda x, y: 2.1 * smooth(1 - x / (w * 0.62)), ss=4),
        0.16,
    )
    paste_centered(img, mark_image(50, INK), w - 12 - 25, h / 2)
    save(img.convert("RGB"), os.path.join(ICONS, "nsis-header.bmp"))

    # sidebar 164x314
    w, h = 164, 314
    img = Image.new("RGBA", (w, h), PAPER + (255,))
    apply_ink(
        img,
        halftone_mask((w, h), 8, lambda x, y: 3.7 * smooth((y - 150) / (h - 150)), ss=4),
        0.22,
    )
    paste_centered(img, mark_image(104, INK), w / 2, 100)
    draw_text_centered(img, w / 2, 152, "aks_whisper", font(False, 25, 500), INK)
    save(img.convert("RGB"), os.path.join(ICONS, "nsis-sidebar.bmp"))


# --- website ----------------------------------------------------------------------------------

def favicon_svg():
    d = "M" + " L".join(f"{x} {y}" for x, y in gi.MARK_VERTS) + " Z"
    width = 44.0
    k = width / gi.MARK_W
    tx, ty = 32 - width / 2, 32 - gi.MARK_H * k / 2 - 0.6
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">\n'
        "<style>.bg{fill:#efe3c6}.fg{fill:#16130f}"
        "@media (prefers-color-scheme: dark){.bg{fill:#16130f}.fg{fill:#efe3c6}}</style>\n"
        '<rect class="bg" width="64" height="64" rx="14"/>\n'
        f'<path class="fg" transform="translate({tx:.3f} {ty:.3f}) scale({k:.6f})" d="{d}"/>\n'
        "</svg>\n"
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


def make_og():
    W, H = 1200, 630
    src = Image.open(BG_SRC).convert("RGB")
    k = max(W / src.width, H / src.height)
    bg = src.resize((math.ceil(src.width * k), math.ceil(src.height * k)), Image.LANCZOS)
    left, top = 0, (bg.height - H) // 2
    bg = bg.crop((left, top, left + W, top + H)).convert("RGBA")

    # paper wash over the left so text stays legible; the peacock stays untouched on the right
    wash = Image.new("L", (W, H), 0)
    px = wash.load()
    for x in range(W):
        a = 0.93 * (1 - smooth((x - 360) / 300.0)) if x > 360 else 0.93
        v = round(255 * a)
        for y in range(H):
            px[x, y] = v
    layer = Image.new("RGBA", (W, H), PAPER + (0,))
    layer.putalpha(wash)
    bg.alpha_composite(layer)

    x0 = 72
    mk = mark_image(170, INK)
    bg.alpha_composite(mk, (x0, 150))
    d = ImageDraw.Draw(bg)
    d.text((x0 - 4, 372), "aks_whisper", font=font(False, 88, 500), fill=INK + (255,), anchor="ls")
    tag = font(True, 36, 400)
    ink2 = mix(PAPER, INK, 0.85) + (255,)
    d.text((x0, 436), "Speak. It types.", font=tag, fill=ink2, anchor="lt")
    d.text((x0, 480), "Nothing leaves your machine.", font=tag, fill=ink2, anchor="lt")
    return bg.convert("RGB")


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
        '  "theme_color": "#efe3c6",\n  "background_color": "#efe3c6",\n'
        '  "icons": [\n'
        '    {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},\n'
        '    {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"}\n'
        "  ]\n}\n",
    )
    if not os.path.isfile(BG_SRC):
        print(f"skipping og.jpg and img/: {BG_SRC} not found (backgrounds/ is local only)")
        return
    save(make_og(), os.path.join(SITE, "og.jpg"), quality=85, progressive=True, optimize=True)

    src = Image.open(BG_SRC).convert("RGB")
    avif = features.check("avif")
    for w in (960, 1600):
        h = round(src.height * w / src.width)
        im = src.resize((w, h), Image.LANCZOS)
        base = os.path.join(SITE, "img", f"bg-peacock-{w}")
        save(im, base + ".webp", quality=78, method=6)
        save(im, base + ".jpg", quality=80, progressive=True, optimize=True)
        if avif:
            save(im, base + ".avif", quality=55, speed=6)


def main():
    make_dmg()
    make_nsis()
    make_site()


if __name__ == "__main__":
    main()
