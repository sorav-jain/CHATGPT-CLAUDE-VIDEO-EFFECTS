"""Drawing helpers shared by every effect.

All sizes are in pixels of the output frame. Multiply design sizes by fx.S
(1.0 at 1080 px wide) so effects look the same at 720p, 1080p and 4K.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .core import ROOT, clamp, hex_rgb

FONTS = os.path.join(ROOT, "fonts")

# name -> (file, variation)
FONT_FILES = {
    "display": ("Anton-Regular.ttf", None),          # tall condensed headlines
    "black": ("ArchivoBlack-Regular.ttf", None),     # heavy rounded headlines
    "sans": ("Inter.ttf", "SemiBold"),               # UI text
    "sans-bold": ("Inter.ttf", "Bold"),
    "sans-black": ("Inter.ttf", "Black"),
    "sans-regular": ("Inter.ttf", "Regular"),
    "serif": ("PlayfairDisplay-Italic.ttf", "Bold Italic"),
    "marker": ("PermanentMarker-Regular.ttf", None),
    "mono": ("SpaceMono-Bold.ttf", None),
}

LIME = (186, 255, 114)
INK = (17, 17, 28)
WHITE = (255, 255, 255)


@lru_cache(maxsize=256)
def font(kind="sans-bold", size=48):
    file, var = FONT_FILES.get(kind, FONT_FILES["sans-bold"])
    f = ImageFont.truetype(os.path.join(FONTS, file), max(6, int(size)))
    if var:
        try:
            f.set_variation_by_name(var)
        except Exception:
            pass
    return f


def _needs_fallback(s, kind):
    # Anton, Archivo Black and the marker font have no rupee sign or Indic glyphs
    return kind in ("display", "black", "marker", "serif") and any(ord(c) > 0x2000 and c not in "–—‘’“”…·•" for c in s)


def text_size(s, kind="sans-bold", size=48):
    if _needs_fallback(s, kind):
        kind = "sans-black"
    f = font(kind, size)
    l, t, r, b = f.getbbox(s)
    return r - l, b - t


def fit_size(s, kind, size, max_w):
    """Shrink a font size until the text fits max_w."""
    size = int(size)
    while size > 8 and text_size(s, kind, size)[0] > max_w:
        size = int(size * 0.92)
    return size


def text(img, s, xy, size=64, kind="sans-bold", fill=WHITE, anchor="mm", max_w=None,
         stroke=0, stroke_fill=INK, shadow=0, shadow_fill=(0, 0, 0, 150), opacity=1.0, spacing=0):
    """Draw text on an RGBA image. anchor follows PIL: 'mm' centre, 'lm' left-middle, 'ls' baseline..."""
    s = str(s)
    if _needs_fallback(s, kind):
        kind = "sans-black"
    if max_w:
        size = fit_size(s, kind, size, max_w)
    f = font(kind, size)
    fill = _rgba(fill, opacity)
    if shadow:
        l, tp, r, b = ImageDraw.Draw(img).textbbox((xy[0], xy[1] + shadow * 0.4), s, font=f, anchor=anchor, stroke_width=stroke)
        pad = int(shadow * 3) + 2
        ox, oy = int(l) - pad, int(tp) - pad
        sh = Image.new("RGBA", (int(r - l) + pad * 2, int(b - tp) + pad * 2), (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((xy[0] - ox, xy[1] + shadow * 0.4 - oy), s, font=f, fill=_rgba(shadow_fill, opacity),
                                anchor=anchor, stroke_width=stroke, stroke_fill=_rgba(shadow_fill, opacity))
        sh = sh.filter(ImageFilter.GaussianBlur(shadow))
        _composite(img, sh, ox, oy)
    d = ImageDraw.Draw(img)
    if spacing:
        # manual letter spacing
        w = sum(text_size(c, kind, size)[0] for c in s) + spacing * (len(s) - 1)
        x = xy[0] - (w / 2 if anchor[0] == "m" else w if anchor[0] == "r" else 0)
        for c in s:
            d.text((x, xy[1]), c, font=f, fill=fill, anchor="l" + anchor[1], stroke_width=stroke,
                   stroke_fill=_rgba(stroke_fill, opacity))
            x += text_size(c, kind, size)[0] + spacing
        return size
    if fill[3] < 255 or (stroke and _rgba(stroke_fill, opacity)[3] < 255):
        l, tp, r, b = ImageDraw.Draw(img).textbbox(xy, s, font=f, anchor=anchor, stroke_width=stroke)
        ox, oy = int(l) - 2, int(tp) - 2
        tmp = Image.new("RGBA", (int(r - l) + 5, int(b - tp) + 5), (0, 0, 0, 0))
        ImageDraw.Draw(tmp).text((xy[0] - ox, xy[1] - oy), s, font=f, fill=fill, anchor=anchor, stroke_width=stroke,
                                 stroke_fill=_rgba(stroke_fill, opacity))
        _composite(img, tmp, ox, oy)
        return size
    d.text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=_rgba(stroke_fill, opacity))
    return size


def _rgba(c, opacity=1.0):
    if isinstance(c, str):
        c = hex_rgb(c)
    c = tuple(int(x) for x in c)
    a = c[3] if len(c) == 4 else 255
    return c[:3] + (int(a * clamp(opacity)),)


def rounded(img, box, r=24, fill=INK, outline=None, width=0, opacity=1.0, shadow=0):
    """A rounded rectangle. box = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = [float(v) for v in box]
    if x1 <= x0 or y1 <= y0:
        return
    if shadow:
        drop_shadow(img, box, r, shadow, opacity)
    fill_c = _rgba(fill, opacity) if fill is not None else None
    line_c = _rgba(outline, opacity) if outline else None
    if (fill_c and fill_c[3] < 255) or (line_c and line_c[3] < 255):
        # ImageDraw replaces pixels; draw on a scratch tile and blend it so see-through fills don't punch holes
        pad = int(width) + 2
        ox, oy = int(math.floor(x0)) - pad, int(math.floor(y0)) - pad
        tile = Image.new("RGBA", (int(math.ceil(x1)) - ox + pad, int(math.ceil(y1)) - oy + pad), (0, 0, 0, 0))
        ImageDraw.Draw(tile).rounded_rectangle((x0 - ox, y0 - oy, x1 - ox, y1 - oy), radius=min(r, (x1 - x0) / 2, (y1 - y0) / 2),
                                               fill=fill_c, outline=line_c, width=int(width))
        _composite(img, tile, ox, oy)
        return
    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x1, y1), radius=min(r, (x1 - x0) / 2, (y1 - y0) / 2),
                                          fill=fill_c, outline=line_c, width=int(width))


def drop_shadow(img, box, r=24, blur=18, opacity=1.0, offset=(0, 10), color=(0, 0, 0, 120)):
    x0, y0, x1, y1 = box
    pad = int(blur * 3)
    w, h = int(x1 - x0) + pad * 2, int(y1 - y0) + pad * 2
    if w <= 0 or h <= 0:
        return
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad, w - pad, h - pad), radius=r, fill=_rgba(color, opacity))
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    _composite(img, sh, int(x0 - pad + offset[0]), int(y0 - pad + offset[1]))


def paste(img, sprite, xy, anchor="mm", opacity=1.0, scale=1.0, rotate=0.0):
    """Paste an RGBA sprite onto img with scale, rotation and opacity."""
    if scale <= 0.01 or opacity <= 0.005:
        return
    s = sprite
    if scale != 1.0:
        s = s.resize((max(1, int(s.width * scale)), max(1, int(s.height * scale))), Image.LANCZOS)
    if rotate:
        s = s.rotate(rotate, resample=Image.BICUBIC, expand=True)
    if opacity < 1:
        a = np.asarray(s).copy()
        a[..., 3] = (a[..., 3] * clamp(opacity)).astype(np.uint8)
        s = Image.fromarray(a, "RGBA")
    x, y = xy
    if anchor[0] == "m":
        x -= s.width / 2
    elif anchor[0] == "r":
        x -= s.width
    if anchor[1] == "m":
        y -= s.height / 2
    elif anchor[1] == "b":
        y -= s.height
    _composite(img, s, int(round(x)), int(round(y)))


def _composite(img, s, x, y):
    # alpha_composite needs the sprite inside the canvas, so crop it first
    W, H = img.size
    l, t = max(0, -x), max(0, -y)
    r, b = min(s.width, W - x), min(s.height, H - y)
    if r <= l or b <= t:
        return
    img.alpha_composite(s.crop((l, t, r, b)), (x + l, y + t))


def card(w, h, r=28, fill=INK, outline=None, width=0, shadow=20, pad=None):
    """A standalone rounded card sprite with a soft shadow, ready for paste()."""
    pad = int(shadow * 2.5) if pad is None else pad
    im = Image.new("RGBA", (int(w) + pad * 2, int(h) + pad * 2), (0, 0, 0, 0))
    if shadow:
        drop_shadow(im, (pad, pad, pad + w, pad + h), r, shadow)
    rounded(im, (pad, pad, pad + w, pad + h), r, fill, outline, width)
    return im, pad


def glass(fx, box, r=36, blur=22, tint=(255, 255, 255, 46), border=(255, 255, 255, 110), opacity=1.0):
    """Frosted glass: blurs the video under box and adds a light tint and border, straight onto fx.frame."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fx.W, x1), min(fx.H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4 or opacity <= 0.01:
        return
    region = fx.frame[y0:y1, x0:x1]
    k = int(blur * fx.S) | 1
    b = cv2.GaussianBlur(region, (0, 0), max(1, k))
    b = np.clip(b.astype(np.float32) * 1.04 + 6, 0, 255)
    lay = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    rounded(lay, (0, 0, x1 - x0 - 1, y1 - y0 - 1), r, tint, border, max(1, int(2 * fx.S)))
    m = Image.new("L", lay.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, x1 - x0 - 1, y1 - y0 - 1), radius=r, fill=255)
    m = np.asarray(m, np.float32)[..., None] / 255 * clamp(opacity)
    base = region.astype(np.float32)
    mixed = base * (1 - m) + b * m
    la = np.asarray(lay, np.float32)
    a = la[..., 3:4] / 255 * clamp(opacity)
    mixed = mixed * (1 - a) + la[..., :3] * a
    fx.frame[y0:y1, x0:x1] = mixed.astype(np.uint8)


def dotted_line(img, p0, p1, color=LIME, width=6, dash=8, gap=12, progress=1.0, opacity=1.0):
    d = ImageDraw.Draw(img)
    x0, y0 = p0
    x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0) * clamp(progress)
    if L < 1:
        return
    ux, uy = (x1 - x0) / max(1e-6, math.hypot(x1 - x0, y1 - y0)), (y1 - y0) / max(1e-6, math.hypot(x1 - x0, y1 - y0))
    s = 0.0
    col = _rgba(color, opacity)
    while s < L:
        e = min(L, s + dash)
        if dash <= width:
            d.ellipse((x0 + ux * s - width / 2, y0 + uy * s - width / 2, x0 + ux * s + width / 2, y0 + uy * s + width / 2), fill=col)
        else:
            d.line((x0 + ux * s, y0 + uy * s, x0 + ux * e, y0 + uy * e), fill=col, width=int(width))
        s += dash + gap


def polyline(img, pts, color=LIME, width=8, progress=1.0, opacity=1.0, joint=True):
    """Draw the first `progress` share of a polyline (for lines that draw themselves)."""
    if len(pts) < 2:
        return None
    seg = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(seg) * clamp(progress)
    out = [pts[0]]
    for i, L in enumerate(seg):
        if total <= 0:
            break
        if total >= L:
            out.append(pts[i + 1])
            total -= L
        else:
            f = total / max(L, 1e-6)
            out.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f))
            total = 0
    d = ImageDraw.Draw(img)
    d.line(out, fill=_rgba(color, opacity), width=int(width), joint="curve" if joint else None)
    r = width / 2
    for p in (out[0], out[-1]):
        d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=_rgba(color, opacity))
    return out[-1]


def arc(img, center, radius, start, end, color=LIME, width=14, opacity=1.0):
    cx, cy = center
    d = ImageDraw.Draw(img)
    if end - start < 0.5:
        return
    d.arc((cx - radius, cy - radius, cx + radius, cy + radius), start, end, fill=_rgba(color, opacity), width=int(width))


def glow(img, radius=18, strength=1.0):
    """Add a soft glow around everything drawn on img (returns a new image)."""
    g = img.filter(ImageFilter.GaussianBlur(radius))
    if strength != 1.0:
        a = np.asarray(g).copy()
        a[..., 3] = np.clip(a[..., 3] * strength, 0, 255).astype(np.uint8)
        g = Image.fromarray(a, "RGBA")
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(g)
    out.alpha_composite(img)
    return out


def icon(img, kind, center, size, color=WHITE, opacity=1.0, width=None):
    """Simple vector icons: check, cross, play, heart, bell, star, plus, arrow, bulb, search, user, chat, gear, mail, chart, rupee, lock, pin, cart, bolt, question, exclaim."""
    cx, cy = center
    s = size / 2
    w = int(width or max(3, size / 9))
    c = _rgba(color, opacity)
    d = ImageDraw.Draw(img)
    if kind == "check":
        d.line([(cx - s * .55, cy), (cx - s * .12, cy + s * .42), (cx + s * .6, cy - s * .45)], fill=c, width=w, joint="curve")
    elif kind == "cross":
        d.line([(cx - s * .5, cy - s * .5), (cx + s * .5, cy + s * .5)], fill=c, width=w)
        d.line([(cx + s * .5, cy - s * .5), (cx - s * .5, cy + s * .5)], fill=c, width=w)
    elif kind == "play":
        d.polygon([(cx - s * .4, cy - s * .55), (cx - s * .4, cy + s * .55), (cx + s * .6, cy)], fill=c)
    elif kind == "heart":
        d.ellipse((cx - s * .9, cy - s * .7, cx, cy + s * .1), fill=c)
        d.ellipse((cx, cy - s * .7, cx + s * .9, cy + s * .1), fill=c)
        d.polygon([(cx - s * .86, cy - s * .2), (cx + s * .86, cy - s * .2), (cx, cy + s * .85)], fill=c)
    elif kind == "bell":
        d.pieslice((cx - s * .7, cy - s * .8, cx + s * .7, cy + s * .6), 180, 360, fill=c)
        d.rectangle((cx - s * .7, cy - s * .1, cx + s * .7, cy + s * .45), fill=c)
        d.polygon([(cx - s * .9, cy + s * .55), (cx + s * .9, cy + s * .55), (cx + s * .7, cy + s * .35), (cx - s * .7, cy + s * .35)], fill=c)
        d.ellipse((cx - s * .22, cy + s * .55, cx + s * .22, cy + s * .9), fill=c)
    elif kind == "star":
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            rr = s if k % 2 == 0 else s * .45
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        d.polygon(pts, fill=c)
    elif kind == "plus":
        d.line([(cx - s * .55, cy), (cx + s * .55, cy)], fill=c, width=w)
        d.line([(cx, cy - s * .55), (cx, cy + s * .55)], fill=c, width=w)
    elif kind == "arrow":
        d.line([(cx - s * .6, cy), (cx + s * .5, cy)], fill=c, width=w)
        d.polygon([(cx + s * .7, cy), (cx + s * .2, cy - s * .4), (cx + s * .2, cy + s * .4)], fill=c)
    elif kind == "up":
        d.line([(cx - s * .6, cy + s * .5), (cx - s * .1, cy), (cx + s * .15, cy + s * .25), (cx + s * .6, cy - s * .4)], fill=c, width=w, joint="curve")
        d.polygon([(cx + s * .75, cy - s * .6), (cx + s * .25, cy - s * .5), (cx + s * .65, cy - s * .1)], fill=c)
    elif kind == "bulb":
        d.ellipse((cx - s * .6, cy - s * .85, cx + s * .6, cy + s * .35), fill=c)
        d.rectangle((cx - s * .3, cy + s * .25, cx + s * .3, cy + s * .7), fill=c)
        d.line([(cx - s * .3, cy + s * .82), (cx + s * .3, cy + s * .82)], fill=c, width=w)
    elif kind == "search":
        d.ellipse((cx - s * .65, cy - s * .65, cx + s * .25, cy + s * .25), outline=c, width=w)
        d.line([(cx + s * .15, cy + s * .15), (cx + s * .65, cy + s * .65)], fill=c, width=w)
    elif kind == "user":
        d.ellipse((cx - s * .35, cy - s * .8, cx + s * .35, cy - s * .1), fill=c)
        d.pieslice((cx - s * .75, cy - s * .05, cx + s * .75, cy + s * 1.3), 180, 360, fill=c)
    elif kind == "chat":
        d.rounded_rectangle((cx - s * .8, cy - s * .6, cx + s * .8, cy + s * .4), radius=s * .3, fill=c)
        d.polygon([(cx - s * .4, cy + s * .35), (cx - s * .55, cy + s * .8), (cx - s * .05, cy + s * .35)], fill=c)
    elif kind == "gear":
        for k in range(8):
            a = k * math.pi / 4
            d.line([(cx, cy), (cx + s * .85 * math.cos(a), cy + s * .85 * math.sin(a))], fill=c, width=int(s * .35))
        d.ellipse((cx - s * .6, cy - s * .6, cx + s * .6, cy + s * .6), fill=c)
        d.ellipse((cx - s * .25, cy - s * .25, cx + s * .25, cy + s * .25), fill=(0, 0, 0, 0))
    elif kind == "mail":
        d.rectangle((cx - s * .8, cy - s * .55, cx + s * .8, cy + s * .55), outline=c, width=w)
        d.line([(cx - s * .8, cy - s * .55), (cx, cy + s * .1), (cx + s * .8, cy - s * .55)], fill=c, width=w)
    elif kind == "chart":
        for k, hgt in enumerate((.4, .7, 1.0)):
            x = cx - s * .7 + k * s * .55
            d.rectangle((x, cy + s * .7 - s * 1.4 * hgt, x + s * .35, cy + s * .7), fill=c)
    elif kind == "rupee":
        text(img, "₹", center, size * 1.1, "sans-black", color, opacity=opacity)
    elif kind == "lock":
        d.rounded_rectangle((cx - s * .65, cy - s * .1, cx + s * .65, cy + s * .8), radius=s * .15, fill=c)
        d.arc((cx - s * .42, cy - s * .75, cx + s * .42, cy + s * .2), 180, 360, fill=c, width=w)
    elif kind == "pin":
        d.ellipse((cx - s * .55, cy - s * .9, cx + s * .55, cy + s * .2), fill=c)
        d.polygon([(cx - s * .45, cy - s * .1), (cx + s * .45, cy - s * .1), (cx, cy + s * .9)], fill=c)
    elif kind == "cart":
        d.line([(cx - s * .9, cy - s * .6), (cx - s * .6, cy - s * .6), (cx - s * .35, cy + s * .3), (cx + s * .6, cy + s * .3), (cx + s * .8, cy - s * .35), (cx - s * .5, cy - s * .35)], fill=c, width=w, joint="curve")
        for x in (-.25, .45):
            d.ellipse((cx + s * x - s * .13, cy + s * .5, cx + s * x + s * .13, cy + s * .76), fill=c)
    elif kind == "bolt":
        d.polygon([(cx + s * .15, cy - s * .9), (cx - s * .55, cy + s * .1), (cx - s * .05, cy + s * .1), (cx - s * .2, cy + s * .9), (cx + s * .55, cy - s * .15), (cx + s * .05, cy - s * .15)], fill=c)
    elif kind in ("question", "exclaim"):
        text(img, "?" if kind == "question" else "!", center, size * 1.2, "sans-black", color, opacity=opacity)
    else:
        d.ellipse((cx - s * .5, cy - s * .5, cx + s * .5, cy + s * .5), fill=c)


def badge(img, center, size, bg=LIME, kind="check", fg=INK, opacity=1.0):
    """A filled circle with an icon inside."""
    cx, cy = center
    r = size / 2
    ImageDraw.Draw(img).ellipse((cx - r, cy - r, cx + r, cy + r), fill=_rgba(bg, opacity))
    icon(img, kind, center, size * 0.62, fg, opacity)


def pill(img, s, center, size=40, bg=INK, fg=WHITE, kind="sans-bold", pad=None, opacity=1.0, outline=None, shadow=0, anchor="mm"):
    """Text inside a rounded pill. Returns the pill box."""
    tw, th = text_size(s, kind, size)
    px = pad if pad is not None else size * 0.7
    w, h = tw + px * 2, size * 1.7
    cx, cy = center
    if anchor[0] == "l":
        cx += w / 2
    elif anchor[0] == "r":
        cx -= w / 2
    box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    rounded(img, box, h / 2, bg, outline, 2 if outline else 0, opacity, shadow)
    text(img, s, (cx, cy), size, kind, fg, "mm", opacity=opacity)
    return box


def safe_side(fx, need_w):
    """Pick the side of the face with more room: returns ('left'|'right', x centre for a box need_w wide)."""
    x, y, w, h = fx.face
    left_room = x
    right_room = fx.W - (x + w)
    if right_room >= left_room:
        return "right", min(fx.W - need_w / 2 - 30 * fx.S, x + w + 40 * fx.S + need_w / 2)
    return "left", max(need_w / 2 + 30 * fx.S, x - 40 * fx.S - need_w / 2)


def below_face(fx, gap=0.35):
    """A y position under the chin, kept above the subtitle zone."""
    x, y, w, h = fx.face
    return min(y + h * (1 + gap) + 60 * fx.S, fx.H * 0.8)


def above_head(fx, gap=0.25):
    x, y, w, h = fx.face
    return max(y - h * gap - 40 * fx.S, fx.H * 0.08)


def noise_rng(fx, key="rng", seed=7):
    """A random generator kept for the whole effect, so randomness is stable frame to frame."""
    if key not in fx.state:
        fx.state[key] = np.random.default_rng(seed)
    return fx.state[key]


def money(v, symbol="₹", indian=True):
    """Format a number the Indian way: 1,24,890."""
    v = int(round(v))
    s = str(abs(v))
    if indian and len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    elif len(s) > 3:
        s = f"{abs(v):,}"
    return ("-" if v < 0 else "") + symbol + s


def parse_number(s, default=0.0):
    """'₹1,24,890' -> 124890, '82%' -> 82, '1.2M' -> 1200000, '50K' -> 50000, '1L' -> 100000."""
    s = str(s).strip().replace(",", "").replace("₹", "").replace("$", "").replace("%", "")
    mult = 1
    if s[-1:].upper() in "KMBL" and s[-1:]:
        mult = {"K": 1e3, "M": 1e6, "B": 1e9, "L": 1e5}[s[-1].upper()]
        s = s[:-1]
    if s[-2:].upper() == "CR":
        mult, s = 1e7, s[:-2]
    try:
        return float(s) * mult
    except ValueError:
        return default
