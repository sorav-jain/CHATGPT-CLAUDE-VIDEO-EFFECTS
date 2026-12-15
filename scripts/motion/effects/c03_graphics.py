"""021-030 Motion graphics."""
import math

import numpy as np
from PIL import Image, ImageDraw

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401

INK = (17, 17, 28)
LIME = (186, 255, 114)
WHITE = (255, 255, 255)


# --------------------------------------------------------------------------
# Shared helpers for this category
# --------------------------------------------------------------------------

def _free(fx, gap=34):
    """The open area beside the speaker: (x0, x1, side), side -1 = left of the face, +1 = right."""
    x, y, w, h = fx.face
    S = fx.S
    if x >= fx.W - (x + w):
        return 36 * S, max(x - gap * S, fx.W * 0.34), -1
    return min(x + w + gap * S, fx.W * 0.66), fx.W - 36 * S, 1


def _glow(L, radius, strength=1.0):
    """D.glow, but only blurs the part of the layer that has something on it (much faster)."""
    bb = L.getbbox()
    if not bb:
        return L
    pad = int(radius * 3) + 2
    x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
    x1, y1 = min(L.width, bb[2] + pad), min(L.height, bb[3] + pad)
    sub = D.glow(L.crop((x0, y0, x1, y1)), radius, strength)
    out = Image.new("RGBA", L.size, (0, 0, 0, 0))
    out.paste(sub, (x0, y0))
    return out


def _grad_card(w, h, r, top, bot, outline=None, ow=0, shadow=18):
    """A card sprite with a vertical gradient fill and a soft shadow. Returns (sprite, pad)."""
    w, h = max(2, int(w)), max(2, int(h))
    im, pad = D.card(w, h, r, top, None, 0, shadow)
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rgb = np.array(top[:3], np.float32) * (1 - g) + np.array(bot[:3], np.float32) * g
    rgb = np.repeat(rgb, w, 1)
    a = np.full((h, w, 1), top[3] if len(top) > 3 else 255, np.float32)
    gi = Image.fromarray(np.concatenate([rgb, a], 2).astype(np.uint8), "RGBA")
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=r, fill=255)
    im.paste(gi, (pad, pad), m)
    if outline:
        ImageDraw.Draw(im).rounded_rectangle((pad, pad, pad + w - 1, pad + h - 1), radius=r,
                                             outline=D._rgba(outline), width=max(1, int(ow)))
    return im, pad


def _glyph(img, kind, c, size, color=WHITE, opacity=1.0):
    """D.icon plus a few media glyphs: image, lines, wave, calendar, video, camera, mic, music, layers, text, sliders."""
    cx, cy = c
    s = size / 2
    col = D._rgba(color, opacity)
    d = ImageDraw.Draw(img)
    w = max(2, int(size / 11))
    if kind == "image":
        d.rounded_rectangle((cx - s * .9, cy - s * .7, cx + s * .9, cy + s * .7), radius=s * .18, outline=col, width=w)
        d.polygon([(cx - s * .72, cy + s * .55), (cx - s * .25, cy - s * .12), (cx + s * .08, cy + s * .3),
                   (cx + s * .35, cy + s * .05), (cx + s * .72, cy + s * .55)], fill=col)
        d.ellipse((cx + s * .3, cy - s * .52, cx + s * .6, cy - s * .22), fill=col)
    elif kind == "lines":
        for k, f in enumerate((1, .78, .92, .55)):
            y = cy - s * .6 + k * s * .4
            d.rounded_rectangle((cx - s * .8, y - w / 2, cx - s * .8 + s * 1.6 * f, y + w / 2), radius=w / 2, fill=col)
    elif kind == "wave":
        for k in range(9):
            hh = s * (.18 + .62 * abs(math.sin(k * 1.3 + .4)))
            x = cx - s * .8 + k * s * .2
            bw = max(1.0, s * .055)
            d.rounded_rectangle((x - bw, cy - hh, x + bw, cy + hh), radius=bw, fill=col)
    elif kind == "calendar":
        d.rounded_rectangle((cx - s * .75, cy - s * .62, cx + s * .75, cy + s * .75), radius=s * .15, outline=col, width=w)
        d.rectangle((cx - s * .75 + w / 2, cy - s * .62 + w / 2, cx + s * .75 - w / 2, cy - s * .28), fill=col)
        for i in range(3):
            for j in range(2):
                x, y = cx - s * .4 + i * s * .4, cy + s * .08 + j * s * .36
                d.ellipse((x - w * .75, y - w * .75, x + w * .75, y + w * .75), fill=col)
    elif kind == "video":
        d.rounded_rectangle((cx - s * .9, cy - s * .65, cx + s * .9, cy + s * .65), radius=s * .2, outline=col, width=w)
        D.icon(img, "play", (cx + s * .06, cy), size * .55, color, opacity)
    elif kind == "camera":
        d.rounded_rectangle((cx - s * .85, cy - s * .45, cx + s * .85, cy + s * .65), radius=s * .18, outline=col, width=w)
        d.rectangle((cx - s * .3, cy - s * .65, cx + s * .3, cy - s * .45), fill=col)
        d.ellipse((cx - s * .33, cy - s * .2, cx + s * .33, cy + s * .46), outline=col, width=w)
    elif kind == "mic":
        d.rounded_rectangle((cx - s * .28, cy - s * .85, cx + s * .28, cy + s * .2), radius=s * .28, fill=col)
        d.arc((cx - s * .55, cy - s * .5, cx + s * .55, cy + s * .45), 0, 180, fill=col, width=w)
        d.line([(cx, cy + s * .45), (cx, cy + s * .8)], fill=col, width=w)
        d.line([(cx - s * .3, cy + s * .82), (cx + s * .3, cy + s * .82)], fill=col, width=w)
    elif kind == "music":
        d.line([(cx - s * .25, cy + s * .5), (cx - s * .25, cy - s * .7), (cx + s * .6, cy - s * .85), (cx + s * .6, cy + s * .35)], fill=col, width=w, joint="curve")
        d.ellipse((cx - s * .7, cy + s * .25, cx - s * .2, cy + s * .7), fill=col)
        d.ellipse((cx + s * .15, cy + s * .1, cx + s * .65, cy + s * .55), fill=col)
    elif kind == "layers":
        for k in (2, 1, 0):
            y = cy + (k - 1) * s * .38
            pts = [(cx, y - s * .4), (cx + s * .8, y), (cx, y + s * .4), (cx - s * .8, y)]
            if k == 0:
                d.polygon(pts, fill=col)
            else:
                d.line(pts + [pts[0]], fill=col, width=w, joint="curve")
    elif kind == "text":
        D.text(img, "T", (cx, cy), size * 1.05, "sans-black", color, opacity=opacity)
    elif kind == "sliders":
        for k, f in enumerate((.3, .7, .45)):
            x = cx - s * .55 + k * s * .55
            d.line([(x, cy - s * .75), (x, cy + s * .75)], fill=col, width=max(2, w // 2 + 1))
            y = cy - s * .75 + s * 1.5 * f
            d.ellipse((x - w * 1.3, y - w * 1.3, x + w * 1.3, y + w * 1.3), fill=col)
    elif kind == "rocket":
        d.polygon([(cx + s * .7, cy - s * .7), (cx + s * .25, cy + s * .25), (cx - s * .25, cy - s * .25)], fill=col)
        d.polygon([(cx - s * .1, cy - s * .3), (cx - s * .6, cy - s * .2), (cx - s * .3, cy + s * .05)], fill=col)
        d.polygon([(cx + s * .3, cy + s * .1), (cx + s * .2, cy + s * .6), (cx - s * .05, cy + s * .3)], fill=col)
        d.line([(cx - s * .25, cy + s * .25), (cx - s * .7, cy + s * .7)], fill=col, width=w)
    elif kind == "target":
        for r in (.85, .55, .25):
            d.ellipse((cx - s * r, cy - s * r, cx + s * r, cy + s * r), outline=col, width=w)
        d.ellipse((cx - s * .1, cy - s * .1, cx + s * .1, cy + s * .1), fill=col)
    else:
        D.icon(img, kind, c, size, color, opacity)


def _edge_alpha(fx, x, y, half):
    """1 when a sprite of half-size `half` at (x, y) sits fully inside the frame, fading to 0 at the edge."""
    d = min(x - half, fx.W - x - half, y - half, fx.H * 0.86 - y - half)
    return clamp(d / (34 * fx.S) + 1) if d < 0 else 1.0


def _app_tile(size, kind, fg, accent):
    """Rounded app-icon tile."""
    r = int(size * 0.26)
    im, pad = _grad_card(size, size, r, (46, 46, 70, 245), (17, 17, 28, 245), accent + (150,), max(2, size // 40), int(size * 0.12))
    _glyph(im, kind, (pad + size / 2, pad + size / 2), size * 0.52, fg)
    return im


# --------------------------------------------------------------------------
# 021 Icon Constellation
# --------------------------------------------------------------------------

@effect("icon-constellation", 21, "Icon Constellation", text="",
        opts={"icons": "icon names joined with | (video, chat, image, chart, mail, bolt, heart, search, wave, camera, mic, music...)",
              "speed": "orbit speed, turns per 10 s (default 0.6)", "color": "path and accent colour"}, mask=True)
def icon_constellation(fx):
    """App icons orbit your head on a dotted path."""
    S = fx.S
    col = fx.color("color", "#baff72")
    kinds = [k.strip() for k in str(fx.opt("icons", "video|chat|image|chart|mail|bolt|heart|mic")).split("|") if k.strip()][:10]
    n = len(kinds)
    size = int(136 * S)
    st = fx.state
    if "tiles" not in st:
        st["tiles"] = [_app_tile(size, k, col if i % 2 == 0 else WHITE, col) for i, k in enumerate(kinds)]
    x, y, w, h = fx.face
    rx = max(w * 1.1, 230 * S) + size * 0.3
    ry = max(h * 0.95, 240 * S) + size * 0.25
    # keep the whole orbit on screen: slide it sideways (it still rings the head)
    cx = clamp(x + w / 2, rx + size * 0.55, fx.W - rx - size * 0.55) if fx.W > 2 * rx + size * 1.1 else fx.W / 2
    cy = max(y + h * 0.42, ry + size * 0.6)
    spin = fx.t * 2 * math.pi * fx.opt("speed", 0.6) / 10
    vis = fx.outro(0.35)
    L = fx.layer()
    # the dotted orbit draws itself from the top, both ways
    pp = ease_in_out(fx.t / 0.7)
    d = ImageDraw.Draw(L)
    dots = 120
    dr = 4.2 * S
    for k in range(dots):
        f = k / dots
        ang = -math.pi / 2 + 2 * math.pi * f
        if min(f, 1 - f) * 2 > pp:
            continue
        px, py = cx + rx * math.cos(ang), cy + ry * math.sin(ang)
        d.ellipse((px - dr, py - dr, px + dr, py + dr), fill=D._rgba(col, 0.85 * vis))
    fx.behind(_glow(L, 8 * S, 0.9))      # the path passes behind the speaker
    L = fx.layer()
    order = []
    for i in range(n):
        a = -math.pi / 2 + 2 * math.pi * i / n + spin
        order.append((math.sin(a), i, a))
    for depth, i, a in sorted(order, reverse=True):   # far (bottom) first
        p = fx.stagger(i, 0.08, 0.5, 0.15)
        if p <= 0:
            continue
        rr = lerp(0.35, 1.0, ease_out(p))
        px, py = cx + rx * rr * math.cos(a), cy + ry * rr * math.sin(a)
        sc = ease_back(p) * (1 - 0.12 * depth) * (0.6 + 0.4 * vis)
        op = clamp(p * 2) * vis * _edge_alpha(fx, px, py, size * 0.62 * sc)
        # icons fade away while they pass behind the head, so they never cover the face
        gx = max(x - w * 0.08 - px, px - (x + w * 1.08), 0)
        gy = max(y - h * 0.1 - py, py - (y + h * 1.18), 0)
        op *= clamp(max(gx, gy) / (size * 0.55 * sc))
        bob = 6 * S * math.sin(fx.t * 2.4 + i)
        D.paste(L, st["tiles"][i], (px, py + bob), opacity=op, scale=sc)
    fx.over(L)


# --------------------------------------------------------------------------
# 022 Gravity Cards
# --------------------------------------------------------------------------

@effect("gravity-cards", 22, "Gravity Cards", text="New Reel|Thumbnail|Script|Podcast",
        opts={"icons": "glyph per card joined with | (default video|image|lines|wave)", "color": "accent colour"}, mask=True)
def gravity_cards(fx):
    """Floating media cards drift around you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    labels = fx.lines("New Reel|Thumbnail|Script|Podcast")[:5]
    kinds = (str(fx.opt("icons", "video|image|lines|wave")).split("|") + ["video", "image", "lines", "wave", "chart"])[:len(labels)]
    x0, x1, side = _free(fx)
    avail = x1 - x0
    cw = min(300 * S, max(190 * S, avail * 0.5))
    ch = cw * 0.68
    st = fx.state
    if "cards" not in st:
        cards = []
        for i, (lab, kind) in enumerate(zip(labels, kinds)):
            hero = i == 0
            top, bot = ((col[0], col[1], col[2], 250), (int(col[0] * .78), int(col[1] * .78), int(col[2] * .78), 250)) if hero else ((52, 52, 78, 238), (20, 20, 32, 238))
            im, pad = _grad_card(cw, ch, int(26 * S), top, bot, None if hero else (255, 255, 255, 60), 2 * S, int(20 * S))
            fg = INK if hero else (col if i % 2 else WHITE)
            _glyph(im, kind.strip(), (pad + cw / 2, pad + ch * 0.42), ch * 0.42, fg)
            D.text(im, lab, (pad + cw / 2, pad + ch * 0.82), 30 * S, "sans-bold", fg, max_w=cw - 30 * S)
            cards.append(im)
        st["cards"] = cards
        rng = np.random.default_rng(3)
        st["ph"] = rng.uniform(0, 6.28, 8)
    slots = [(0.27, 0.13, -6), (0.73, 0.25, 5), (0.26, 0.38, 4), (0.72, 0.50, -5), (0.40, 0.63, 3)]
    vis = fx.outro(0.4)
    L = fx.layer()
    for i, im in enumerate(st["cards"]):
        u, v, rot0 = slots[i]
        cxp = x0 + avail * (u if side < 0 else 1 - u)
        cyp = fx.H * v
        ph = st["ph"][i]
        p = fx.stagger(i, 0.14, 0.7)
        if p <= 0:
            continue
        dx = 18 * S * math.sin(fx.t * 0.9 + ph)
        dy = 22 * S * math.sin(fx.t * 0.7 + ph * 1.3) + (1 - p) * 260 * S - (1 - vis) * 160 * S
        rot = rot0 + 4 * math.sin(fx.t * 0.6 + ph) + (1 - p) * 18 * (1 if i % 2 else -1)
        D.paste(L, im, (cxp + dx, cyp + dy), opacity=clamp(p * 1.6) * vis, scale=lerp(0.7, 1.0, ease_back(p)), rotate=rot)
    fx.behind(L)


# --------------------------------------------------------------------------
# 023 Magnetic Assembly
# --------------------------------------------------------------------------

def _shards(sprite, n, rng):
    """Cut a sprite into jittered triangles. Returns [(piece, dx, dy)] with offsets from the sprite centre."""
    w, h = sprite.size
    pts = {}
    for i in range(n + 1):
        for j in range(n + 1):
            jx = rng.uniform(-.32, .32) if 0 < i < n else 0
            jy = rng.uniform(-.32, .32) if 0 < j < n else 0
            pts[i, j] = ((i + jx) * w / n, (j + jy) * h / n)
    out = []
    for i in range(n):
        for j in range(n):
            a, b, c, dd = pts[i, j], pts[i + 1, j], pts[i + 1, j + 1], pts[i, j + 1]
            tris = [(a, b, c), (a, c, dd)] if (i + j) % 2 else [(a, b, dd), (b, c, dd)]
            for tri in tris:
                xs, ys = [p[0] for p in tri], [p[1] for p in tri]
                bx0, by0 = int(max(0, min(xs) - 1)), int(max(0, min(ys) - 1))
                bx1, by1 = int(min(w, max(xs) + 2)), int(min(h, max(ys) + 2))
                if bx1 - bx0 < 2 or by1 - by0 < 2:
                    continue
                m = Image.new("L", (bx1 - bx0, by1 - by0), 0)
                ImageDraw.Draw(m).polygon([(p[0] - bx0, p[1] - by0) for p in tri], fill=255)
                piece = sprite.crop((bx0, by0, bx1, by1))
                a_ = np.minimum(np.asarray(piece)[..., 3], np.asarray(m))
                arr = np.asarray(piece).copy()
                arr[..., 3] = a_
                if not a_.any():
                    continue
                out.append((Image.fromarray(arr, "RGBA"), (bx0 + bx1) / 2 - w / 2, (by0 + by1) / 2 - h / 2))
    return out


@effect("magnetic-assembly", 23, "Magnetic Assembly", text="AI WORKFLOW",
        opts={"icon": "icon in the tile (default play)", "x": "centre 0-1 across", "y": "centre 0-1 down", "color": "accent colour"})
def magnetic_assembly(fx):
    """Pieces fly in and snap together into a logo or icon."""
    S = fx.S
    col = fx.color("color", "#baff72")
    size = int(340 * S)
    st = fx.state
    if "tile" not in st:
        im, pad = _grad_card(size, size, int(70 * S), (58, 58, 92, 255), (17, 17, 28, 255), col + (230,), 5 * S, 0)
        c = size / 2
        r = size * 0.27
        ImageDraw.Draw(im).ellipse((c - r, c - r, c + r, c + r), fill=col)
        kind = str(fx.opt("icon", "play"))
        _glyph(im, kind, (c + (6 * S if kind == "play" else 0), c), r * 1.15, INK)
        st["tile"] = im
        rng = np.random.default_rng(11)
        st["shards"] = []
        for piece, dx, dy in _shards(im, 4, rng):
            # come in from the sides and below, never from above (the face is up there)
            ang = math.atan2(dy, dx) + rng.uniform(-0.9, 0.9)
            ang = math.radians(clamp(math.degrees(ang) % 360 if math.degrees(ang) % 360 < 270 else math.degrees(ang) % 360 - 360, -15, 195))
            dist = rng.uniform(420, 760) * S
            st["shards"].append((piece, dx, dy, dist * math.cos(ang), dist * math.sin(ang),
                                 rng.uniform(-220, 220), rng.uniform(0, 0.32)))
    if fx.opt("x") is not None:
        cx = fx.opt("x", 0.5, float) * fx.W
    else:
        cx = clamp(fx.face_center[0], size / 2 + 60 * S, fx.W - size / 2 - 60 * S)
    cy = fx.opt("y", 0, float) * fx.H if fx.opt("y") is not None else min(D.below_face(fx, 0.3) + size / 2, fx.H * 0.72)
    L = fx.layer()
    fly = 0.55
    done = 0.32 + fly
    out = 1 - fx.outro(0.45)        # 0 -> 1 during the exit
    if fx.t < done or out > 0:
        for piece, dx, dy, ox, oy, rot, dl in st["shards"]:
            if out > 0:
                e = ease_in_out(out) * 0.9
                op = 1 - out
            else:
                u = clamp((fx.t - dl) / fly)
                e = 1 - u ** 2.6          # accelerates into place like a magnet
                op = clamp(fx.t / 0.2) * (0.55 + 0.45 * u)
            px, py = cx + dx + ox * e, cy + dy + oy * e
            fxx, fyy, fww, fhh = fx.face
            if fxx - 30 * S < px < fxx + fww + 30 * S and py < fyy + fhh * 1.1:
                op *= clamp((py - fyy - fhh * 0.85) / (fhh * 0.25))
            D.paste(L, piece, (px, py), opacity=op, rotate=rot * e)
    else:
        f = clamp((fx.t - done) / 0.5)
        sc = 1 + 0.09 * math.sin(math.pi * f) * (1 - f)
        D.paste(L, st["tile"], (cx, cy), scale=sc)
        if f < 1:
            d = ImageDraw.Draw(L)
            rr = size * (0.55 + 0.6 * ease_out(f))
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=D._rgba(col, 1 - f), width=int(6 * S * (1 - f) + 1))
            fl = Image.new("RGBA", L.size, (0, 0, 0, 0))
            D.rounded(fl, (cx - size / 2 * sc, cy - size / 2 * sc, cx + size / 2 * sc, cy + size / 2 * sc), 70 * S, WHITE, None, 0, 0.7 * (1 - f) ** 2)
            L.alpha_composite(fl)
    lp = ease_out((fx.t - done - 0.15) / 0.35) * (1 - out)
    if lp > 0 and fx.text:
        D.pill(L, fx.text, (cx, cy + size / 2 + 70 * S + 20 * S * (1 - lp)), 38 * S, INK, col, "sans-black",
               opacity=lp, outline=col + (120,))
    fx.over(_glow(L, 14 * S, 0.55))


# --------------------------------------------------------------------------
# 024 Glass Panels
# --------------------------------------------------------------------------

@effect("glass-panels", 24, "Glass Panels", text="WEEKLY REACH|+212%|NEW LEADS|3.4x",
        opts={"color": "chart colour"})
def glass_panels(fx):
    """Frosted glass charts float beside you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    ln = fx.lines("WEEKLY REACH|+212%|NEW LEADS|3.4x") + ["", "", "", ""]
    x0, x1, side = _free(fx)
    avail = x1 - x0
    pw = min(440 * S, avail * 0.94)
    ph = pw * 0.74
    vis = fx.outro(0.35)
    xc = (x0 + x1) / 2
    top = max(fx.H * 0.14, fx.face[1] - 40 * S)
    boxes = []
    for k in range(2):
        p = fx.stagger(k, 0.28, 0.55)
        bob = 9 * S * math.sin(fx.t * 1.3 + k * 1.7)
        bx = xc + (-1 if k == 0 else 1) * side * -18 * S
        by = top + k * (ph + 44 * S) + ph / 2 + bob + (1 - p) * 90 * S
        box = (bx - pw / 2, by - ph / 2, bx + pw / 2, by + ph / 2)
        boxes.append((box, p))
        if p > 0:
            D.glass(fx, box, int(34 * S), 22, (22, 22, 38, 105), (255, 255, 255, 120), p * vis)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    pad = 30 * S
    for k, (box, p) in enumerate(boxes):
        if p <= 0:
            continue
        a = p * vis
        bx0, by0, bx1, by1 = box
        D.text(L, ln[k * 2], (bx0 + pad, by0 + pad + 14 * S), 26 * S, "sans-bold", (235, 235, 245), "lm", opacity=a * 0.9, max_w=pw * 0.6)
        D.text(L, ln[k * 2 + 1], (bx0 + pad, by0 + pad + 64 * S), 60 * S, "sans-black", col, "lm", opacity=a, max_w=pw * 0.55)
        cb = (bx0 + pad, by0 + ph * 0.48, bx1 - pad, by1 - pad)
        if k == 0:
            hs = (.32, .48, .42, .64, .78, 1.0)
            n = len(hs)
            bw = (cb[2] - cb[0]) / n
            for i, hh in enumerate(hs):
                g = ease_back(fx.stagger(i, 0.07, 0.45, 0.35))
                if g <= 0:
                    continue
                top_y = cb[3] - (cb[3] - cb[1]) * hh * g
                fill = col if i == n - 1 else (255, 255, 255, 150)
                D.rounded(L, (cb[0] + i * bw + bw * 0.16, top_y, cb[0] + (i + 1) * bw - bw * 0.16, cb[3]), 8 * S, fill, None, 0, a)
        else:
            ys = (.85, .7, .76, .5, .56, .3, .1)
            pts = [(cb[0] + (cb[2] - cb[0]) * i / (len(ys) - 1), cb[1] + (cb[3] - cb[1]) * v) for i, v in enumerate(ys)]
            for gy in (0.0, 0.5, 1.0):
                yy = cb[1] + (cb[3] - cb[1]) * gy
                d.line([(cb[0], yy), (cb[2], yy)], fill=D._rgba((255, 255, 255, 50), a), width=max(1, int(2 * S)))
            g = ease_in_out(fx.stagger(0, 0, 0.9, 0.55))
            end = D.polyline(L, pts, col, 7 * S, g, a)
            if end and g > 0:
                r = 12 * S
                d.ellipse((end[0] - r, end[1] - r, end[0] + r, end[1] + r), fill=D._rgba(WHITE, a), outline=D._rgba(col, a), width=int(4 * S))
            # donut in the corner
            dcx, dcy, dr = bx1 - pad - 52 * S, by0 + pad + 46 * S, 44 * S
            D.arc(L, (dcx, dcy), dr, 0, 360, (255, 255, 255, 50), 13 * S, a)
            D.arc(L, (dcx, dcy), dr, -90, -90 + 270 * ease_out(fx.stagger(0, 0, 0.8, 0.6)), col, 13 * S, a)
    fx.over(_glow(L, 8 * S, 0.35))


# --------------------------------------------------------------------------
# 025 Bento Expand
# --------------------------------------------------------------------------

@effect("bento-expand", 25, "Bento Expand", text="Reels|Carousels|Scripts|Podcasts|Community|Calendar",
        opts={"x": "hand position 0-1 across (where tiles grow from)", "y": "hand position 0-1 down", "color": "accent colour"})
def bento_expand(fx):
    """A bento grid of tiles expands from your hand."""
    S = fx.S
    col = fx.color("color", "#baff72")
    labels = (fx.lines("Reels|Carousels|Scripts|Podcasts|Community|Calendar") + [""] * 6)[:6]
    x0, x1, side = _free(fx, 70)
    gw = min(560 * S, x1 - x0)
    gap = 18 * S
    unit = (gw - gap) / 2
    rh = min(unit * 0.72, 190 * S)
    gx = x0 if side < 0 else x1 - gw
    if side < 0:
        gx = max(x0, x1 - gw)
    gy = clamp(fx.face[1] - 30 * S, fx.H * 0.1, fx.H * 0.82 - 4 * rh - 3 * gap)
    layout = [(0, 0, 2, 1, "video"), (0, 1, 1, 1, "image"), (1, 1, 1, 1, "lines"),
              (0, 2, 2, 1, "wave"), (0, 3, 1, 1, "user"), (1, 3, 1, 1, "calendar")]
    st = fx.state
    key = (int(gw), int(rh))
    if st.get("key") != key:
        st["key"] = key
        sprites = []
        for i, (c, r, cs, rs, kind) in enumerate(layout):
            tw, th = unit * cs + gap * (cs - 1), rh * rs + gap * (rs - 1)
            hero = i == 0
            top, bot = ((col[0], col[1], col[2], 250), (int(col[0] * .8), int(col[1] * .8), int(col[2] * .8), 250)) if hero else ((50, 50, 76, 240), (22, 22, 36, 240))
            im, pad = _grad_card(tw, th, int(28 * S), top, bot, None if hero else (255, 255, 255, 55), 2 * S, int(16 * S))
            fg = INK if hero else (col if i in (1, 3, 5) else WHITE)
            gs = min(th * 0.42, 74 * S)
            _glyph(im, kind, (pad + 28 * S + gs / 2, pad + 26 * S + gs / 2), gs, fg)
            if labels[i]:
                D.text(im, labels[i], (pad + 26 * S, pad + th - 34 * S), 32 * S, "sans-bold", fg, "lm", max_w=tw - 50 * S)
            if hero:
                D.pill(im, "NEW", (pad + tw - 26 * S, pad + 50 * S), 24 * S, INK, col, "sans-black", anchor="rm")
            sprites.append((im, tw, th))
        st["sprites"] = sprites
    if fx.opt("x") is not None:
        ox, oy = fx.opt("x", 0.5, float) * fx.W, fx.opt("y", 0.7, float) * fx.H
    else:
        ox = gx + gw if side < 0 else gx
        oy = gy + 4 * rh + 3 * gap + 40 * S
    out = 1 - fx.outro(0.4)
    L = fx.layer()
    n = len(layout)
    for i, (c, r, cs, rs, kind) in enumerate(layout):
        im, tw, th = st["sprites"][i]
        tx = gx + c * (unit + gap) + tw / 2
        ty = gy + r * (rh + gap) + th / 2
        p = ease_back(fx.stagger(i, 0.08, 0.5, 0.05), 1.2)
        if out > 0:
            p = min(p, 1 - ease_in_out(clamp(out * 1.6 - (n - 1 - i) * 0.08)))
        if p <= 0.01:
            continue
        x = lerp(ox, tx, p)
        y = lerp(oy, ty, p)
        D.paste(L, im, (x, y), opacity=clamp(p * 2), scale=clamp(lerp(0.12, 1.0, p), 0.05, 1.15))
    fx.over(L)


@effect("dotted-explainer", 26, "Dotted Explainer", text="Your offer",
        opts={"x": "point to explain, 0-1 across (default: beside the face)", "y": "0-1 down", "color": "line colour"})
def dotted_explainer(fx):
    """Dotted lines point to labels like "Voice" and "Style"."""
    labels = fx.lines("Your offer")
    col = fx.color("color", "#baff72")
    L = fx.layer()
    fx_, fy_, fw, fh = fx.face
    vis = fx.outro(0.3)
    anchors = []
    for k, lab in enumerate(labels[:3]):
        if fx.opt("x") is not None and k == 0:
            px, py = fx.opt("x", 0.5) * fx.W, fx.opt("y", 0.6) * fx.H
        else:
            side = -1 if k % 2 else 1
            px = fx_ + fw / 2 + side * fw * 0.75
            py = fy_ + fh * (1.25 + 0.45 * k)
        anchors.append((px, py, lab))
    for k, (px, py, lab) in enumerate(anchors):
        p = fx.stagger(k, 0.3, 0.45)
        side = 1 if px > fx.W / 2 else -1
        if k % 2:
            side = -side
        lx = clamp(px + side * 230 * fx.S, 200 * fx.S, fx.W - 200 * fx.S)
        ly = py + (140 if k == 0 else -60) * fx.S
        r = 11 * fx.S * ease_back(p)
        D.ImageDraw.Draw(L).ellipse((px - r, py - r, px + r, py + r), fill=D._rgba(col, vis))
        D.dotted_line(L, (px, py), (lx, ly), col, 7 * fx.S, 7 * fx.S, 11 * fx.S, ease_out(p * 1.3), vis)
        tp = fx.stagger(k, 0.3, 0.35, 0.25)
        if tp > 0:
            size = 46 * fx.S
            tw, _ = D.text_size(lab, "sans-bold", size)
            box = (lx - tw / 2 - 28 * fx.S, ly - 40 * fx.S, lx + tw / 2 + 28 * fx.S, ly + 40 * fx.S)
            D.rounded(L, box, 22 * fx.S, (17, 17, 28, 235), col, 3 * fx.S, tp * vis, shadow=14 * fx.S)
            D.text(L, lab, (lx, ly + 2 * fx.S), size, "sans-bold", col, opacity=tp * vis)
    fx.over(L)


# --------------------------------------------------------------------------
# 027 Radial Menu
# --------------------------------------------------------------------------

def _wedge(r0, r1, a0, a1, cx, cy, steps=14):
    pts = []
    for k in range(steps + 1):
        a = math.radians(a0 + (a1 - a0) * k / steps)
        pts.append((cx + r1 * math.cos(a), cy + r1 * math.sin(a)))
    for k in range(steps, -1, -1):
        a = math.radians(a0 + (a1 - a0) * k / steps)
        pts.append((cx + r0 * math.cos(a), cy + r0 * math.sin(a)))
    return pts


@effect("radial-menu", 27, "Radial Menu", text="",
        opts={"icons": "segment icons joined with | (default camera|image|music|sliders|text|layers|video|mic)",
              "x": "centre 0-1 across", "y": "centre 0-1 down", "color": "accent colour"})
def radial_menu(fx):
    """A circular menu of tools opens around your hands."""
    S = fx.S
    col = fx.color("color", "#baff72")
    kinds = [k.strip() for k in str(fx.opt("icons", "camera|image|music|sliders|text|layers|video|mic")).split("|") if k.strip()][:10]
    n = max(3, len(kinds))
    R1, R0 = 240 * S, 118 * S
    if fx.opt("x") is not None:
        cx = fx.opt("x", 0.5, float) * fx.W
    else:
        cx = clamp(fx.face_center[0], R1 + 50 * S, fx.W - R1 - 50 * S)
    x, y, w, h = fx.face
    cy = fx.opt("y", 0, float) * fx.H if fx.opt("y") is not None else clamp(y + h + R1 + 120 * S, 0, fx.H * 0.84 - R1)
    vis = fx.outro(0.35)
    out = 1 - vis
    # draw at 2x in a local sprite for clean edges, then scale down
    k2 = 2
    side = int((R1 + 70 * S) * 2 * k2)
    spr = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    d = ImageDraw.Draw(spr)
    c = side / 2
    open_ = ease_out(fx.t / 0.6)
    turn = (1 - open_) * -70 + out * 40
    active = int((fx.t - 0.9) / 0.55) % n if fx.t > 0.9 else -1
    span = 360 / n
    for k in range(n):
        p = fx.stagger(k, 0.05, 0.4, 0.12)
        if out > 0:
            p = min(p, 1 - ease_in_out(clamp(out * 1.4)))
        if p <= 0.01:
            continue
        g = ease_back(p, 1.4)
        a0 = -90 - span / 2 + k * span + 2.2 + turn
        a1 = a0 + span - 4.4
        r0 = R0 * k2 * lerp(0.6, 1, g)
        r1 = R1 * k2 * lerp(0.6, 1, g)
        on = k == active
        fill = D._rgba(col, 0.95 * p) if on else D._rgba((24, 24, 40, 225), p)
        d.polygon(_wedge(r0, r1, a0, a1, c, c), fill=fill, outline=D._rgba(col, (0.9 if on else 0.55) * p), width=int(3 * S * k2))
        am = math.radians((a0 + a1) / 2)
        rm = (r0 + r1) / 2
        _glyph(spr, kinds[k % len(kinds)], (c + rm * math.cos(am), c + rm * math.sin(am)), 66 * S * k2 * g, INK if on else WHITE, p)
    # centre button and outer ring
    cp = ease_back(fx.intro(0.4)) * (1 - ease_in_out(clamp(out * 1.2)))
    if cp > 0.01:
        rc = 88 * S * k2 * cp
        pulse = 1 + 0.04 * math.sin(fx.t * 6)
        d.ellipse((c - rc * 1.25 * pulse, c - rc * 1.25 * pulse, c + rc * 1.25 * pulse, c + rc * 1.25 * pulse), outline=D._rgba(col, 0.5 * cp), width=int(3 * S * k2))
        d.ellipse((c - rc, c - rc, c + rc, c + rc), fill=D._rgba(col, cp))
        D.icon(spr, "play", (c + 8 * S * k2 * cp, c), rc * 1.05, INK, cp)
    ring = ease_in_out(fx.t / 0.8) * vis
    if ring > 0.01:
        rr = (R1 + 26 * S) * k2
        d.arc((c - rr, c - rr, c + rr, c + rr), -90 + turn, -90 + turn + 360 * ring, fill=D._rgba(col, 0.75 * vis), width=int(4 * S * k2))
        for k in range(48):
            if k / 48 > ring:
                break
            a = math.radians(-90 + turn + k * 7.5)
            r_a, r_b = rr + 12 * S * k2, rr + (24 if k % 6 == 0 else 18) * S * k2
            d.line([(c + r_a * math.cos(a), c + r_a * math.sin(a)), (c + r_b * math.cos(a), c + r_b * math.sin(a))],
                   fill=D._rgba(col, 0.5 * vis), width=int(2 * S * k2))
    spr = spr.resize((side // k2, side // k2), Image.LANCZOS)
    L = fx.layer()
    D.paste(L, spr, (cx, cy))
    fx.over(_glow(L, 16 * S, 0.7))


# --------------------------------------------------------------------------
# 028 Sticky Notes
# --------------------------------------------------------------------------

def _note_sprite(ns, col, kind, label, S):
    pad = int(26 * S)
    im = Image.new("RGBA", (int(ns) + pad * 2, int(ns) + pad * 2), (0, 0, 0, 0))
    D.drop_shadow(im, (pad, pad, pad + ns, pad + ns), int(4 * S), int(14 * S), offset=(int(6 * S), int(12 * S)), color=(0, 0, 0, 140))
    g = np.linspace(0, 1, int(ns), dtype=np.float32)[:, None, None]
    c0 = np.array([min(255, v * 1.06 + 10) for v in col], np.float32)
    c1 = np.array([v * 0.9 for v in col], np.float32)
    rgb = np.repeat(c0 * (1 - g) + c1 * g, int(ns), 1)
    sq = Image.fromarray(np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.float32)], 2).astype(np.uint8), "RGBA")
    m = Image.new("L", sq.size, 0)
    f = ns * 0.16
    ImageDraw.Draw(m).polygon([(0, 0), (ns, 0), (ns, ns - f), (ns - f, ns), (0, ns)], fill=255)
    im.paste(sq, (pad, pad), m)
    dk = tuple(int(v * 0.72) for v in col)
    ImageDraw.Draw(im).polygon([(pad + ns, pad + ns - f), (pad + ns - f, pad + ns), (pad + ns - f, pad + ns - f)], fill=dk + (255,))
    _glyph(im, kind, (pad + ns / 2, pad + ns * 0.36), ns * 0.32, INK)
    D.text(im, label, (pad + ns / 2, pad + ns * 0.74), 44 * S, "marker", INK, max_w=ns * 0.84)
    return im


@effect("sticky-notes", 28, "Sticky Notes", text="Hook|Story|Value|CTA",
        opts={"icons": "icon per note joined with | (default bolt|chat|target|bell)", "color": "note colour"})
def sticky_notes(fx):
    """Sticky notes with icons pin themselves around you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    labels = fx.lines("Hook|Story|Value|CTA")[:6]
    kinds = (str(fx.opt("icons", "bolt|chat|target|bell|rocket|star")).split("|") + ["bolt", "chat", "target", "bell", "rocket", "star"])[:len(labels)]
    n = len(labels)
    x0, x1, side = _free(fx)
    avail = x1 - x0
    ns = int(min(250 * S, max(150 * S, avail * 0.42)))
    st = fx.state
    if "notes" not in st:
        st["notes"] = [_note_sprite(ns, col, kinds[i].strip(), labels[i], S) for i in range(n)]
    x, y, w, h = fx.face
    slots = []
    if avail >= ns * 1.9:
        cols = [(x0 + avail * 0.27, -5), (x0 + avail * 0.73, 6)]
        if side > 0:
            cols = cols[::-1]
        for i in range(n):
            cxs, rot = cols[i % 2]
            slots.append((cxs, fx.H * 0.08 + ns * 0.6 + (i // 2) * ns * 1.32 + (ns * 0.55 if i % 2 else 0), rot + (i // 2) * 3))
    elif avail >= ns * 1.05:
        for i in range(n):
            slots.append(((x0 + x1) / 2, fx.H * 0.16 + i * ns * 1.08, (-5, 5)[i % 2]))
    else:
        by = D.below_face(fx, 0.25) + ns / 2
        for i in range(n):
            slots.append((fx.W / 2 + (i % 2 - 0.5) * ns * 1.2 + (i // 2) * 20 * S, by + (i // 2) * ns * 1.1, (-6, 6)[i % 2]))
    out = 1 - fx.outro(0.45)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    for i in range(n):
        sx, sy, rot0 = slots[i]
        t0 = 0.05 + i * 0.28
        p = clamp((fx.t - t0) / 0.3)
        if p <= 0:
            continue
        e = ease_out(p)
        q = clamp((fx.t - t0 - 0.3) / 0.25)
        sc = lerp(1.7, 1.0, e) * (1 - 0.06 * math.sin(math.pi * q))
        rot = rot0 + (1 - e) * (24 if i % 2 else -24) + 1.2 * math.sin(fx.t * 2.1 + i)
        o = clamp(out * 1.5 - i * 0.12) if out > 0 else 0
        dy = (o ** 2) * 260 * S
        rot += o * (18 if i % 2 else -18)
        op = clamp(p * 3) * (1 - o)
        D.paste(L, st["notes"][i], (sx, sy + dy), opacity=op, scale=sc, rotate=rot)
        if q > 0:
            pr = 15 * S * ease_back(q, 2.2)
            px, py = sx + math.sin(math.radians(rot)) * ns * -0.42, sy + dy - math.cos(math.radians(rot)) * ns * 0.42
            d.ellipse((px - pr + 3 * S, py - pr + 5 * S, px + pr + 3 * S, py + pr + 5 * S), fill=D._rgba((0, 0, 0, 90), op))
            d.ellipse((px - pr, py - pr, px + pr, py + pr), fill=D._rgba((235, 64, 64), op))
            d.ellipse((px - pr * 0.45, py - pr * 0.6, px - pr * 0.05, py - pr * 0.2), fill=D._rgba((255, 255, 255, 200), op))
    fx.over(L)


# --------------------------------------------------------------------------
# 029 Spring Stack
# --------------------------------------------------------------------------

@effect("spring-stack", 29, "Spring Stack", text="Script|Shoot|Edit|Post",
        opts={"icons": "icon per card joined with | (default lines|camera|layers|play)", "x": "centre 0-1 across", "color": "top card colour"})
def spring_stack(fx):
    """Cards stack up with a springy bounce."""
    S = fx.S
    col = fx.color("color", "#baff72")
    labels = fx.lines("Script|Shoot|Edit|Post")[:6]
    n = len(labels)
    kinds = (str(fx.opt("icons", "lines|camera|layers|play")).split("|") + ["bolt", "star"] * 3)[:n]
    w, h = 500 * S, 112 * S
    step = h + 16 * S
    st = fx.state
    if "cards" not in st:
        cards = []
        for i, lab in enumerate(labels):
            hero = i == n - 1
            top, bot = ((col[0], col[1], col[2], 255), (int(col[0] * .8), int(col[1] * .8), int(col[2] * .8), 255)) if hero else ((56, 56, 84, 250), (24, 24, 38, 250))
            im, pad = _grad_card(w, h, int(30 * S), top, bot, None if hero else (255, 255, 255, 60), 2 * S, int(18 * S))
            fg = INK if hero else WHITE
            bc = INK if hero else col
            r = h * 0.32
            ImageDraw.Draw(im).ellipse((pad + 30 * S, pad + h / 2 - r, pad + 30 * S + 2 * r, pad + h / 2 + r), fill=bc + (255,))
            _glyph(im, kinds[i].strip(), (pad + 30 * S + r + (3 * S if kinds[i].strip() == "play" else 0), pad + h / 2), r * 1.1, col if hero else INK)
            D.text(im, lab, (pad + 60 * S + 2 * r, pad + h / 2 + 2 * S), 52 * S, "sans-black", fg, "lm", max_w=w - 200 * S)
            D.text(im, f"0{i + 1}", (pad + w - 36 * S, pad + h / 2), 28 * S, "mono", (17, 17, 28, 150) if hero else col, "rm")
            cards.append(im)
        st["cards"] = cards
    if fx.opt("x") is not None:
        cx = fx.opt("x", 0.5, float) * fx.W
    else:
        cx = clamp(fx.face_center[0], w / 2 + 50 * S, fx.W - w / 2 - 50 * S)
    top_c = D.below_face(fx, 0.3) + h / 2
    base = min(top_c + (n - 1) * step, fx.H * 0.84 - h / 2)
    times = [0.05 + i * 0.36 for i in range(n)]
    out = 1 - fx.outro(0.4)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    for i in range(n):
        u = (fx.t - times[i]) / 0.75
        if u <= 0:
            continue
        ty = base - i * step
        y = ty + (1 - spring(u, 0.4, 2.6)) * 560 * S
        # cards below dip when a new one lands on them
        for m in range(i + 1, n):
            x_ = fx.t - times[m] - 0.12
            if 0 < x_ < 0.28:
                y += 12 * S * math.sin(math.pi * x_ / 0.28) * (0.75 ** (m - i - 1))
        o = clamp(out * 1.6 - (n - 1 - i) * 0.15) if out > 0 else 0
        xo = ease_in_out(o) * 260 * S * (1 if i % 2 else -1)
        op = clamp(u * 4) * (1 - o)
        D.paste(L, st["cards"][i], (cx + xo, y), opacity=op, rotate=o * (8 if i % 2 else -8))
        lx = fx.t - times[i] - 0.12
        if 0 < lx < 0.4 and out == 0:
            a = 1 - lx / 0.4
            for sgn in (-1, 1):
                for j in range(2):
                    rr = (40 + j * 26 + lx * 90) * S
                    ex = cx + sgn * (w / 2 + 6 * S)
                    a0 = -40 if sgn > 0 else 140
                    d.arc((ex - rr, y - rr, ex + rr, y + rr), a0, a0 + 80, fill=D._rgba(col, a * 0.9), width=int(5 * S))
    fx.over(L)


# --------------------------------------------------------------------------
# 030 Infinite Canvas
# --------------------------------------------------------------------------

def _qbez(p0, p1, p2, n=24):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in (k / n for k in range(n + 1))]


@effect("infinite-canvas", 30, "Infinite Canvas", text="Your Brand|Content|Community|Ads|SEO|Email|Collabs",
        opts={"icons": "icon per idea joined with | (default video|chat|chart|search|mail|user)", "color": "accent colour"}, mask=True)
def infinite_canvas(fx):
    """A mind-map board of linked ideas spreads behind you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    labels = fx.lines("Your Brand|Content|Community|Ads|SEO|Email|Collabs")
    hub, kids = labels[0], labels[1:7]
    kinds = (str(fx.opt("icons", "video|chat|chart|search|mail|user")).split("|") + ["star"] * 6)[:len(kids)]
    x0, x1, side = _free(fx)
    vis = fx.outro(0.4)
    a_in = ease_out(fx.t / 0.6)
    st = fx.state
    # the board: darkened background with a drifting dot grid
    g = int(46 * S)
    if "grid" not in st:
        gi = Image.new("RGBA", (fx.W + g, fx.H + g), (0, 0, 0, 0))
        dd = ImageDraw.Draw(gi)
        r = 2.4 * S
        for yy in range(0, fx.H + g, g):
            for xx in range(0, fx.W + g, g):
                dd.ellipse((xx - r, yy - r, xx + r, yy + r), fill=(255, 255, 255, 60))
        st["grid"] = gi
    off = int(fx.t * 18 * S) % g
    L = Image.new("RGBA", (fx.W, fx.H), (12, 12, 22, int(150 * a_in * vis)))
    L.alpha_composite(st["grid"].crop((off, off // 2, off + fx.W, off // 2 + fx.H)))
    if a_in * vis < 1:
        a = np.asarray(L).copy()
        a[..., 3] = (a[..., 3] * (a_in * vis)).astype(np.uint8)
        L = Image.fromarray(a, "RGBA")
    # mind map, zooming out as it spreads
    z = lerp(1.3, 1.0, ease_out(fx.t / 1.4)) * (1 + 0.012 * fx.t)
    avail = x1 - x0
    fxx, fyy, fww, fhh = fx.face

    def at(u, v):      # u: 0 = outer frame edge, 1 = next to the speaker
        return (x0 + avail * u if side < 0 else x1 - avail * u), fx.H * v

    hx, hy = at(0.5, 0.36)
    spots = [at(0.25, 0.17), (fxx + fww / 2, max(fx.H * 0.075, fyy - fhh * 0.55)), at(0.74, 0.25),
             at(0.24, 0.52), at(0.76, 0.47), at(0.42, 0.62)]
    far = [(fx.W - 40 * S if side < 0 else 40 * S, fx.H * 0.31), at(-0.02, 0.07), at(0.02, 0.74), at(1.25, 0.6)]
    G = Image.new("RGBA", (fx.W, fx.H), (0, 0, 0, 0))
    d = ImageDraw.Draw(G)
    nodes = []
    for i, lab in enumerate(kids):
        sx_, sy_ = spots[i % len(spots)]
        nx, ny = hx + (sx_ - hx) * z, hy + (sy_ - hy) * z
        nw = D.text_size(lab, "sans-bold", 34 * S)[0] + 100 * S
        nx = clamp(nx, nw / 2 + 24 * S, fx.W - nw / 2 - 24 * S)
        nodes.append((nx, ny, nw, lab, kinds[i].strip()))
    # far-away cards imply the board keeps going past the frame and behind you
    for j, (sx, sy) in enumerate(far):
        src = nodes[[0, 1, 3, 4][j] % len(nodes)] if nodes else (hx, hy)
        sx, sy = hx + (sx - hx) * z, hy + (sy - hy) * z
        pp = fx.stagger(j, 0.15, 0.6, 0.9)
        if pp > 0:
            D.polyline(G, _qbez(src[:2], ((src[0] + sx) / 2 + 40 * S, (src[1] + sy) / 2), (sx, sy)), col, 2.5 * S, pp, 0.35 * vis)
            D.rounded(G, (sx - 70 * S, sy - 40 * S, sx + 70 * S, sy + 40 * S), 16 * S, (30, 30, 48, 220), (255, 255, 255, 60), 2 * S, pp * vis)
            for k_ in range(3):
                D.rounded(G, (sx - 46 * S, sy - 20 * S + k_ * 16 * S, sx + (46 - 30 * (k_ == 2)) * S, sy - 12 * S + k_ * 16 * S), 4 * S, (255, 255, 255, 90), None, 0, pp * vis)
    for i, (nx, ny, nw, lab, kind) in enumerate(nodes):
        lp = ease_in_out(fx.stagger(i, 0.12, 0.5, 0.3))
        if lp <= 0:
            continue
        mid = ((hx + nx) / 2 + (ny - hy) * 0.18, (hy + ny) / 2 - (nx - hx) * 0.18)
        D.polyline(G, _qbez((hx, hy), mid, (nx, ny)), col, 4.5 * S, lp, 0.85 * vis)
    G = _glow(G, 6 * S, 0.6)
    for i, (nx, ny, nw, lab, kind) in enumerate(nodes):
        np_ = ease_back(fx.stagger(i, 0.12, 0.4, 0.65))
        if np_ <= 0.01:
            continue
        hh = 78 * S * np_
        ww = nw * np_
        D.rounded(G, (nx - ww / 2, ny - hh / 2, nx + ww / 2, ny + hh / 2), 22 * S * np_, (22, 22, 36, 240), col + (170,), 3 * S, vis, shadow=12 * S)
        if np_ > 0.6:
            a = clamp((np_ - 0.6) / 0.4) * vis
            _glyph(G, kind, (nx - ww / 2 + 40 * S, ny), 34 * S, col, a)
            D.text(G, lab, (nx - ww / 2 + 70 * S, ny + 1 * S), 34 * S, "sans-bold", WHITE, "lm", opacity=a)
    hp = ease_back(fx.intro(0.45, 0.1))
    if hp > 0.01:
        hw = (D.text_size(hub, "sans-black", 44 * S)[0] + 70 * S) * hp
        hh = 100 * S * hp
        D.rounded(G, (hx - hw / 2, hy - hh / 2, hx + hw / 2, hy + hh / 2), 30 * S * hp, col, None, 0, vis, shadow=20 * S)
        if hp > 0.5:
            D.text(G, hub, (hx, hy + 2 * S), 44 * S * hp, "sans-black", INK, opacity=vis)
    L.alpha_composite(G)
    fx.behind(L)
