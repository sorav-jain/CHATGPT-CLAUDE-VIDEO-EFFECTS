"""061-070 Transitions.

There is only one clip, so every transition runs over its window like this:
the first half carries the current footage away (to a colour title card, or
to a picture given with the `image` option) and the second half brings the
footage back as the "next shot", framed a little closer and easing back to
normal by the end so the cut back to the untouched video is invisible.

Shared options: `image` (picture for the middle card), `bg` (card colour),
`color` (accent), `speed` (seconds each half of the move takes, default 0.8),
`zoom` (how much closer the returning shot starts, default 1.12; 1 = off).
"""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import draw as D
from ..core import clamp, ease_back, ease_in, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401

INK = (17, 17, 28)
LIME = (186, 255, 114)
WHITE = (255, 255, 255)

CARD_OPTS = {
    "image": "picture shown mid-transition instead of the title card",
    "bg": "card colour (default ink #11111c)",
    "color": "accent colour (default lime)",
    "speed": "seconds for each half of the move (default 0.8)",
    "zoom": "how much closer the returning shot starts (default 1.12, 1 = off)",
}


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def _u(fx):
    """Transition position: 0 -> 1 covers the footage, 1 -> 2 reveals it again."""
    d = min(fx.dur / 2, max(0.15, fx.opt("speed", 0.8)))
    if fx.t < fx.dur / 2:
        return clamp(fx.t / d)
    return 2.0 - clamp(fx.left / d)


def _cover_fit(im, W, H):
    s = max(W / im.width, H / im.height)
    im = im.resize((max(W, int(im.width * s + 0.5)), max(H, int(im.height * s + 0.5))), Image.LANCZOS)
    x0, y0 = (im.width - W) // 2, (im.height - H) // 2
    return np.asarray(im.crop((x0, y0, x0 + W, y0 + H)).convert("RGB")).copy()


def _bg(fx):
    """The card background without text (cached)."""
    if "bg_img" in fx.state:
        return fx.state["bg_img"]
    W, H, S = fx.W, fx.H, fx.S
    img = None
    path = fx.opt("image")
    if path:
        try:
            img = _cover_fit(Image.open(os.path.expanduser(str(path))), W, H)
        except Exception:
            img = None
    fx.state["is_image"] = img is not None
    if img is None:
        bg = np.array(fx.color("bg", "#11111c"), np.float32)
        col = np.array(fx.color("color", "#baff72"), np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W * 0.5) / W) ** 2 + ((yy - H * 0.4) / W) ** 2)
        glow = np.exp(-(r / 0.42) ** 2)[..., None]
        vig = (1 - 0.45 * np.clip(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2 * 1.6, 0, 1))[..., None]
        f = bg * vig + col * glow * 0.16
        # faint diagonal pinstripes
        stripe = ((xx + yy) // max(2, int(26 * S)) % 2 == 0)[..., None] * 3.0
        img = np.clip(f + stripe, 0, 255).astype(np.uint8)
    fx.state["bg_img"] = img
    return img


def _card(fx, default="NEXT UP|Part 2"):
    """Full-frame title card (or the `image` option), RGB uint8, cached."""
    if "card" in fx.state:
        return fx.state["card"]
    base = _bg(fx)
    if fx.state.get("is_image"):
        fx.state["card"] = base
        return base
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    L = Image.fromarray(base).convert("RGBA")
    lines = fx.lines(default)
    cy = H * 0.42
    if lines:
        size = D.fit_size(lines[0], "display", 200 * S, W * 0.84)
        D.text(L, lines[0], (W / 2, cy), size, "display", WHITE, shadow=int(14 * S))
        hh = D.text_size(lines[0], "display", size)[1]
        D.rounded(L, (W / 2 - 70 * S, cy + hh / 2 + 34 * S, W / 2 + 70 * S, cy + hh / 2 + 44 * S), 5 * S, col)
        if len(lines) > 1:
            D.text(L, lines[1], (W / 2, cy + hh / 2 + 110 * S), 54 * S, "sans-bold", col, max_w=W * 0.8)
    out = np.asarray(L.convert("RGB")).copy()
    fx.state["card"] = out
    return out


def _zoom_img(img, z, cx, cy, dx=0.0, dy=0.0):
    if abs(z - 1) < 1e-3 and not dx and not dy:
        return img
    H, W = img.shape[:2]
    A = cv2.getRotationMatrix2D((float(cx), float(cy)), 0, float(z))
    A[0, 2] += dx
    A[1, 2] += dy
    return cv2.warpAffine(img, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _shot_b(fx, k):
    """The returning footage: starts a little closer, eases back to normal at k = 1."""
    z = max(1.0, fx.opt("zoom", 1.12))
    zz = 1 + (z - 1) * (1 - ease_in_out(k))
    cx, cy = fx.face_center
    return _zoom_img(fx.frame, zz, cx, cy)


def _f32(m):
    return np.ascontiguousarray(m, dtype=np.float32)


def _mix(a, b, w):
    """Per-pixel a*(1-w) + b*w for uint8 images, w float32 (H, W) in 0..1. Fast (OpenCV)."""
    w = _f32(np.clip(w, 0, 1))
    return cv2.blendLinear(np.ascontiguousarray(a, np.uint8), np.ascontiguousarray(b, np.uint8), 1 - w, w)


def _over(fx, L, opacity=1.0, hide=None):
    a = np.asarray(L)
    al = a[..., 3]
    if not al.any() or opacity <= 0.003:
        return
    w = al.astype(np.float32) * (opacity / 255.0)
    if hide is not None:
        w *= (1 - hide)
    fx.frame = _mix(fx.frame, a[..., :3], w)


def _glow8(L, radius, strength=1.0, f=4):
    """Soft glow (uint8 RGB, premultiplied) of an RGBA image, worked out at 1/f size."""
    a = np.asarray(L)
    H, W = a.shape[:2]
    small = cv2.resize(a, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    al = np.ascontiguousarray(small[..., 3])
    pm = cv2.multiply(np.ascontiguousarray(small[..., :3]), cv2.merge([al, al, al]), scale=1 / 255.0)
    pm = cv2.GaussianBlur(pm, (0, 0), max(0.6, radius / f))
    g = cv2.resize(pm, (W, H), interpolation=cv2.INTER_LINEAR)
    if strength != 1.0:
        g = cv2.convertScaleAbs(g, alpha=strength)
    return g


def _screen(frame, light):
    """Screen-blend light (uint8 or float 0-255) onto a uint8 frame."""
    l8 = light if light.dtype == np.uint8 else cv2.convertScaleAbs(light)
    return cv2.bitwise_not(cv2.multiply(cv2.bitwise_not(frame), cv2.bitwise_not(l8), scale=1 / 255.0))


def _over_glow(fx, L, radius, strength=1.0):
    """Composite a layer with a soft additive glow."""
    fx.frame = _screen(fx.frame, _glow8(L, radius, strength))
    _over(fx, L)


def _blend(a, b, w):
    if w <= 0:
        return a
    if w >= 1:
        return b
    return cv2.addWeighted(a, 1 - w, b, w, 0)


def _value_noise(rng, h, w, scales=(4, 8, 16, 32), weights=(1, .5, .25, .125)):
    out = np.zeros((h, w), np.float32)
    for s, wt in zip(scales, weights):
        g = rng.random((s * h // max(h, w) + 2, s * w // max(h, w) + 2)).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * wt
    out -= out.min()
    return out / max(1e-6, out.max())


# --------------------------------------------------------------------------
# 061 Hand Swipe
# --------------------------------------------------------------------------

def _swoosh(fx, L, head_x, y, strength, direction, col):
    """A tapered glowing streak with an arrow head, trailing behind head_x."""
    S = fx.S
    n = 26
    length = fx.W * 0.62
    d = ImageDraw.Draw(L)
    pts = []
    for i in range(n + 1):
        f = i / n                         # 0 tail .. 1 head
        x = head_x + direction * length * (1 - f)
        yy = y + 70 * S * math.sin(math.pi * f) - 40 * S * f
        pts.append((x, yy, f))
    for i in range(n):
        x0, y0, f0 = pts[i]
        x1, y1, f1 = pts[i + 1]
        w = (4 + 30 * f1 ** 1.4) * S
        a = strength * f1 ** 0.8
        d.line([(x0, y0), (x1, y1)], fill=D._rgba(col, a), width=int(w))
        d.line([(x0, y0), (x1, y1)], fill=D._rgba(WHITE, a * 0.9), width=max(1, int(w * 0.35)))
    hx, hy, _ = pts[-1]
    s = 48 * S
    tip = (hx - direction * s * 0.9, hy)
    d.polygon([tip, (hx + direction * s * 0.3, hy - s * 0.75), (hx + direction * s * 0.3, hy + s * 0.75)], fill=D._rgba(col, strength))


@effect("hand-swipe", 61, "Hand Swipe", text="NEXT UP|Part 2",
        opts=dict(CARD_OPTS, direction="left or right: which way the scene is pushed (default left)",
                  y="height of the swoosh, 0-1 down (default hand height)"))
def hand_swipe(fx):
    """Your hand swipe pushes the next scene in."""
    u = _u(fx)
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    card = _card(fx, "NEXT UP|Part 2")
    if u <= 1:
        k = ease_in_out(u)
        a, b = fx.frame, card
    else:
        k = ease_in_out(u - 1)
        a, b = card, _shot_b(fx, u - 1)
    left = str(fx.opt("direction", "left")).lower() != "right"
    off = int(round(W * k))
    out = np.empty_like(a)
    if left:
        out[:, :W - off] = a[:, off:]
        out[:, W - off:] = b[:, :off]
        seam = W - off
    else:
        out[:, off:] = a[:, :W - off]
        out[:, :off] = b[:, W - off:]
        seam = off
    speed = math.sin(math.pi * k)
    kx = int(1 + 110 * S * speed)
    if kx > 2:
        out = cv2.blur(out, (kx, 1))
    fx.frame = out
    if speed > 0.04:
        L = fx.layer()
        y = fx.opt("y", None, float)
        y = y * H if y is not None else H * 0.66
        _swoosh(fx, L, seam + (-1 if left else 1) * 40 * S, y, min(1, speed * 1.6), 1 if left else -1, col)
        _over_glow(fx, L, 26 * S, 1.2)


# --------------------------------------------------------------------------
# 062 Paper Rip
# --------------------------------------------------------------------------

def _tear_masks(fx, seed, flip):
    """Masks for the two torn halves (with a white paper fringe), cached."""
    key = ("tear", seed, flip)
    if key in fx.state:
        return fx.state[key]
    W, H, S = fx.W, fx.H, fx.S
    rng = np.random.default_rng(seed)
    n = 60
    xs = np.linspace(-20 * S, W + 20 * S, n)
    y0, y1 = (H * 0.6, H * 0.4) if not flip else (H * 0.42, H * 0.6)
    base = y0 + (y1 - y0) * (xs / W)
    wob = np.cumsum(rng.normal(0, 9 * S, n))
    wob -= np.linspace(wob[0], wob[-1], n)
    jag = rng.uniform(-14, 14, n) * S
    ys = base + wob + jag
    fr1 = rng.uniform(5, 20, n) * S          # fringe on the top piece
    fr2 = rng.uniform(4, 14, n) * S          # fringe on the bottom piece

    def poly(yv, top):
        pts = list(zip(xs, yv))
        return pts + ([(W + 40 * S, -40 * S), (-40 * S, -40 * S)] if top else [(W + 40 * S, H + 40 * S), (-40 * S, H + 40 * S)])

    def m(pts):
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).polygon(pts, fill=255)
        return np.asarray(im, np.float32) / 255.0

    top_core = m(poly(ys, True))
    top_all = m(poly(ys + fr1, True))
    bot_core = 1 - m(poly(ys + 0.5, True))
    bot_all = 1 - m(poly(ys - fr2, True))
    # paper colour with fibre noise
    nz = _value_noise(rng, H // 4, W // 4, (32, 64), (1, .6))
    nz = cv2.resize(nz, (W, H))[..., None]
    paper = np.clip(np.array([246, 243, 236], np.float32) - 22 * nz, 0, 255)
    res = (top_core, top_all, bot_core, bot_all, paper, (xs, ys))
    fx.state[key] = res
    return res


def _rip(fx, img, under, c, seed, flip):
    W, H, S = fx.W, fx.H, fx.S
    top_core, top_all, bot_core, bot_all, paper, _ = _tear_masks(fx, seed, flip)
    key = ("tear8", seed, flip)
    if key not in fx.state:
        fx.state[key] = (np.clip(paper, 0, 255).astype(np.uint8), (top_all * 255).astype(np.uint8),
                         (bot_all * 255).astype(np.uint8))
    paper8, ta8, ba8 = fx.state[key]
    top = np.dstack([_mix(paper8, img, top_core), ta8])
    bot = np.dstack([_mix(paper8, img, bot_core), ba8])
    e = ease_in(c)
    gap = 26 * S * ease_out(c / 0.25)
    dist = H * 0.95 * e + gap
    out = under
    layers = []
    for piece, sgn in ((bot, 1), (top, -1)):
        rot = sgn * (-7 * e - 1.2 * ease_out(c / 0.25)) * (-1 if flip else 1)
        cx = W * (0.15 if sgn < 0 else 0.85)
        cy = H * 0.5
        A = cv2.getRotationMatrix2D((cx, cy), rot, 1.0)
        A[0, 2] += sgn * W * 0.08 * e * (-1 if flip else 1)
        A[1, 2] += sgn * dist
        layers.append(cv2.warpAffine(piece, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)))
    # soft shadow the pieces cast on what is underneath
    al = np.maximum(layers[0][..., 3], layers[1][..., 3])
    sm = cv2.resize(al, (W // 8, H // 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    sm = cv2.GaussianBlur(sm, (0, 0), 3)
    sm = cv2.resize(sm, (W, H))
    sh = np.roll(sm, int(14 * S), axis=0)
    out = _mix(out, np.zeros_like(out), 0.55 * sh)
    for lay in layers:
        out = _mix(out, lay[..., :3], lay[..., 3].astype(np.float32) / 255.0)
    return out


@effect("paper-rip", 62, "Paper Rip", text="THE TRUTH|What nobody tells you", opts=dict(CARD_OPTS))
def paper_rip(fx):
    """The frame tears like paper to reveal the next shot."""
    u = _u(fx)
    card = _card(fx, "THE TRUTH|What nobody tells you")
    if u <= 0:
        return
    if u < 1:
        fx.frame = _rip(fx, fx.frame, card, u, 11, False)
    elif u <= 1.0001:
        fx.frame = card.copy()
    elif u < 2:
        fx.frame = _rip(fx, card, _shot_b(fx, u - 1), u - 1, 23, True)
    if u < 2:
        # a quick shake when the paper starts to tear
        k = u % 1
        if k < 0.25:
            sh = 6 * fx.S * math.sin(k * 140) * (1 - k / 0.25)
            fx.frame = _zoom_img(fx.frame, 1.0, 0, 0, sh, sh * 0.5)


# --------------------------------------------------------------------------
# 063 Lens Dive
# --------------------------------------------------------------------------

def _radial_zoom(img, z, cx, cy, spread):
    """Zoom with a radial blur made from a few stacked scales."""
    if spread < 0.01:
        return _zoom_img(img, z, cx, cy)
    acc = np.zeros(img.shape, np.float32)
    n = 4
    for i in range(n):
        acc += _zoom_img(img, z * (1 + spread * i / (n - 1)), cx, cy)
    return (acc / n).astype(np.uint8)


def _lens_ring(fx, L, cx, cy, R, col, op, spin):
    S = fx.S
    if R < 8 * S or op <= 0.01:
        return
    d = ImageDraw.Draw(L)
    w = max(18 * S, R * 0.14)
    box = lambda r: (cx - r, cy - r, cx + r, cy + r)  # noqa: E731
    d.ellipse(box(R + w), outline=D._rgba((22, 24, 32), op), width=int(w * 1.05))
    d.ellipse(box(R + w * 0.55), outline=D._rgba((70, 74, 88), op), width=max(2, int(w * 0.12)))
    d.ellipse(box(R + w * 0.98), outline=D._rgba((120, 125, 140), op), width=max(2, int(w * 0.06)))
    d.ellipse(box(R + 2 * S), outline=D._rgba(WHITE, op * 0.85), width=max(2, int(4 * S)))
    # grip ridges
    for i in range(72):
        a = math.radians(i * 5 + spin * 0.3)
        r0, r1 = R + w * 0.62, R + w * 0.92
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))],
               fill=D._rgba((48, 52, 64), op), width=max(1, int(3 * S)))
    D.arc(L, (cx, cy), R + w * 0.3, spin, spin + 70, col, max(3, w * 0.16), op)
    D.arc(L, (cx, cy), R + w * 0.3, spin + 180, spin + 215, (120, 170, 255), max(3, w * 0.12), op * 0.9)
    D.arc(L, (cx, cy), max(2.0, R - w * 0.15), -spin * 1.3 + 40, -spin * 1.3 + 75, WHITE, max(2, w * 0.06), op * 0.7)


@effect("lens-dive", 63, "Lens Dive", text="ZOOM IN|The details matter", opts=dict(CARD_OPTS))
def lens_dive(fx):
    """The camera dives through a lens into the next shot."""
    u = _u(fx)
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    card = _card(fx, "ZOOM IN|The details matter")
    cx, cy = fx.face_center
    if u >= 2 or u <= 0:
        return
    if u < 1:
        k, outer, inner = u, fx.frame, card
    else:
        k, outer, inner = u - 1, card, None
    Rmax = max(math.hypot(cx - x, cy - y) for x in (0, W) for y in (0, H)) + 40 * S
    R = lerp(70 * S, Rmax * 1.05, ease_in(k) * 0.98 + 0.02 * k) * ease_out(k / 0.18)
    zo = 1 + 1.6 * ease_in(k)
    out_img = _radial_zoom(outer, zo, cx, cy, 0.09 * ease_in(k))
    zi = 1.45 - 0.45 * ease_out(k)
    if inner is None:
        inner = _shot_b(fx, k) if k > 0.999 else _zoom_img(fx.frame, zi * (1 + (max(1.0, fx.opt("zoom", 1.12)) - 1) * (1 - k)), cx, cy)
    else:
        inner = _zoom_img(inner, zi, cx, cy)
    if "grid" not in fx.state:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        fx.state["grid"] = (xx, yy)
    xx, yy = fx.state["grid"]
    dist = cv2.magnitude(xx - np.float32(cx), yy - np.float32(cy))
    m = np.clip((R - dist) / (3 * S) + 0.5, 0, 1)
    # the glass darkens the edge of the inside a touch
    edge = np.clip(1 - (R - dist) / (R * 0.35 + 1), 0, 1) * 0.35
    inside = _mix(inner, np.zeros_like(inner), edge)
    fx.frame = _mix(out_img, inside, m)
    L = fx.layer()
    op = ease_out(k / 0.15) * (1 - ease_in(clamp((k - 0.85) / 0.15)))
    _lens_ring(fx, L, cx, cy, R, col, op, fx.t * 260)
    _over_glow(fx, L, 22 * S, 0.9)


# --------------------------------------------------------------------------
# 064 Whip Motion
# --------------------------------------------------------------------------

@effect("whip-motion", 64, "Whip Motion", text="MEANWHILE|Same day, 6 PM",
        opts=dict(CARD_OPTS, direction="left or right (default left)"))
def whip_motion(fx):
    """A fast whip pan with motion blur."""
    u = _u(fx)
    W, H, S = fx.W, fx.H, fx.S
    card = _card(fx, "MEANWHILE|Same day, 6 PM")
    if u <= 0 or u >= 2:
        return
    if u <= 1:
        k = ease_in_out(u)
        a, b = fx.frame, card
    else:
        k = ease_in_out(u - 1)
        a, b = card, _shot_b(fx, u - 1)
    left = str(fx.opt("direction", "left")).lower() != "right"
    off = int(round(W * k))
    out = np.empty_like(a)
    if left:
        out[:, :W - off] = a[:, off:]
        out[:, W - off:] = b[:, :off]
    else:
        out[:, off:] = a[:, :W - off]
        out[:, :off] = b[:, W - off:]
    speed = math.sin(math.pi * k) ** 0.7
    kx = int(1 + 260 * S * speed)
    if kx > 2:
        small = cv2.resize(out, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        small = cv2.blur(small, (max(3, kx // 2), 1))
        small = cv2.blur(small, (max(3, kx // 3), 1))
        blurred = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        out = _blend(out, blurred, min(1, speed * 1.8))
    # a slight tilt and bump while it moves
    tilt = (2.5 if left else -2.5) * speed
    A = cv2.getRotationMatrix2D((W / 2, H / 2), tilt, 1 + 0.06 * speed)
    out = cv2.warpAffine(out, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fx.frame = out
    if speed > 0.1:
        L = fx.layer()
        d = ImageDraw.Draw(L)
        rng = np.random.default_rng(int(fx.t * 30))
        for _ in range(22):
            y = rng.uniform(0.05, 0.95) * H
            x = rng.uniform(-0.2, 1.0) * W
            ln = rng.uniform(0.2, 0.6) * W
            d.line([(x, y), (x + ln, y)], fill=D._rgba(WHITE, 0.22 * speed * rng.uniform(0.4, 1)), width=max(1, int(rng.uniform(2, 5) * S)))
        _over(fx, L)


# --------------------------------------------------------------------------
# 065 Ink Spread
# --------------------------------------------------------------------------

def _ink_field(fx, seed, flip):
    key = ("ink", seed, flip)
    if key in fx.state:
        return fx.state[key]
    W, H = fx.W, fx.H
    w, h = W // 4, H // 4
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= w
    yy /= w
    seeds = [(0.0, h / w), (1.0, 0.0), (1.05, 0.62 * h / w)] if not flip else [(1.0, h / w), (0.0, 0.0), (-0.05, 0.5 * h / w)]
    dist = np.min([np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2) for sx, sy in seeds], axis=0)
    nz = _value_noise(rng, h, w, (3, 7, 15, 31), (1, .6, .35, .2))
    F = dist / dist.max() * 0.55 + nz * 0.45
    F = (F - F.min()) / (F.max() - F.min())
    tex = _value_noise(rng, h, w, (5, 11, 23), (1, .6, .4))
    fx.state[key] = (F, tex)
    return F, tex


def _ink(fx, under, target, c, seed, flip, cols):
    W, H = fx.W, fx.H
    F, tex = _ink_field(fx, seed, flip)
    wob = 0.015 * np.sin(fx.t * 3 + F * 20)
    out = under
    span = 0.2
    total = 1 + span * len(cols) + 0.08
    for i, col in enumerate(cols + [None]):
        th = c * total - span * i
        m = np.clip((th - F + wob) / (0.025 if col is None else 0.07), 0, 1) ** 1.5
        if not m.any():
            continue
        mf = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        if col is None:
            src = target
        else:
            key = ("inktex", seed, tuple(col))
            if key not in fx.state:
                # inky colour with darker and lighter swirls (worked out once)
                lt = (np.array(col, np.float32) * (0.45 + 0.85 * tex[..., None]) + 60 * np.clip(tex[..., None] - 0.7, 0, 1))
                fx.state[key] = cv2.resize(np.clip(lt, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
            src = fx.state[key]
            # darker rim at the advancing edge, like wet ink
            rim = np.clip(1 - np.abs(th - F) / 0.05, 0, 1) * (F < th + 0.05)
            if rim.any():
                rim = cv2.resize((rim * 0.35).astype(np.float32), (W, H))
                src = _mix(src, np.zeros_like(src), rim)
        out = _mix(out, src, mf)
    return out


@effect("ink-spread", 65, "Ink Spread", text="NEW IDEA|Let's build it",
        opts=dict(CARD_OPTS, colors="ink colours, joined with | (default lime|cyan|violet)"))
def ink_spread(fx):
    """Colourful ink floods in to change scenes."""
    u = _u(fx)
    card = _card(fx, "NEW IDEA|Let's build it")
    cols = [D.hex_rgb(c) for c in str(fx.opt("colors", "#baff72|#38d0ff|#8b5cff")).split("|") if c.strip()]
    if u <= 0 or u >= 2:
        return
    if u <= 1:
        fx.frame = _ink(fx, fx.frame, card, ease_in_out(u), 5, False, cols)
    else:
        fx.frame = _ink(fx, card, _shot_b(fx, u - 1), ease_in_out(u - 1), 9, True, cols[::-1])


# --------------------------------------------------------------------------
# 066 Light Burn
# --------------------------------------------------------------------------

def _leak(fx, I, t):
    W, H = fx.W, fx.H
    w, h = W // 8, H // 8
    if "lgrid" not in fx.state:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fx.state["lgrid"] = (xx / w, yy / w)
    xx, yy = fx.state["lgrid"]
    hh = h / w
    acc = np.zeros((h, w, 3), np.float32)
    blobs = [((255, 110, 30), -0.1, 0.25, 0.55, 0.0), ((255, 40, 20), -0.05, 0.75, 0.5, 1.3),
             ((255, 200, 90), 0.0, 0.5, 0.45, 2.1), ((255, 150, 60), 1.05, 0.15, 0.35, 3.0),
             ((255, 70, 40), 1.1, 0.9, 0.4, 4.2)]
    for col, bx, by, r, ph in blobs:
        x = bx + (0.35 if bx < 0.5 else -0.35) * I + 0.04 * math.sin(t * 1.3 + ph)
        y = by * hh + 0.05 * math.cos(t * 1.1 + ph)
        rr = r * (0.6 + 1.2 * I)
        g = np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (rr * rr)))
        acc += g[..., None] * np.array(col, np.float32)
    acc *= I * 1.25
    acc += np.array([255, 235, 200], np.float32) * clamp((I - 0.75) / 0.25) ** 2 * 0.9
    return cv2.resize(acc, (W, H), interpolation=cv2.INTER_LINEAR)


@effect("light-burn", 66, "Light Burn", text="FLASHBACK|2019", opts=dict(CARD_OPTS))
def light_burn(fx):
    """A film light leak burns to the next shot."""
    u = _u(fx)
    card = _card(fx, "FLASHBACK|2019")
    if u <= 0 or u >= 2:
        return
    if u <= 1:
        I = ease_in(u) ** 0.8
        base = _blend(fx.frame, card, clamp((u - 0.72) / 0.22))
    else:
        k = u - 1
        I = (1 - ease_out(k)) ** 1.2
        base = _blend(card, _shot_b(fx, k), clamp(k / 0.25))
    if 0.999 < u < 1.001:
        # holding on the card: let the burn settle to a warm glow
        d = min(fx.dur / 2, max(0.15, fx.opt("speed", 0.8)))
        since = fx.t - d if fx.t < fx.dur / 2 else fx.left - d
        I = max(0.16, 1 - ease_out(since / 0.45))
    if I < 0.003:
        fx.frame = base
        return
    lit = _screen(base, _leak(fx, I, fx.time))
    # warm the whole picture a little as the burn builds
    fx.frame = cv2.addWeighted(lit, 1.0, np.full_like(lit, (40, 18, 0)), 0.6 * I, 0)


# --------------------------------------------------------------------------
# 067 Object Wipe
# --------------------------------------------------------------------------

def _clapper(fx, angle):
    """Clapperboard sprite with the stick opened by `angle` degrees."""
    key = ("clap", int(angle))
    if key in fx.state:
        return fx.state[key]
    S = fx.S
    col = fx.color("color", "#baff72")
    bw = int(fx.W * 0.86)
    bh = int(bw * 0.62)
    sh = int(bw * 0.13)
    pad = int(bw * 0.3)
    im = Image.new("RGBA", (bw + pad * 2, bh + sh * 2 + pad * 2), (0, 0, 0, 0))
    ox, oy = pad, pad + sh * 2
    D.drop_shadow(im, (ox, oy, ox + bw, oy + bh), 18 * S, 26 * S, 1.0, (0, int(18 * S)), (0, 0, 0, 150))
    D.rounded(im, (ox, oy, ox + bw, oy + bh), 18 * S, INK)
    d = ImageDraw.Draw(im)
    chalk = (235, 235, 240, 230)
    lw = max(2, int(3 * S))
    d.line([(ox + 30 * S, oy + bh * 0.42), (ox + bw - 30 * S, oy + bh * 0.42)], fill=chalk, width=lw)
    d.line([(ox + 30 * S, oy + bh * 0.7), (ox + bw - 30 * S, oy + bh * 0.7)], fill=chalk, width=lw)
    d.line([(ox + bw * 0.5, oy + bh * 0.42), (ox + bw * 0.5, oy + bh - 25 * S)], fill=chalk, width=lw)
    lines = fx.lines("TAKE 2|Scene 02")
    title = lines[0] if lines else "TAKE 2"
    D.text(im, title, (ox + bw / 2, oy + bh * 0.22), D.fit_size(title, "display", 120 * S, bw * 0.85), "display", WHITE)
    D.text(im, "SCENE", (ox + 40 * S, oy + bh * 0.49), 26 * S, "mono", (170, 170, 185), "lm")
    D.text(im, "TAKE", (ox + bw * 0.5 + 30 * S, oy + bh * 0.49), 26 * S, "mono", (170, 170, 185), "lm")
    sub = lines[1] if len(lines) > 1 else "Scene 02"
    D.text(im, sub, (ox + bw * 0.25, oy + bh * 0.6), 44 * S, "marker", col, max_w=bw * 0.44)
    D.text(im, "01", (ox + bw * 0.75, oy + bh * 0.6), 52 * S, "marker", col)
    D.text(im, "MOTION 100", (ox + 40 * S, oy + bh * 0.85), 30 * S, "mono", chalk, "lm")
    D.text(im, "DIR. SORAV JAIN", (ox + bw - 40 * S, oy + bh * 0.85), 30 * S, "mono", chalk, "rm")

    def stick(y0, ang):
        st = Image.new("RGBA", (bw, sh), (0, 0, 0, 0))
        sd = ImageDraw.Draw(st)
        sd.rounded_rectangle((0, 0, bw - 1, sh - 1), radius=8 * S, fill=INK)
        n = 7
        for i in range(-1, n + 1):
            x = i * bw / n
            sd.polygon([(x, 0), (x + bw / n / 2, 0), (x + bw / n / 2 - sh * 0.6, sh), (x - sh * 0.6, sh)],
                       fill=WHITE if i % 2 == 0 else col)
        canvas = Image.new("RGBA", im.size, (0, 0, 0, 0))
        canvas.alpha_composite(st, (ox, int(y0)))
        if ang:
            canvas = canvas.rotate(ang, resample=Image.BICUBIC, center=(ox + 10 * S, y0 + sh))
        im.alpha_composite(canvas)

    stick(oy - sh - 2 * S, 0)
    stick(oy - sh * 2 - 4 * S, angle)
    fx.state[key] = im
    return im


@effect("object-wipe", 67, "Object Wipe", text="TAKE 2|Scene 02", opts=dict(CARD_OPTS))
def object_wipe(fx):
    """An object, such as a clapperboard, wipes across the frame."""
    u = _u(fx)
    W, H, S = fx.W, fx.H, fx.S
    card = _card(fx, "TAKE 2|Scene 02")
    if u <= 0 or u >= 2:
        return
    if u <= 1:
        k, old, new = u, fx.frame, card
    else:
        k, old, new = u - 1, card, _shot_b(fx, u - 1)
    e = ease_in_out(k)
    span = W * 1.0 + W * 0.95
    x = W + W * 0.48 - span * e          # board centre, moving right to left
    seam = int(clamp(x, 0, W))
    out = old.copy()
    out[:, seam:] = new[:, seam:]
    fx.frame = out
    # the stick snaps shut as the board crosses the middle
    ang = 26 * clamp(abs(e - 0.5) / 0.22) ** 1.5
    spr = _clapper(fx, round(ang / 2) * 2)
    speed = math.sin(math.pi * k)
    a = np.asarray(spr)
    kx = int(1 + 60 * S * speed)
    if kx > 2:
        a = cv2.blur(a, (kx, 1))
    spr2 = Image.fromarray(a, "RGBA").rotate(-7, resample=Image.BILINEAR, expand=True)
    L = fx.layer()
    D.paste(L, spr2, (x, H * 0.47), "mm")
    _over(fx, L)
    if abs(e - 0.5) < 0.04:
        fx.frame = cv2.addWeighted(fx.frame, 1, np.full_like(fx.frame, 255), 0.25 * (1 - abs(e - 0.5) / 0.04), 0)


# --------------------------------------------------------------------------
# 068 Seamless Match
# --------------------------------------------------------------------------

def _diag_mask(fx, pos):
    """1 where a diagonal sweep (pos 0 -> 1, top-left to bottom-right) has passed."""
    W, H = fx.W, fx.H
    if "dgrid" not in fx.state:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        fx.state["dgrid"] = (xx * 0.6 + yy * 0.4) / (W * 0.6 + H * 0.4)
    g = fx.state["dgrid"]
    v = pos * 1.1 - 0.05
    return np.clip((v - g) / 0.004, 0, 1), v


@effect("seamless-match", 68, "Seamless Match", text="SAME ENERGY|New chapter",
        opts=dict(CARD_OPTS, icon="icon inside the circle (default bolt)"))
def seamless_match(fx):
    """A match cut joins two shots in the same shape."""
    u = _u(fx)
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    if u <= 0 or u >= 2:
        return
    fcx, fcy = fx.face_center
    _, _, fw, fh = fx.face
    R = max(fw, fh) * 0.78
    # the card: same circle, same place, filled with the accent colour
    base = _bg(fx)
    lines = fx.lines("SAME ENERGY|New chapter")
    C = Image.fromarray(base).convert("RGBA")
    if not fx.state.get("is_image"):
        d = ImageDraw.Draw(C)
        d.ellipse((fcx - R, fcy - R, fcx + R, fcy + R), fill=col + (255,))
        D.icon(C, str(fx.opt("icon", "bolt")), (fcx, fcy), R * 1.1, INK)
        ty = fcy + R + 150 * S
        if lines:
            D.text(C, lines[0], (W / 2, ty), D.fit_size(lines[0], "display", 150 * S, W * 0.84), "display", WHITE)
        if len(lines) > 1:
            D.text(C, lines[1], (W / 2, ty + 140 * S), 50 * S, "sans-bold", col, max_w=W * 0.8)
    card = np.asarray(C.convert("RGB"))
    if "grid" not in fx.state:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        fx.state["grid"] = (xx, yy)
    xx, yy = fx.state["grid"]
    inside = np.clip((R - cv2.magnitude(xx - np.float32(fcx), yy - np.float32(fcy))) / (2 * S) + 0.5, 0, 1)
    if u <= 1:
        k = u
        ring = ease_in_out(k / 0.4)
        sweep = ease_in_out((k - 0.35) / 0.4)
        fill = ease_in_out((k - 0.72) / 0.28)
        a, b = fx.frame, card
    else:
        k = u - 1
        fill = 1 - ease_in_out(k / 0.28)
        sweep = 1 - ease_in_out((k - 0.25) / 0.4)
        ring = 1 - ease_in_out((k - 0.62) / 0.38)
        a, b = _shot_b(fx, k), card
    m, v = _diag_mask(fx, sweep)
    outside_img = _mix(a, b, m)
    in_img = cv2.addWeighted(np.ascontiguousarray(a), 1 - fill, np.ascontiguousarray(b), fill, 0)
    fx.frame = _mix(outside_img, in_img, inside)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    if ring > 0.005:
        start = -90
        D.arc(L, (fcx, fcy), R + 6 * S, start, start + 360 * ring, col, 10 * S)
        D.arc(L, (fcx, fcy), R + 6 * S, start, start + 360 * ring, WHITE, 3 * S)
    if 0.0 < sweep < 1.0:
        # glowing seam along the sweep line: x*0.6 + y*0.4 = v * (W*0.6 + H*0.4)
        K = v * (W * 0.6 + H * 0.4)
        p0 = ((K - 0.4 * -50) / 0.6, -50)
        p1 = ((K - 0.4 * (H + 50)) / 0.6, H + 50)
        op = math.sin(math.pi * sweep)
        d.line([p0, p1], fill=D._rgba((120, 200, 255), op), width=int(18 * S))
        d.line([p0, p1], fill=D._rgba(WHITE, op), width=int(5 * S))
    _over_glow(fx, L, 20 * S, 1.1)


# --------------------------------------------------------------------------
# 069 Pixel Break
# --------------------------------------------------------------------------

def _pixel_state(fx):
    if "pix" in fx.state:
        return fx.state["pix"]
    W, H, S = fx.W, fx.H, fx.S
    bs = max(6, int(fx.opt("block", 40.0) * S))
    cols, rows = -(-W // bs), -(-H // bs)
    rng = np.random.default_rng(3)
    xs = (np.arange(cols) + 0.5) / cols
    ys = (np.arange(rows) + 0.5) / rows
    order = 0.6 * xs[None, :] + 0.12 * ys[:, None] + 0.4 * rng.random((rows, cols))
    order = (order - order.min()) / (order.max() - order.min())
    tint = rng.random((rows, cols))
    jit = rng.normal(0, 1, (rows, cols, 2))
    st = (bs, cols, rows, order, tint, jit)
    fx.state["pix"] = st
    return st


def _mosaic(img, bs, W, H):
    if bs <= 1.5:
        return img
    cw, ch = max(1, int(round(W / bs))), max(1, int(round(H / bs)))
    small = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def _pixel_break(fx, img, under, c, col):
    W, H, S = fx.W, fx.H, fx.S
    bs, cols, rows, order, tint, jit = _pixel_state(fx)
    pix = ease_in(clamp(c / 0.35))
    cur = max(1.0, bs * pix)
    mos = _mosaic(img, cur, W, H)
    g = clamp((c - 0.3) / 0.65) * 1.25 - 0.05
    gone = order < g
    if gone.any():
        mfull = cv2.resize(gone.astype(np.uint8), (cols * bs, rows * bs), interpolation=cv2.INTER_NEAREST)[:H, :W]
        out = np.where(mfull[..., None] > 0, under, mos)
    else:
        out = mos
    # flying pixels
    fly = (order < g) & (order > g - 0.2)
    if fly.any():
        grid = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
        L = fx.layer()
        d = ImageDraw.Draw(L)
        ys, xs = np.nonzero(fly)
        for r, cc in zip(ys, xs):
            f = (g - order[r, cc]) / 0.2
            x = cc * bs + f * (220 + 140 * jit[r, cc, 0]) * S
            y = r * bs + f * (-120 + 90 * jit[r, cc, 1]) * S
            s = bs * (1 - 0.6 * f)
            tv = tint[r, cc]
            colr = tuple(int(v) for v in grid[r, cc])
            if tv > 0.8:
                colr = col
            elif tv > 0.62:
                colr = (139, 92, 255)
            d.rectangle((x, y, x + s - 2 * S, y + s - 2 * S), fill=colr + (int(255 * (1 - f ** 2)),))
        tmp = Image.fromarray(out).convert("RGBA")
        tmp.alpha_composite(L)
        out = np.asarray(tmp.convert("RGB"))
    return out


@effect("pixel-break", 69, "Pixel Break", text="REBOOT|Version 2.0",
        opts=dict(CARD_OPTS, block="pixel size at 1080p (default 40)"))
def pixel_break(fx):
    """The frame breaks into pixels and rebuilds."""
    u = _u(fx)
    col = fx.color("color", "#baff72")
    card = _card(fx, "REBOOT|Version 2.0")
    if u <= 0 or u >= 2:
        return
    if u <= 1:
        fx.frame = _pixel_break(fx, fx.frame, card, u, col)
    else:
        k = u - 1
        fx.frame = _pixel_break(fx, _shot_b(fx, k), card, 1 - k, col)


# --------------------------------------------------------------------------
# 070 Loop Return
# --------------------------------------------------------------------------

def _loop_arc(fx, L, cx, cy, R, a0, sweep, col, op):
    """A comet-like arc from a0 sweeping `sweep` degrees, with an arrow head."""
    S = fx.S
    d = ImageDraw.Draw(L)
    n = max(2, int(abs(sweep) / 4))
    warm = (255, 170, 60)
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        t0, t1 = math.radians(a0 + sweep * f0), math.radians(a0 + sweep * f1)
        w = (8 + 18 * f1) * S
        c = tuple(int(lerp(warm[j], col[j], f1)) for j in range(3))
        p0 = (cx + R * math.cos(t0), cy + R * math.sin(t0))
        p1 = (cx + R * math.cos(t1), cy + R * math.sin(t1))
        d.line([p0, p1], fill=D._rgba(c, op * (0.5 + 0.5 * f1)), width=int(w))
        d.line([p0, p1], fill=D._rgba(WHITE, op * f1 * 0.9), width=max(1, int(w * 0.3)))
    th = math.radians(a0 + sweep)
    hx, hy = cx + R * math.cos(th), cy + R * math.sin(th)
    tx, ty = -math.sin(th) * (1 if sweep > 0 else -1), math.cos(th) * (1 if sweep > 0 else -1)
    nx, ny = math.cos(th), math.sin(th)
    s = 42 * S
    d.polygon([(hx + tx * s, hy + ty * s), (hx + nx * s * 0.7, hy + ny * s * 0.7), (hx - nx * s * 0.7, hy - ny * s * 0.7)],
              fill=D._rgba(col, op))


@effect("loop-return", 70, "Loop Return", text="BACK TO THE START",
        opts={"color": "arc colour (default lime)", "speed": "seconds for each half (default: half the window)"})
def loop_return(fx):
    """An arc of light carries the video back to its start."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    half = fx.dur / 2
    buf = fx.state.setdefault("buf", [])
    if fx.t < half:
        step = max(1, int(fx.fps * half / 90))
        if fx.i % step == 0:
            buf.append(cv2.resize(fx.frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    fcx, fcy = fx.face_center
    _, _, fw, fh = fx.face
    R = max(fw, fh) * 1.2
    cx, cy = clamp(fcx, R + 50 * S, W - R - 50 * S) if W > 2 * R + 100 * S else W / 2, fcy + fh * 0.3
    fx0, fy0 = fcx - fw / 2, fcy - fh / 2
    R = max(R, max(math.hypot(x - cx, y - cy) for x in (fx0, fx0 + fw) for y in (fy0, fy0 + fh)) + 30 * S)
    L = fx.layer()
    if fx.t < half:
        k = clamp(fx.t / half)
        draw = ease_in_out(clamp(k / 0.85))
        op = ease_out(k / 0.15)
        _loop_arc(fx, L, cx, cy, R, -200, 330 * draw + 10, col, op)
        _over_glow(fx, L, 22 * S, 1.2)
        return
    k = clamp((fx.t - half) / half)
    land = clamp((k - 0.82) / 0.18)
    if buf:
        idx = int(round((len(buf) - 1) * (1 - ease_in_out(clamp(k / 0.82)))))
        f = cv2.resize(buf[idx], (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        f = fx.frame.copy()
    # rewind look: chroma split, desaturate, a rolling tracking band
    sh = int(10 * S * (1 - land))
    if sh:
        f[..., 0] = np.roll(f[..., 0], sh, axis=1)
        f[..., 2] = np.roll(f[..., 2], -sh, axis=1)
    g = f.mean(2, keepdims=True)
    f = (f * 0.7 + g * 0.3).astype(np.uint8)
    by = int((fx.t * 900 * S) % (H + 200 * S) - 100 * S)
    y0, y1 = max(0, by), min(H, by + int(60 * S))
    if y1 > y0:
        f[y0:y1] = np.clip(np.roll(f[y0:y1], int(30 * S), axis=1).astype(np.int16) + 25, 0, 255).astype(np.uint8)
    fx.frame = _blend(f, fx.frame, ease_in_out(land))
    spin = -720 * ease_in_out(clamp(k / 0.85))
    op = 1 - ease_in(land)
    _loop_arc(fx, L, cx, cy, R * (1 + 0.25 * land), -200 + spin + 340, -330, col, op)
    lab = fx.text or "BACK TO THE START"
    if lab:
        D.pill(L, "◀◀  " + lab if False else lab, (W / 2, max(H * 0.08, cy - R - 110 * S)), 36 * S, INK, col,
               "sans-black", opacity=op * ease_out(k / 0.1))
    _over_glow(fx, L, 22 * S, 1.2)
    if land > 0:
        fl = math.sin(math.pi * land) * 0.35
        fx.frame = cv2.addWeighted(fx.frame, 1, np.full_like(fx.frame, 255), fl, 0)
