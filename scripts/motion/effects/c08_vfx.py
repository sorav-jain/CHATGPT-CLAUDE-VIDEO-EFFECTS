"""071-080 Visual effects.

These fake bigger VFX with what the engine has: the speaker cut-out
(fx.mask / fx.person_only), short frame history kept in fx.state, layers
behind the speaker, glows and particles.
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
BLUE = (80, 180, 255)
VIOLET = (139, 92, 255)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def _f32(m):
    return np.ascontiguousarray(m, dtype=np.float32)


def _mix(a, b, w):
    """Per-pixel a*(1-w) + b*w for uint8 images, w float32 (H, W) in 0..1. Fast (OpenCV)."""
    w = _f32(np.clip(w, 0, 1))
    return cv2.blendLinear(np.ascontiguousarray(a, np.uint8), np.ascontiguousarray(b, np.uint8), 1 - w, w)


def _over(fx, L, opacity=1.0, hide=None):
    """Composite an RGBA layer on top of fx.frame (hide: float mask where the layer is held back)."""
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


def _over_glow(fx, L, radius, strength=1.0, behind=False, m=None):
    g = _glow8(L, radius, strength)
    if behind:
        m = _f32(fx.mask() if m is None else m)
        fx.frame = _mix(_screen(fx.frame, g), fx.frame, m)
        _over(fx, L, hide=m)
    else:
        fx.frame = _screen(fx.frame, g)
        _over(fx, L)


def _bg_fill(frame, m, f=8, sigma=10):
    """A rough clean plate: the background smeared in to where the speaker is."""
    H, W = frame.shape[:2]
    w = np.clip(1 - m * 1.6, 0, 1)
    sw, sh = max(4, W // f), max(4, H // f)
    ws = cv2.resize(w, (sw, sh), interpolation=cv2.INTER_AREA)
    fs = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) * (ws[..., None] > 0.98)
    ws = (ws > 0.98).astype(np.float32)
    fs = cv2.GaussianBlur(fs, (0, 0), sigma)
    ws = cv2.GaussianBlur(ws, (0, 0), sigma)[..., None]
    fill = fs / np.maximum(ws, 1e-3)
    return cv2.convertScaleAbs(cv2.resize(fill, (W, H), interpolation=cv2.INTER_LINEAR))


def _push_hist(fx, item, keep):
    h = fx.state.setdefault("hist", [])
    h.append(item)
    if len(h) > keep:
        del h[0]
    return h


def _delayed(fx, sec):
    h = fx.state.get("hist", [])
    if not h:
        return None
    k = int(round(sec * fx.fps))
    return h[max(0, len(h) - 1 - k)]


def _side(fx):
    """+1 if there is more room to the right of the face, else -1."""
    fcx, _ = fx.face_center
    return 1 if fx.W - fcx > fcx else -1


# --------------------------------------------------------------------------
# 071 Triple Role
# --------------------------------------------------------------------------

@effect("triple-role", 71, "Triple Role", text="THE CREATOR|THE STRATEGIST|THE ANALYST",
        opts={"labels": "show the name tags (default true)", "color": "tag colour",
              "delay": "seconds each copy lags behind you (default 0.3)"}, mask=True)
def triple_role(fx):
    """Three copies of you share one frame."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    lag = max(0.05, fx.opt("delay", 0.3))
    m = fx.mask()
    rgba = np.dstack([fx.frame, (m * 255).astype(np.uint8)])
    hist = _push_hist(fx, rgba, int(lag * 2 * fx.fps) + 2)
    fcx, fcy = fx.face_center
    fx_, fy_, fw, fh = fx.face
    # where the copies stand
    targets = []
    for off in (-0.34, 0.34):
        x = fcx + off * W
        if 0.1 * W < x < 0.9 * W:
            targets.append(x)
    while len(targets) < 2:
        s = 1 if W - fcx > fcx else -1
        targets.append(fcx + s * W * (0.34 if not targets else 0.64))
        targets = sorted(set(targets), key=lambda v: abs(v - fcx))
    targets = sorted(targets, key=lambda v: abs(v - fcx))[:2]
    vis = fx.vis(0.55, 0.4)
    out = fx.frame
    black = np.zeros_like(out)
    heads = []
    for n, tx in enumerate(targets[::-1]):           # far copy first
        k = len(targets) - 1 - n
        sc = 0.84 - 0.1 * k
        src = hist[max(0, len(hist) - 1 - int(lag * (k + 1) * fx.fps))]
        p = ease_back(clamp((fx.t - 0.1 * k) / 0.55), 1.2) if fx.left > 0.4 else vis
        x = lerp(fcx, tx, p)
        flip = tx > fcx
        A = np.array([[sc * (-1 if flip else 1), 0, 0], [0, sc, 0]], np.float64)
        # keep the copy's face at (x, fcy + drop)
        drop = fh * (0.35 + 0.25 * k)
        A[0, 2] = x - A[0, 0] * fcx
        A[1, 2] = fcy + drop - sc * fcy
        cp = cv2.warpAffine(src, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        rgb = cv2.convertScaleAbs(np.ascontiguousarray(cp[..., :3]), alpha=0.86 - 0.08 * k)   # sit them back in depth
        a = cp[..., 3].astype(np.float32) * (clamp(p * 1.4) * min(1.0, vis * 1.5) / 255.0)
        # soft contact shadow
        sh = cv2.GaussianBlur(cv2.resize(a, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 3)
        sh = np.roll(cv2.resize(sh, (W, H)), int(20 * S), axis=1)
        out = _mix(out, black, sh * 0.35)
        out = _mix(out, rgb, a)
        heads.append((x, fcy + drop - fh * sc * 0.5, sc))
    fx.frame = _mix(out, fx.frame, m)
    if fx.opt("labels", True, bool):
        lines = fx.lines("THE CREATOR|THE STRATEGIST|THE ANALYST")
        L = fx.layer()
        spots = [(fcx, fy_ - 60 * S, 1.0)] + [(x, y - 70 * S * s, s) for x, y, s in heads[::-1]]
        for i, (x, y, s) in enumerate(spots[:len(lines)]):
            op = fx.stagger(i, 0.2, 0.35, 0.45) * fx.outro(0.3)
            if op <= 0:
                continue
            size = 34 * S
            tw = D.text_size(lines[i], "sans-black", size)[0]
            x = clamp(x, tw / 2 + 50 * S, W - tw / 2 - 50 * S)
            D.pill(L, lines[i], (x, max(70 * S, y) - 20 * S * (1 - op)), size, INK if i else col, col if i else INK,
                   "sans-black", opacity=op, shadow=10 * S)
        _over(fx, L)


# --------------------------------------------------------------------------
# 072 Hologram Display
# --------------------------------------------------------------------------

def _holo_panel(fx, w, h, col, t, grow):
    S = fx.S
    im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    tint = tuple(int(8 + 0.16 * c) for c in col) + (170,)
    d.rounded_rectangle((2, 2, w - 3, h - 3), radius=22 * S, fill=tint, outline=col + (240,), width=max(2, int(4 * S)))
    # corner brackets
    c = 34 * S
    for (x, y, sx, sy) in ((8 * S, 8 * S, 1, 1), (w - 8 * S, 8 * S, -1, 1), (8 * S, h - 8 * S, 1, -1), (w - 8 * S, h - 8 * S, -1, -1)):
        d.line([(x, y + sy * c), (x, y), (x + sx * c, y)], fill=WHITE + (220,), width=max(2, int(4 * S)))
    lines = fx.lines("AI DASHBOARD|+248%|reach this month")
    title = lines[0] if lines else "AI DASHBOARD"
    D.text(im, title, (28 * S, 40 * S), 32 * S, "mono", col, "lm", max_w=w * 0.6)
    D.text(im, "LIVE", (w - 56 * S, 40 * S), 24 * S, "mono", WHITE, "mm", opacity=0.6 + 0.4 * (int(t * 3) % 2))
    d.ellipse((w - 100 * S, 34 * S, w - 88 * S, 46 * S), fill=(255, 90, 90, 230))
    big = lines[1] if len(lines) > 1 else "+248%"
    num = D.parse_number(big, None)
    if num is not None and grow < 1:
        pre = "+" if big.strip().startswith("+") else ""
        suf = "%" if big.strip().endswith("%") else ""
        big = f"{pre}{int(round(num * ease_out(grow)))}{suf}"
    D.text(im, big, (28 * S, 120 * S), 92 * S, "sans-black", WHITE, "lm", max_w=w * 0.62)
    if len(lines) > 2:
        D.text(im, lines[2], (30 * S, 185 * S), 34 * S, "sans-bold", col, "lm", max_w=w * 0.6)
    # bar chart on the right
    vals = (0.35, 0.5, 0.42, 0.68, 0.8, 1.0)
    bx0, bx1 = w * 0.64, w - 28 * S
    by1 = h * 0.62
    bh = h * 0.42
    bw = (bx1 - bx0) / len(vals)
    for i, v in enumerate(vals):
        g = ease_out(clamp(grow * 1.6 - i * 0.12))
        x = bx0 + i * bw
        d.rectangle((x + 4 * S, by1 - bh * v * g, x + bw - 4 * S, by1), fill=col + (200 if i == len(vals) - 1 else 120,))
    # line graph along the bottom
    pts = []
    for i in range(24):
        x = 28 * S + (w - 56 * S) * i / 23
        y = h * 0.86 - (h * 0.14) * (0.5 + 0.5 * math.sin(i * 0.7 + t * 2)) * (i / 23 + 0.2)
        pts.append((x, y))
    D.polyline(im, pts, WHITE + (200,), max(2, 4 * S), progress=ease_out(grow * 1.3))
    d.line([(28 * S, h * 0.72), (w - 28 * S, h * 0.72)], fill=col + (90,), width=max(1, int(2 * S)))
    # scanlines
    a = np.asarray(im).copy()
    step = max(2, int(5 * S))
    a[::step, :, 3] = (a[::step, :, 3] * 0.45).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


@effect("hologram-display", 72, "Hologram Display", text="AI DASHBOARD|+248%|reach this month",
        opts={"x": "hand position 0-1 across (default: the open side)", "y": "hand position 0-1 down (default 0.72)",
              "color": "hologram colour (default lime)"})
def hologram_display(fx):
    """A hologram dashboard rises from your hand."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    pw, ph = W * 0.5, W * 0.36
    side, sx = D.safe_side(fx, pw)
    x = fx.opt("x", None, float)
    y = fx.opt("y", None, float)
    bx = x * W if x is not None else sx
    by = y * H if y is not None else H * 0.72
    rise = ease_out(fx.t / 0.7)
    vis = fx.outro(0.35)
    flick = 0.85 + 0.15 * math.sin(fx.t * 47) * math.sin(fx.t * 13)
    op = vis * flick
    L = fx.layer()
    d = ImageDraw.Draw(L)
    # base rings at the palm
    for i, r in enumerate((95, 70, 46)):
        rr = r * S * ease_back(clamp((fx.t - 0.05 * i) / 0.4))
        d.ellipse((bx - rr, by - rr * 0.28, bx + rr, by + rr * 0.28), outline=D._rgba(col, op * (0.9 - 0.2 * i)), width=max(2, int(4 * S)))
    rr = 120 * S * ease_out(fx.t / 0.5)
    a0 = fx.t * 140
    for k in range(6):
        D.ImageDraw.Draw(L).arc((bx - rr, by - rr * 0.3, bx + rr, by + rr * 0.3), a0 + k * 60, a0 + k * 60 + 30,
                                fill=D._rgba(WHITE, op * 0.8), width=max(2, int(3 * S)))
    # panel rises above the hand
    pcx = clamp(bx, pw / 2 + 30 * S, W - pw / 2 - 30 * S)
    pcy = by - 120 * S - ph / 2 - 120 * S * (1 - rise)
    fx_, fy_, fw, fh = fx.face
    # keep the panel off the face
    if pcx - pw / 2 < fx_ + fw and pcx + pw / 2 > fx_ and pcy - ph / 2 < fy_ + fh * 1.1:
        pcy = fy_ + fh * 1.1 + ph / 2 + 20 * S
    # light beam from palm to panel
    beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    top = pcy + ph / 2
    for i in range(10):
        f = i / 10
        bd.polygon([(bx - 60 * S * (1 - f), by), (bx + 60 * S * (1 - f), by),
                    (pcx + pw * 0.48 * (1 - f), top), (pcx - pw * 0.48 * (1 - f), top)],
                   fill=D._rgba(col, op * 0.07 * rise))
    L.alpha_composite(beam)
    grow = clamp((fx.t - 0.3) / 1.2)
    panel = _holo_panel(fx, pw, ph, col, fx.t, grow)
    sy = max(0.02, ease_out(fx.t / 0.55))
    panel = panel.resize((panel.width, max(1, int(panel.height * sy))), Image.BILINEAR)
    D.paste(L, panel, (pcx, pcy), "mm", op * min(1, fx.t / 0.2))
    # floating icon tiles above the panel
    for i, ic in enumerate(("play", "chart", "user")):
        p = fx.stagger(i, 0.12, 0.4, 0.6)
        if p <= 0:
            continue
        ix = pcx + (i - 1) * 130 * S
        iy = pcy - ph / 2 - 80 * S + 8 * S * math.sin(fx.t * 2.5 + i)
        s = 46 * S * ease_back(p)
        D.rounded(L, (ix - s, iy - s, ix + s, iy + s), 18 * S, col + (40,), col, max(2, 3 * S), op)
        D.icon(L, ic, (ix, iy), s * 1.1, WHITE, op)
    # floating specks
    rng = np.random.default_rng(4)
    for k in range(26):
        ph_ = rng.random()
        f = (fx.t * 0.5 + ph_) % 1
        sx_ = bx + rng.uniform(-1, 1) * 110 * S * (1 - f)
        sy_ = by - f * (by - pcy)
        r = rng.uniform(2, 5) * S
        d.ellipse((sx_ - r, sy_ - r, sx_ + r, sy_ + r), fill=D._rgba(WHITE, op * (1 - f) * 0.8))
    _over_glow(fx, L, 18 * S, 1.0)


# --------------------------------------------------------------------------
# 073 Particle Form
# --------------------------------------------------------------------------

@effect("particle-form", 73, "Particle Form", text="",
        opts={"side": "left or right half to dissolve (default: the side with more of you)",
              "color": "particle colour (default lime-gold)"}, mask=True)
def particle_form(fx):
    """Half of you dissolves into glowing particles."""
    W, H, S = fx.W, fx.H, fx.S
    col = np.array(fx.color("color", "#baff72"), np.float32)
    gold = np.array([255, 196, 90], np.float32)
    m = fx.mask()
    fcx, fcy = fx.face_center
    _, _, fw, fh = fx.face
    if "side" not in fx.state:
        o = str(fx.opt("side", "")).lower()
        if o in ("left", "right"):
            fx.state["side"] = 1 if o == "right" else -1
        else:
            xs = np.arange(W)[None, :]
            fx.state["side"] = 1 if (m * (xs > fcx)).sum() > (m * (xs < fcx)).sum() else -1
    s = fx.state["side"]
    edge = fcx + s * fw * 0.62
    far = W + 80 * S if s > 0 else -80 * S
    p = ease_out(fx.t / 1.0) * fx.outro(0.8)
    bx = lerp(far, edge, p)
    if "grid" not in fx.state:
        g = max(3, int(7 * S))
        ys, xs = np.mgrid[g // 2:H:g, g // 2:W:g]
        rng = np.random.default_rng(2)
        jx = rng.uniform(-g / 2, g / 2, xs.shape)
        jy = rng.uniform(-g / 2, g / 2, xs.shape)
        rnd = rng.random(xs.shape + (3,)).astype(np.float32)
        yy = np.arange(H, dtype=np.float32)
        wav = (np.sin(yy / (37 * S)) * 0.6 + np.sin(yy / (13 * S) + 1.7) * 0.4) * 40 * S
        fx.state["grid"] = (xs, ys, jx, jy, rnd, wav)
    xs, ys, jx, jy, rnd, wav = fx.state["grid"]
    # dissolve weight per pixel (row-wise wobbly boundary)
    xx = np.arange(W, dtype=np.float32)[None, :]
    dz = np.clip((s * (xx - bx - wav[:, None] * s)) / (36 * S), 0, 1)
    gone = m * dz
    if gone.max() > 0.01:
        fill = _bg_fill(fx.frame, m)
        fx.frame = _mix(fx.frame, fill, gone)
    # particles: grid samples of the speaker beyond the boundary drift away
    mv = m[ys, xs]
    dist = s * (xs - bx - wav[ys] * s)
    sel = (mv > 0.5) & (dist > -10 * S)
    if sel.any():
        d = np.maximum(dist[sel], 0)
        r = rnd[sel]
        t = fx.t
        drift = d * (0.25 + 0.9 * r[:, 0]) + 30 * S * r[:, 1] * (dist[sel] > 0)
        px = xs[sel] + jx[sel] + s * drift
        py = ys[sel] + jy[sel] - d * (0.15 + 0.5 * r[:, 1]) + 6 * S * np.sin(t * 3 + r[:, 2] * 6)
        keep = r[:, 2] > np.clip(d / (W * 0.45), 0, 1) ** 0.7  # thinner as they fly further
        px, py, r = px[keep], py[keep], r[keep]
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        px, py, r = px[ok].astype(np.int32), py[ok].astype(np.int32), r[ok]
        src = fx.src[np.clip(ys[sel][keep][ok], 0, H - 1), np.clip(xs[sel][keep][ok], 0, W - 1)].astype(np.float32)
        lum = (src.mean(1, keepdims=True) / 255.0) * 0.6 + 0.4
        tint = np.where(r[:, :1] > 0.5, col, gold)
        c = tint * lum * (0.5 + 0.8 * r[:, 2:3])
        acc = np.zeros((H, W, 3), np.float32)
        np.add.at(acc, (py, px), c)
        core = cv2.GaussianBlur(acc, (0, 0), max(0.8, 1.3 * S)) * 6
        halo = _glow_small(acc, 10 * S) * 16
        fx.frame = _screen(fx.frame, core + halo)


def _glow_small(acc, sigma, f=4):
    H, W = acc.shape[:2]
    sm = cv2.resize(acc, (W // f, H // f), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), max(0.6, sigma / f))
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------
# 074 Energy Ring
# --------------------------------------------------------------------------

@effect("energy-ring", 74, "Energy Ring", text="",
        opts={"color": "main ring colour (default lime)", "color2": "second colour (default electric blue)",
              "y": "ring height 0-1 down (default chest)"}, mask=True)
def energy_ring(fx):
    """A ring of energy spins around you."""
    W, H, S = fx.W, fx.H, fx.S
    c1 = fx.color("color", "#baff72")
    c2 = fx.color("color2", "#50b4ff")
    fcx, fcy = fx.face_center
    _, _, fw, fh = fx.face
    grow = ease_back(clamp(fx.t / 0.6), 1.3)
    vis = fx.vis(0.3, 0.35)
    rx = clamp(fw * 1.9, W * 0.3, W * 0.48) * (0.3 + 0.7 * grow)
    ry = rx * 0.3
    y = fx.opt("y", None, float)
    cy = y * H if y is not None else max(fcy + fh * 1.35, fcy + fh * 0.5 + ry + 40 * S)
    cx = clamp(fcx, rx * 0.85, W - rx * 0.85)
    tilt = math.radians(-8)
    spin = fx.t * 5.0 + 3 * (1 - grow)
    front, back = fx.layer(), fx.layer()
    df, db = ImageDraw.Draw(front), ImageDraw.Draw(back)
    n = 140
    for k in range(4):
        colr = c1 if k % 2 == 0 else c2
        rk = 1 + 0.05 * (k - 1.5)
        prev = None
        for i in range(n + 1):
            th = 2 * math.pi * i / n
            wob = 1 + 0.035 * math.sin(3 * th + fx.t * (4 + k) + k * 1.3)
            ex = rx * rk * wob * math.cos(th)
            ey = ry * rk * wob * math.sin(th) + 8 * S * math.sin(5 * th - fx.t * 6 + k)
            x = cx + ex * math.cos(tilt) - ey * math.sin(tilt)
            yy = cy + ex * math.sin(tilt) + ey * math.cos(tilt)
            if prev is not None:
                # comet: bright head that chases round the ring
                ph = (th - spin * (1 + 0.15 * k) - k * 1.6) % (2 * math.pi)
                hot = math.exp(-((2 * math.pi - ph) % (2 * math.pi)) * 1.3)
                a = vis * (0.5 + 0.5 * hot)
                w = (7 + 20 * hot) * S
                dd = df if math.sin(th) > 0 else db
                dd.line([prev, (x, yy)], fill=D._rgba(colr, a * 0.22), width=int(w * 3.2))
                dd.line([prev, (x, yy)], fill=D._rgba(colr, a), width=int(max(1, w)))
                if hot > 0.45:
                    dd.line([prev, (x, yy)], fill=D._rgba(WHITE, a), width=int(max(1, w * 0.4)))
            prev = (x, yy)
    # sparks thrown off the ring
    rng = np.random.default_rng(8)
    for j in range(40):
        th0 = rng.uniform(0, 2 * math.pi)
        life = (fx.t * rng.uniform(0.8, 1.6) + rng.random()) % 1
        th = th0 + spin * 0.3
        r = 1 + life * rng.uniform(0.1, 0.35)
        ex, ey = rx * r * math.cos(th), ry * r * math.sin(th) - life * 60 * S
        x = cx + ex * math.cos(tilt) - ey * math.sin(tilt)
        yy = cy + ex * math.sin(tilt) + ey * math.cos(tilt)
        rr = (1 - life) * 4 * S + 1
        dd = df if math.sin(th) > 0 else db
        dd.ellipse((x - rr, yy - rr, x + rr, yy + rr), fill=D._rgba(c1 if j % 3 else c2, vis * (1 - life)))
    m = fx.mask()
    _over_glow(fx, back, 20 * S, 2.2, behind=True, m=m)
    _over_glow(fx, front, 20 * S, 2.2)


# --------------------------------------------------------------------------
# 075 Comic Freeze
# --------------------------------------------------------------------------

def _star(cx, cy, r0, r1, n, rot, rng):
    pts = []
    for i in range(n * 2):
        a = rot + math.pi * i / n
        r = (r1 if i % 2 == 0 else r0) * (0.85 + 0.3 * rng.random())
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.8))
    return pts


def _comic_frame(fx, frame, m, col):
    W, H, S = fx.W, fx.H, fx.S
    small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    sm = cv2.bilateralFilter(small, 9, 60, 60)
    sm = cv2.bilateralFilter(sm, 9, 60, 60)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.35, 0, 255)
    hsv[..., 2] = np.clip(np.floor(hsv[..., 2] / 52) * 52 + 46, 0, 255)
    q = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(g, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 7)
    q = cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    edges = cv2.resize(edges, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
    # halftone dots in the shadows
    step = max(4, int(9 * S))
    yy, xx = np.mgrid[0:H, 0:W]
    lum = q.mean(2) / 255.0
    cell = np.sqrt(((xx % step) - step / 2) ** 2 + ((yy % step) - step / 2) ** 2)
    dots = (cell < (1 - lum) * step * 0.55) & (lum < 0.45)
    person = q * (0.25 + 0.75 * edges)
    person[dots] *= 0.55
    person = np.clip((person - 128) * 1.2 + 140, 0, 255)
    # burst background
    cx, cy = fx.face_center
    ang = np.arctan2(yy - cy, xx - cx)
    rays = (np.floor((ang + math.pi) / (2 * math.pi) * 36) % 2).astype(np.float32)[..., None]
    y1 = np.array([255, 221, 51], np.float32)
    y2 = np.array([255, 244, 140], np.float32)
    bg = y1 * rays + y2 * (1 - rays)
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (W * 0.9)
    bdots = cell < np.clip(rad, 0, 1) * step * 0.35
    bg[bdots] *= 0.86
    mm = m[..., None]
    out = person * mm + bg * (1 - mm)
    # an ink outline round the speaker
    ring = cv2.dilate((m > 0.5).astype(np.uint8), np.ones((int(9 * S) | 1, int(9 * S) | 1), np.uint8)).astype(np.float32) - (m > 0.5)
    out[ring > 0] = INK
    # comic panel border
    b = int(14 * S)
    out[:b], out[-b:], out[:, :b], out[:, -b:] = WHITE, WHITE, WHITE, WHITE
    out[b:b + int(6 * S)], out[-b - int(6 * S):-b] = INK, INK
    out[:, b:b + int(6 * S)], out[:, -b - int(6 * S):-b] = INK, INK
    return np.clip(out, 0, 255).astype(np.uint8)


def _pow_sprite(fx, word, col):
    S = fx.S
    w = int(560 * S)
    im = Image.new("RGBA", (w, int(w * 0.8)), (0, 0, 0, 0))
    cx, cy = w / 2, w * 0.4
    rng = np.random.default_rng(12)
    d = ImageDraw.Draw(im)
    d.polygon(_star(cx + 10 * S, cy + 14 * S, w * 0.27, w * 0.48, 14, 0.1, rng), fill=INK)
    rng = np.random.default_rng(12)
    d.polygon(_star(cx, cy, w * 0.27, w * 0.48, 14, 0.1, rng), fill=(230, 30, 45), outline=INK, width=int(8 * S))
    rng = np.random.default_rng(5)
    d.polygon(_star(cx, cy, w * 0.2, w * 0.33, 12, 0.3, rng), fill=(255, 221, 51))
    size = D.fit_size(word, "black", 150 * S, w * 0.62)
    D.text(im, word, (cx, cy + 6 * S), size, "black", (230, 30, 45), stroke=int(9 * S), stroke_fill=INK)
    D.text(im, word, (cx - 4 * S, cy + 1 * S), size, "black", (255, 255, 255), stroke=int(4 * S), stroke_fill=INK)
    return im


@effect("comic-freeze", 75, "Comic Freeze", text="POW!",
        opts={"x": "burst position 0-1 across (default the open side)", "y": "0-1 down (default 0.68)",
              "color": "unused accent"}, mask=True)
def comic_freeze(fx):
    """A comic-book freeze frame with a "POW!" burst."""
    W, H, S = fx.W, fx.H, fx.S
    if "comic" not in fx.state:
        m = fx.mask()
        fx.state["comic"] = _comic_frame(fx, fx.frame, m, None)
        fx.state["pow"] = _pow_sprite(fx, fx.text or "POW!", None)
        fx.state["fc"] = fx.face
    comic = fx.state["comic"]
    k = fx.intro(0.12) * fx.outro(0.3)
    fx.frame = cv2.addWeighted(fx.frame, 1 - k, comic, k, 0)
    if fx.t < 0.12:
        fx.frame = cv2.addWeighted(fx.frame, 1, np.full_like(fx.frame, 255), 0.7 * (1 - fx.t / 0.12), 0)
    fx_, fy_, fw, fh = fx.state["fc"]
    x = fx.opt("x", None, float)
    y = fx.opt("y", None, float)
    spr = fx.state["pow"]
    side, sx = D.safe_side(fx, spr.width * 0.8)
    px = x * W if x is not None else sx
    py = y * H if y is not None else max(H * 0.66, fy_ + fh + spr.height * 0.5)
    p = clamp((fx.t - 0.15) / 0.35)
    sc = ease_back(p, 2.4) * (1 + 0.03 * math.sin(fx.t * 9))
    shake = 8 * S * math.sin(fx.t * 70) * max(0, 1 - (fx.t - 0.15) / 0.3) if p > 0 else 0
    L = fx.layer()
    D.paste(L, spr, (px + shake, py), "mm", fx.outro(0.25), sc, -10)
    # speed lines from the burst
    if p > 0:
        d = ImageDraw.Draw(L)
        for i in range(10):
            a = math.radians(200 + i * 14)
            r0 = spr.width * 0.5 * sc
            r1 = r0 + 70 * S
            d.line([(px + r0 * math.cos(a), py + r0 * math.sin(a)), (px + r1 * math.cos(a), py + r1 * math.sin(a))],
                   fill=D._rgba(INK, fx.outro(0.25)), width=int(7 * S))
    _over(fx, L)


# --------------------------------------------------------------------------
# 076 World Pause
# --------------------------------------------------------------------------

def _shards(fx):
    if "shards" in fx.state:
        return fx.state["shards"]
    W, H, S = fx.W, fx.H, fx.S
    rng = np.random.default_rng(21)
    fx_, fy_, fw, fh = fx.face
    out = []
    tries = 0
    while len(out) < 16 and tries < 400:
        tries += 1
        x, y = rng.uniform(0.04, 0.96) * W, rng.uniform(0.06, 0.8) * H
        if fx_ - 60 * S < x < fx_ + fw + 60 * S and fy_ - 80 * S < y < fy_ + fh + 60 * S:
            continue
        size = rng.uniform(36, 100) * S
        n = rng.integers(3, 6)
        angs = np.sort(rng.uniform(0, 2 * math.pi, n))
        poly = [(math.cos(a) * size * rng.uniform(0.5, 1), math.sin(a) * size * rng.uniform(0.5, 1)) for a in angs]
        vx, vy = rng.uniform(-1, 1) * 300 * S, rng.uniform(-1, 0.4) * 300 * S
        out.append(dict(x=x, y=y, poly=poly, vx=vx, vy=vy, rot=rng.uniform(0, 360), vr=rng.uniform(-200, 200),
                        ph=rng.uniform(0, 6.28), front=rng.random() < 0.35))
    fx.state["shards"] = out
    return out


@effect("world-pause", 76, "World Pause", text="WORLD PAUSED",
        opts={"color": "accent colour", "badge": "show the pause badge (default true)"}, mask=True)
def world_pause(fx):
    """Everything freezes mid-air while you keep moving."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    m = fx.mask()
    if "still" not in fx.state:
        md = cv2.dilate(m, np.ones((int(25 * S) | 1, int(25 * S) | 1), np.uint8))
        fill = _bg_fill(fx.frame, md)
        still = _mix(fx.frame, fill, md).astype(np.float32)
        g = still.mean(2, keepdims=True)
        frozen = np.clip((still * 0.45 + g * 0.55) * np.array([0.9, 0.97, 1.1]) * 0.9, 0, 255)
        fx.state["still"] = frozen.astype(np.uint8)
    k = fx.vis(0.35, 0.35)
    bg = cv2.addWeighted(fx.frame, 1 - k, fx.state["still"], k, 0)
    fx.frame = _mix(bg, fx.frame, m)
    # time runs at full speed, then almost stops, then resumes at the end
    def warp(t):
        slow_at = 0.35
        if t < slow_at:
            return t
        tt = slow_at + 0.35 * (1 - math.exp(-(t - slow_at) / 0.25)) + 0.02 * (t - slow_at)
        return tt
    tt = warp(fx.t)
    if fx.left < 0.35:
        tt += (0.35 - fx.left) ** 2 * 3
    back, front = fx.layer(), fx.layer()
    for s in _shards(fx):
        x = s["x"] + s["vx"] * (tt - 0.35) * 0.5
        y = s["y"] + s["vy"] * (tt - 0.35) * 0.5 + 4 * S * math.sin(fx.t * 1.3 + s["ph"])
        r = math.radians(s["rot"] + s["vr"] * tt * 0.3)
        pts = [(x + px * math.cos(r) - py * math.sin(r), y + px * math.sin(r) + py * math.cos(r)) for px, py in s["poly"]]
        L = front if s["front"] else back
        d = ImageDraw.Draw(L)
        d.polygon(pts, fill=D._rgba((220, 235, 255), 0.32 * k), outline=D._rgba(WHITE, 0.95 * k), width=max(2, int(3 * S)))
        d.line([pts[0], pts[1]], fill=D._rgba(WHITE, k), width=max(2, int(4 * S)))
    _over_glow(fx, back, 8 * S, 0.9, behind=True, m=m)
    _over_glow(fx, front, 8 * S, 0.9)
    L = fx.layer()
    if fx.opt("badge", True, bool):
        side, bx = D.safe_side(fx, 220 * S)
        by = H * 0.7
        p = ease_back(clamp((fx.t - 0.25) / 0.4)) * fx.outro(0.3)
        R = 92 * S * p
        if R > 2:
            D.glass(fx, (bx - R, by - R, bx + R, by + R), R, 18, (255, 255, 255, 40), (255, 255, 255, 160), p)
            d = ImageDraw.Draw(L)
            d.ellipse((bx - R, by - R, bx + R, by + R), outline=D._rgba(col, p), width=max(2, int(5 * S)))
            bw, bh = R * 0.18, R * 0.75
            for sx in (-1, 1):
                D.rounded(L, (bx + sx * R * 0.25 - bw, by - bh / 2, bx + sx * R * 0.25 + bw, by + bh / 2), bw * 0.6, WHITE, opacity=p)
            if fx.text:
                D.pill(L, fx.text, (bx, by + R + 60 * S), 32 * S, INK, col, "sans-black", opacity=p)
    _over(fx, L)


# --------------------------------------------------------------------------
# 077 Digital Breakdown
# --------------------------------------------------------------------------

@effect("digital-breakdown", 77, "Digital Breakdown", text="",
        opts={"amount": "glitch strength 0-1 (default 0.8)", "color": "fragment colour (default lime)"}, mask=True)
def digital_breakdown(fx):
    """You glitch into digital fragments."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    amt = clamp(fx.opt("amount", 0.8)) * fx.vis(0.4, 0.35)
    if amt <= 0.01:
        return
    m = fx.mask()
    fcx, fcy = fx.face_center
    fx_, fy_, fw, fh = fx.face
    s = _side(fx)
    fill = _bg_fill(fx.frame, m)
    frame = fx.frame
    # 1) horizontal slice displacement of the speaker, re-rolled ~12 times a second
    rng = np.random.default_rng(int(fx.time * 12) + 5)
    shifted = frame.copy()
    smask = m.copy()
    burst = 0.5 + 0.5 * (rng.random() > 0.4)
    for _ in range(14):
        y0 = int(rng.uniform(0, H))
        hh = int(rng.uniform(8, 90) * S)
        y1 = min(H, y0 + hh)
        off = int(rng.normal(0, 70) * S * amt * burst)
        face_row = fy_ - 20 * S < y1 and y0 < fy_ + fh + 20 * S
        if face_row:
            off = int(off * 0.25)                      # keep the face readable
        shifted[y0:y1] = np.roll(frame[y0:y1], off, axis=1)
        smask[y0:y1] = np.roll(m[y0:y1], off, axis=1)
        if rng.random() < 0.3 and off and not face_row:
            shifted[y0:y1] = (shifted[y0:y1] * 0.6 + np.array(col, np.float32) * 0.4).astype(np.uint8)
    # 2) RGB split on the speaker
    k = int(10 * S * amt * burst)
    if k:
        shifted[..., 0] = np.roll(shifted[..., 0], k, axis=1)
        shifted[..., 2] = np.roll(shifted[..., 2], -k, axis=1)
    # scanlines on the speaker
    st = max(2, int(4 * S))
    shifted[::st] = cv2.convertScaleAbs(np.ascontiguousarray(shifted[::st]), alpha=0.75)
    base = _mix(frame, fill, m)
    fx.frame = _mix(base, shifted, smask)
    # 3) pixel fragments breaking off the open side
    L = fx.layer()
    d = ImageDraw.Draw(L)
    g = max(6, int(22 * S))
    if "frag" not in fx.state:
        r2 = np.random.default_rng(9)
        ys, xs = np.mgrid[g // 2:H:g, g // 2:W:g]
        fx.state["frag"] = (xs, ys, r2.random(xs.shape + (4,)))
    xs, ys, rr = fx.state["frag"]
    edge = fcx + s * fw * 0.45
    dist = s * (xs - edge)
    inface = (xs > fx_ - 50 * S) & (xs < fx_ + fw + 50 * S) & (ys > fy_ - 60 * S) & (ys < fy_ + fh + 40 * S)
    sel = (m[ys, xs] > 0.5) & (dist > 0) & ~inface & (rr[..., 0] < 0.35 * amt + 0.1 * math.sin(fx.t * 9))
    cols = [col, (0, 230, 255), (255, 60, 200), (139, 92, 255)]
    for y, x, r in zip(ys[sel], xs[sel], rr[sel]):
        dd = s * (x - edge)
        fly = (dd / (W * 0.4)) ** 1.5 * W * 0.35 * amt * (0.5 + r[1]) + 20 * S * math.sin(fx.t * 5 + r[2] * 6)
        px = x + s * fly
        py = y + (r[2] - 0.5) * 30 * S
        sz = g * (0.5 + 0.7 * r[3])
        if r[1] > 0.55:
            c = cols[int(r[2] * 4) % 4]
        else:
            c = tuple(int(v) for v in fx.src[min(H - 1, y), min(W - 1, x)])
        d.rectangle((px, py, px + sz, py + sz), fill=c + (int(230 * amt),))
    _over_glow(fx, L, 10 * S, 0.8)


# --------------------------------------------------------------------------
# 078 Mini Me
# --------------------------------------------------------------------------

@effect("mini-me", 78, "Mini Me", text="",
        opts={"x": "palm position 0-1 across (default the open side)", "y": "palm height 0-1 down (default 0.74)",
              "size": "mini size as a share of you (default 0.3)", "color": "glow colour (default warm gold)"}, mask=True)
def mini_me(fx):
    """A tiny version of you stands on your palm."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#ffc65a")
    m = fx.mask()
    rgba = np.dstack([fx.frame, (m * 255).astype(np.uint8)])
    _push_hist(fx, rgba, int(0.4 * fx.fps) + 2)
    src = _delayed(fx, 0.25)
    fcx, fcy = fx.face_center
    _, fy_, fw, fh = fx.face
    x = fx.opt("x", None, float)
    y = fx.opt("y", None, float)
    px = x * W if x is not None else (W * 0.3 if fcx > W / 2 else W * 0.7)
    py = y * H if y is not None else H * 0.74
    sc = fx.opt("size", 0.34)
    pop = spring(clamp(fx.t / 0.7), 0.4) * fx.outro(0.35)
    if pop <= 0.01:
        return
    # crop the cut-out to the person's box
    al = src[..., 3]
    rows = np.nonzero(al.max(1) > 40)[0]
    cols = np.nonzero(al.max(0) > 40)[0]
    if len(rows) < 10 or len(cols) < 10:
        return
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = src[y0:y1, x0:x1]
    s = sc * pop
    tw, th = max(2, int(crop.shape[1] * s)), max(2, int(crop.shape[0] * s))
    mini = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    # fade the cut-off bottom into the glow
    fade = np.clip((1 - np.linspace(0, 1, th)) / 0.18, 0, 1)
    mini[..., 3] *= fade[:, None]
    # soften sides where the frame edge cut the speaker off
    ramp = np.clip(np.linspace(0, 1, tw) / 0.15, 0, 1)
    if x1 >= W * 0.97:
        mini[..., 3] *= ramp[::-1][None, :]
    if x0 <= W * 0.03:
        mini[..., 3] *= ramp[None, :]
    mini[..., :3] = np.clip(mini[..., :3] * 1.05 + 6, 0, 255)
    # centre the mini on its own face column
    fcx_crop = (fcx - x0) * s
    bob = 6 * S * math.sin(fx.t * 3)
    ox = int(px - fcx_crop)
    oy = int(py - th + th * 0.12 + bob)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    # glowing platform on the palm
    pr = (60 + 50 * pop) * S
    for i in range(4):
        rr = pr * (1 + i * 0.25)
        d.ellipse((px - rr, py - rr * 0.25, px + rr, py + rr * 0.25), outline=D._rgba(col, pop * (0.8 - 0.18 * i)), width=max(2, int(4 * S)))
    d.ellipse((px - pr * 0.8, py - pr * 0.18, px + pr * 0.8, py + pr * 0.18), fill=D._rgba(col, 0.55 * pop))
    # little rays above the head
    hy = oy + (fy_ - y0) * s - 30 * S
    for i in range(7):
        a = math.radians(-90 + (i - 3) * 22)
        r0, r1 = 26 * S, (46 + 10 * math.sin(fx.t * 6 + i)) * S
        d.line([(px + r0 * math.cos(a), hy + r0 * math.sin(a)), (px + r1 * math.cos(a), hy + r1 * math.sin(a))],
               fill=D._rgba(col, pop), width=max(2, int(5 * S)))
    _over_glow(fx, L, 22 * S, 1.4)
    # paste the mini with a rim glow
    M = Image.fromarray(mini.astype(np.uint8), "RGBA")
    rim = Image.new("RGBA", M.size, col + (0,))
    ra = np.asarray(M)[..., 3]
    rim.putalpha(Image.fromarray(ra))
    R = fx.layer()
    D.paste(R, rim, (ox, oy), "lt")
    fx.frame = _screen(fx.frame, _glow8(R, 10 * S, 1.0))
    L2 = fx.layer()
    D.paste(L2, M, (ox, oy), "lt")
    _over(fx, L2)
    # sparkles
    L3 = fx.layer()
    d3 = ImageDraw.Draw(L3)
    rng = np.random.default_rng(6)
    for i in range(14):
        f = (fx.t * rng.uniform(0.4, 0.9) + rng.random()) % 1
        sx = px + rng.uniform(-1, 1) * pr * 1.2
        sy = py - f * th * 0.9
        r = (1 - f) * 5 * S
        d3.ellipse((sx - r, sy - r, sx + r, sy + r), fill=D._rgba(WHITE, pop * (1 - f)))
    _over_glow(fx, L3, 6 * S, 1.0)


# --------------------------------------------------------------------------
# 079 Mirror Dimension
# --------------------------------------------------------------------------

@effect("mirror-dimension", 79, "Mirror Dimension", text="",
        opts={"depth": "number of reflections (default 7)", "color": "mirror edge colour (default lime)"}, mask=True)
def mirror_dimension(fx):
    """Mirrored copies of you fold into a tunnel."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    n = int(clamp(fx.opt("depth", 7), 2, 12))
    m = fx.mask()
    k = ease_in_out(fx.t / 0.8) * fx.outro(0.5)
    if k <= 0.005:
        return
    fcx, fcy = fx.face_center
    s = _side(fx)
    vx = W / 2 + s * W * 0.12 * k
    vy = fcy + 40 * S
    scale = lerp(1.0, 0.8, k)
    # continuous drift deeper into the tunnel
    phase = (fx.t * 0.25) % 1.0
    base = fx.frame.copy()
    bw = max(2, int(10 * S))
    framed = base.copy()
    framed[:bw], framed[-bw:], framed[:, :bw], framed[:, -bw:] = col, col, col, col
    framed[bw:bw * 2], framed[-bw * 2:-bw] = WHITE, WHITE
    framed[:, bw:bw * 2], framed[:, -bw * 2:-bw] = WHITE, WHITE
    T = framed
    for i in range(n):
        sc = scale * (1 + 0.0 * i)
        sw, sh = max(2, int(W * sc)), max(2, int(H * sc))
        small = cv2.resize(T, (sw, sh), interpolation=cv2.INTER_AREA)
        if i % 2 == 0:
            small = small[:, ::-1]
        small = cv2.convertScaleAbs(np.ascontiguousarray(small), alpha=0.86)
        nxt = framed.copy()
        x0 = int(vx - sw * (vx / W))
        y0 = int(vy - sh * (vy / H))
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + sw), min(H, y0 + sh)
        nxt[ya:yb, xa:xb] = small[ya - y0:yb - y0, xa - x0:xb - x0]
        T = nxt
    # zoom slowly into the tunnel, looping one level at a time
    z = (1 / scale ** 2) ** (phase * k)
    A = cv2.getRotationMatrix2D((vx, vy), 0, z)
    T = cv2.warpAffine(T, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    tunnel = cv2.addWeighted(fx.frame, 1 - k, T, k, 0)
    tunnel = cv2.transform(tunnel, np.diag([0.92, 0.96, 1.06]).astype(np.float32))
    fx.frame = _mix(tunnel, fx.frame, m)


# --------------------------------------------------------------------------
# 080 Portal Window
# --------------------------------------------------------------------------

def _world(fx, w, h):
    key = ("world", w, h)
    if key in fx.state:
        return fx.state[key]
    path = fx.opt("image")
    img = None
    if path:
        try:
            im = Image.open(os.path.expanduser(str(path))).convert("RGB")
            s = max(w / im.width, h / im.height)
            im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)
            x0, y0 = (im.width - w) // 2, (im.height - h) // 2
            img = np.asarray(im.crop((x0, y0, x0 + w, y0 + h))).astype(np.uint8)
        except Exception:
            img = None
    if img is None:
        rng = np.random.default_rng(31)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        v = yy / h
        top = np.array([40, 30, 110], np.float32)
        mid = np.array([255, 120, 90], np.float32)
        hor = np.array([255, 210, 130], np.float32)
        sky = np.where(v[..., None] < 0.45, top + (mid - top) * (v[..., None] / 0.45),
                       mid + (hor - mid) * np.clip((v[..., None] - 0.45) / 0.2, 0, 1))
        # sun
        sx, sy = w * 0.6, h * 0.55
        dsun = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2) / w
        sky += (np.exp(-(dsun / 0.08) ** 2) * 160 + np.exp(-(dsun / 0.3) ** 2) * 60)[..., None] * np.array([1, 0.85, 0.6])
        # stars
        st = rng.random((h, w)) > 0.9985
        sky[st & (v < 0.35)] = 255
        img = sky
        # mountain layers
        layers = [(0.5, (90, 60, 120), 0.10), (0.6, (60, 45, 95), 0.13), (0.72, (30, 30, 60), 0.16)]
        for base, c, amp in layers:
            xsn = np.linspace(0, 1, w)
            ridge = np.zeros(w)
            for f, a in ((2, 1), (5, .45), (11, .2), (23, .1)):
                ridge += a * np.sin(xsn * f * math.pi + rng.uniform(0, 6))
            ridge = h * (base - amp * ridge / 1.75)
            mask = yy > ridge[None, :]
            img = np.where(mask[..., None], np.array(c, np.float32) * (0.85 + 0.15 * (1 - v[..., None])), img)
        # lake with reflection
        lake = v > 0.82
        img[lake] = img[lake] * 0.4 + np.array([80, 120, 200]) * 0.4
        img = np.clip(img, 0, 255).astype(np.uint8)
    fx.state[key] = img
    return img


@effect("portal-window", 80, "Portal Window", text="",
        opts={"image": "picture to show through the portal (default a sunset world)",
              "x": "portal centre 0-1 across (default the open side)", "y": "0-1 down",
              "color": "portal colour (default violet)", "color2": "second colour (default lime)"}, mask=True)
def portal_window(fx):
    """A glowing portal opens onto another world."""
    W, H, S = fx.W, fx.H, fx.S
    c1 = fx.color("color", "#8b5cff")
    c2 = fx.color("color2", "#baff72")
    rx0, ry0 = W * 0.27, W * 0.4
    side, sx = D.safe_side(fx, rx0 * 2)
    fcx, fcy = fx.face_center
    x = fx.opt("x", None, float)
    y = fx.opt("y", None, float)
    cx = x * W if x is not None else sx
    cy = y * H if y is not None else clamp(fcy + ry0 * 0.55, ry0 + 60 * S, H * 0.78 - ry0)
    op = ease_back(clamp(fx.t / 0.7), 1.4) * fx.outro(0.4)
    if op <= 0.01:
        return
    rx, ry = rx0 * op, ry0 * op
    ww, wh = int(rx0 * 2.4), int(ry0 * 2.4)
    world = _world(fx, ww, wh)
    # the world drifts a little behind the window
    dx = int(20 * S * math.sin(fx.t * 0.6))
    wx0, wy0 = int(cx - ww / 2) + dx, int(cy - wh / 2)
    inside = np.zeros((H, W, 4), np.uint8)
    xa, ya = max(0, wx0), max(0, wy0)
    xb, yb = min(W, wx0 + ww), min(H, wy0 + wh)
    if xb > xa and yb > ya:
        inside[ya:yb, xa:xb, :3] = world[ya - wy0:yb - wy0, xa - wx0:xb - wx0]
    # wobbly elliptical window mask
    mimg = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mimg)
    pts = []
    for i in range(90):
        a = 2 * math.pi * i / 90
        r = 1 + 0.03 * math.sin(5 * a + fx.t * 3) + 0.02 * math.sin(9 * a - fx.t * 4)
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    md.polygon(pts, fill=255)
    ma = cv2.GaussianBlur(np.asarray(mimg), (0, 0), 3 * S)
    inside[..., 3] = ma
    L = Image.fromarray(inside, "RGBA")
    # swirling energy rim
    R = fx.layer()
    d = ImageDraw.Draw(R)
    rng = np.random.default_rng(17)
    d.ellipse((cx - rx * 1.03, cy - ry * 1.03, cx + rx * 1.03, cy + ry * 1.03), outline=D._rgba(c1, 0.45), width=int(22 * S))
    for j in range(34):
        a0 = rng.uniform(0, 360) + fx.t * rng.uniform(90, 220) * (1 if j % 2 else -1)
        ln = rng.uniform(25, 80)
        sc = 1 + rng.uniform(-0.04, 0.12)
        c = c1 if j % 3 else c2
        w = rng.uniform(4, 12) * S
        d.arc((cx - rx * sc, cy - ry * sc, cx + rx * sc, cy + ry * sc), a0, a0 + ln, fill=D._rgba(c, 0.9), width=int(w))
        if j % 4 == 0:
            d.arc((cx - rx * sc, cy - ry * sc, cx + rx * sc, cy + ry * sc), a0, a0 + ln * 0.6, fill=D._rgba(WHITE, 0.9), width=max(1, int(w * 0.4)))
    # sparks spiralling in
    for j in range(40):
        f = (fx.t * rng.uniform(0.5, 1.2) + rng.random()) % 1
        a = rng.uniform(0, 2 * math.pi) + f * 2.5
        r = 1.35 - 0.35 * f
        px, py = cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)
        rr = (1 - f) * 5 * S + 1
        d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=D._rgba(c2 if j % 3 == 0 else c1, (1 - f) * 0.9))
    L.alpha_composite(R)
    m = fx.mask()
    _over_glow(fx, L, 26 * S, 0.9, behind=True, m=m)
