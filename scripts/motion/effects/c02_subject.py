"""011-020 Subject and depth."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .. import draw as D
from ..core import blend, clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401

INK = (17, 17, 28)
WHITE = (255, 255, 255)


# --------------------------------------------------------------------------
# helpers local to this file
# --------------------------------------------------------------------------
def _soft_glow(L, radius, strength=1.0, f=4):
    """Fast glow: blur a downscaled premultiplied copy of the layer and put it under the layer."""
    a = np.asarray(L).astype(np.float32)
    H, W = a.shape[:2]
    al = a[..., 3:4] / 255.0
    pm = np.concatenate([a[..., :3] * al, al], 2)
    sm = cv2.resize(pm, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), max(0.6, radius / f))
    g = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR) * strength
    g[..., 3] = np.clip(g[..., 3], 0, 1)
    out = pm + g * (1 - al)
    oa = np.clip(out[..., 3:4], 0, 1)
    rgb = out[..., :3] / np.maximum(oa, 1e-4)
    return Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), oa * 255], 2).astype(np.uint8), "RGBA")


def _comp(fx, L, glow=0.0, strength=1.0, behind=False, opacity=1.0, f=4):
    """Composite an RGBA layer onto fx.frame, optionally with a soft glow and/or behind the speaker.
    Works only inside the layer's drawn area and uses OpenCV blends, so it stays fast at 1080p."""
    a = np.asarray(L)
    al = a[..., 3]
    rows = np.flatnonzero(al.any(1))
    if not len(rows) or opacity <= 0.003:
        return
    cols = np.flatnonzero(al.any(0))
    H, W = al.shape
    pad = int(glow * 3) + 2 if glow else 0
    y0, y1 = max(0, rows[0] - pad), min(H, rows[-1] + 1 + pad)
    x0, x1 = max(0, cols[0] - pad), min(W, cols[-1] + 1 + pad)
    h, w = y1 - y0, x1 - x0
    c = a[y0:y1, x0:x1]
    rgb = np.ascontiguousarray(c[..., :3])
    A = c[..., 3].astype(np.float32) * (opacity / 255.0)
    keep = None
    if behind:
        keep = 1 - fx.mask()[y0:y1, x0:x1]
        A = cv2.multiply(A, keep)
    fr = fx.frame if fx.frame.flags.writeable else fx.frame.copy()
    reg = np.ascontiguousarray(fr[y0:y1, x0:x1])
    if glow:
        sw, sh = max(1, w // f), max(1, h // f)
        sm = cv2.resize(c, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        sa = sm[..., 3:4] / 255.0
        pm = np.concatenate([sm[..., :3] * sa, sa], 2)
        pm = cv2.GaussianBlur(pm, (0, 0), max(0.6, glow / f))
        ga = np.clip(pm[..., 3] * strength * opacity, 0, 1)
        grgb = np.clip(pm[..., :3] / np.maximum(pm[..., 3:4], 1e-4), 0, 255).astype(np.uint8)
        grgb = cv2.resize(grgb, (w, h), interpolation=cv2.INTER_LINEAR)
        ga = cv2.resize(ga, (w, h), interpolation=cv2.INTER_LINEAR)
        if keep is not None:
            ga = cv2.multiply(ga, keep)
        reg = cv2.blendLinear(reg, grgb, 1 - ga, ga)
    reg = cv2.blendLinear(reg, rgb, 1 - A, A)
    fr[y0:y1, x0:x1] = reg
    fx.frame = fr


def _lut_grade(frame, look="film", amount=1.0):
    """Cheap per-channel grade with lookup tables (fx.grade is slow at 1080p)."""
    if amount <= 0.003:
        return frame
    x = np.arange(256, dtype=np.float32) / 255
    if look == "film":
        ch = [np.clip((x * 0.92 + 0.04) * k, 0, 1) for k in (1.04, 1.0, 0.94)]
    elif look == "moody":
        ch = [np.clip((x - 0.5) * 1.15 + 0.44, 0, 1) * k for k in (0.93, 0.96, 1.04)]
    else:
        ch = [x, x, x]
    lut = np.stack([x + (c - x) * amount for c in ch], 1)
    lut = np.clip(lut * 255 + 0.5, 0, 255).astype(np.uint8).reshape(256, 1, 3)
    return cv2.LUT(frame, lut)


def _rgba_from(rgb, alpha):
    """RGBA PIL image from float/uint8 rgb (H, W, 3) and alpha 0..1 (H, W)."""
    a = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    if np.ndim(rgb) == 1:
        rgb = np.broadcast_to(np.array(rgb, np.uint8), a.shape + (3,))
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), a]), "RGBA")


def _fill_person(frame, m, f=8):
    """Paint the speaker out of the frame with a smooth guess of the background."""
    H, W = frame.shape[:2]
    sw, sh = max(8, W // f), max(8, H // f)
    sm = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    ms = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    ms = np.clip(cv2.dilate(ms, np.ones((5, 5), np.uint8)) * 1.6, 0, 1)
    known = (1 - ms) ** 2
    res = None
    for s in (40, 16, 6, 2.5):
        den = cv2.GaussianBlur(known, (0, 0), s)
        est = cv2.GaussianBlur(sm * known[..., None], (0, 0), s) / np.maximum(den, 1e-4)[..., None]
        if res is None:
            res = est
        else:
            c = np.clip(den * 2.5, 0, 1)[..., None]
            res = est * c + res * (1 - c)
    up = cv2.resize(res, (W, H), interpolation=cv2.INTER_LINEAR)
    md = cv2.resize(ms, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.blendLinear(frame, np.clip(up, 0, 255).astype(np.uint8), 1 - md, md)


def _shift(a, dx, dy):
    """Shift an image by whole pixels, filling with zeros."""
    out = np.zeros_like(a)
    H, W = a.shape[:2]
    dx, dy = int(round(dx)), int(round(dy))
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return out
    out[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] = a[ys0:ys1, xs0:xs1]
    return out


def _face_box(fx, pad=0.15):
    x, y, w, h = fx.face
    return (x - w * pad, y - h * pad, x + w * (1 + pad), y + h * (1 + pad))


def _hits(b, f):
    return not (b[2] < f[0] or b[0] > f[2] or b[3] < f[1] or b[1] > f[3])


# --------------------------------------------------------------------------
# 011 Depth Headline
# --------------------------------------------------------------------------
@effect("depth-headline", 11, "Depth Headline", text="CREATE", mask=True,
        opts={"color": "headline colour", "y": "headline centre 0-1 down (default: behind the top of your head)", "dark": "background darkening 0-1 (default 0.45)"})
def depth_headline(fx):
    """A giant headline sits behind you, with you in front."""
    S = fx.S
    word = (fx.text or "CREATE").upper()
    col = fx.color("color", "#baff72")
    vis = fx.outro(0.35)
    if "spr" not in fx.state:
        size = D.fit_size(word, "display", 520 * S, fx.W * 0.94)
        tw, th = D.text_size(word, "display", size)
        pad = int(150 * S)
        w, h = int(tw + pad * 2), int(th * 1.5 + pad * 2)
        L = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        D.text(L, word, (w / 2, h / 2), size, "display", WHITE)
        a = np.asarray(L)[..., 3].astype(np.float32) / 255
        ys = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        c1 = np.array(col, np.float32)
        c0 = np.array([lerp(c, 255, 0.3) for c in col], np.float32)
        rgb = c0 * (1 - ys) + c1 * ys
        rgb = np.broadcast_to(rgb, (h, w, 3))
        spr = _rgba_from(rgb, a)
        # inner edge darkening for a bit of depth
        edge = cv2.GaussianBlur(a, (0, 0), 6 * S)
        shade = np.clip((a - edge) * 2.5, 0, 1)[..., None]
        arr = np.asarray(spr).astype(np.float32)
        arr[..., :3] = arr[..., :3] * (1 - 0.0 * shade) + 0
        spr = Image.fromarray(arr.astype(np.uint8), "RGBA")
        fx.state["spr"] = _soft_glow(spr, 40 * S, 0.85, f=2)
        fx.state["th"] = th
    spr = fx.state["spr"]
    fx_, fy_, fw, fh = fx.face
    y = fx.opt("y", None, float)
    cy = y * fx.H if y is not None else max(fx.H * 0.12, fy_ + fh * 0.05)
    p = ease_out(fx.t / 0.6)
    L = fx.layer()
    # dark backdrop so the word pops
    dk = fx.opt("dark", 0.45)
    if dk > 0:
        d = ImageDraw.Draw(L)
        d.rectangle((0, 0, fx.W, fx.H), fill=D._rgba(INK, dk * p * vis))
    # warm light burst behind the word
    if "burst" not in fx.state:
        B = Image.new("RGBA", (int(fx.W * 1.2), int(fx.H * 0.5)), (0, 0, 0, 0))
        bd = ImageDraw.Draw(B)
        bw, bh = B.size
        for k in range(28):
            a0 = k * 360 / 28
            pts = [(bw / 2, bh / 2)]
            for aa in (a0, a0 + 5):
                pts.append((bw / 2 + bw * math.cos(math.radians(aa)), bh / 2 + bw * math.sin(math.radians(aa))))
            bd.polygon(pts, fill=D._rgba(col, 0.22))
        bd.ellipse((bw / 2 - bw * 0.3, bh / 2 - bh * 0.25, bw / 2 + bw * 0.3, bh / 2 + bh * 0.25), fill=D._rgba(col, 0.35))
        B = B.filter(ImageFilter.GaussianBlur(30 * S))
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        fall = np.clip(1 - np.hypot((xx - bw / 2) / (bw / 2), (yy - bh / 2) / (bh / 2)), 0, 1) ** 1.5
        arr = np.asarray(B).copy()
        arr[..., 3] = (arr[..., 3] * fall).astype(np.uint8)
        fx.state["burst"] = Image.fromarray(arr, "RGBA")
    D.paste(L, fx.state["burst"], (fx.W / 2, cy), "mm", opacity=p * vis, rotate=fx.t * 4)
    sc = lerp(1.25, 1.0, p)
    D.paste(L, spr, (fx.W / 2, cy + (1 - p) * 120 * S), "mm", opacity=p * vis, scale=sc)
    _comp(fx, L, behind=True)


# --------------------------------------------------------------------------
# 012 Palm Display
# --------------------------------------------------------------------------
def _find_palm(fx):
    """Best guess at an open hand: the biggest skin-coloured blob below the face."""
    f = 6
    H, W = fx.H, fx.W
    sm = cv2.resize(fx.frame, (W // f, H // f), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(sm, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    pm = cv2.resize(fx.mask(), (W // f, H // f), interpolation=cv2.INTER_AREA)
    pm = cv2.dilate(pm, np.ones((5, 5), np.uint8))
    skin = ((Cr > 138) & (Cr < 178) & (Cb > 80) & (Cb < 128) & (Y > 70) & (pm > 0.4)).astype(np.uint8)
    x, y, w, h = fx.face
    # ignore face and neck
    y_cut = int((y + h * 1.35) / f)
    skin[:max(0, y_cut)] = 0
    nx0, nx1 = int((x + w * 0.1) / f), int((x + w * 0.9) / f)
    skin[:int((y + h * 1.9) / f), max(0, nx0):max(0, nx1)] = 0
    skin[int(H * 0.9 / f):] = 0
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(skin)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < (w / f) * (h / f) * 0.06:
            continue
        cx = cent[i][0] * f
        score = area * (1 + abs(cx - (x + w / 2)) / W)
        if best is None or score > best[0]:
            best = (score, cx, (stats[i, cv2.CC_STAT_TOP] + 0.3 * stats[i, cv2.CC_STAT_HEIGHT]) * f)
    return None if best is None else (best[1], best[2])


def _app_tile(size, col, kind):
    s2 = int(size * 2)
    pad = int(s2 * 0.45)
    im = Image.new("RGBA", (s2 + pad * 2, s2 + pad * 2), (0, 0, 0, 0))
    # gradient tile
    g = np.linspace(0, 1, s2, dtype=np.float32)
    gx, gy = np.meshgrid(g, g)
    t = np.clip((gx + gy) / 2, 0, 1)[..., None]
    c0 = np.array([min(255, c * 0.8 + 70) for c in col], np.float32)
    c1 = np.array([c * 0.78 for c in col], np.float32)
    rgb = c0 * (1 - t) + c1 * t
    m = Image.new("L", (s2, s2), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, s2 - 1, s2 - 1), radius=s2 * 0.26, fill=255)
    tile = _rgba_from(rgb, np.asarray(m, np.float32) / 255)
    im.alpha_composite(tile, (pad, pad))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((pad, pad, pad + s2 - 1, pad + s2 - 1), radius=s2 * 0.26, outline=(255, 255, 255, 170), width=int(s2 * 0.02))
    # gloss
    gl = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(gl).ellipse((pad - s2 * 0.2, pad - s2 * 0.55, pad + s2 * 1.1, pad + s2 * 0.45), fill=(255, 255, 255, 60))
    gm = Image.new("L", im.size, 0)
    ImageDraw.Draw(gm).rounded_rectangle((pad, pad, pad + s2 - 1, pad + s2 - 1), radius=s2 * 0.26, fill=255)
    gl.putalpha(Image.fromarray(np.minimum(np.asarray(gl)[..., 3], np.asarray(gm))))
    im.alpha_composite(gl)
    D.icon(im, kind, (im.width / 2 + (s2 * 0.04 if kind == "play" else 0), im.height / 2), s2 * 0.62, INK)
    im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    return _soft_glow(im, size * 0.12, 1.5, f=2)


@effect("palm-display", 12, "Palm Display", text="NEW VIDEO", mask=True,
        opts={"icon": "icon on the tile: play, bulb, chat, heart, star, bell, chart, bolt... (default play)", "x": "palm position 0-1 across (default: finds your hand)",
              "y": "palm position 0-1 down", "color": "glow colour"})
def palm_display(fx):
    """A glowing icon floats above your open hand."""
    S = fx.S
    col = fx.color("color", "#baff72")
    kind = fx.opt("icon", "play")
    if "tile" not in fx.state:
        fx.state["tile"] = _app_tile(230 * S, col, kind)
        rng = np.random.default_rng(4)
        fx.state["sp"] = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0.5, 1.2)) for _ in range(22)]
    # palm position
    if fx.opt("x") is not None:
        target = np.array([fx.opt("x", 0.3) * fx.W, fx.opt("y", 0.65) * fx.H])
    else:
        hit = _find_palm(fx) if fx.i % 2 == 0 or "palm" not in fx.state else None
        x, y, w, h = fx.face
        default = np.array([clamp(x + w / 2 - w * 1.2, 160 * S, fx.W - 160 * S), y + h * 2.6])
        target = np.array(hit, float) if hit is not None else fx.state.get("palm", default)
    pal = fx.state.get("palm")
    pal = target if pal is None else pal * 0.8 + target * 0.2
    fx.state["palm"] = pal
    px, py = float(pal[0]), float(pal[1])
    px = clamp(px, 170 * S, fx.W - 170 * S)
    rise = ease_back(fx.t / 0.6, 1.3)
    vis = fx.outro(0.35)
    bob = math.sin(fx.t * 2.4) * 12 * S
    iy = py - (40 + 230 * rise) * S + bob
    L = fx.layer()
    d = ImageDraw.Draw(L)
    # light cone from palm to tile
    cone = fx.layer()
    ImageDraw.Draw(cone).polygon([(px - 45 * S, py), (px + 45 * S, py), (px + 130 * S, iy), (px - 130 * S, iy)], fill=D._rgba(col, 0.28 * rise * vis))
    L.alpha_composite(cone.filter(ImageFilter.GaussianBlur(14 * S)))
    # holo rings at the palm
    for k in range(3):
        rr = (70 + 34 * k) * S * ease_out(fx.t / 0.5) * (1 + 0.05 * math.sin(fx.t * 3 + k))
        d.ellipse((px - rr, py - rr * 0.28, px + rr, py + rr * 0.28), outline=D._rgba(col, vis * (0.9 - 0.25 * k)), width=int(4 * S))
        a0 = (fx.t * 120 * (1 if k % 2 else -1) + k * 60) % 360
        d.arc((px - rr, py - rr * 0.28, px + rr, py + rr * 0.28), a0, a0 + 70, fill=D._rgba(WHITE, vis), width=int(6 * S))
    # sparkles rising
    for sx, o, v in fx.state["sp"]:
        ph = (o + fx.t * 0.6 * v) % 1
        xx = px + sx * 120 * S * (1 - ph * 0.4)
        yy = py - ph * 330 * S
        r = 5 * S * (1 - ph) + 1.5 * S
        d.ellipse((xx - r, yy - r, xx + r, yy + r), fill=D._rgba(WHITE if v > 0.9 else col, vis * (1 - ph) * rise))
    D.paste(L, fx.state["tile"], (px, iy), "mm", opacity=vis * clamp(fx.t / 0.2), scale=0.4 + 0.6 * rise, rotate=6 * math.sin(fx.t * 1.7))
    lab = fx.text
    if lab:
        lp = ease_out((fx.t - 0.45) / 0.35) * vis
        if lp > 0:
            D.pill(L, lab, (px, iy - 190 * S), 36 * S, INK, col, "sans-black", opacity=lp, outline=col)
    _comp(fx, L, 10 * S, 0.7)


# --------------------------------------------------------------------------
# 013 Shoulder Bubbles
# --------------------------------------------------------------------------
@effect("shoulder-bubbles", 13, "Shoulder Bubbles", text="This changed my workflow|How do I start?|Saving this!",
        opts={"gap": "seconds between bubbles (default 0.5)", "color": "accent bubble colour"})
def shoulder_bubbles(fx):
    """Chat bubbles pop up around your shoulders."""
    S = fx.S
    msgs = fx.lines("This changed my workflow|How do I start?|Saving this!")[:4]
    col = fx.color("color", "#baff72")
    gap = fx.opt("gap", 0.5)
    vis = fx.outro(0.3)
    x, y, w, h = fx.face
    fb = _face_box(fx, 0.12)
    room_l, room_r = x, fx.W - (x + w)
    first = -1 if room_l >= room_r else 1
    size = 40 * S
    L = fx.layer()
    fcx0, fcy0 = x + w / 2, y + h / 2
    if "layout" not in fx.state:
        # lay the bubbles out once, relative to the face, so they move with you without jumping
        lay = []
        placed = []
        for k, msg in enumerate(msgs):
            side = first if k % 2 == 0 else -first
            room = (x if side < 0 else fx.W - (x + w)) - w * 0.14 - 44 * S
            maxw = max(room, fx.W * 0.5) if room > fx.W * 0.42 else fx.W * 0.62
            fs = max(D.fit_size(msg, "sans-bold", size, maxw - 150 * S), 34 * S)
            tw, th = D.text_size(msg, "sans-bold", fs)
            bw, bh = tw + 140 * S, 104 * S
            row = k // 2
            cy = y + h * (0.35 + 0.95 * row) + (h * 0.5 if k % 2 else 0)
            cx = x - w * 0.14 - 20 * S - bw / 2 if side < 0 else x + w * 1.14 + 20 * S + bw / 2
            cx = clamp(cx, bw / 2 + 24 * S, fx.W - bw / 2 - 24 * S)
            box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            while _hits(box, fb) or any(_hits(box, (q[0] - 10 * S, q[1] - 14 * S, q[2] + 10 * S, q[3] + 14 * S)) for q in placed):
                cy += 20 * S
                box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                if cy > fx.H * 0.8:
                    break
            placed.append(box)
            lay.append((cx - fcx0, cy - fcy0, bw, bh, fs))
        fx.state["layout"] = lay
    for k, msg in enumerate(msgs):
        dxo, dyo, bw, bh, fs = fx.state["layout"][k]
        cx = clamp(fcx0 + dxo, bw / 2 + 24 * S, fx.W - bw / 2 - 24 * S)
        cy = fcy0 + dyo
        p = fx.stagger(k, gap, 0.45, 0.1)
        if p <= 0:
            continue
        pop = ease_back(clamp((fx.t - 0.1 - k * gap) / 0.4), 2.0)
        bob = math.sin(fx.t * 2 + k * 1.7) * 6 * S
        acc = k % 3 == 1
        fill = col if acc else (255, 255, 255)
        fg = INK
        sc = max(0.01, pop)
        since = fx.t - 0.1 - k * gap
        typing = since < 0.55
        ex = ease_out((since - 0.55) / 0.22)
        cw = lerp(min(bw, 230 * S), bw, ex)
        # grow from the side nearest the speaker
        near = 1 if (x + w / 2) > cx else -1
        ccx = cx + near * (bw - cw) / 2
        ccy = cy + bob
        bx0, by0 = ccx - cw / 2 * sc, ccy - bh / 2 * sc
        bx1, by1 = ccx + cw / 2 * sc, ccy + bh / 2 * sc
        D.rounded(L, (bx0, by0, bx1, by1), bh / 2 * sc, fill, None, 0, vis, shadow=16 * S)
        dd = ImageDraw.Draw(L)
        fcx = x + w / 2
        tx = bx1 - 40 * S * sc if fcx > ccx else bx0 + 40 * S * sc
        tdir = 1 if fcx > ccx else -1
        dd.polygon([(tx - 18 * S * sc, by1 - 4 * S), (tx + 18 * S * sc, by1 - 4 * S), (tx + tdir * 30 * S * sc, by1 + 26 * S * sc)], fill=D._rgba(fill, vis))
        ax = bx0 + 52 * S * sc
        ar = 30 * S * sc
        dd.ellipse((ax - ar, ccy - ar, ax + ar, ccy + ar), fill=D._rgba(INK if not acc else WHITE, vis))
        D.icon(L, "user", (ax, ccy + 2 * S), 34 * S * sc, col if not acc else INK, vis)
        if sc > 0.6:
            if typing:
                for j in range(3):
                    ph = math.sin(fx.t * 12 - j * 0.9)
                    r = 8 * S
                    jx = ax + 60 * S + j * 28 * S
                    jy = ccy - ph * 5 * S
                    dd.ellipse((jx - r, jy - r, jx + r, jy + r), fill=D._rgba(INK, vis * (0.6 + 0.4 * ph)))
            elif ex > 0.5:
                ta = ease_out((ex - 0.5) / 0.5)
                D.text(L, msg, (ax + 50 * S, ccy + 2 * S), fs * sc, "sans-bold", fg, "lm", opacity=vis * ta)
    _comp(fx, L)


# --------------------------------------------------------------------------
# 014 Portrait Outline
# --------------------------------------------------------------------------
@effect("portrait-outline", 14, "Portrait Outline", mask=True,
        opts={"color": "outline colour (default white)", "width": "line width in px at 1080p (default 12)", "glow": "outer glow colour (default lime)"})
def portrait_outline(fx):
    """A clean white outline traces around you."""
    S = fx.S
    col = fx.color("color", "#ffffff")
    gcol = fx.color("glow", "#baff72")
    lw = max(2, int(fx.opt("width", 12.0) * S))
    vis = fx.outro(0.35)
    m = fx.mask()
    f = 2
    ms = cv2.resize(m, (fx.W // f, fx.H // f), interpolation=cv2.INTER_AREA)
    k = max(3, int(14 * S / f)) | 1
    ms = cv2.dilate(ms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    b = (ms > 0.5).astype(np.uint8)
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) * f
    # start the trace at the top of the head
    top = int(np.argmin(c[:, 1]))
    c = np.roll(c, -top, 0)
    prog = ease_in_out(fx.t / 0.9)
    n = max(2, int(len(c) * prog))
    # draw both directions from the top so the line wraps around you
    half = n // 2
    seg1 = c[:half + 1]
    seg2 = c[::-1][:half + 1] if half > 0 else c[:1]
    canvas = np.zeros((fx.H, fx.W), np.uint8)
    for seg in (seg1, seg2):
        if len(seg) > 1:
            cv2.polylines(canvas, [np.round(seg).astype(np.int32)], False, 255, lw, cv2.LINE_AA)
    e = lw * 2
    canvas[:, :e] = 0
    canvas[:, -e:] = 0
    canvas[-e:, :] = 0
    a = canvas.astype(np.float32) * (vis / 255)
    if prog < 1:
        for seg in (seg1, seg2):
            if len(seg):
                hx, hy = seg[-1]
                if hy < fx.H - e:
                    cv2.circle(canvas, (int(hx), int(hy)), int(lw * 1.4), 255, -1, cv2.LINE_AA)
        a = canvas.astype(np.float32) * (vis / 255)
    _comp(fx, _rgba_from(gcol, a), 12 * S, 2.2, opacity=0.9)
    _comp(fx, _rgba_from(col, a))


# --------------------------------------------------------------------------
# 015 Echo Body
# --------------------------------------------------------------------------
@effect("echo-body", 15, "Echo Body", mask=True,
        opts={"copies": "number of ghosts (default 4)", "spacing": "px between ghosts at 1080p (default 150)", "side": "left or right (default: the side with more room)",
              "color": "ghost tint"})
def echo_body(fx):
    """Ghost copies of you trail to the side."""
    S = fx.S
    col = np.array(fx.color("color", "#7fb8ff"), np.float32)
    n = int(clamp(fx.opt("copies", 4), 1, 8))
    sp = fx.opt("spacing", 150.0) * S
    side = str(fx.opt("side", "")).lower()
    if side not in ("left", "right"):
        x, y, w, h = fx.face
        side = "left" if x > fx.W - (x + w) else "right"
    sg = -1 if side == "left" else 1
    m = fx.mask()
    hist = fx.state.setdefault("hist", [])
    lum = cv2.cvtColor(fx.frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    rim = np.clip((m - cv2.GaussianBlur(m, (0, 0), 5 * S)) * 4, 0, 1)
    tint = (lum[..., None] * 0.9 + 0.25) * col + rim[..., None] * 160
    hist.append((np.clip(tint, 0, 255).astype(np.uint8), m))
    lag = 2
    if len(hist) > n * lag + 1:
        hist.pop(0)
    env = min(ease_out(fx.t / 0.6), fx.outro(0.4))
    out = fx.frame
    for k in range(n, 0, -1):
        idx = max(0, len(hist) - 1 - k * lag)
        gt, gm = hist[idx]
        dx = sg * k * sp * env
        a = (0.8 - 0.13 * k) * env
        if a <= 0.01:
            continue
        ga = _shift(gm, dx, 0) * a
        out = cv2.blendLinear(out, _shift(gt, dx, 0), 1 - ga, ga)
    out = cv2.blendLinear(fx.frame, out, m, 1 - m)
    fx.frame = out


# --------------------------------------------------------------------------
# 016 Colour Isolation
# --------------------------------------------------------------------------
@effect("colour-isolation", 16, "Colour Isolation", mask=True,
        opts={"tint": "optional colour for the background (e.g. #baff72 for a duotone)", "pop": "extra colour on you 0-1 (default 0.35)"})
def colour_isolation(fx):
    """The scene goes black and white and you stay in colour."""
    W, H, S = fx.W, fx.H, fx.S
    m = fx.mask()
    cx, cy = fx.face_center
    Rmax = math.hypot(max(cx, W - cx), max(cy, H - cy))
    grow = ease_in_out(fx.t / 0.7)
    shrink = ease_in_out(fx.left / 0.5)
    R = Rmax * 1.05 * min(grow, shrink)
    if R <= 1:
        return
    if "d" not in fx.state or fx.state["d"][0] != (int(cx) // 8, int(cy) // 8):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        fx.state["d"] = ((int(cx) // 8, int(cy) // 8), np.hypot(xx - cx, yy - cy))
    dist = fx.state["d"][1]
    feather = 120 * S
    w = np.clip((R - dist) / feather, 0, 1)
    f = fx.frame.astype(np.float32)
    g = f @ np.array([0.299, 0.587, 0.114], np.float32)
    g = np.clip((g - 128) * 1.2 + 120, 0, 255)
    bw = np.repeat(g[..., None], 3, 2)
    tint = fx.opt("tint", "")
    if tint:
        tc = np.array(D.hex_rgb(tint), np.float32)
        bw = bw / 255 * (tc * 0.85 + 30)
    pop = fx.opt("pop", 0.35)
    gm = f.mean(2, keepdims=True)
    person = np.clip(gm + (f - gm) * (1 + pop * w[..., None]), 0, 255)
    bgw = (w * (1 - m))[..., None]
    out = person * (1 - bgw) + bw * bgw
    # bright ring at the wipe edge
    ring = np.clip(1 - np.abs(R - dist) / (10 * S), 0, 1) * (1 - m) * 0.35 * (1 if R < Rmax else 0)
    out = out + ring[..., None] * 255
    fx.frame = np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 017 Human Cutout
# --------------------------------------------------------------------------
def _torn_paper(w, h, rng, S):
    """Points of a torn paper rectangle, centred on 0,0."""
    pts = []
    for (x0, y0, x1, y1) in ((-w / 2, -h / 2, w / 2, -h / 2), (w / 2, -h / 2, w / 2, h / 2), (w / 2, h / 2, -w / 2, h / 2), (-w / 2, h / 2, -w / 2, -h / 2)):
        n = 26
        for i in range(n):
            t = i / n
            j = rng.uniform(-1, 1) * 16 * S
            nx, ny = (y1 - y0), -(x1 - x0)
            ln = math.hypot(nx, ny) or 1
            pts.append((x0 + (x1 - x0) * t + nx / ln * j, y0 + (y1 - y0) * t + ny / ln * j))
    return pts


@effect("human-cutout", 17, "Human Cutout", mask=True,
        opts={"color": "paper colour", "border": "sticker border in px at 1080p (default 16)", "doodles": "draw marker doodles (default true)"})
def human_cutout(fx):
    """You pop out of the frame as a paper cut-out sticker."""
    W, H, S = fx.W, fx.H, fx.S
    col = fx.color("color", "#baff72")
    bpx = fx.opt("border", 16.0) * S
    pop = ease_back(fx.t / 0.45, 2.2)
    vis = fx.outro(0.35)
    amt = clamp(min(ease_out(fx.t / 0.3), vis))
    if amt <= 0.003:
        return
    m = fx.mask()
    x, y, w, h = fx.face
    fcx = x + w / 2
    src = fx.frame
    # background: person painted out, dimmed and desaturated
    bg = _fill_person(src, m)
    gray = cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    bg = cv2.addWeighted(bg, 0.4 * 0.55, gray, 0.6 * 0.55, 0)
    # paper
    if "paper" not in fx.state:
        rng = np.random.default_rng(21)
        fx.state["paper"] = _torn_paper(w * 2.9, h * 3.1, rng, S)
    L = fx.layer()
    ang = math.radians(-7)
    pcx, pcy = fcx - w * 0.25, y + h * 1.45
    ps = lerp(0.6, 1.0, ease_back(fx.t / 0.4, 1.5))
    pts = [(pcx + (px * math.cos(ang) - py * math.sin(ang)) * ps, pcy + (px * math.sin(ang) + py * math.cos(ang)) * ps) for px, py in fx.state["paper"]]
    pd = ImageDraw.Draw(L)
    pd.polygon(pts, fill=D._rgba(col, 1))
    pd.line(pts + [pts[0]], fill=(250, 248, 240, 255), width=int(9 * S), joint="curve")
    keep = fx.frame
    fx.frame = bg
    sh = fx.layer()
    ImageDraw.Draw(sh).polygon([(px + 10 * S, py + 16 * S) for px, py in pts], fill=(0, 0, 0, 120))
    _comp(fx, sh, 0)
    _comp(fx, L)
    bg = fx.frame
    fx.frame = keep
    # sticker: you plus a white border
    k = max(3, int(bpx * 2)) | 1
    hard = (m > 0.5).astype(np.uint8)
    border = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    border = cv2.GaussianBlur(border, (0, 0), 1.2 * S)
    rgb = cv2.blendLinear(np.full_like(src, 255), src, 1 - m, m)
    alpha = np.maximum(border, m)
    s = 1 + 0.05 * pop
    rot = -2.5 * pop
    A = cv2.getRotationMatrix2D((fcx, H * 0.98), rot, s)
    rgbw = cv2.warpAffine(rgb, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    aw = cv2.warpAffine(alpha, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    # drop shadow, made at quarter size
    q = cv2.resize(_shift(aw, 14 * S, 20 * S), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    shd = cv2.resize(cv2.GaussianBlur(q, (0, 0), 3 * S), (W, H), interpolation=cv2.INTER_LINEAR) * 0.6
    bg = cv2.blendLinear(bg, np.zeros_like(bg), 1 - shd, shd)
    out = cv2.blendLinear(bg, rgbw, 1 - aw, aw)
    fx.frame = cv2.addWeighted(src, 1 - amt, out, amt, 0) if amt < 1 else out
    fx.M = np.vstack([A, [0, 0, 1]]) @ fx.M
    # marker doodles by the head
    if fx.opt("doodles", True):
        dp = ease_out((fx.t - 0.35) / 0.3) * vis
        if dp > 0:
            L = fx.layer()
            d = ImageDraw.Draw(L)
            x, y, w, h = fx.face
            hx, hy = x + w * 1.02, y - h * 0.02
            if hx > W - 90 * S:
                hx, hy = x - w * 0.02, y - h * 0.02
                dirs = (-1, -1)
            else:
                dirs = (1, -1)
            for j, a in enumerate((-60, -25, 10)):
                aa = math.radians(a if dirs[0] > 0 else 180 - a)
                r0, r1 = 70 * S, (70 + 85 * dp) * S
                d.line([(hx + r0 * math.cos(aa), hy + r0 * math.sin(aa)), (hx + r1 * math.cos(aa), hy + r1 * math.sin(aa))],
                       fill=D._rgba(col, vis), width=int(11 * S))
            _comp(fx, L)


# --------------------------------------------------------------------------
# 018 Depth Layers
# --------------------------------------------------------------------------
def _orb(r, col, blur=0.0):
    """A glossy sphere sprite with radius r."""
    n = int(r * 2 + 4)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    dx, dy = (xx - c) / r, (yy - c) / r
    d2 = dx * dx + dy * dy
    inside = np.clip((1 - np.sqrt(d2)) * r / 1.5, 0, 1)
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    light = np.clip(-0.5 * dx - 0.6 * dy + 0.62 * z, 0, 1)
    colf = np.array(col, np.float32)
    rgb = colf * (0.25 + 0.85 * light[..., None])
    spec = np.clip((light - 0.82) / 0.18, 0, 1) ** 2
    rim = np.clip((np.sqrt(d2) - 0.78) / 0.22, 0, 1) * np.clip(0.4 * dx + 0.5 * dy + 0.4, 0, 1)
    rgb = rgb + 255 * spec[..., None] * 0.9 + colf * rim[..., None] * 0.8
    a = inside * (0.9 + 0.1 * z)
    if blur > 0.5:
        pad = int(blur * 3)
        pm = np.dstack([rgb * a[..., None], a])
        pm = cv2.copyMakeBorder(pm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        pm = cv2.GaussianBlur(pm, (0, 0), blur)
        a = np.clip(pm[..., 3], 0, 1)
        rgb = pm[..., :3] / np.maximum(a, 1e-4)[..., None]
    return _rgba_from(rgb, a)


@effect("depth-layers", 18, "Depth Layers", mask=True,
        opts={"color": "main orb colour", "count": "orbs (default 8)"})
def depth_layers(fx):
    """Floating orbs sit in front of and behind you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    palette = [col, (155, 107, 255), (255, 170, 80), (110, 210, 255), col, (255, 110, 190), (155, 107, 255), col]
    # (dx, dy in face units, radius px, front?)
    layout = [(-1.7, 0.1, 95, True), (1.15, -0.85, 70, False), (-2.1, -1.0, 55, False), (-0.95, 3.0, 140, True),
              (1.35, 2.3, 80, True), (-0.3, -1.45, 40, False), (1.5, 0.6, 50, False), (-2.0, 2.0, 45, False)]
    n = int(clamp(fx.opt("count", 8), 1, len(layout)))
    if "orbs" not in fx.state:
        rng = np.random.default_rng(8)
        sprites = []
        for k in range(n):
            dx, dy, r, front = layout[k]
            rr = r * S
            sprites.append((_orb(rr, palette[k % len(palette)], blur=(3.5 * S if front and r > 120 else 0)), rng.uniform(0, 6.28)))
        fx.state["orbs"] = sprites
    x, y, w, h = fx.face
    fcx, fcy = x + w / 2, y + h / 2
    fb = _face_box(fx, 0.2)
    vis = fx.outro(0.35)
    back, front = fx.layer(), fx.layer()
    for k in range(n):
        dx, dy, r, isf = layout[k]
        spr, ph = fx.state["orbs"][k]
        p = ease_back(fx.stagger(k, 0.09, 0.5), 1.8) if fx.t < 1.5 else 1.0
        par = 1.6 if isf else 0.6
        ox = fcx + dx * w + math.sin(fx.t * 0.9 + ph) * 18 * S * par
        oy = fcy + dy * h + math.cos(fx.t * 1.2 + ph) * 22 * S * par
        rr = spr.width / 2
        ox = clamp(ox, rr * 0.4, fx.W - rr * 0.4)
        oy = clamp(oy, rr * 0.5, fx.H * 0.84)
        if isf and _hits((ox - rr, oy - rr, ox + rr, oy + rr), fb):
            ox = fb[0] - rr - 10 * S if ox < fcx else fb[2] + rr + 10 * S
        D.paste(front if isf else back, spr, (ox, oy), "mm", opacity=vis, scale=max(0.01, p * vis))
    _comp(fx, back, 22 * S, 0.8, behind=True)
    _comp(fx, front, 24 * S, 0.7)


# --------------------------------------------------------------------------
# 019 Moving Shadow
# --------------------------------------------------------------------------
@effect("moving-shadow", 19, "Moving Shadow", mask=True,
        opts={"side": "left or right (default: the side with more room)", "delay": "how far the shadow lags you, seconds (default 0.5)",
              "color": "wall light colour (default warm amber)", "strength": "shadow darkness 0-1 (default 0.7)"})
def moving_shadow(fx):
    """Your shadow moves on its own on the wall behind you."""
    W, H, S = fx.W, fx.H, fx.S
    col = np.array(fx.color("color", "#ffb15e"), np.float32)
    f = 4
    m = fx.mask()
    ms = cv2.resize(m, (W // f, H // f), interpolation=cv2.INTER_AREA)
    hist = fx.state.setdefault("hist", [])
    hist.append(ms)
    lagn = max(1, int(fx.opt("delay", 0.5) * fx.fps))
    if len(hist) > lagn + 1:
        hist.pop(0)
    old = hist[0]
    side = str(fx.opt("side", "")).lower()
    x, y, w, h = fx.face
    if side not in ("left", "right"):
        side = "left" if x > W - (x + w) else "right"
    sg = -1 if side == "left" else 1
    env = min(ease_out(fx.t / 0.6), fx.outro(0.4))
    t = fx.t
    # the shadow sways, leans and drifts on its own
    dx = sg * (0.2 * W + 0.06 * W * math.sin(t * 1.3)) * env
    dy = 0.03 * H * env
    rot = (-sg * 6 + 7 * math.sin(t * 0.9 + 1)) * env
    sc = 1.08 + 0.04 * math.sin(t * 0.7)
    pivot = ((x + w / 2) / f, H * 0.95 / f)
    A = cv2.getRotationMatrix2D(pivot, rot, sc)
    A[0, 2] += dx / f
    A[1, 2] += dy / f
    shadow = cv2.warpAffine(old, A, (W // f, H // f), flags=cv2.INTER_LINEAR, borderValue=0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 2.5 * S)
    shadow = cv2.resize(shadow, (W, H), interpolation=cv2.INTER_LINEAR)
    # warm light on the wall, centred on the shadow
    if "glow" not in fx.state:
        yy, xx = np.mgrid[0:H // f, 0:W // f].astype(np.float32)
        fx.state["grid"] = (xx, yy)
    xx, yy = fx.state["grid"]
    lx, ly = (x + w / 2 + dx * 0.8) / f, (y + h * 1.4) / f
    light = np.exp(-(((xx - lx) / (W * 0.45 / f)) ** 2 + ((yy - ly) / (H * 0.4 / f)) ** 2))
    light = cv2.resize(light, (W, H), interpolation=cv2.INTER_LINEAR)
    st = fx.opt("strength", 0.7)
    f32 = fx.frame.astype(np.float32)
    lit = f32 * (1 + 0.5 * light[..., None] * env) + col * 0.22 * light[..., None] * env
    wall = lit * (1 - st * shadow[..., None]) + np.array(INK, np.float32) * st * 0.3 * shadow[..., None]
    m3 = m[..., None]
    fx.frame = np.clip(f32 * m3 + wall * (1 - m3), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 020 Background Collapse
# --------------------------------------------------------------------------
@effect("background-collapse", 20, "Background Collapse", mask=True,
        opts={"color": "tunnel glow colour", "spin": "swirl strength (default 1.0)"})
def background_collapse(fx):
    """The background spirals into a tunnel behind you."""
    W, H, S = fx.W, fx.H, fx.S
    col = np.array(fx.color("color", "#baff72"), np.float32)
    spin = fx.opt("spin", 1.0)
    a = min(ease_in_out(fx.t / 0.9), fx.outro(0.5))
    if a <= 0.002:
        return
    f = 2
    w2, h2 = W // f, H // f
    if "grid" not in fx.state:
        yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
        fx.state["grid"] = (xx * f, yy * f)
    xx, yy = fx.state["grid"]
    x, y, w, h = fx.face
    c = np.array([x + w / 2, y + h * 0.7])
    pc = fx.state.get("c")
    c = c if pc is None else pc * 0.9 + c * 0.1
    fx.state["c"] = c
    cx, cy = float(c[0]), float(c[1])
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    th = np.arctan2(dy, dx)
    Rm = math.hypot(max(cx, W - cx), max(cy, H - cy))
    rn = np.clip(r / Rm, 0, 1)
    g = 0.55 * a
    rs = Rm * rn ** (1 - g)
    ths = th + spin * a * (3.2 * (1 - rn) ** 2 + 0.9 * fx.t)
    mx = (cx + rs * np.cos(ths)).astype(np.float32)
    my = (cy + rs * np.sin(ths)).astype(np.float32)
    mx = cv2.resize(mx, (W, H), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my, (W, H), interpolation=cv2.INTER_LINEAR)
    m = fx.mask()
    bg = _fill_person(fx.frame, m)
    warped = cv2.remap(bg, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    # spiral light arms and a dark tunnel throat
    arms = (0.5 + 0.5 * np.sin(9 * np.log(r / 40 + 1) - 5 * th - 4.5 * fx.t)) ** 6
    rings = (0.5 + 0.5 * np.sin(14 * np.log(r / 40 + 1) - 6 * fx.t)) ** 10
    pat = (arms * 0.8 + rings * 0.45) * np.clip(rn * 2.2, 0, 1) * a
    throat = 1 - 0.75 * np.clip(1 - rn / 0.45, 0, 1) ** 1.5 * a
    pat = cv2.resize(pat.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    throat = cv2.resize(throat.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    out = warped * throat[..., None] * (1 - 0.25 * a) + col * pat[..., None] * 0.85
    out = out * a + fx.frame.astype(np.float32) * (1 - a) if a < 1 else out
    m3 = m[..., None]
    fx.frame = np.clip(fx.frame * m3 + out * (1 - m3), 0, 255).astype(np.uint8)
