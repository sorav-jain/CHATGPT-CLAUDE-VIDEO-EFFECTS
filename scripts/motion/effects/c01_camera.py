"""001-010 Camera and movement."""
import math

from .. import draw as D  # noqa: F401
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


@effect("impact-zoom", 1, "Impact Zoom", opts={"zoom": "how far to punch in (default 1.35)"})
def impact_zoom(fx):
    """A fast punch-in lands on your key word, then eases back."""
    z = fx.opt("zoom", 1.35)
    hit = ease_back(fx.t / 0.22, 2.2)          # fast in, slight overshoot
    out = ease_in_out(fx.left / 0.45)          # ease back before the end
    k = 1 + (z - 1) * min(hit, out)
    blur = 22 * fx.S * max(0.0, 1 - fx.t / 0.12)
    fx.camera(zoom=k, blur=blur)


@effect("cinematic-drift", 2, "Cinematic Drift", opts={"zoom": "framing scale (default 1.12)", "drift": "side drift in px at 1080p (default 40)"})
def cinematic_drift(fx):
    """A slow, steady camera drift adds film-like movement."""
    z = fx.opt("zoom", 1.12)
    d = fx.opt("drift", 40.0) * fx.S
    v = ease_in_out(fx.p)
    fx.camera(zoom=lerp(1.0, z, min(1, fx.t / 0.6)) + 0.03 * v, dx=lerp(-d, d, v), cx=fx.W / 2, cy=fx.H * 0.42)


# --------------------------------------------------------------------------
# helpers local to this file
# --------------------------------------------------------------------------
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ..core import blend  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

INK = (17, 17, 28)
WHITE = (255, 255, 255)


def _soft_glow(L, radius, strength=1.0, f=4):
    """Fast glow: blur a downscaled premultiplied copy of the layer and put it under the layer."""
    a = np.asarray(L).astype(np.float32)
    H, W = a.shape[:2]
    al = a[..., 3:4] / 255.0
    pm = np.concatenate([a[..., :3] * al, al], 2)
    sw, sh = max(1, W // f), max(1, H // f)
    sm = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), max(0.6, radius / f))
    g = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR) * strength
    g[..., 3] = np.clip(g[..., 3], 0, 1)
    out = pm + g * (1 - al)
    oa = np.clip(out[..., 3:4], 0, 1)
    rgb = out[..., :3] / np.maximum(oa, 1e-4)
    res = np.concatenate([np.clip(rgb, 0, 255), oa * 255], 2).astype(np.uint8)
    return Image.fromarray(res, "RGBA")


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


def _fast_blur(img, sigma, f=4):
    """Big gaussian blur done at low resolution."""
    if sigma < 0.5:
        return img
    H, W = img.shape[:2]
    f = max(1, min(f, int(sigma / 1.5) or 1))
    sm = cv2.resize(img, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), max(0.5, sigma / f))
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)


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


def _corners(img, box, length, width, color, opacity=1.0):
    """Four L-shaped corner brackets around box."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    c = D._rgba(color, opacity)
    w = int(max(1, width))
    for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(x, y + sy * length), (x, y), (x + sx * length, y)], fill=c, width=w, joint="curve")
        r = w / 2
        for px, py in ((x, y + sy * length), (x + sx * length, y)):
            d.ellipse((px - r, py - r, px + r, py + r), fill=c)


def _set_affine(fx, A):
    """Record an extra 2x3 transform so face and mask follow the picture."""
    fx.M = np.vstack([A, [0, 0, 1]]) @ fx.M


# --------------------------------------------------------------------------
# 003 Snap Back
# --------------------------------------------------------------------------
@effect("snap-back", 3, "Snap Back",
        opts={"zoom": "how small the picture gets (default 0.66)", "color": "border colour", "at": "seconds into the effect when it snaps back (default ~60%)"})
def snap_back(fx):
    """The frame zooms out through layered borders, then snaps back to you."""
    S = fx.S
    kmin = clamp(fx.opt("zoom", 0.66), 0.3, 0.95)
    col = fx.color("color", "#baff72")
    t_out = 0.5
    ts = fx.opt("at", None, float)
    if ts is None:
        ts = max(t_out + 0.35, min(fx.dur * 0.6, fx.dur - 0.7))
    snap_d = 0.32
    if fx.t < ts:
        a = ease_out(fx.t / t_out)
        k = lerp(1.0, kmin, a) - 0.025 * clamp((fx.t - t_out) / max(0.1, ts - t_out))
        rot = -2.2 * a
    else:
        u = (fx.t - ts) / snap_d
        k0 = kmin - 0.025
        k = lerp(k0, 1.0, ease_back(u, 2.6)) if u < 1 else 1.0
        rot = lerp(-2.2, 0, ease_out(u))
        a = 1 - clamp(u)
    flash = 0.0
    if fx.t >= ts:
        flash = max(0.0, 1 - (fx.t - ts - snap_d * 0.6) / 0.35) if fx.t > ts + snap_d * 0.6 else 0.0
    if abs(k - 1) < 0.004 and flash <= 0:
        return
    cx, cy = fx.W / 2, fx.H * 0.46
    if k >= 1:
        fx.camera(zoom=k, cx=cx, cy=cy, blur=14 * S * flash)
    else:
        src = fx.frame
        bg = _fast_blur(src, 26 * S)
        bg = cv2.addWeighted(bg, 0.32, np.full_like(bg, INK), 0.25, 0)
        A = cv2.getRotationMatrix2D((cx, cy), rot, k)
        pic = cv2.warpAffine(src, A, (fx.W, fx.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mk = cv2.warpAffine(np.full((fx.H, fx.W), 255, np.uint8), A, (fx.W, fx.H), flags=cv2.INTER_LINEAR)
        # drop shadow under the picture
        sh = _fast_blur(mk, 30 * S).astype(np.float32) * (0.7 / 255)
        bg = cv2.blendLinear(bg, np.zeros_like(bg), 1 - sh, sh)
        # layered borders: frames the camera pulled back through
        L = fx.layer()
        d = ImageDraw.Draw(L)
        corners = np.array([[0, 0], [fx.W, 0], [fx.W, fx.H], [0, fx.H]], float)
        for j in range(5, 0, -1):
            kj = k * (1 + 0.085 * j * (0.4 + 0.6 * a))
            Aj = cv2.getRotationMatrix2D((cx, cy), rot * (1 + 0.5 * j), kj)
            pts = np.hstack([corners, np.ones((4, 1))]) @ Aj.T
            op = (1 - j / 6.5) * a
            c = col if j % 2 else WHITE
            d.line([tuple(p) for p in pts] + [tuple(pts[0])], fill=D._rgba(c, op * 0.85), width=int(max(2, (7 - j) * 1.3 * S)), joint="curve")
        m = mk.astype(np.float32) * (1 / 255.0)
        fx.frame = cv2.blendLinear(bg, pic, 1 - m, m)
        _set_affine(fx, A)
        _comp(fx, L, 16 * S, 1.4)
        # crisp border on the picture
        L2 = fx.layer()
        pts = np.hstack([corners, np.ones((4, 1))]) @ A.T
        ImageDraw.Draw(L2).line([tuple(p) for p in pts] + [tuple(pts[0])], fill=D._rgba(col, a), width=int(6 * S), joint="curve")
        _comp(fx, L2, 10 * S, 1.2)
    if flash > 0:
        L = fx.layer()
        m = 26 * S
        D.rounded(L, (m, m, fx.W - m, fx.H - m), 40 * S, None, col, 10 * S, flash)
        _comp(fx, L, 18 * S, 1.3)


# --------------------------------------------------------------------------
# 004 Focus Shift
# --------------------------------------------------------------------------
def _lens_sprite(size):
    """A camera lens seen from the front, drawn at 2x and scaled down."""
    s2 = int(size * 2)
    im = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = s2 / 2
    R = s2 * 0.48
    # barrel with ridges
    for k in range(18):
        r = R * (1 - k * 0.012)
        g = 34 + (14 if k % 2 else 0) + int(10 * math.sin(k))
        d.ellipse((c - r, c - r, c + r, c + r), fill=(g, g, g + 6, 255))
    r = R * 0.78
    d.ellipse((c - r, c - r, c + r, c + r), fill=(14, 14, 20, 255))
    r = R * 0.74
    d.ellipse((c - r, c - r, c + r, c + r), outline=(90, 90, 100, 255), width=int(s2 * 0.006))
    # glass: dark core with coloured coating rings
    for k in range(40):
        r = R * 0.7 * (1 - k / 40)
        v = k / 40
        col = (int(lerp(20, 60, v)), int(lerp(18, 30, v)), int(lerp(40, 110, v)), 255)
        d.ellipse((c - r, c - r, c + r, c + r), fill=col)
    for (a0, a1, cc, rr) in ((200, 260, (186, 255, 114, 200), 0.62), (20, 70, (190, 120, 255, 180), 0.55),
                             (290, 330, (120, 220, 255, 160), 0.4), (110, 150, (255, 160, 90, 150), 0.48)):
        r = R * rr
        d.arc((c - r, c - r, c + r, c + r), a0, a1, fill=cc, width=int(s2 * 0.018))
    r = R * 0.16
    d.ellipse((c - r, c - r, c + r, c + r), fill=(6, 6, 10, 255))
    # highlight
    hl = Image.new("RGBA", (s2, s2), (0, 0, 0, 0))
    ImageDraw.Draw(hl).ellipse((c - R * 0.48, c - R * 0.55, c - R * 0.08, c - R * 0.3), fill=(255, 255, 255, 170))
    hl = hl.filter(D.ImageFilter.GaussianBlur(s2 * 0.02))
    im.alpha_composite(hl)
    d = ImageDraw.Draw(im)
    d.text((c, c + R * 0.86), "50mm  1:1.4", font=D.font("mono", s2 * 0.035), fill=(200, 200, 210, 200), anchor="mm")
    return im.resize((int(size), int(size)), Image.LANCZOS)


@effect("focus-shift", 4, "Focus Shift", text="AF",
        opts={"x": "lens centre 0-1 across (default 0.2)", "y": "lens centre 0-1 down (default 0.8)", "image": "PNG to use as the foreground object instead of a lens",
              "blur": "max blur in px at 1080p (default 16)", "color": "focus box colour"})
def focus_shift(fx):
    """Focus racks from a foreground object to you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    if "obj" not in fx.state:
        size = 620 * S
        path = fx.opt("image", "")
        spr = None
        if path:
            try:
                spr = Image.open(path).convert("RGBA")
                sc = size / max(spr.size)
                spr = spr.resize((max(1, int(spr.width * sc)), max(1, int(spr.height * sc))), Image.LANCZOS)
            except Exception:
                spr = None
        fx.state["obj"] = spr or _lens_sprite(size)
    obj = fx.state["obj"]
    maxb = fx.opt("blur", 16.0) * S
    r = ease_in_out((fx.t - 0.55) / 0.9)            # 0 = object sharp, 1 = you sharp
    enter = ease_out(fx.t / 0.45)
    leave = fx.outro(0.4)
    vis = min(enter, leave)
    # background (you) blur: comes in with the object, racks out
    bgb = (1 - r) * enter
    if bgb > 0.01:
        bl = _fast_blur(fx.frame, maxb)
        fx.frame = (fx.frame * (1 - bgb) + bl * bgb).astype(np.uint8)
        fx.frame = _lut_grade(fx.frame, "moody", 0.35 * bgb)
    ox = fx.opt("x", 0.2) * fx.W - (1 - vis) * 520 * S
    oy = fx.opt("y", 0.8) * fx.H + (1 - vis) * 380 * S
    ob = r * 13 * S
    spr = obj
    if ob > 0.6:
        a = np.asarray(obj).astype(np.float32)
        al = a[..., 3:4] / 255
        pm = np.concatenate([a[..., :3] * al, al], 2)
        pad = int(ob * 3)
        pm = cv2.copyMakeBorder(pm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        pm = cv2.GaussianBlur(pm, (0, 0), ob)
        oa = np.clip(pm[..., 3:4], 0, 1)
        spr = Image.fromarray(np.concatenate([pm[..., :3] / np.maximum(oa, 1e-4), oa * 255], 2).clip(0, 255).astype(np.uint8), "RGBA")
    L = fx.layer()
    D.paste(L, spr, (ox, oy), "mm", opacity=1.0, rotate=0)
    _comp(fx, L)
    # focus box travels from the object to the face
    fx_, fy_, fw, fh = fx.face
    fcx, fcy = fx_ + fw / 2, fy_ + fh / 2
    u = ease_in_out((fx.t - 0.45) / 0.85)
    bx, by = lerp(ox, fcx, u), lerp(oy, fcy, u)
    bw = lerp(obj.width * 0.62, fw * 1.25, u)
    bh = lerp(obj.width * 0.62, fh * 1.25, u)
    lock = ease_back((fx.t - 1.3) / 0.3)
    bv = min(ease_out((fx.t - 0.1) / 0.3), fx.outro(0.3))
    if bv > 0:
        L = fx.layer()
        grow = 1 + 0.12 * (1 - lock) * (fx.t > 1.3)
        box = (bx - bw / 2 * grow, by - bh / 2 * grow, bx + bw / 2 * grow, by + bh / 2 * grow)
        c = col if fx.t > 1.3 else WHITE
        _corners(L, box, min(bw, bh) * 0.2, 5 * S, c, bv)
        lab = fx.text or "AF"
        D.pill(L, lab + (" LOCKED" if fx.t > 1.3 else ""), (box[0], box[1] - 36 * S), 34 * S, c if fx.t > 1.3 else (17, 17, 28, 200),
               INK if fx.t > 1.3 else WHITE, "mono", opacity=bv, anchor="lm")
        _comp(fx, L)


# --------------------------------------------------------------------------
# 005 Documentary Shake
# --------------------------------------------------------------------------
@effect("documentary-shake", 5, "Documentary Shake", text="REC",
        opts={"amount": "shake strength (default 1.0)", "color": "accent colour for the frame text", "time": "timecode to start from, e.g. 00:12:04"})
def documentary_shake(fx):
    """Handheld shake with a REC frame for a raw, on-the-ground feel."""
    S = fx.S
    amt = fx.opt("amount", 1.0)
    vis = fx.vis(0.35, 0.35)
    if "ph" not in fx.state:
        rng = np.random.default_rng(11)
        fx.state["ph"] = rng.uniform(0, 2 * math.pi, 9)
    ph = fx.state["ph"]
    t = fx.t

    def n(o):
        return (0.6 * math.sin(2 * math.pi * 0.7 * t + ph[o]) + 0.28 * math.sin(2 * math.pi * 1.9 * t + ph[o + 1])
                + 0.12 * math.sin(2 * math.pi * 4.7 * t + ph[o + 2]))
    A = amt * vis
    dx, dy, rot = n(0) * 24 * S * A, n(3) * 18 * S * A, n(6) * 0.7 * A
    fx.camera(zoom=1 + 0.09 * vis, cx=fx.W / 2, cy=fx.H / 2, dx=dx, dy=dy, rot=rot)
    fx.frame = _lut_grade(fx.frame, "film", 0.6 * vis)
    # light grain from a few cached noise frames
    if "grain" not in fx.state:
        rng = np.random.default_rng(3)
        gs = []
        for _ in range(4):
            g = rng.normal(128, 40, (fx.H // 2, fx.W // 2)).clip(0, 255).astype(np.uint8)
            g = cv2.resize(g, (fx.W, fx.H), interpolation=cv2.INTER_NEAREST)
            gs.append(cv2.merge([g, g, g]))
        fx.state["grain"] = gs
    amt = 0.13 * vis
    fx.frame = cv2.addWeighted(fx.frame, 1.0, fx.state["grain"][fx.i % 4], amt, -128 * amt)
    # REC frame
    L = fx.layer()
    m = 56 * S
    _corners(L, (m, m * 1.6, fx.W - m, fx.H - m * 2.2), 120 * S, 6 * S, WHITE, vis * 0.95)
    blink = 1.0 if int(fx.t * 2) % 2 == 0 else 0.25
    d = ImageDraw.Draw(L)
    rx, ry = m + 52 * S, m * 1.6 + 70 * S
    rr = 15 * S
    d.ellipse((rx - rr, ry - rr, rx + rr, ry + rr), fill=D._rgba((255, 48, 64), vis * blink))
    D.text(L, fx.text or "REC", (rx + 32 * S, ry + 2 * S), 44 * S, "sans-black", WHITE, "lm", opacity=vis, stroke=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 140))
    # timecode
    base = 0
    tc = str(fx.opt("time", "00:12:04"))
    try:
        hh, mm, ss = [int(x) for x in tc.split(":")[:3]]
        base = hh * 3600 + mm * 60 + ss
    except Exception:
        pass
    sec = base + fx.t
    fr = int((sec % 1) * 25)
    sec = int(sec)
    code = f"{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}:{fr:02d}"
    D.text(L, code, (rx - rr, ry + 58 * S), 36 * S, "mono", fx.color("color", "#ffffff"), "lm", opacity=vis, stroke=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 140))
    # battery
    bx1, by = fx.W - m - 52 * S, ry
    bw, bh = 74 * S, 36 * S
    D.rounded(L, (bx1 - bw, by - bh / 2, bx1, by + bh / 2), 7 * S, None, WHITE, 4 * S, vis)
    D.rounded(L, (bx1, by - 8 * S, bx1 + 7 * S, by + 8 * S), 2 * S, WHITE, None, 0, vis)
    lvl = 0.72
    D.rounded(L, (bx1 - bw + 8 * S, by - bh / 2 + 8 * S, bx1 - bw + 8 * S + (bw - 16 * S) * lvl, by + bh / 2 - 8 * S), 3 * S, WHITE, None, 0, vis)
    D.text(L, "4K 25", (bx1 - bw - 22 * S, by + 2 * S), 34 * S, "mono", WHITE, "rm", opacity=vis, stroke=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 140))
    # centre cross, very faint
    cx, cy = fx.W / 2, fx.H / 2
    d.line([(cx - 22 * S, cy), (cx + 22 * S, cy)], fill=D._rgba(WHITE, 0.35 * vis), width=int(3 * S))
    d.line([(cx, cy - 22 * S), (cx, cy + 22 * S)], fill=D._rgba(WHITE, 0.35 * vis), width=int(3 * S))
    _comp(fx, L)


# --------------------------------------------------------------------------
# 006 Digital Dolly
# --------------------------------------------------------------------------
@effect("digital-dolly", 6, "Digital Dolly", mask=True,
        opts={"zoom": "how far the dolly pushes (default 1.14)", "color": "grid colour", "dark": "background darkening 0-1 (default 0.7)"})
def digital_dolly(fx):
    """A virtual dolly push with a glowing grid behind you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    z = fx.opt("zoom", 1.14)
    vis = fx.vis(0.5, 0.4)
    k = 1 + (z - 1) * ease_in_out(fx.t / max(0.8, fx.dur - 0.4)) * fx.outro(0.45)
    fx.camera(zoom=k, cx=fx.W / 2, cy=fx.H * 0.4)
    fx_, fy_, fw, fh = fx.face
    vx = lerp(fx.W / 2, fx_ + fw / 2, 0.5)
    hy = fy_ + fh * 1.05                     # horizon a little under the chin
    # darken the room behind you
    dk = fx.opt("dark", 0.7) * 0.95 * vis
    if dk > 0:
        m = fx.mask()[..., None]
        k = (1 - dk * (1 - m)).astype(np.float32)
        fx.frame = (fx.frame * k + np.array(INK, np.float32) * (dk * (1 - m))).astype(np.uint8)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    lw = max(2, int(3 * S))
    speed = 0.9
    # floor and ceiling
    for sgn, edge in ((1, fx.H), (-1, 0)):
        span = abs(edge - hy)
        n = 13
        for j in range(-n, n + 1):
            x_far = vx + j * 34 * S
            x_near = vx + j * 340 * S
            d.line([(x_far, hy + sgn * 8 * S), (x_near, edge)], fill=D._rgba(col, 0.7 if sgn > 0 else 0.4), width=lw)
        for j in range(14):
            zz = ((j + (fx.t * speed) % 1.0) / 14.0)
            depth = zz ** 1.7
            y = hy + sgn * (8 * S + span * depth)
            a = clamp(depth * 3)
            d.line([(0, y), (fx.W, y)], fill=D._rgba(col, (0.85 if sgn > 0 else 0.45) * a), width=lw)
    # bright horizon and a soft bloom at the vanishing point
    B = Image.new("RGBA", (int(800 * S), int(320 * S)), (0, 0, 0, 0))
    ImageDraw.Draw(B).ellipse((40 * S, 40 * S, 760 * S, 280 * S), fill=D._rgba(col, 0.5))
    if "bloom" not in fx.state:
        fx.state["bloom"] = B.filter(D.ImageFilter.GaussianBlur(50 * S))
    D.paste(L, fx.state["bloom"], (vx, hy), "mm", opacity=0.45)
    d.line([(0, hy), (fx.W, hy)], fill=D._rgba(WHITE, 0.9), width=int(4 * S))
    # reveal the grid from the horizon outwards
    rv = ease_out(fx.t / 0.7)
    if rv < 1:
        arr = np.asarray(L).copy()
        yy = np.abs(np.arange(fx.H) - hy)[:, None]
        cut = rv * max(hy, fx.H - hy) * 1.05
        arr[..., 3] = (arr[..., 3] * np.clip((cut - yy) / (60 * S), 0, 1)).astype(np.uint8)
        L = Image.fromarray(arr, "RGBA")
    _comp(fx, L, 14 * S, 1.6, behind=True, opacity=vis)


# --------------------------------------------------------------------------
# 007 Rhythm Zoom
# --------------------------------------------------------------------------
@effect("rhythm-zoom", 7, "Rhythm Zoom", mask=True,
        opts={"bpm": "beats per minute of the music (default 120)", "offset": "seconds of the first beat after the start (default 0)",
              "zoom": "punch per beat (default 0.06)", "color": "ring colour", "color2": "second ring colour (default white)"})
def rhythm_zoom(fx):
    """Pulsing zooms and a beat ring that move with the music."""
    S = fx.S
    col = np.array(fx.color("color", "#baff72"), float)
    col2 = np.array(fx.color("color2", "#ffffff"), float)
    bpm = max(30.0, fx.opt("bpm", 120.0))
    bt = (fx.t - fx.opt("offset", 0.0)) * bpm / 60
    beat = int(math.floor(bt))
    ph = bt - beat if bt >= 0 else 1.0
    kick = math.exp(-ph * 5.5)
    vis = fx.vis(0.3, 0.35)
    zp = fx.opt("zoom", 0.06)
    fx.camera(zoom=1 + (0.025 + zp * kick) * vis)
    fx_, fy_, fw, fh = fx.face
    cx, cy = fx_ + fw / 2, fy_ + fh * 0.45
    R = max(fw, fh) * 0.78
    if "seed" not in fx.state:
        fx.state["seed"] = np.random.default_rng(5).uniform(0.2, 1.0, (4096, 72))
    vals = fx.state["seed"][beat % 4096] if beat >= 0 else np.zeros(72)
    prev = fx.state["seed"][(beat - 1) % 4096]
    N = 72
    L = fx.layer()
    d = ImageDraw.Draw(L)
    grow = ease_back(fx.t / 0.45) * fx.outro(0.35)
    Rr = R * (0.7 + 0.3 * grow) * (1 + 0.04 * kick)
    lw = max(3, int(9 * S))
    for i in range(N):
        a = -math.pi / 2 + i * 2 * math.pi / N
        v = lerp(prev[i], vals[i], clamp(ph * 6)) * (0.35 + 0.65 * kick) + 0.08 * math.sin(fx.t * 6 + i * 0.7)
        v = max(0.05, v)
        ln = (16 + 110 * v) * S * grow
        f = 0.5 + 0.5 * math.cos(a * 2 + fx.t * 1.5)
        c = tuple(int(x) for x in col * f + col2 * (1 - f))
        r0 = Rr + 10 * S
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + (r0 + ln) * math.cos(a), cy + (r0 + ln) * math.sin(a))],
               fill=D._rgba(c, vis), width=lw)
    d.ellipse((cx - Rr, cy - Rr, cx + Rr, cy + Rr), outline=D._rgba(tuple(int(x) for x in col), vis), width=int(5 * S))
    # beat ripple
    rr = Rr + 40 * S + ph * 260 * S
    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=D._rgba(tuple(int(x) for x in col2), vis * (1 - ph) * 0.8), width=int(4 * S))
    _comp(fx, L, 14 * S, 1.5, behind=True)


# --------------------------------------------------------------------------
# 008 Speaker Follow
# --------------------------------------------------------------------------
@effect("speaker-follow", 8, "Speaker Follow", text="TRACKING",
        opts={"zoom": "reframe zoom (default 1.22)", "color": "bracket colour", "y": "where to put your face, 0-1 down (default 0.36)"})
def speaker_follow(fx):
    """Tracking brackets lock onto your face and the frame follows you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    z = fx.opt("zoom", 1.22)
    env = ease_in_out(fx.t / 0.7) * fx.outro(0.45)
    fx_, fy_, fw, fh = fx.face
    fc = np.array([fx_ + fw / 2, fy_ + fh / 2])
    sm = fx.state.get("c")
    sm = fc if sm is None else sm * 0.8 + fc * 0.2
    fx.state["c"] = sm
    ty = fx.opt("y", 0.36) * fx.H
    fx.camera(zoom=1 + (z - 1) * env, cx=sm[0], cy=sm[1], dx=(fx.W / 2 - sm[0]) * env, dy=(ty - sm[1]) * env)
    fx_, fy_, fw, fh = fx.face
    cx, cy = fx_ + fw / 2, fy_ + fh / 2
    lock = ease_back((fx.t - 0.15) / 0.5, 1.4)
    vis = min(ease_out(fx.t / 0.25), fx.outro(0.3))
    sc = lerp(2.0, 1.0, lock)
    bw, bh = fw * 1.35 * sc, fh * 1.3 * sc
    mg = 24 * S
    box = (max(mg, cx - bw / 2), max(mg, cy - bh / 2), min(fx.W - mg, cx + bw / 2), min(fx.H - mg, cy + bh / 2))
    L = fx.layer()
    locked = fx.t > 0.7
    c = col if locked else WHITE
    _corners(L, box, min(bw, bh) * 0.18, 7 * S, c, vis)
    d = ImageDraw.Draw(L)
    # side ticks
    for (x, y, dx_, dy_) in ((box[0], cy, -1, 0), (box[2], cy, 1, 0), (cx, box[1], 0, -1), (cx, box[3], 0, 1)):
        d.line([(x, y), (x + dx_ * 26 * S, y + dy_ * 26 * S)], fill=D._rgba(c, vis * 0.9), width=int(4 * S))
    # label
    lab = (fx.text or "TRACKING") if not locked else "LOCKED"
    if locked and fx.text and fx.text != "TRACKING":
        lab = fx.text
    tw, th = D.text_size(lab, "mono", 34 * S)
    lx = clamp(box[0], 30 * S, fx.W - tw - 90 * S)
    ly = max(60 * S, box[1] - 44 * S)
    D.pill(L, lab, (lx, ly), 34 * S, c, INK, "mono", opacity=vis, anchor="lm")
    D.text(L, f"x{int(cx):04d} y{int(cy):04d}", (box[2], box[3] + 34 * S), 34 * S, "mono", c, "rm", opacity=vis * 0.9, stroke=max(1, int(2 * S)), stroke_fill=(0, 0, 0, 140))
    _comp(fx, L, 8 * S, 0.8)


# --------------------------------------------------------------------------
# 009 Perspective Tilt
# --------------------------------------------------------------------------
def _tilt_h(W, H, yaw, pitch, roll, f):
    cx, cy = W / 2, H / 2
    a, b, c = math.radians(pitch), math.radians(yaw), math.radians(roll)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    dst = []
    for x, y in src:
        P = R @ np.array([x - cx, y - cy, 0.0])
        zz = f + P[2]
        dst.append([cx + f * P[0] / zz, cy + f * P[1] / zz])
    return cv2.getPerspectiveTransform(src, np.array(dst, np.float32))


def _covers(Hm, W, H):
    inv = np.linalg.inv(Hm)
    pts = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1], [W / 2, 0, 1], [W / 2, H, 1], [0, H / 2, 1], [W, H / 2, 1]], float) @ inv.T
    pts = pts[:, :2] / pts[:, 2:3]
    return pts[:, 0].min() >= -1 and pts[:, 1].min() >= -1 and pts[:, 0].max() <= W + 1 and pts[:, 1].max() <= H + 1


@effect("perspective-tilt", 9, "Perspective Tilt",
        opts={"angle": "tilt in degrees (default 18)", "side": "left or right (default: towards the face)", "color": "edge light colour"})
def perspective_tilt(fx):
    """The frame tilts in 3D for a dramatic angle."""
    W, H, S = fx.W, fx.H, fx.S
    ang = fx.opt("angle", 18.0)
    col = fx.color("color", "#baff72")
    side = str(fx.opt("side", "")).lower()
    if side not in ("left", "right"):
        # swing the far edge away from the face so the face side comes towards the viewer
        side = "left" if fx.face_center[0] > W / 2 else "right"
    sg = 1 if side == "right" else -1
    env = min(ease_back(fx.t / 0.6, 1.3), fx.outro(0.45))
    if abs(env) < 1e-3:
        return
    drift = 0.1 * math.sin(fx.t * 1.3)
    yaw = sg * ang * env * (1 + drift)
    pitch = ang * 0.35 * env
    roll = -sg * ang * 0.22 * env
    Hm = _tilt_h(W, H, yaw, pitch, roll, W * 1.6)
    s = lerp(1.0, 0.9, clamp(abs(env)))
    Sm = np.array([[s, 0, W / 2 * (1 - s)], [0, s, H * 0.48 * (1 - s)], [0, 0, 1]])
    Hs = Sm @ Hm
    src = fx.frame
    bg = _fast_blur(src, 30 * S)
    bg = cv2.addWeighted(bg, 0.35, np.full_like(bg, INK), 0.3, 0)
    # light falls off towards the far side
    if "grad" not in fx.state:
        fx.state["grad"] = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    g = 1 - 0.28 * clamp(abs(env)) * np.clip(fx.state["grad"] * sg, 0, 1)
    pic = cv2.warpPerspective(src, Hs, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mk = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hs, (W, H), flags=cv2.INTER_LINEAR)
    sh = _fast_blur(np.roll(mk, int(30 * S), 0), 34 * S).astype(np.float32) * (0.75 / 255)
    bg = cv2.blendLinear(bg, np.zeros_like(bg), 1 - sh, sh)
    m = mk.astype(np.float32) * (1 / 255.0)
    dark = (1 - np.repeat(g, H, 0)).astype(np.float32)
    pic = cv2.blendLinear(pic, np.zeros_like(pic), 1 - dark, dark)
    fx.frame = cv2.blendLinear(bg, pic, 1 - m, m)
    # glowing edge on the card
    pts = cv2.perspectiveTransform(np.array([[[0, 0], [W, 0], [W, H], [0, H]]], np.float32), Hs)[0]
    L = fx.layer()
    ImageDraw.Draw(L).line([tuple(p) for p in pts] + [tuple(pts[0])], fill=D._rgba(col, clamp(env)), width=int(5 * S), joint="curve")
    _comp(fx, L, 12 * S, 1.3)
    # keep face tracking right for effects after this one
    fx_, fy_, fw, fh = fx.face
    p = np.array([[fx_, fy_], [fx_ + fw, fy_], [fx_, fy_ + fh]], np.float32)
    q = cv2.perspectiveTransform(p[None], Hs)[0].astype(np.float32)
    _set_affine(fx, cv2.getAffineTransform(p, q))


# --------------------------------------------------------------------------
# 010 Vertigo Push
# --------------------------------------------------------------------------
@effect("vertigo-push", 10, "Vertigo Push", mask=True,
        opts={"zoom": "how far the background moves (default 1.6)", "streaks": "radial streak strength 0-2 (default 1)", "color": "streak colour (default white)"})
def vertigo_push(fx):
    """The background stretches away while you stay the same size."""
    W, H = fx.W, fx.H
    zmax = fx.opt("zoom", 1.6)
    fade = fx.outro(0.4)
    u = ease_in_out(fx.t / max(0.6, fx.dur - 0.2))
    z = 1 + (zmax - 1) * u
    speed = (zmax - 1) * 6 * u * (1 - u) * fx.opt("streaks", 1.0)
    m = fx.mask()
    person = fx.frame
    bg = _fill_person(fx.frame, m)
    fx_, fy_, fw, fh = fx.face
    cx, cy = lerp(fx_ + fw / 2, W / 2, 0.7), fy_ + fh * 0.6
    # zoom the background (with a radial streak blur) at half size; it is soft anyway
    h2, w2 = H // 2, W // 2
    half = cv2.resize(bg, (w2, h2), interpolation=cv2.INTER_AREA)
    n = 6
    acc = None
    for i in range(n):
        zi = z * (1 + 0.04 * i * speed)
        A = cv2.getRotationMatrix2D((cx / 2, cy / 2), 0, zi)
        wi = cv2.warpAffine(half, A, (w2, h2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        acc = wi.astype(np.float32) if acc is None else cv2.add(acc, wi.astype(np.float32))
    # tunnel vignette deepens with the push
    if "vig" not in fx.state:
        yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
        fx.state["vig"] = (((xx - cx / 2) / w2) ** 2 + ((yy - cy / 2) / h2) ** 2)
    v = 1 - np.clip(fx.state["vig"] * 1.6 * u, 0, 0.55)
    acc = acc * (v[..., None] / n)
    out = cv2.resize(np.clip(acc, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    # light streaks rushing out of the vanishing point
    if "streaks" not in fx.state:
        rng = np.random.default_rng(9)
        fx.state["streaks"] = [(rng.uniform(0, 2 * math.pi), rng.uniform(0, 1), rng.uniform(0.5, 1.0)) for _ in range(70)]
    sp = min(1.0, (zmax - 1) * 6 * u * (1 - u) * 1.6 + 0.25 * u) * fx.opt("streaks", 1.0)
    if sp > 0.02:
        L = fx.layer()
        d = ImageDraw.Draw(L)
        R = math.hypot(W, H) * 0.6
        col = fx.color("color", "#ffffff")
        for a, o, v in fx.state["streaks"]:
            ph = (o + fx.t * 0.8 * v) % 1.0
            r0 = R * (0.15 + ph ** 1.6)
            r1 = r0 + R * 0.4 * ph * v
            d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))],
                   fill=D._rgba(col, sp * 0.55 * ph), width=max(2, int(4 * fx.S * (0.5 + ph))))
        keep = fx.frame
        fx.frame = out
        _comp(fx, L, 6 * fx.S, 1.0)
        out = fx.frame
        fx.frame = keep
    if fade < 1:
        out = cv2.addWeighted(out, fade, bg, 1 - fade, 0)
    fx.frame = cv2.blendLinear(out, person, 1 - m, m)
