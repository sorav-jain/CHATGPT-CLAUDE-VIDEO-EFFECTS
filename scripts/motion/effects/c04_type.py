"""031-040 Kinetic typography."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401

INK = (17, 17, 28)
LIME = (186, 255, 114)
WHITE = (255, 255, 255)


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


def _text_mask(s, kind, size, pad):
    """White-on-black 'L' mask of a string with `pad` px around it. Returns (mask, (w, h) of the text)."""
    tw, th = D.text_size(s, kind, size)
    m = Image.new("L", (int(tw + pad * 2), int(th + pad * 2)), 0)
    ImageDraw.Draw(m).text((m.width / 2, m.height / 2), s, font=D.font(kind, size), fill=255, anchor="mm")
    return m, (tw, th)


_STEXT = {}


def _stext(L, s, xy, size, kind, fill, anchor="mm", opacity=1.0, shadow=0):
    """D.text with a soft shadow, but blurring only a small sprite instead of a full-frame layer."""
    if opacity <= 0.005:
        return
    f = D.font(kind, size)
    key = (s, kind, int(size), tuple(fill), int(shadow))
    if key not in _STEXT:
        l, t, r, b = f.getbbox(s, anchor="mm")
        pad = int(shadow * 3) + 4
        w, h = int(r - l) + pad * 2, int(b - t) + pad * 2
        spr = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        c = (pad - l, pad - t)
        if shadow:
            sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(sh).text((c[0], c[1] + shadow * 0.4), s, font=f, fill=(0, 0, 0, 150), anchor="mm")
            spr.alpha_composite(sh.filter(ImageFilter.GaussianBlur(shadow)))
        ImageDraw.Draw(spr).text(c, s, font=f, fill=D._rgba(fill), anchor="mm")
        if len(_STEXT) > 64:
            _STEXT.clear()
        _STEXT[key] = (spr, c)
    spr, c = _STEXT[key]
    w, h = spr.size
    x, y = xy
    tw = f.getlength(s)
    if anchor[0] == "l":
        x += tw / 2
    elif anchor[0] == "r":
        x -= tw / 2
    D.paste(L, spr, (x - c[0] + w / 2, y - c[1] + h / 2), opacity=opacity)


def _warp_to(L, sprite, quad, fx_w, fx_h):
    """Perspective-warp an RGBA numpy sprite onto quad (tl, tr, br, bl) and composite it into layer L."""
    q = np.array(quad, np.float32)
    x0, y0 = int(max(0, math.floor(q[:, 0].min()))), int(max(0, math.floor(q[:, 1].min())))
    x1, y1 = int(min(fx_w, math.ceil(q[:, 0].max()) + 1)), int(min(fx_h, math.ceil(q[:, 1].max()) + 1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    h, w = sprite.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(src, q - np.array([x0, y0], np.float32))
    out = cv2.warpPerspective(sprite, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    L.alpha_composite(Image.fromarray(out, "RGBA"), (x0, y0))


@effect("word-impact", 31, "Word Impact", text="CREATE", opts={"color": "word colour", "y": "0-1 down (default under the chin)"})
def word_impact(fx):
    """One bold word slams in with sparks."""
    word = fx.text or "CREATE"
    col = fx.color("color", "#baff72")
    y = fx.opt("y", None, float)
    cy = y * fx.H if y is not None else D.below_face(fx, 0.55)
    s = 1 + 1.6 * (1 - ease_out(fx.t / 0.16))
    shake = 14 * fx.S * math.sin(fx.t * 90) * max(0, 1 - fx.t / 0.3)
    vis = fx.outro(0.25)
    L = fx.layer()
    size = D.fit_size(word, "display", 230 * fx.S, fx.W * 0.86)
    D.text(L, word, (fx.W / 2 + shake, cy), size * s, "display", col, stroke=int(6 * fx.S), stroke_fill=(17, 17, 28), shadow=int(18 * fx.S), opacity=vis * min(1, fx.t / 0.05))
    rng = D.noise_rng(fx)
    if "sparks" not in fx.state:
        fx.state["sparks"] = [(rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.4)) for _ in range(26)]
    sp = clamp((fx.t - 0.1) / 0.45)
    if 0 < sp < 1:
        d = D.ImageDraw.Draw(L)
        for a, v in fx.state["sparks"]:
            r0 = 120 * fx.S + 380 * fx.S * v * ease_out(sp)
            r1 = r0 + 60 * fx.S * (1 - sp)
            d.line([(fx.W / 2 + r0 * math.cos(a), cy + r0 * 0.6 * math.sin(a)), (fx.W / 2 + r1 * math.cos(a), cy + r1 * 0.6 * math.sin(a))],
                   fill=D._rgba((255, 214, 90), 1 - sp), width=int(6 * fx.S))
    fx.over(D.glow(L, 10 * fx.S, 0.6))



# --------------------------------------------------------------------------
# 032 Letter Scramble
# --------------------------------------------------------------------------

def _keycap(k, S, col):
    pad = int(18 * S)
    im = Image.new("RGBA", (int(k) + pad * 2, int(k) + pad * 2), (0, 0, 0, 0))
    D.drop_shadow(im, (pad, pad, pad + k, pad + k), int(18 * S), int(12 * S), offset=(0, int(12 * S)), color=(0, 0, 0, 150))
    D.rounded(im, (pad, pad + 8 * S, pad + k, pad + k), 20 * S, (8, 8, 14, 255))                      # key wall
    D.rounded(im, (pad, pad, pad + k, pad + k - 8 * S), 20 * S, (40, 40, 62, 255), col + (170,), max(2, int(3 * S)))
    return im


@effect("letter-scramble", 32, "Letter Scramble", text="PROMPT",
        opts={"x": "hands position 0-1 across", "y": "hands position 0-1 down", "color": "key glow colour"})
def letter_scramble(fx):
    """Keyboard letters scatter and reform around your hands."""
    S = fx.S
    col = fx.color("color", "#baff72")
    word = (fx.text or "PROMPT").upper()[:12]
    n = len(word)
    gap = 14 * S
    k = min(140 * S, (fx.W * 0.9 - gap * (n - 1)) / max(1, n))
    st = fx.state
    if st.get("k") != int(k):
        st["k"] = int(k)
        st["cap"] = _keycap(int(k), S, col)
        st["lit"] = _keycap(int(k), S, col)
        D.rounded(st["lit"], (int(18 * S), int(18 * S), int(18 * S) + int(k), int(18 * S) + int(k) - 8 * S), 20 * S, col)
        rng = np.random.default_rng(5)
        st["sc"] = [(rng.uniform(0, 2 * math.pi), rng.uniform(0.65, 1.0), rng.uniform(-30, 30)) for _ in range(n)]
        st["rng"] = rng
    row_y = D.below_face(fx, 0.45) + k / 2
    row_w = n * k + (n - 1) * gap
    rx0 = fx.W / 2 - row_w / 2
    if fx.opt("x") is not None:
        hx, hy = fx.opt("x", 0.5, float) * fx.W, fx.opt("y", 0.65, float) * fx.H
    else:
        hy = row_y + 90 * S
    rx = min(330 * S, fx.W / 2 - k * 0.8)
    if fx.opt("x") is None:
        hx = clamp(fx.face_center[0], rx + k * 0.8, fx.W - rx - k * 0.8)
    ry = clamp(hy - (fx.face[1] + fx.face[3]) - k * 0.6, 60 * S, 190 * S)
    out = 1 - fx.outro(0.4)
    L = fx.layer()
    spin = fx.t * 1.6
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, ch in enumerate(word):
        a0, rr, rot0 = st["sc"][i]
        pop = ease_back(fx.stagger(i, 0.04, 0.35))
        if pop <= 0.01:
            continue
        sx = hx + rx * rr * math.cos(a0 + spin)
        sy = hy + ry * rr * math.sin(a0 + spin)
        tx = rx0 + i * (k + gap) + k / 2
        ty = row_y + 6 * S * math.sin(fx.t * 4 - i * 0.6) * clamp(fx.t - 1.8)
        f0 = 0.85 + i * 0.07
        u = ease_in_out(clamp((fx.t - f0) / 0.45))
        if out > 0:
            u = min(u, 1 - ease_in_out(clamp(out * 1.5 - i * 0.05)))
        x, y = lerp(sx, tx, u), lerp(sy, ty, u)
        rot = rot0 * (1 - u)
        locked = fx.t >= f0 + 0.45 and out == 0
        flash = clamp(1 - (fx.t - f0 - 0.45) / 0.3) if locked else 0
        c = ch if locked or u > 0.9 else letters[(int(fx.t * 16) + i * 7) % 26]
        op = clamp(pop * 2) * (1 - clamp(out * 1.3 - 0.3))
        cap = st["lit"] if flash > 0.5 else st["cap"]
        D.paste(L, cap, (x, y), opacity=op, scale=pop, rotate=rot)
        if pop > 0.5 and c.strip():
            sub = Image.new("RGBA", cap.size, (0, 0, 0, 0))
            D.text(sub, c, (sub.width / 2, sub.height / 2 - 4 * S), k * 0.52, "sans-black", INK if flash > 0.5 else (col if locked else WHITE))
            D.paste(L, sub, (x, y), opacity=op, scale=pop, rotate=rot)
    fx.over(_glow(L, 10 * S, 0.5))



@effect("typewriter-pro", 33, "Typewriter Pro", text="What if we tried AI?", opts={"speed": "characters per second (default 18)"})
def typewriter_pro(fx):
    """A typewriter types your line on screen."""
    s = fx.text or "What if we tried AI?"
    cps = fx.opt("speed", 18.0)
    n = int(clamp(fx.t * cps, 0, len(s)))
    vis = fx.vis(0.2, 0.25)
    L = fx.layer()
    size = D.fit_size(s, "mono", 58 * fx.S, fx.W * 0.78)
    tw, th = D.text_size(s, "mono", size)
    cy = D.below_face(fx, 0.5)
    box = (fx.W / 2 - tw / 2 - 44 * fx.S, cy - 62 * fx.S, fx.W / 2 + tw / 2 + 44 * fx.S, cy + 62 * fx.S)
    D.rounded(L, box, 26 * fx.S, (17, 17, 28, 235), (255, 255, 255, 40), 2 * fx.S, vis, shadow=18 * fx.S)
    caret = "|" if int(fx.t * 2.4) % 2 == 0 or n < len(s) else ""
    D.text(L, s[:n] + caret, (box[0] + 44 * fx.S, cy + 2 * fx.S), size, "mono", (186, 255, 114), "lm", opacity=vis)
    fx.over(L)



# --------------------------------------------------------------------------
# 034 Liquid Text
# --------------------------------------------------------------------------

@effect("liquid-text", 34, "Liquid Text", text="FLOW",
        opts={"y": "top of the word, 0-1 down (default under the chin)", "color": "liquid colour"})
def liquid_text(fx):
    """A word melts and drips like liquid."""
    S = fx.S
    col = np.array(fx.color("color", "#baff72"), np.float32)
    word = fx.text or "FLOW"
    y_top = fx.opt("y", 0, float) * fx.H if fx.opt("y") is not None else D.below_face(fx, 0.3)
    st = fx.state
    if "A" not in st:
        size = D.fit_size(word, "black", 300 * S, fx.W * 0.86)
        pad = int(40 * S)
        m, (tw, th) = _text_mask(word, "black", size, pad)
        drip_room = int(clamp(fx.H * 0.86 - (y_top + th + pad * 2), 60 * S, 380 * S))
        A = np.zeros((m.height + drip_room, m.width), np.float32)
        A[:m.height] = np.asarray(m, np.float32) / 255
        # rounder, blobby letters
        A = cv2.GaussianBlur(A, (0, 0), 3 * S)
        A = np.clip((A - 0.3) / 0.4, 0, 1)
        rng = np.random.default_rng(9)
        drips = []
        bottom = pad + th
        xs = [x for x in range(pad, m.width - pad, max(1, int(6 * S))) if A[int(bottom - 12 * S):int(bottom + 2 * S), x].max() > 0.5]
        picks = sorted(rng.choice(xs, size=min(len(xs), 11), replace=False)) if xs else []
        for x in picks:
            col_ = A[:, x]
            yb = int(np.nonzero(col_ > 0.5)[0].max())
            drips.append((int(x), yb, rng.uniform(0.3, 1.0) * drip_room * 0.9, rng.uniform(13, 24) * S, rng.uniform(0, 0.7)))
        st.update(A=A, drips=drips, pad=pad, th=th, size=size, sag=rng.uniform(0, 6.28, 3))
    A, pad, th = st["A"], st["pad"], st["th"]
    h, w = A.shape
    melt = ease_in_out((fx.t - 0.35) / 1.8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    amp = (2.5 + 7 * melt) * S
    sag = (24 * S) * melt * (0.6 + 0.4 * np.sin(xx / (55 * S) + st["sag"][0]))
    rel = np.clip((yy - pad) / max(1, th), 0, 1)
    mx = xx + amp * np.sin(yy / (38 * S) + fx.t * 4.5)
    my = yy - sag * rel
    warped = cv2.remap(A, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    dr = np.zeros_like(A)
    for x, yb, ln, wd, dl in st["drips"]:
        g = ease_out(clamp((fx.t - 0.5 - dl) / 1.7))
        if g <= 0:
            continue
        y0 = int(yb - 10 * S + sag[min(yb, h - 1), x] * 1.0)
        y1 = int(y0 + ln * g)
        cv2.line(dr, (x, y0), (x, y1), 1.0, max(1, int(wd)))
        cv2.circle(dr, (x, y1), max(1, int(wd * (0.75 + 0.35 * g))), 1.0, -1)
    a = np.maximum(warped, dr)
    a = cv2.GaussianBlur(a, (0, 0), 3.5 * S)
    a = np.clip((a - 0.32) / 0.3, 0, 1)            # gooey merge of drips and letters
    hgt = cv2.GaussianBlur(a, (0, 0), 7 * S)
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3)
    light = -(gx * 0.55 + gy * 0.85) * (9 * S)
    shade = np.clip(0.78 + 0.55 * light, 0.45, 1.25)
    spec = np.clip((light - 0.38) / 0.3, 0, 1) ** 1.5
    rim = np.clip(1 - hgt * 1.6, 0, 1) * a
    rgb = col[None, None] * shade[..., None] * (1 - 0.2 * rim[..., None])
    rgb = rgb * (1 - spec[..., None]) + 255 * spec[..., None]
    p_in = ease_out(fx.t / 0.35)
    vis = fx.outro(0.35)
    alpha = a * clamp(p_in * 1.5) * vis
    spr = Image.fromarray(np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8), "RGBA")
    L = fx.layer()
    sc = lerp(1.25, 1.0, ease_back(p_in))
    D.paste(L, spr, (fx.W / 2, y_top - pad + h / 2 - (1 - p_in) * 40 * S), scale=sc)
    fx.over(_glow(L, 14 * S, 0.45))


# --------------------------------------------------------------------------
# 035 Word Replacement
# --------------------------------------------------------------------------

@effect("word-replacement", 35, "Word Replacement", text="Likes|Leads",
        opts={"strike": "strike-through colour (default red)", "color": "new word colour"})
def word_replacement(fx):
    """An old word is crossed out and a new one pops in."""
    S = fx.S
    col = fx.color("color", "#baff72")
    red = fx.color("strike", "#ff4b4b")
    ws = fx.lines("Likes|Leads")
    old, new = (ws + ["Leads"])[:2] if len(ws) > 1 else ("Likes", ws[0] if ws else "Leads")
    vis = fx.outro(0.35)
    y1 = D.below_face(fx, 0.3) + 30 * S
    y2 = min(y1 + 330 * S, fx.H * 0.8)
    cx = fx.W / 2
    L = fx.layer()
    d = ImageDraw.Draw(L)
    # old word
    p1 = ease_out(fx.t / 0.3)
    s1 = D.fit_size(old, "black", 112 * S, fx.W * 0.74)
    tw, th = D.text_size(old, "black", s1)
    strike = ease_in_out((fx.t - 0.45) / 0.32)
    dim = 1 - 0.4 * strike
    oy = y1 + (1 - p1) * 30 * S
    D.rounded(L, (cx - tw / 2 - 40 * S, oy - th / 2 - 34 * S, cx + tw / 2 + 40 * S, oy + th / 2 + 34 * S), 26 * S,
              (17, 17, 28, 215), (255, 255, 255, 40), 2 * S, p1 * vis, shadow=16 * S)
    D.text(L, old, (cx, oy), s1, "black", tuple(int(v * dim) for v in (255, 255, 255)), opacity=p1 * vis)
    if strike > 0:
        xa, xb = cx - tw / 2 - 26 * S, cx + tw / 2 + 26 * S
        ya, yb = y1 + 14 * S, y1 - 8 * S
        D.polyline(L, [(xa, ya), (xb, yb)], red, 15 * S, strike, vis)
    # curved marker arrow
    ap = ease_in_out((fx.t - 0.75) / 0.35)
    if ap > 0:
        ax = cx + tw * 0.32
        ya, yb = y1 + th / 2 + 50 * S, y2 - 110 * S
        pts = []
        for k in range(21):
            u = k / 20
            pts.append((ax + 70 * S * math.sin(u * math.pi), ya + u * (yb - ya)))
        end = D.polyline(L, pts, col, 9 * S, ap, vis)
        if ap > 0.95 and end:
            ex, ey = end
            d.polygon([(ex, ey + 26 * S), (ex - 22 * S, ey - 6 * S), (ex + 22 * S, ey - 6 * S)], fill=D._rgba(col, vis))
    # new word pops in, tilted, in a lime block
    np_ = clamp((fx.t - 1.0) / 0.4)
    if np_ > 0:
        st = fx.state
        if "new" not in st:
            s2 = D.fit_size(new, "black", 130 * S, fx.W * 0.74)
            w2, h2 = D.text_size(new, "black", s2)
            im, pad = D.card(w2 + 90 * S, h2 + 80 * S, int(26 * S), col, None, 0, int(20 * S))
            D.text(im, new, (im.width / 2, im.height / 2 + 2 * S), s2, "black", INK)
            st["new"] = im
        sc = ease_back(np_, 2.4)
        shake = 6 * S * math.sin(fx.t * 70) * max(0, 1 - (fx.t - 1.0) / 0.35)
        D.paste(L, st["new"], (cx + shake, y2), opacity=clamp(np_ * 3) * vis, scale=lerp(0.3, 1, sc), rotate=-4)
        sp = clamp((fx.t - 1.15) / 0.45)
        if 0 < sp < 1:
            for j in range(10):
                a = j / 10 * 2 * math.pi + 0.3
                r0 = (180 + 200 * ease_out(sp)) * S
                r1 = r0 + 50 * S * (1 - sp)
                d.line([(cx + r0 * math.cos(a), y2 + r0 * 0.45 * math.sin(a)), (cx + r1 * math.cos(a), y2 + r1 * 0.45 * math.sin(a))],
                       fill=D._rgba(col, (1 - sp) * vis), width=int(6 * S))
    fx.over(L)


# --------------------------------------------------------------------------
# 036 Video in Text
# --------------------------------------------------------------------------

@effect("video-in-text", 36, "Video in Text", text="GROW",
        opts={"image": "optional image path to fill the letters instead of the video", "player": "show the player bar (default true)",
              "color": "outline and bar colour"})
def video_in_text(fx):
    """Video plays inside the letters of a big word."""
    S = fx.S
    col = fx.color("color", "#ffffff")
    word = fx.text or "GROW"
    st = fx.state
    if "mask" not in st:
        size = D.fit_size(word, "display", 470 * S, fx.W * 0.88)
        pad = int(80 * S)
        m, (tw, th) = _text_mask(word, "display", size, pad)
        M = np.asarray(m, np.float32) / 255
        ok = int(13 * S) | 1
        O = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        Sh = cv2.GaussianBlur(cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok * 3, ok * 3))), (0, 0), 22 * S)
        Sh = np.clip(Sh * 1.6, 0, 1)
        st.update(M=M, O=O, Sh=Sh, tw=tw, th=th)
        img = fx.opt("image")
        st["img"] = None
        if img:
            try:
                st["img"] = np.asarray(Image.open(str(img)).convert("RGB"))
            except OSError:
                st["img"] = None
    M, O, Sh = st["M"], st["O"], st["Sh"]
    h, w = M.shape
    x, y, fw, fh = fx.face
    cx = fx.W / 2
    cy = clamp(D.below_face(fx, 0.25) + h / 2 - 30 * S, h / 2, fx.H * 0.8 - h / 2)
    p = ease_out(fx.t / 0.5)
    vis = fx.outro(0.35)
    a = p * vis
    rise = (1 - p) * 50 * S
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2 + rise))
    # clip to the frame
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(fx.W, x0 + w), min(fx.H, y0 + h)
    if fx1 - fx0 < 2 or fy1 - fy0 < 2 or a <= 0:
        return
    sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    # what plays inside: the video itself (or an image), scaled to cover the word, slowly pushing in
    srcimg = st["img"] if st["img"] is not None else fx.src
    sh_, sw_ = srcimg.shape[:2]
    z = max(w / sw_, h / sh_) * (1.0 + 0.08 * fx.p)
    rw, rh = int(sw_ * z), int(sh_ * z)
    big = cv2.resize(srcimg, (rw, rh), interpolation=cv2.INTER_AREA)
    fcy = (y + fh * 0.5) / fx.H * rh if st["img"] is None else rh / 2
    oy = int(clamp(fcy - h / 2, 0, rh - h))
    ox = int(clamp((x + fw / 2) / fx.W * rw - w / 2, 0, rw - w)) if st["img"] is None else (rw - w) // 2
    content = big[oy:oy + h, ox:ox + w].astype(np.float32)
    g_ = content.mean(2, keepdims=True)
    content = np.clip(((g_ + (content - g_) * 1.3) - 128) * 1.18 + 142, 0, 255)
    reg = fx.frame[fy0:fy1, fx0:fx1].astype(np.float32)
    m, o, s = M[sl][..., None] * a, O[sl][..., None] * a, Sh[sl][..., None] * a
    reg = reg * (1 - 0.72 * s)
    reg = reg * (1 - o) + np.array(col, np.float32) * o
    reg = reg * (1 - m) + content[sl] * m
    fx.frame[fy0:fy1, fx0:fx1] = reg.astype(np.uint8)
    if str(fx.opt("player", "true")).lower() not in ("0", "false", "no", "off"):
        L = fx.layer()
        bw = st["tw"] * 0.86
        by = y0 + h + 8 * S
        bx0 = cx - bw / 2
        D.icon(L, "play", (bx0 + 14 * S, by), 34 * S, WHITE, a)
        tx0, tx1 = bx0 + 56 * S, cx + bw / 2 - 200 * S
        D.rounded(L, (tx0, by - 4 * S, tx1, by + 4 * S), 4 * S, (255, 255, 255, 90), None, 0, a)
        px = lerp(tx0, tx1, fx.p)
        D.rounded(L, (tx0, by - 4 * S, px, by + 4 * S), 4 * S, LIME if col == (255, 255, 255) else col, None, 0, a)
        D.ImageDraw.Draw(L).ellipse((px - 10 * S, by - 10 * S, px + 10 * S, by + 10 * S), fill=D._rgba(WHITE, a))
        sec = int(fx.t)
        D.text(L, f"0:{sec:02d} / 0:{int(fx.dur):02d}", (cx + bw / 2, by), 26 * S, "mono", WHITE, "rm", opacity=a)
        fx.over(L)



@effect("marker-sweep", 37, "Marker Sweep", text="Human judgement", opts={"color": "highlighter colour"})
def marker_sweep(fx):
    """A highlighter sweeps across your key phrase."""
    s = fx.text or "Human judgement"
    col = fx.color("color", "#baff72")
    p = ease_in_out(fx.t / 0.55)
    vis = fx.vis(0.15, 0.25)
    L = fx.layer()
    size = D.fit_size(s, "black", 84 * fx.S, fx.W * 0.8)
    tw, th = D.text_size(s, "black", size)
    cy = D.below_face(fx, 0.5)
    x0 = fx.W / 2 - tw / 2 - 30 * fx.S
    D.rounded(L, (x0, cy - 70 * fx.S, x0 + (tw + 60 * fx.S), cy + 70 * fx.S), 20 * fx.S, (17, 17, 28, 210), None, 0, vis)
    D.rounded(L, (x0 + 8 * fx.S, cy - 52 * fx.S, x0 + 8 * fx.S + (tw + 44 * fx.S) * p, cy + 52 * fx.S), 8 * fx.S, col, None, 0, vis)
    # text flips to dark where the marker has passed
    D.text(L, s, (fx.W / 2, cy + 2 * fx.S), size, "black", (255, 255, 255), opacity=vis)
    dark = fx.layer()
    D.text(dark, s, (fx.W / 2, cy + 2 * fx.S), size, "black", (17, 17, 28), opacity=vis)
    cut = int(x0 + 8 * fx.S + (tw + 44 * fx.S) * p)
    a = D.np.asarray(dark).copy()
    a[:, max(0, cut):, 3] = 0
    L.alpha_composite(D.Image.fromarray(a, "RGBA"))
    fx.over(L)


# --------------------------------------------------------------------------
# 038 Extruded Title
# --------------------------------------------------------------------------

def _extruded_sprite(word, size, depth, col, S):
    pad = int(30 * S)
    m, (tw, th) = _text_mask(word, "black", size, pad)
    M = np.asarray(m, np.float32) / 255
    h0, w0 = M.shape
    h, w = h0 + depth, w0 + depth // 3
    rgb = np.zeros((h, w, 3), np.float32)
    al = np.zeros((h, w), np.float32)
    dark = np.array([12, 18, 10], np.float32)
    near = np.array(col, np.float32) * 0.62
    for k in range(depth, 0, -1):                     # back layers first
        f = 1 - k / depth
        c = dark * (1 - f) + near * f
        sub = M * (1.0 if k % 2 else 0.98)
        ys, xs = k, k // 3
        reg = al[ys:ys + h0, xs:xs + w0]
        rgb[ys:ys + h0, xs:xs + w0] = rgb[ys:ys + h0, xs:xs + w0] * (1 - sub[..., None]) + c * sub[..., None]
        al[ys:ys + h0, xs:xs + w0] = np.maximum(reg, sub)
    # front face: bright silver-white with a lime rim
    g = np.linspace(0, 1, h0, dtype=np.float32)[:, None, None]
    front = np.array([255, 255, 255], np.float32) * (1 - g) + np.array([196, 204, 218], np.float32) * g
    edge = np.clip(M - cv2.erode(M, np.ones((max(3, int(5 * S)), max(3, int(5 * S))), np.uint8)), 0, 1)[..., None]
    front = front * (1 - edge) + np.array(col, np.float32) * edge
    rgb[:h0, :w0] = rgb[:h0, :w0] * (1 - M[..., None]) + front * M[..., None]
    al[:h0, :w0] = np.maximum(al[:h0, :w0], M)
    Mf = np.zeros((h, w), np.float32)
    Mf[:h0, :w0] = M
    return rgb, al, Mf, (tw, th), pad


@effect("extruded-title", 38, "Extruded Title", text="AI",
        opts={"y": "baseline 0-1 down (default under the chin)", "color": "edge and glow colour"})
def extruded_title(fx):
    """A 3D word stands up in front of you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    word = fx.text or "AI"
    st = fx.state
    if "rgb" not in st:
        size = D.fit_size(word, "black", 400 * S, fx.W * 0.8)
        depth = int(44 * S)
        st["rgb"], st["al"], st["Mf"], st["tsz"], st["pad"] = _extruded_sprite(word, size, depth, col, S)
    rgb, al, Mf = st["rgb"], st["al"], st["Mf"]
    h, w = al.shape
    pad = st["pad"]
    cx = fx.W / 2
    base = fx.opt("y", 0, float) * fx.H if fx.opt("y") is not None else min(D.below_face(fx, 0.2) + h - pad * 0.5, fx.H * 0.82)
    vis = fx.outro(0.35)
    L = fx.layer()
    d = ImageDraw.Draw(L)
    # glowing platform first
    pp = ease_out(fx.t / 0.35)
    rx = w * 0.56 * lerp(0.4, 1, pp)
    py_ = base - pad * 0.6
    d.ellipse((cx - rx * 0.95, py_ - 40 * S, cx + rx * 0.95, py_ + 40 * S), fill=D._rgba(col, 0.28 * pp * vis))
    for j, (sc, a) in enumerate(((1.0, 1.0), (0.78, 0.6), (1.2, 0.4))):
        r1, r2 = rx * sc, 44 * S * sc
        d.ellipse((cx - r1, py_ - r2, cx + r1, py_ + r2), outline=D._rgba(col, a * pp * vis), width=int(6 * S if j == 0 else 3 * S))
    L = _glow(L, 18 * S, 1.6)
    # stand up: the word rotates up from lying flat, with a little overshoot
    u = clamp((fx.t - 0.15) / 0.75)
    ang = ease_back(u, 1.8) if u < 1 else 1.0
    if vis < 1:
        ang = min(ang, 1 - ease_in_out(1 - vis) * 0.9)
    if ang > 0.01:
        a = rgb.copy()
        if fx.t > 1.0:      # light sweep across the face
            pos = (fx.t - 1.0) / 0.9 * (w + h) - h
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            band = np.exp(-((xx - pos - yy * 0.45) / (40 * S)) ** 2) * Mf * 0.75
            a = a * (1 - band[..., None]) + 255 * band[..., None]
        spr = np.dstack([np.clip(a, 0, 255), al * 255 * vis]).astype(np.uint8)
        hv = h * ang
        f = clamp(lerp(0.55, 1.0, ang), 0, 1.06)
        b = base
        quad = [(cx - w / 2 * f, b - hv), (cx + w / 2 * f, b - hv), (cx + w / 2, b), (cx - w / 2, b)]
        _warp_to(L, spr, quad, fx.W, fx.H)
    fx.over(_glow(L, 10 * S, 0.35))


# --------------------------------------------------------------------------
# 039 Perspective Wall
# --------------------------------------------------------------------------

@effect("perspective-wall", 39, "Perspective Wall", text="CREATE|EDIT|GROW|SCALE",
        opts={"color": "highlight colour"})
def perspective_wall(fx):
    """Stacked words recede on a slanted wall beside you."""
    S = fx.S
    col = fx.color("color", "#baff72")
    words = fx.lines("CREATE|EDIT|GROW|SCALE")[:6]
    n = len(words)
    st = fx.state
    sw = int(1000 * S)
    lh = int(270 * S)
    if "spr" not in st:
        size = min(D.fit_size(wd, "black", 250 * S, sw * 0.9) for wd in words)
        spr = []
        for wd in words:
            pair = []
            for c in (WHITE, col):
                im = Image.new("RGBA", (sw, lh), c + (0,))
                ImageDraw.Draw(im).text((30 * S, lh / 2), wd, font=D.font("black", size), fill=c + (255,), anchor="lm")
                pair.append(im)
            spr.append(pair)
        st["spr"] = spr
    x, y, fw, fh = fx.face
    x0, x1, side = _free(fx, 50)
    out_x = x0 if side < 0 else x1
    in_x = x1 if side < 0 else x0
    open_ = ease_out(fx.t / 0.7) * (1 - ease_in_out(1 - fx.outro(0.45)))
    in_x = lerp(out_x, in_x, open_)
    tot = n * lh
    near_top, near_bot = fx.H * 0.07, fx.H * 0.8
    mid = (near_top + near_bot) / 2
    k = 0.62                                         # how much the far edge shrinks
    far_top, far_bot = mid - (mid - near_top) * k, mid + (near_bot - mid) * k
    # build the flat wall: words slide in one by one, the active one lights up
    wall = Image.new("RGBA", (sw, tot), (0, 0, 0, 0))
    active = int((fx.t - 0.4 - n * 0.2) / 0.6) % n if fx.t > 0.4 + n * 0.2 else -1
    dd = ImageDraw.Draw(wall)
    for i in range(n):
        p = ease_out(fx.stagger(i, 0.2, 0.45, 0.25))
        if p <= 0:
            continue
        im = st["spr"][i][1 if i == active else 0]
        a = np.asarray(im).copy()
        a[..., 3] = (a[..., 3] * p).astype(np.uint8)
        wall.alpha_composite(Image.fromarray(a, "RGBA"), (int(-(1 - p) * sw * 0.35), i * lh))
        if i:
            dd.line([(30 * S, i * lh), (sw * 0.8 * p, i * lh)], fill=(255, 255, 255, 50), width=max(1, int(3 * S)))
    arr = np.asarray(wall)
    if side < 0:     # near (big) edge on the outer side of the frame
        quad = [(out_x, near_top), (in_x, far_top), (in_x, far_bot), (out_x, near_bot)]
    else:
        quad = [(in_x, far_top), (out_x, near_top), (out_x, near_bot), (in_x, far_bot)]
    if abs(in_x - out_x) < 4:
        return
    L = fx.layer()
    _warp_to(L, arr, quad, fx.W, fx.H)
    bb = L.getbbox()
    if bb:      # soft dark shadow keeps white words readable over bright backgrounds
        pad = int(30 * S)
        bx0, by0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
        bx1, by1 = min(fx.W, bb[2] + pad), min(fx.H, bb[3] + pad)
        al = np.asarray(L)[by0:by1, bx0:bx1, 3]
        sh = cv2.GaussianBlur(al, (0, 0), 12 * S).astype(np.float32) * 0.75
        sl = np.zeros((by1 - by0, bx1 - bx0, 4), np.uint8)
        sl[..., :3] = INK
        sl[..., 3] = np.clip(sh, 0, 255).astype(np.uint8)
        Sh = fx.layer()
        Sh.paste(Image.fromarray(sl, "RGBA"), (bx0, int(by0 + 8 * S)))
        Sh.alpha_composite(L)
        L = Sh
    fx.over(L)


# --------------------------------------------------------------------------
# 040 Editorial Reveal
# --------------------------------------------------------------------------

@effect("editorial-reveal", 40, "Editorial Reveal", text="CREATOR|AI TOOLS|GUIDE|10 PRO TIPS|GROW FASTER",
        opts={"issue": "small line under the masthead (default THE AI ISSUE · 2026)", "color": "accent colour"}, mask=True)
def editorial_reveal(fx):
    """You appear on a magazine cover with headlines."""
    S = fx.S
    col = fx.color("color", "#baff72")
    ln = fx.lines("CREATOR|AI TOOLS|GUIDE|10 PRO TIPS|GROW FASTER") + [""] * 5
    mast, h1, h2, badge, bottom = ln[:5]
    issue = fx.opt("issue", "THE AI ISSUE · 2026")
    vis = fx.outro(0.4)
    p0 = ease_out(fx.t / 0.5)
    fx.grade("pop", 0.45 * p0 * vis)
    x0, x1, side = _free(fx, 30)
    avail = x1 - x0
    lx = x0 + 14 * S if side < 0 else x0 + 10 * S
    # masthead, behind the speaker's head like a real cover
    M = fx.layer()
    msize = D.fit_size(mast, "display", 420 * S, fx.W - 110 * S)
    mw, mh = D.text_size(mast, "display", msize)
    mp = ease_out((fx.t - 0.05) / 0.5)
    # sits low enough that the top of the head overlaps it, like a real cover
    my = max(fx.H * 0.035 + 26 * S + mh / 2, fx.face[1] - fx.face[3] * 0.2 - mh / 2 + 20 * S) - (1 - mp) * 120 * S
    _stext(M, mast, (fx.W / 2, my), msize, "display", WHITE, opacity=mp * vis, shadow=int(16 * S))
    fx.behind(M)
    L = fx.layer()
    ty = my + mh / 2 + 34 * S
    D.text(L, issue, (fx.W / 2 if side == 0 else (lx if side < 0 else x1 - 10 * S), ty), 28 * S, "sans-bold", col,
           "lm" if side < 0 else "rm", opacity=ease_out((fx.t - 0.35) / 0.4) * vis, spacing=int(3 * S))
    # headline block on the open side
    hy = max(fx.H * 0.43, ty + 220 * S)
    hs = D.fit_size(h1, "black", 112 * S, avail - 30 * S)
    for k, (txt, c, sz) in enumerate(((h1, WHITE, hs), (h2, col, D.fit_size(h2, "black", 112 * S, avail - 30 * S)))):
        if not txt:
            continue
        p = ease_out(fx.stagger(k, 0.15, 0.45, 0.45))
        off = (1 - p) * 120 * S * (-1 if side < 0 else 1)
        _stext(L, txt, ((lx if side < 0 else x1 - 10 * S) + off, hy + k * sz * 1.12), sz, "black", c,
               "lm" if side < 0 else "rm", opacity=p * vis, shadow=int(10 * S))
    # round badge
    bp = ease_back(clamp((fx.t - 0.85) / 0.4), 2.0)
    if badge and bp > 0.01:
        parts = badge.split(" ", 1)
        num, rest = (parts[0], parts[1] if len(parts) > 1 else "") if parts[0][:1].isdigit() else ("", badge)
        r = 118 * S
        bsp = fx.state.get("badge")
    if badge and bp > 0.01 and bsp is None:
        bsp = Image.new("RGBA", (int(r * 2.4), int(r * 2.4)), (0, 0, 0, 0))
        c_ = bsp.width / 2
        D.drop_shadow(bsp, (c_ - r, c_ - r, c_ + r, c_ + r), int(r), int(14 * S))
        ImageDraw.Draw(bsp).ellipse((c_ - r, c_ - r, c_ + r, c_ + r), fill=col + (255,))
        ImageDraw.Draw(bsp).ellipse((c_ - r * 0.88, c_ - r * 0.88, c_ + r * 0.88, c_ + r * 0.88), outline=INK + (255,), width=max(2, int(3 * S)))
        if num:
            D.text(bsp, num, (c_, c_ - 22 * S), 96 * S, "black", INK)
            D.text(bsp, rest, (c_, c_ + 52 * S), 30 * S, "sans-black", INK, max_w=r * 1.6)
        else:
            D.text(bsp, rest, (c_, c_), 40 * S, "sans-black", INK, max_w=r * 1.6)
        fx.state["badge"] = bsp
    if badge and bp > 0.01:
        bx = (x0 + avail * 0.72) if side < 0 else (x1 - avail * 0.72)
        by = hy - 210 * S
        D.paste(L, bsp, (bx, by), scale=bp, rotate=-10, opacity=vis)
    # bottom cover line with an underline bar, and a barcode in the corner
    if bottom:
        p = ease_out((fx.t - 0.7) / 0.45)
        bs = D.fit_size(bottom, "black", 84 * S, fx.W * 0.6)
        bw, bh = D.text_size(bottom, "black", bs)
        byy = fx.H * 0.78
        bxx = 60 * S if side <= 0 else fx.W - 60 * S - bw
        _stext(L, bottom, (bxx - (1 - p) * 80 * S, byy), bs, "black", WHITE, "lm", opacity=p * vis, shadow=int(10 * S))
        D.rounded(L, (bxx, byy + bh / 2 + 16 * S, bxx + bw * ease_in_out((fx.t - 0.9) / 0.5), byy + bh / 2 + 30 * S), 6 * S, col, None, 0, vis)
    bc = ease_out((fx.t - 1.0) / 0.4) * vis
    if bc > 0:
        bx1, by1 = fx.W - 50 * S, fx.H * 0.84
        bx0_, by0_ = bx1 - 150 * S, by1 - 90 * S
        D.rounded(L, (bx0_, by0_, bx1, by1), 6 * S, WHITE, None, 0, bc)
        dd = ImageDraw.Draw(L)
        xx = bx0_ + 12 * S
        rng = np.random.default_rng(4)
        while xx < bx1 - 14 * S:
            wd = rng.choice([1, 1, 2, 3]) * 2.2 * S
            dd.rectangle((xx, by0_ + 10 * S, xx + wd, by1 - 22 * S), fill=D._rgba(INK, bc))
            xx += wd + rng.choice([1, 2]) * 2.4 * S
        D.text(L, "9 771234 567003", ((bx0_ + bx1) / 2, by1 - 11 * S), 13 * S, "mono", INK, opacity=bc)
    # paper border slides in from the edges
    b = 24 * S * p0 * vis
    if b > 0.5:
        dd = ImageDraw.Draw(L)
        paper = (246, 244, 238, 255)
        dd.rectangle((0, 0, fx.W, b), fill=paper)
        dd.rectangle((0, fx.H - b, fx.W, fx.H), fill=paper)
        dd.rectangle((0, 0, b, fx.H), fill=paper)
        dd.rectangle((fx.W - b, 0, fx.W, fx.H), fill=paper)
    fx.over(L)
