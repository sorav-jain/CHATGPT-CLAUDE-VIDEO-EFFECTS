"""091-100 Storytelling."""
import math

import cv2
import numpy as np

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


@effect("signature-finale", 100, "Signature Finale", text="Digital Scholar",
        opts={"sub": "small line under the name, e.g. your handle", "color": "accent colour"})
def signature_finale(fx):
    """A branded end card with your signature."""
    name = fx.text or "Digital Scholar"
    sub = fx.opt("sub", "@soravjain")
    col = fx.color("color", "#baff72")
    p = ease_out(fx.t / 0.6)
    vis = fx.outro(0.4)
    fx.grade("moody", 0.6 * p)
    L = fx.layer()
    S = fx.S
    cy = D.below_face(fx, 0.9)
    w = fx.W * 0.82
    D.rounded(L, (fx.W / 2 - w / 2, cy - 95 * S, fx.W / 2 + w / 2, cy + 95 * S), 34 * S, (17, 17, 28, 230), None, 0, p * vis, shadow=24 * S)
    D.text(L, name, (fx.W / 2, cy - 12 * S + 40 * S * (1 - p)), 74 * S, "serif", (255, 255, 255), opacity=p * vis, max_w=w - 80 * S)
    if sub:
        D.text(L, sub, (fx.W / 2, cy + 52 * S), 32 * S, "sans", (200, 200, 210), opacity=ease_out((fx.t - 0.35) / 0.4) * vis)
    lw = (w - 140 * S) * ease_in_out((fx.t - 0.25) / 0.7)
    D.rounded(L, (fx.W / 2 - lw / 2, cy + 82 * S, fx.W / 2 + lw / 2, cy + 90 * S), 4 * S, col, None, 0, vis)
    fx.over(L)


# --------------------------------------------------------------------------
# Shared helpers for 091-099 (the layout helpers live in c09_business.py)
# --------------------------------------------------------------------------

from .c09_business import _blur, _circle, _fit_below, _glow, _mix, _over, _wrap  # noqa: E402

INK = (17, 17, 28)
WHITE = (255, 255, 255)
GREY = (196, 198, 212)
RED = (255, 84, 96)


def _side_room(fx):
    """('left'|'right', free width) beside the face."""
    x, y, fw, fh = fx.face
    left, right = x, fx.W - (x + fw)
    return ("right", right) if right >= left else ("left", left)


# --------------------------------------------------------------------------
# 091 Myth vs Fact
# --------------------------------------------------------------------------

def _mf_card(u, label, body, col, kind):
    w = 820 * u
    fs = 44 * u
    lines = _wrap(body, "sans-bold", fs, w - 90 * u)[:3]
    h = 128 * u + len(lines) * 56 * u + 30 * u
    pad = int(30 * u)
    im = D.Image.new("RGBA", (int(w) + 2 * pad, int(h) + 2 * pad), (0, 0, 0, 0))
    D.rounded(im, (pad, pad, pad + w, pad + h), 30 * u, (17, 17, 28, 245), col, 5 * u, shadow=20 * u)
    D.badge(im, (pad + 72 * u, pad + 66 * u), 72 * u, col, kind, INK if kind == "check" else WHITE)
    D.text(im, label, (pad + 128 * u, pad + 70 * u), 76 * u, "display", col, "lm", spacing=int(3 * u))
    for i, ln in enumerate(lines):
        D.text(im, ln, (pad + 45 * u, pad + 150 * u + i * 56 * u), fs, "sans-bold", WHITE, "lm")
    return im, h


@effect("myth-vs-fact", 91, "Myth vs Fact", text="AI will replace you|People who use AI will replace people who don't",
        opts={"at": "seconds after the start when FACT lands (default ~40% in)", "labels": "default MYTH|FACT",
              "color": "fact colour", "myth_color": "myth colour"})
def myth_vs_fact(fx):
    """Myth and fact labels face off."""
    lines = fx.lines("AI will replace you|People who use AI will replace people who don't")
    myth = lines[0]
    fact = lines[1] if len(lines) > 1 else ""
    labs = [x.strip() for x in str(fx.opt("labels", "MYTH|FACT")).split("|")] + ["FACT"]
    col = fx.color("color", "#baff72")
    mcol = fx.color("myth_color", "#ff5460")
    t_fact = fx.opt("at", None, float)
    t_fact = t_fact if t_fact is not None else clamp(fx.dur * 0.38, 0.8, 2.2)
    key = round(fx.S, 4)
    if fx.state.get("key") != key:
        a, ha = _mf_card(fx.S, labs[0], myth, mcol, "cross")
        b, hb = _mf_card(fx.S, labs[1], fact, col, "check")
        fx.state.update(key=key, a=a, b=b, ha=ha, hb=hb)
    A, B, ha, hb = fx.state["a"], fx.state["b"], fx.state["ha"], fx.state["hb"]
    gap = 70 * fx.S
    total = ha + hb + gap
    cx, cy, k = _fit_below(fx, 920 * fx.S, total)
    top = cy - total * k / 2
    vis = fx.outro(0.35)
    L = fx.layer()
    # myth slams in from the left
    e = ease_back(fx.t / 0.38, 1.3)
    dim = 1 - 0.4 * ease_out((fx.t - t_fact - 0.25) / 0.3)
    ax = cx - 50 * fx.S * k - (1 - clamp(e)) * fx.W
    ay = top + ha * k / 2
    shake = 0.0
    if 0 <= fx.t - t_fact < 0.3:
        shake = math.sin((fx.t - t_fact) * 80) * 10 * fx.S * (1 - (fx.t - t_fact) / 0.3)
    D.paste(L, A, (ax + shake, ay), opacity=vis * dim * clamp(fx.t / 0.12), scale=k * (1 + 0.12 * (1 - clamp(e))), rotate=2.5)
    # fact slams in from the right
    if fx.t >= t_fact:
        f = ease_back((fx.t - t_fact) / 0.38, 1.3)
        bx = cx + 50 * fx.S * k + (1 - clamp(f)) * fx.W
        by = top + ha * k + gap * k + hb * k / 2
        D.paste(L, B, (bx, by), opacity=vis, scale=k * (1 + 0.12 * (1 - clamp(f))), rotate=-2)
        # strike through the myth
        sp = ease_out((fx.t - t_fact - 0.2) / 0.3)
        if sp > 0:
            w = 720 * fx.S * k
            x0 = ax - w / 2
            y0 = ay + 34 * fx.S * k
            D.ImageDraw.Draw(L).line((x0, y0 + 12 * fx.S, x0 + w * sp, y0 - 12 * fx.S * (2 * sp - 1)),
                                     fill=D._rgba(mcol, vis), width=int(10 * fx.S * k))
        # VS badge between the cards
        vp = ease_back((fx.t - t_fact - 0.1) / 0.35, 2.2)
        if vp > 0:
            vy = top + ha * k + gap * k / 2
            r = 58 * fx.S * k * vp
            _circle(L, (cx + 330 * fx.S * k, vy), r, WHITE, INK, 5 * fx.S, vis)
            D.text(L, "VS", (cx + 330 * fx.S * k, vy + 2 * fx.S), 56 * fx.S * k * vp, "display", INK, opacity=vis)
        fl = 1 - clamp((fx.t - t_fact) / 0.25)
        if fl > 0:
            G = fx.layer()
            _circle(G, (bx, by), 300 * fx.S * k * (1.2 - fl), None, col, 14 * fx.S * fl, vis * fl)
            _over(fx, _glow(G, 16 * fx.S, 1.0))
    _over(fx, _glow(L, 10 * fx.S, 0.35))


# --------------------------------------------------------------------------
# 092 Choose Your Side
# --------------------------------------------------------------------------

def _wash(w, h, rgb, flip):
    x = np.linspace(1, 0, w, dtype=np.float32)
    if flip:
        x = x[::-1]
    a = 70 + 160 * x ** 1.4
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    a = a[None, :] * (0.75 + 0.25 * np.cos(y * math.pi * 0.9))
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = rgb
    arr[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
    return D.Image.fromarray(arr, "RGBA")


@effect("choose-your-side", 92, "Choose Your Side", text="ChatGPT|Claude",
        opts={"a_color": "left side colour", "b_color": "right side colour", "ask": "question pill at the bottom",
              "color": "accent colour for the seam"}, mask=True)
def choose_your_side(fx):
    """Two rival sides clash behind you."""
    lines = fx.lines("ChatGPT|Claude")
    la = lines[0].upper()
    lb = (lines[1] if len(lines) > 1 else "THEM").upper()
    ca = fx.color("a_color", "#ff4d5e")
    cb = fx.color("b_color", "#4da3ff")
    seam = fx.color("color", "#baff72")
    ask = fx.opt("ask", "Which side are you on?")
    S = fx.S
    t_clash = 0.42
    e = ease_in_out(fx.t / t_clash)
    vis = fx.outro(0.4)
    # impact shake right after the clash
    q = fx.t - t_clash
    if 0 <= q < 0.35:
        fx.camera(zoom=1.03, dx=math.sin(q * 70) * 16 * S * (1 - q / 0.35), cx=fx.W / 2, cy=fx.H / 2)
    if fx.state.get("vkey") != (fx.W, fx.H):
        yy, xx = np.mgrid[0:fx.H, 0:fx.W].astype(np.float32)
        v = 1 - 0.5 * (((xx - fx.W / 2) / (fx.W * 0.75)) ** 2 + ((yy - fx.H / 2) / (fx.H * 0.75)) ** 2)
        fx.state.update(vkey=(fx.W, fx.H), vig=np.clip(v, 0.3, 1).astype(np.float32))
    amt = 0.55 * vis
    if amt > 0.01:
        gray = cv2.cvtColor(cv2.cvtColor(fx.frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        f = cv2.addWeighted(fx.frame, 1 - 0.3 * amt, gray, 0.3 * amt, 0)
        vg = cv2.cvtColor(((1 - amt + amt * fx.state["vig"]) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        fx.frame = cv2.multiply(f, vg, scale=1 / 255.0)
    hw = fx.W // 2
    if fx.state.get("wkey") != (fx.W, fx.H):
        fx.state.update(wkey=(fx.W, fx.H), wa=_wash(hw + 2, fx.H, ca, False), wb=_wash(fx.W - hw + 2, fx.H, cb, True))
    B = fx.layer()
    off = (1 - e) * hw
    D.paste(B, fx.state["wa"], (-off, 0), "lt", opacity=vis)
    D.paste(B, fx.state["wb"], (hw - 2 + off, 0), "lt", opacity=vis)
    T = fx.layer()
    ty = fx.H * 0.12
    for lab, c, x0, sgn in ((la, ca, fx.W * 0.25, -1), (lb, cb, fx.W * 0.75, 1)):
        size = D.fit_size(lab, "display", 190 * S, fx.W * 0.38)
        D.text(T, lab, (x0 + sgn * off, ty), size, "display", WHITE, stroke=int(6 * S), stroke_fill=c, opacity=vis)
    Z = fx.layer()
    if fx.t > t_clash:
        rng = D.noise_rng(fx)
        if fx.i % 2 == 0 or "bolt" not in fx.state:
            pts, y = [], 0.0
            while y < fx.H:
                pts.append((fx.W / 2 + rng.uniform(-28, 28) * S, y))
                y += rng.uniform(40, 90) * S
            pts.append((fx.W / 2, fx.H))
            fx.state["bolt"] = pts
        dd = D.ImageDraw.Draw(Z)
        dd.line(fx.state["bolt"], fill=D._rgba(seam, vis), width=int(12 * S), joint="curve")
        dd.line(fx.state["bolt"], fill=D._rgba(WHITE, vis), width=int(5 * S), joint="curve")
        r = 70 * S * ease_back(clamp((fx.t - t_clash) / 0.3), 2)
        _circle(T, (fx.W / 2, ty), r, INK, seam, 5 * S, vis)
        D.text(T, "VS", (fx.W / 2, ty + 3 * S), 64 * S * clamp(r / (70 * S), 0.01, 1.2), "display", seam, opacity=vis)
    B.alpha_composite(_glow(Z, 16 * S, 0.9))
    B.alpha_composite(_glow(T, 16 * S, 0.9))
    fl = 1 - clamp((fx.t - t_clash) / 0.3)
    if fx.t >= t_clash and fl > 0:
        F = D.Image.new("RGBA", B.size, (255, 255, 255, int(150 * fl)))
        B.alpha_composite(F)
    fx.behind(B)
    if ask:
        ap = ease_back((fx.t - 0.8) / 0.4, 1.6)
        if ap > 0:
            L = fx.layer()
            D.pill(L, ask, (fx.W / 2, fx.H * 0.8), 40 * S * clamp(ap, 0.05, 1.2), INK, WHITE, "sans-bold", opacity=vis,
                   outline=seam, shadow=int(14 * S))
            _over(fx, L)


# --------------------------------------------------------------------------
# 093 Thought Cloud
# --------------------------------------------------------------------------

def _cloud(w, h, col, text_, u):
    pad = int(40 * u)
    im = D.Image.new("RGBA", (int(w) + 2 * pad, int(h) + 2 * pad), (0, 0, 0, 0))
    cx, cy = im.width / 2, im.height / 2
    bumps = []
    n = 11
    for i in range(n):
        a = -math.pi + i * 2 * math.pi / n
        r = (0.2 + 0.05 * ((i * 7) % 3)) * h
        bumps.append((cx + (w / 2 - r * 0.9) * math.cos(a), cy + (h / 2 - r * 0.9) * math.sin(a), r))
    d = D.ImageDraw.Draw(im)
    for grow, fill in ((7 * u, col), (0, (250, 250, 252))):
        d.ellipse((cx - w * 0.42 - grow, cy - h * 0.34 - grow, cx + w * 0.42 + grow, cy + h * 0.34 + grow), fill=fill + (255,))
        for x, y, r in bumps:
            d.ellipse((x - r - grow, y - r - grow, x + r + grow, y + r + grow), fill=fill + (255,))
    im = D.glow(im, 18 * u, 0.9)
    fs = 44 * u
    lines = _wrap(text_, "sans-black", fs, w * 0.55)[:3]
    tx = cx + 62 * u
    for i, ln in enumerate(lines):
        D.text(im, ln, (tx, cy + (i - (len(lines) - 1) / 2) * 54 * u), fs, "sans-black", INK)
    return im


@effect("thought-cloud", 93, "Thought Cloud", text="What if AI wrote my scripts?",
        opts={"color": "glow colour"})
def thought_cloud(fx):
    """A thought bubble with an idea appears above your head."""
    s = fx.text or "What if AI wrote my scripts?"
    col = fx.color("color", "#baff72")
    S = fx.S
    x, y, fw, fh = fx.face
    fcx = x + fw / 2
    w, h = 660 * S, 330 * S
    room_up = y - 50 * S - 80 * S
    if room_up >= 0.72 * h:
        k = min(1.0, room_up / h)
        side = 1 if fx.W - fcx > fcx else -1
        cx = clamp(fcx + side * w * 0.18, w * k / 2 + 40 * S, fx.W - w * k / 2 - 40 * S)
        cy = y - 80 * S - h * k / 2
        start = (fcx + side * fw * 0.25, y + 10 * S)
    else:
        sd, room = _side_room(fx)
        k = clamp((room + fw * 0.25) / w, 0.5, 1.0)
        side = 1 if sd == "right" else -1
        cx = x + fw + room / 2 if side > 0 else room / 2
        cx = clamp(cx, w * k / 2 + 20 * S, fx.W - w * k / 2 - 20 * S)
        cy = max(h * k / 2 + 40 * S, y - h * k * 0.1)
        start = (fcx + side * fw * 0.45, y + fh * 0.15)
    if fx.state.get("key") != (round(S, 4), s):
        fx.state.update(key=(round(S, 4), s), cloud=_cloud(w, h, col, s, S))
    vis = fx.outro(0.35)
    bob = math.sin(fx.t * 2.0) * 7 * S
    L = fx.layer()
    end = (cx - side * w * k * 0.12, cy + h * k * 0.42)
    for i, (f, r) in enumerate(((0.22, 13), (0.5, 21), (0.78, 30))):
        p = ease_back((fx.t - i * 0.11) / 0.3, 2)
        if p > 0:
            px, py = lerp(start[0], end[0], f), lerp(start[1], end[1], f) + bob * f
            _circle(L, (px, py), (r + 6) * S * k * p, col, opacity=vis)
            _circle(L, (px, py), r * S * k * p, (250, 250, 252), opacity=vis)
    cp = ease_back((fx.t - 0.3) / 0.45, 1.6)
    if cp > 0:
        D.paste(L, fx.state["cloud"], (cx, cy + bob), opacity=vis * clamp(cp * 2), scale=max(0.02, k * cp))
        # the idea bulb switches on
        bp = clamp((fx.t - 0.7) / 0.2)
        flick = 1.0 if fx.t > 1.0 else (0.4 + 0.6 * (int(fx.t * 30) % 3 != 0))
        bx, by = cx - w * k * 0.33 * cp, cy + bob - 4 * S
        G = fx.layer()
        if bp > 0:
            _circle(G, (bx, by - 8 * S * k), 52 * S * k * bp, (255, 226, 110, 120), opacity=vis * flick)
            for j in range(8):
                a = -math.pi / 2 + (j - 3.5) * 0.42
                r0, r1 = 66 * S * k, (88 + 10 * math.sin(fx.t * 8 + j)) * S * k
                D.ImageDraw.Draw(G).line((bx + r0 * math.cos(a), by - 8 * S * k + r0 * math.sin(a), bx + r1 * math.cos(a), by - 8 * S * k + r1 * math.sin(a)),
                                         fill=D._rgba((255, 200, 60), vis * bp * flick), width=max(2, int(6 * S * k)))
        D.icon(G, "bulb", (bx, by), 84 * S * k * cp, _mix((150, 150, 160), (255, 205, 60), bp * flick), vis)
        L.alpha_composite(_glow(G, 10 * S, 0.8 * bp + 0.01))
    _over(fx, L)


# --------------------------------------------------------------------------
# 094 Memory Window
# --------------------------------------------------------------------------

def _memory_grade(img_arr):
    f = img_arr.astype(np.float32) / 255.0
    g = f @ np.array([0.299, 0.587, 0.114], np.float32)
    sep = np.stack([g * 1.07 + 0.04, g * 0.95 + 0.02, g * 0.78], -1)
    out = 0.35 * f + 0.65 * sep
    out = np.clip((out - 0.5) * 0.9 + 0.52, 0, 1)
    H, W = out.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.6 * (((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    out = np.clip(out * np.clip(v, 0.25, 1)[..., None], 0, 1)
    return (out * 255).astype(np.uint8)


@effect("memory-window", 94, "Memory Window", text="2016 · Where it all started",
        opts={"image": "photo to show in the window (default: a film-graded flashback of this shot)", "color": "frame glow colour"})
def memory_window(fx):
    """A memory plays in a floating window."""
    cap = fx.text or "2016 · Where it all started"
    col = fx.color("color", "#baff72")
    S = fx.S
    cw, chh, bar = 720, 405, 64
    cx, cy, k = _fit_below(fx, (cw + 80) * S, (chh + bar + 110) * S)
    u = S * k
    W_, H_ = int(cw * u), int(chh * u)
    if "src" not in fx.state:
        im = None
        path = fx.opt("image", "")
        if path:
            try:
                im = np.asarray(D.Image.open(path).convert("RGB"))
            except Exception:
                im = None
        if im is None:
            x, y, fw, fh = fx.face
            bw = fx.W
            bh = bw * 9 / 16
            y0 = int(clamp(y + fh * 0.45 - bh / 2, 0, fx.H - bh))
            im = fx.src[y0:y0 + int(bh), :]
        sw, sh = int(W_ * 1.18), int(H_ * 1.18)
        ih, iw = im.shape[:2]
        sc = max(sw / iw, sh / ih)
        im = cv2.resize(im, (max(sw, int(iw * sc)), max(sh, int(ih * sc))), interpolation=cv2.INTER_AREA)
        oy, ox = (im.shape[0] - sh) // 2, (im.shape[1] - sw) // 2
        im = _memory_grade(np.ascontiguousarray(im[oy:oy + sh, ox:ox + sw]))
        rng = np.random.default_rng(5)
        grain = [rng.normal(0, 11, (H_, W_, 1)).astype(np.float32) for _ in range(3)]
        m = D.Image.new("L", (W_, H_), 0)
        D.ImageDraw.Draw(m).rounded_rectangle((0, 0, W_ - 1, H_ - 1), radius=int(18 * u), fill=255)
        fx.state.update(src=im, grain=grain, cmask=m)
    src = fx.state["src"]
    # slow Ken Burns push
    z = 1.0 + 0.15 * ease_in_out(fx.p)
    sh, sw = src.shape[:2]
    cw_, ch_ = int(sw / 1.18 * 1.18 / z), int(sh / 1.18 * 1.18 / z)
    ox = int((sw - cw_) * (0.5 + 0.2 * fx.p)) if sw > cw_ else 0
    oy = int((sh - ch_) * 0.45)
    frame = cv2.resize(src[oy:oy + ch_, ox:ox + cw_], (W_, H_), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    frame = frame * (0.93 + 0.07 * math.sin(fx.t * 23) * math.sin(fx.t * 7)) + fx.state["grain"][fx.i % 3]
    content = D.Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    content.putalpha(fx.state["cmask"])
    # window sprite
    pad = int(26 * u)
    ww, wh = W_ + 2 * pad, H_ + int(bar * u) + 2 * pad - int(8 * u)
    win = D.Image.new("RGBA", (ww, wh), (0, 0, 0, 0))
    D.rounded(win, (0, 0, ww - 1, wh - 1), 30 * u, (20, 20, 32, 250), col, 3 * u)
    for j, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        _circle(win, (pad + 14 * u + j * 34 * u, pad + 22 * u), 10 * u, c)
    D.text(win, cap, (ww - pad, pad + 22 * u), 30 * u, "sans-bold", WHITE, "rm", max_w=ww - 2 * pad - 140 * u)
    top = pad + int(bar * u) - int(8 * u)
    win.alpha_composite(content, (pad, top))
    # playback bar
    by = top + H_ - 26 * u
    D.rounded(win, (pad + 70 * u, by - 4 * u, pad + W_ - 120 * u, by + 4 * u), 4 * u, (120, 118, 112), None, 0)
    D.rounded(win, (pad + 70 * u, by - 4 * u, pad + 70 * u + (W_ - 190 * u) * fx.p, by + 4 * u), 4 * u, col, None, 0)
    _circle(win, (pad + 70 * u + (W_ - 190 * u) * fx.p, by), 10 * u, WHITE)
    D.icon(win, "play", (pad + 38 * u, by), 34 * u, WHITE)
    secs = int(fx.t)
    D.text(win, f"00:{secs:02d}", (pad + W_ - 24 * u, by), 24 * u, "mono", WHITE, "rm")
    a = ease_back(fx.t / 0.55, 1.4)
    vis = fx.outro(0.35)
    L = fx.layer()
    D.paste(L, win, (cx, cy + (1 - clamp(a)) * 80 * u), opacity=vis * clamp(fx.t / 0.2),
            scale=max(0.05, 0.7 + 0.3 * a), rotate=lerp(-9, -2.5, clamp(a)) + math.sin(fx.t * 1.3) * 0.6)
    if fx.state.get("gkey") != (ww, wh):
        gp = int(60 * u)
        gs = D.Image.new("RGBA", (ww + 2 * gp, wh + 2 * gp), (0, 0, 0, 0))
        D.rounded(gs, (gp, gp, gp + ww, gp + wh), 30 * u, None, col, 10 * u)
        fx.state.update(gkey=(ww, wh), gsprite=gs.filter(D.ImageFilter.GaussianBlur(16 * u)))
    G = fx.layer()
    D.paste(G, fx.state["gsprite"], (cx, cy + (1 - clamp(a)) * 80 * u), opacity=vis * clamp(a),
            scale=max(0.05, 0.7 + 0.3 * a), rotate=lerp(-9, -2.5, clamp(a)) + math.sin(fx.t * 1.3) * 0.6)
    G.alpha_composite(L)
    _over(fx, G)


# --------------------------------------------------------------------------
# 095 Decision Tree
# --------------------------------------------------------------------------

@effect("decision-tree", 95, "Decision Tree", text="Should you niche down?|Pick a niche|Post everything",
        opts={"pick": "which branch wins, 1 or 2 (default 1)", "color": "winning path colour"})
def decision_tree(fx):
    """A flowchart branches to the right choice."""
    lines = fx.lines("Should you niche down?|Pick a niche|Post everything")
    q = lines[0]
    opts_ = (lines[1:] + ["Option A", "Option B"])[:2]
    pick = 0 if int(fx.opt("pick", 1)) != 2 else 1
    col = fx.color("color", "#baff72")
    ts = clamp(fx.dur / 3.6, 0.55, 1.0)
    cx, cy, k = _fit_below(fx, 960 * fx.S, 660 * fx.S)
    u = fx.S * k
    vis = fx.outro(0.35)
    P = lambda x, y: (cx + x * u, cy + y * u)  # noqa: E731
    L = fx.layer()
    hl = ease_out((fx.t - 1.75 * ts) / 0.4)
    # root question
    rp = ease_back(fx.t / 0.4, 1.5)
    if rp > 0:
        fs = D.fit_size(q, "sans-black", 42 * u, 700 * u)
        tw, _ = D.text_size(q, "sans-black", fs)
        w = (tw + 150 * u) * clamp(rp, 0, 1.1)
        rx, ry = P(0, -250)
        D.rounded(L, (rx - w / 2, ry - 50 * u, rx + w / 2, ry + 50 * u), 50 * u, (17, 17, 28, 245), WHITE, 3 * u, vis, shadow=int(14 * u))
        D.badge(L, (rx - w / 2 + 50 * u, ry), 64 * u * clamp(rp), col, "question", INK, vis)
        D.text(L, q, (rx + 30 * u, ry + 2 * u), fs, "sans-black", WHITE, opacity=vis * clamp(rp))
    # branches
    for j, sx in enumerate((-230, 230)):
        lp = ease_in_out((fx.t - (0.35 + 0.1 * j) * ts) / (0.45 * ts))
        win = j == pick
        c = _mix((110, 112, 128), col, hl) if win else _mix(WHITE, (90, 92, 108), hl)
        wid = (6 + 4 * hl * win) * u
        pts = [P(0, -200), P(0, -140), P(sx, -140), P(sx, -70)]
        D.polyline(L, pts, c, wid, lp, vis)
        if lp >= 1:
            ax, ay = P(sx, -66)
            D.ImageDraw.Draw(L).polygon([(ax - 14 * u, ay - 18 * u), (ax + 14 * u, ay - 18 * u), (ax, ay)], fill=D._rgba(c, vis))
        np_ = ease_back((fx.t - (0.75 + 0.12 * j) * ts) / 0.35, 1.8)
        if np_ > 0:
            nx, ny = P(sx, 10)
            hs = 74 * u * np_
            fill = _mix(INK, col, hl) if win else INK
            out = col if win else _mix(WHITE, (90, 92, 108), hl)
            D.rounded(L, (nx - hs, ny - hs, nx + hs, ny + hs), 28 * u, fill, out, 4 * u, vis * (1 - 0.4 * hl * (not win)), shadow=int(14 * u))
            D.text(L, "AB"[j], (nx, ny + 4 * u), 96 * u * np_, "display", INK if (win and hl > 0.5) else WHITE, opacity=vis * (1 - 0.4 * hl * (not win)))
            lt = clamp((fx.t - (0.95 + 0.12 * j) * ts) / 0.3)
            if lt > 0:
                D.pill(L, opts_[j], (nx, ny + hs + 48 * u), 34 * u, (17, 17, 28, 240), WHITE if win or hl < 0.5 else (150, 152, 168), "sans-bold",
                       opacity=vis * lt * (1 - 0.35 * hl * (not win)), shadow=int(10 * u))
        op_ = ease_back((fx.t - (1.4 + 0.15 * j) * ts) / 0.35, 2.2)
        if op_ > 0:
            ox, oy = P(sx, 250)
            D.badge(L, (ox, oy), 84 * u * op_, col if win else RED, "check" if win else "cross", INK if win else WHITE, vis)
    _over(fx, _glow(L, 12 * u, 0.25 + 0.45 * hl))


# --------------------------------------------------------------------------
# 096 Expectation Reality
# --------------------------------------------------------------------------

def _vgrad(w, h, top, bot):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    return np.repeat(arr, w, 1)


def _scene_expect(w, h):
    a = _vgrad(w, h, (70, 150, 250), (200, 235, 255))
    a[int(h * 0.62):] = _vgrad(w, h - int(h * 0.62), (30, 150, 210), (60, 190, 220))
    a[int(h * 0.8):] = _vgrad(w, h - int(h * 0.8), (245, 222, 170), (230, 200, 140))
    im = D.Image.fromarray(a.astype(np.uint8), "RGB").convert("RGBA")
    g = D.Image.new("RGBA", im.size, (0, 0, 0, 0))
    _circle(g, (w * 0.74, h * 0.28), h * 0.2, (255, 240, 150))
    im.alpha_composite(g.filter(D.ImageFilter.GaussianBlur(h * 0.06)))
    _circle(im, (w * 0.74, h * 0.28), h * 0.11, (255, 220, 80))
    d = D.ImageDraw.Draw(im)
    tx = w * 0.22
    d.line([(tx, h * 0.92), (tx + w * 0.02, h * 0.6), (tx + w * 0.07, h * 0.36)], fill=(110, 76, 44), width=max(3, int(w * 0.03)), joint="curve")
    top = (tx + w * 0.07, h * 0.36)
    for ang in (200, 240, 290, 330, 10):
        a_ = math.radians(ang)
        d.line([top, (top[0] + w * 0.13 * math.cos(a_), top[1] + h * 0.12 * math.sin(a_) + h * 0.05)], fill=(40, 150, 70), width=max(3, int(w * 0.028)))
    for x in (0.55, 0.85):
        d.arc((w * x - 10, h * 0.15, w * x + 10, h * 0.2), 200, 340, fill=(40, 40, 60), width=2)
    return im


def _scene_reality(w, h):
    a = _vgrad(w, h, (36, 40, 54), (88, 94, 110))
    a[int(h * 0.7):] = _vgrad(w, h - int(h * 0.7), (40, 52, 66), (26, 32, 44))
    im = D.Image.fromarray(a.astype(np.uint8), "RGB").convert("RGBA")
    c = D.Image.new("RGBA", im.size, (0, 0, 0, 0))
    rng = np.random.default_rng(3)
    for _ in range(9):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h * 0.35), rng.uniform(h * 0.12, h * 0.24)
        D.ImageDraw.Draw(c).ellipse((x - r * 1.5, y - r, x + r * 1.5, y + r), fill=(54, 58, 72, 235))
    im.alpha_composite(c.filter(D.ImageFilter.GaussianBlur(h * 0.03)))
    d = D.ImageDraw.Draw(im)
    for _ in range(70):
        x, y = rng.uniform(-20, w), rng.uniform(h * 0.2, h)
        d.line((x, y, x - h * 0.03, y + h * 0.09), fill=(170, 185, 210, 150), width=max(1, int(w * 0.006)))
    bolt = [(w * 0.62, h * 0.2), (w * 0.56, h * 0.42), (w * 0.62, h * 0.44), (w * 0.54, h * 0.68)]
    g = D.Image.new("RGBA", im.size, (0, 0, 0, 0))
    D.ImageDraw.Draw(g).line(bolt, fill=(255, 250, 200, 255), width=max(2, int(w * 0.014)))
    im.alpha_composite(D.glow(g, h * 0.03, 1.4))
    return im


def _polaroid(img, w, h, label, lab_bg, lab_fg, caption, u):
    pad = int(30 * u)
    fw, fh = int(w + 36 * u), int(h + 36 * u + 86 * u)
    im = D.Image.new("RGBA", (fw + 2 * pad, fh + 2 * pad + int(30 * u)), (0, 0, 0, 0))
    oy = pad + int(30 * u)
    D.rounded(im, (pad, oy, pad + fw, oy + fh), 14 * u, (250, 250, 246), None, 0, shadow=18 * u)
    im.alpha_composite(img.resize((int(w), int(h)), D.Image.LANCZOS), (pad + int(18 * u), oy + int(18 * u)))
    lines = _wrap(caption, "sans-bold", 30 * u, w)[:2]
    for i, ln in enumerate(lines):
        D.text(im, ln, (pad + fw / 2, oy + h + 18 * u + 46 * u + (i - (len(lines) - 1) / 2) * 36 * u), 30 * u, "sans-bold", INK)
    D.pill(im, label.upper(), (pad + fw / 2, oy + 4 * u), 32 * u, lab_bg, lab_fg, "sans-black", shadow=int(8 * u))
    return im


@effect("expectation-reality", 96, "Expectation Reality", text="1M views overnight|12 views (8 were mom)",
        opts={"labels": "default Expectation|Reality", "left_image": "photo for the expectation card",
              "right_image": "photo for the reality card", "color": "expectation label colour"})
def expectation_reality(fx):
    """Expectation and reality images side by side."""
    caps = (fx.lines("1M views overnight|12 views (8 were mom)") + ["", ""])[:2]
    labs = ([x.strip() for x in str(fx.opt("labels", "Expectation|Reality")).split("|")] + ["Reality"])[:2]
    col = fx.color("color", "#baff72")
    ts = clamp(fx.dur / 3.5, 0.55, 1.0)
    S = fx.S
    iw, ih = 380, 290
    cx, cy, k = _fit_below(fx, 980 * S, (ih + 230) * S)
    u = S * k
    if fx.state.get("key") != round(u, 4):
        imgs = []
        for opt_name, fn in (("left_image", _scene_expect), ("right_image", _scene_reality)):
            im = None
            if fx.opt(opt_name):
                try:
                    im = D.Image.open(fx.opt(opt_name)).convert("RGBA")
                    sc = max(iw * u / im.width, ih * u / im.height)
                    im = im.resize((int(im.width * sc) + 1, int(im.height * sc) + 1), D.Image.LANCZOS)
                    l_, t_ = (im.width - int(iw * u)) // 2, (im.height - int(ih * u)) // 2
                    im = im.crop((l_, t_, l_ + int(iw * u), t_ + int(ih * u)))
                except Exception:
                    im = None
            imgs.append(im or fn(int(iw * u), int(ih * u)))
        fx.state.update(key=round(u, 4),
                        a=_polaroid(imgs[0], iw * u, ih * u, labs[0], col, INK, caps[0], u),
                        b=_polaroid(imgs[1], iw * u, ih * u, labs[1], RED, WHITE, caps[1], u))
    vis = fx.outro(0.35)
    L = fx.layer()
    for j, (spr, dx, rot) in enumerate(((fx.state["a"], -238, -5), (fx.state["b"], 238, 4))):
        t0 = j * 0.7 * ts
        e = ease_back((fx.t - t0) / 0.45, 1.5)
        if e <= 0:
            continue
        x = cx + dx * u
        y = cy + (14 * u if j else 0) - (1 - clamp(e)) * 260 * u
        D.paste(L, spr, (x, y), opacity=vis * clamp((fx.t - t0) / 0.15), scale=max(0.05, 0.75 + 0.25 * e), rotate=rot * (2 - clamp(e)))
    ap = ease_in_out((fx.t - 1.05 * ts) / 0.4)
    if ap > 0:
        pts = [(cx - 150 * u + 300 * u * s / 20, cy + (ih / 2 + 150) * u + 60 * u * math.sin(math.pi * s / 20)) for s in range(21)]
        end = D.polyline(L, pts, WHITE, 8 * u, ap, vis)
        if ap > 0.97:
            D.ImageDraw.Draw(L).polygon([(end[0] + 6 * u, end[1] - 26 * u), (end[0] - 24 * u, end[1] + 4 * u), (end[0] + 18 * u, end[1] + 16 * u)],
                                        fill=D._rgba(WHITE, vis))
    _over(fx, L)


# --------------------------------------------------------------------------
# 097 Problem Solution
# --------------------------------------------------------------------------

def _maze(n, seed=4):
    """Walls of a perfect maze on an n x n grid plus the solution path (cell list)."""
    rng = np.random.default_rng(seed)
    right = np.ones((n, n), bool)
    down = np.ones((n, n), bool)
    seen = np.zeros((n, n), bool)
    stack = [(0, 0)]
    seen[0, 0] = True
    while stack:
        r, c = stack[-1]
        nb = [(r + dr, c + dc) for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)) if 0 <= r + dr < n and 0 <= c + dc < n and not seen[r + dr, c + dc]]
        if not nb:
            stack.pop()
            continue
        nr, nc = nb[rng.integers(len(nb))]
        if nr == r:
            right[r, min(c, nc)] = False
        else:
            down[min(r, nr), c] = False
        seen[nr, nc] = True
        stack.append((nr, nc))
    # BFS for the route from (0,0) to (n-1,n-1)
    prev = {(0, 0): None}
    q = [(0, 0)]
    while q:
        r, c = q.pop(0)
        for nr, nc in ((r, c + 1), (r + 1, c), (r, c - 1), (r - 1, c)):
            if not (0 <= nr < n and 0 <= nc < n) or (nr, nc) in prev:
                continue
            if nr == r and right[r, min(c, nc)]:
                continue
            if nc == c and down[min(r, nr), c]:
                continue
            prev[(nr, nc)] = (r, c)
            q.append((nr, nc))
    path, cur = [], (n - 1, n - 1)
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return right, down, path[::-1]


@effect("problem-solution", 97, "Problem Solution", text="No leads coming in|An AI-powered funnel",
        opts={"labels": "default Problem|Solution", "color": "solution colour"})
def problem_solution(fx):
    """A problem maze leads to a solution."""
    caps = (fx.lines("No leads coming in|An AI-powered funnel") + ["", ""])[:2]
    labs = ([x.strip() for x in str(fx.opt("labels", "Problem|Solution")).split("|")] + ["Solution"])[:2]
    col = fx.color("color", "#baff72")
    ts = clamp(fx.dur / 3.6, 0.55, 1.0)
    cx, cy, k = _fit_below(fx, 980 * fx.S, 600 * fx.S)
    u = fx.S * k
    n, cell = 7, 48
    ms = n * cell
    mx, my = cx - 235 * u, cy + 10 * u
    x0, y0 = mx - ms / 2 * u, my - ms / 2 * u
    if fx.state.get("key") != round(u, 4):
        right, down, path = _maze(n)
        sz = int(ms * u + 80 * u)
        sp = D.Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        o = 40 * u
        D.rounded(sp, (o - 22 * u, o - 22 * u, o + ms * u + 22 * u, o + ms * u + 22 * u), 26 * u, (17, 17, 28, 240), None, 0)
        W_ = D.Image.new("RGBA", sp.size, (0, 0, 0, 0))
        d = D.ImageDraw.Draw(W_)
        wd = max(2, int(6 * u))
        c_ = cell * u
        segs = [((o, o + c_), (o, o + ms * u)), ((o, o), (o + ms * u, o)), ((o, o + ms * u), (o + ms * u, o + ms * u)),
                ((o + ms * u, o), (o + ms * u, o + ms * u - c_))]
        for r in range(n):
            for c in range(n):
                if c < n - 1 and right[r, c]:
                    segs.append(((o + (c + 1) * c_, o + r * c_), (o + (c + 1) * c_, o + (r + 1) * c_)))
                if r < n - 1 and down[r, c]:
                    segs.append(((o + c * c_, o + (r + 1) * c_), (o + (c + 1) * c_, o + (r + 1) * c_)))
        for a, b in segs:
            d.line((a, b), fill=RED + (255,), width=wd)
            _circle(W_, a, wd / 2, RED)
            _circle(W_, b, wd / 2, RED)
        sp.alpha_composite(D.glow(W_, 8 * u, 1.0))
        pts = [(x0 - 40 * u, y0 + c_ / 2)] + [(x0 + (c + 0.5) * c_, y0 + (r + 0.5) * c_) for r, c in path] + [(x0 + ms * u + 30 * u, y0 + ms * u - c_ / 2)]
        fx.state.update(key=round(u, 4), maze=sp, pts=pts)
    vis = fx.outro(0.35)
    L = fx.layer()
    mp = ease_back(fx.t / 0.45, 1.4)
    if mp > 0:
        D.paste(L, fx.state["maze"], (mx, my), opacity=vis * clamp(mp * 2), scale=max(0.05, 0.7 + 0.3 * mp), rotate=-4 * (1 - clamp(mp)))
        D.pill(L, labs[0].upper(), (mx, y0 - 68 * u), 34 * u, RED, WHITE, "sans-black", opacity=vis * clamp(mp), shadow=int(10 * u))
        D.text(L, caps[0], (mx, y0 + ms * u + 74 * u), 34 * u, "sans-bold", WHITE, opacity=vis * clamp((fx.t - 0.3) / 0.3),
               max_w=440 * u, shadow=int(8 * u), shadow_fill=(0, 0, 0, 230))
    # route through the maze
    pp = ease_in_out((fx.t - 0.55 * ts) / (1.1 * ts))
    G = fx.layer()
    if pp > 0:
        end = D.polyline(G, fx.state["pts"], col, 9 * u, pp, vis, joint=False)
        _circle(G, end, 14 * u, WHITE, col, 4 * u, vis)
    # arrow to the solution
    sx, sy = cx + 255 * u, my
    ap = ease_in_out((fx.t - 1.65 * ts) / (0.35 * ts))
    if ap > 0:
        a0 = (x0 + ms * u + 46 * u, y0 + ms * u - cell * u / 2)
        a1 = (sx - 150 * u, sy)
        pts = [(lerp(a0[0], a1[0], s / 16), lerp(a0[1], a1[1], s / 16) - 60 * u * math.sin(math.pi * s / 16)) for s in range(17)]
        e = D.polyline(G, pts, col, 8 * u, ap, vis)
        if ap > 0.97:
            D.ImageDraw.Draw(G).polygon([(e[0] + 22 * u, e[1]), (e[0] - 6 * u, e[1] - 18 * u), (e[0] - 6 * u, e[1] + 18 * u)], fill=D._rgba(col, vis))
    # solution target
    sp_ = ease_back((fx.t - 1.9 * ts) / 0.45, 1.8)
    if sp_ > 0:
        R = 140 * u * sp_
        _circle(G, (sx, sy), R, (17, 17, 28, 245), col, 5 * u, vis)
        for i, rr in enumerate((0.72, 0.5, 0.28)):
            _circle(G, (sx, sy), R * rr, col if i % 2 == 0 else INK, opacity=vis)
        _circle(G, (sx, sy), R * 0.1, WHITE, opacity=vis)
        D.ImageDraw.Draw(G).line((sx + 4 * u, sy - 4 * u, sx + R * 0.85, sy - R * 0.85), fill=D._rgba(WHITE, vis), width=int(8 * u))
        tk = clamp(sp_)
        D.pill(G, labs[1].upper(), (sx, sy - 210 * u), 34 * u, col, INK, "sans-black", opacity=vis * tk, shadow=int(10 * u))
        D.text(G, caps[1], (sx, sy + 210 * u), 34 * u, "sans-bold", WHITE, opacity=vis * tk, max_w=440 * u, stroke=int(4 * u),
               stroke_fill=INK)
    L.alpha_composite(_glow(G, 10 * u, 0.6))
    _over(fx, L)


# --------------------------------------------------------------------------
# 098 Question Reveal
# --------------------------------------------------------------------------

def _glyph(ch, size, fill, glowc, u):
    w, h = int(size * 0.75 + 120 * u), int(size * 1.1 + 120 * u)
    im = D.Image.new("RGBA", (w, h), (0, 0, 0, 0))
    D.text(im, ch, (w / 2, h / 2), size, "sans-black", fill, stroke=int(8 * u), stroke_fill=glowc)
    g = im.filter(D.ImageFilter.GaussianBlur(28 * u))
    a = np.asarray(g).copy()
    a[..., :3] = glowc
    a[..., 3] = np.clip(a[..., 3].astype(np.float32) * 1.8, 0, 255).astype(np.uint8)
    out = D.Image.fromarray(a, "RGBA")
    out.alpha_composite(im)
    return out


@effect("question-reveal", 98, "Question Reveal", text="Why do most reels flop?|The first 2 seconds",
        opts={"at": "seconds after the start when the answer flips in (default ~40% in)", "color": "answer colour"})
def question_reveal(fx):
    """A giant question mark turns into an answer."""
    lines = fx.lines("Why do most reels flop?|The first 2 seconds")
    q = lines[0]
    ans = lines[1] if len(lines) > 1 else lines[0]
    col = fx.color("color", "#baff72")
    S = fx.S
    t_flip = fx.opt("at", None, float)
    t_flip = t_flip if t_flip is not None else clamp(fx.dur * 0.3, 0.9, 1.6)
    if fx.state.get("key") != round(S, 4):
        fx.state.update(key=round(S, 4), q=_glyph("?", 560 * S, WHITE, (120, 160, 255), S), a=_glyph("!", 560 * S, col, col, S))
    x, y, fw, fh = fx.face
    side, room = _side_room(fx)
    gw = fx.state["q"].width
    k = clamp((room + 60 * S) / gw, 0.45, 1.0)
    gx = (x + fw + room / 2) if side == "right" else room / 2
    gx = clamp(gx, gw * k * 0.3, fx.W - gw * k * 0.3)
    gy = y + fh * 0.4
    vis = fx.outro(0.35)
    qf = clamp((fx.t - t_flip) / 0.4)
    flip = abs(math.cos(math.pi * qf)) if 0 < qf < 1 else 1.0
    spr = fx.state["q"] if qf < 0.5 else fx.state["a"]
    pop = ease_back(fx.t / 0.5, 1.8)
    L = fx.layer()
    if pop > 0:
        sc = max(0.02, k * pop)
        wob = math.sin(fx.t * 3) * 4 * (1 - qf)
        s_ = spr.resize((max(1, int(spr.width * sc * max(flip, 0.03))), max(1, int(spr.height * sc))), D.Image.BILINEAR)
        D.paste(L, s_, (gx, gy + math.sin(fx.t * 2) * 8 * S), opacity=vis * clamp(fx.t / 0.15), rotate=wob)
    if qf > 0.5:
        rng = D.noise_rng(fx)
        if "sp" not in fx.state:
            fx.state["sp"] = [(rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.2)) for _ in range(20)]
        sq = clamp((fx.t - t_flip - 0.2) / 0.6)
        if sq < 1:
            for a, v in fx.state["sp"]:
                r = (80 + 320 * v * ease_out(sq)) * S * k
                D.icon(L, "star", (gx + r * math.cos(a), gy + r * math.sin(a)), 26 * S * (1 - sq), col, vis * (1 - sq))
    # caption card under the face: question, then the answer
    cy = D.below_face(fx, 0.45)
    cp = ease_back((fx.t - 0.25) / 0.4, 1.5)
    if cp > 0:
        showing_ans = qf >= 0.5
        s = ans if showing_ans else q
        fs = D.fit_size(s, "sans-black", 64 * S, fx.W * 0.78)
        tw, _ = D.text_size(s, "sans-black", fs)
        w = tw + 90 * S
        hgt = 140 * S * flip * clamp(cp, 0, 1.1)
        bg, fg = (col, INK) if showing_ans else ((17, 17, 28, 240), WHITE)
        D.rounded(L, (fx.W / 2 - w / 2, cy - hgt / 2, fx.W / 2 + w / 2, cy + hgt / 2), 36 * S, bg, None if showing_ans else (255, 255, 255, 70),
                  3 * S, vis, shadow=int(18 * S))
        if flip > 0.3:
            fb = D.Image.new("RGBA", (int(w), int(140 * S)), (0, 0, 0, 0))
            D.text(fb, s, (w / 2, 72 * S), fs, "sans-black", fg)
            fb = fb.resize((fb.width, max(1, int(fb.height * flip * clamp(cp, 0, 1.1)))), D.Image.BILINEAR)
            D.paste(L, fb, (fx.W / 2, cy), opacity=vis)
        if not showing_ans:
            D.pill(L, "QUESTION", (fx.W / 2, cy - hgt / 2 - 6 * S), 24 * S, WHITE, INK, "sans-black", opacity=vis * clamp(cp) * flip)
        else:
            D.pill(L, "ANSWER", (fx.W / 2, cy - hgt / 2 - 6 * S), 24 * S, INK, col, "sans-black", opacity=vis * flip)
    _over(fx, L)


# --------------------------------------------------------------------------
# 099 Visual Metaphor
# --------------------------------------------------------------------------

def _tree(seed=11, depth=5):
    rng = np.random.default_rng(seed)
    segs, leaves = [], []

    def grow(x, y, ang, ln, d):
        x2, y2 = x + ln * math.cos(ang), y + ln * math.sin(ang)
        segs.append((x, y, x2, y2, d))
        if d == depth - 1:
            for _ in range(6):
                leaves.append((x2 + rng.uniform(-44, 44), y2 + rng.uniform(-40, 26), rng.uniform(24, 42), int(rng.integers(4)), rng.uniform(0, 0.25)))
            return
        kids = 2 if d < 1 or rng.random() < 0.55 else 3
        for i in range(kids):
            spread = (i - (kids - 1) / 2) * rng.uniform(0.42, 0.62)
            grow(x2, y2, ang + spread + rng.uniform(-0.12, 0.12), ln * rng.uniform(0.68, 0.78), d + 1)

    grow(0, 0, -math.pi / 2, 165, 0)
    return segs, leaves


@effect("visual-metaphor", 99, "Visual Metaphor", text="Consistency compounds",
        opts={"color": "leaf colour", "x": "centre, 0-1 across", "y": "island top, 0-1 down"})
def visual_metaphor(fx):
    """An illustrated metaphor, such as a growing tree, explains your idea."""
    cap = fx.text or "Consistency compounds"
    col = fx.color("color", "#baff72")
    S = fx.S
    D_ = 5
    if "segs" not in fx.state:
        fx.state["segs"], fx.state["leaves"] = _tree(depth=D_)
    segs, leaves = fx.state["segs"], fx.state["leaves"]
    cx, cy, k = _fit_below(fx, 760 * S, 860 * S)
    u = S * k
    if fx.opt("x") is not None:
        cx = fx.opt("x", 0.5, float) * fx.W
    bob = math.sin(fx.t * 1.6) * 10 * u
    base = (cx, cy + 110 * u + bob)
    if fx.opt("y") is not None:
        base = (cx, fx.opt("y", 0.6, float) * fx.H + bob)
    vis = fx.outro(0.35)
    ip = ease_back(fx.t / 0.5, 1.3)
    L = fx.layer()
    bx, by = base
    by += (1 - clamp(ip)) * 120 * u
    # glow + clouds under the island
    B = fx.layer()
    _circle(B, (bx, by + 90 * u), 190 * u * clamp(ip), col + (60,), opacity=vis)
    _over(fx, _blur(B, 30 * u))
    B = fx.layer()
    for dx, dy, r in ((-150, 150, 38), (-95, 165, 48), (-35, 160, 40), (95, 140, 36), (140, 150, 44)):
        _circle(B, (bx + dx * u, by + dy * u + bob * 0.5), r * u * clamp(ip), (240, 242, 250, 230), opacity=vis)
    _over(fx, _blur(B, 5 * u))
    # island
    if ip > 0:
        d = D.ImageDraw.Draw(L)
        rock = [(-235, 0), (-200, 50), (-150, 90), (-120, 150), (-60, 175), (-20, 230), (20, 200), (60, 170), (120, 140), (170, 80), (215, 40), (235, 0)]
        sc = 0.8 * (0.6 + 0.4 * clamp(ip))
        d.polygon([(bx + x * u * sc, by + y * u * sc) for x, y in rock], fill=D._rgba((96, 74, 62), vis))
        d.polygon([(bx + x * u * sc, by + y * u * sc) for x, y in [(-235, 0), (-160, 40), (-60, 60), (40, 55), (140, 40), (235, 0), (170, 80), (60, 120), (-40, 130), (-150, 90)]],
                  fill=D._rgba((120, 94, 78), vis))
        d.ellipse((bx - 245 * u * sc, by - 30 * u * sc, bx + 245 * u * sc, by + 30 * u * sc), fill=D._rgba((84, 160, 70), vis))
        d.ellipse((bx - 225 * u * sc, by - 24 * u * sc, bx + 225 * u * sc, by + 16 * u * sc), fill=D._rgba(_mix((84, 160, 70), col, 0.55), vis))
    # tree grows
    g = ease_in_out((fx.t - 0.4) / max(1.0, min(1.8, fx.dur * 0.45)))
    if g > 0:
        d = D.ImageDraw.Draw(L)
        for x1, y1, x2, y2, dep in segs:
            f = clamp(g * D_ - dep)
            if f <= 0:
                continue
            ex, ey = x1 + (x2 - x1) * f, y1 + (y2 - y1) * f
            wd = max(2, (26 - 5 * dep) * u)
            d.line((bx + x1 * u, by + y1 * u, bx + ex * u, by + ey * u), fill=D._rgba(_mix((92, 62, 40), (130, 92, 60), dep / D_), vis), width=int(wd))
            _circle(L, (bx + ex * u, by + ey * u), wd / 2, _mix((92, 62, 40), (130, 92, 60), dep / D_), opacity=vis)
        shades = [col, _mix(col, (60, 150, 60), 0.4), _mix(col, (40, 120, 50), 0.65), _mix(col, WHITE, 0.25)]
        for x, y, r, c, off in leaves:
            lp = ease_back((g - 0.78 - off * 0.5) / 0.15, 2)
            if lp > 0:
                _circle(L, (bx + x * u, by + y * u), r * u * clamp(lp, 0, 1.15), shades[c], opacity=vis)
    # growth chart pops in at the end
    cp = ease_back((g - 0.9) / 0.1, 1.8) if g > 0.9 else 0
    if cp > 0:
        gold = (255, 206, 84)
        ox, oy = bx + 250 * u, by - 200 * u
        for i, hh in enumerate((40, 70, 105)):
            hh *= clamp(cp)
            D.rounded(L, (ox + i * 34 * u, oy - hh * u, ox + i * 34 * u + 24 * u, oy), 5 * u, gold, None, 0, vis)
        D.icon(L, "up", (ox + 60 * u, oy - 140 * u), 90 * u * clamp(cp), gold, vis)
    L = _glow(L, 10 * u, 0.35)
    tp = ease_out((fx.t - 0.6) / 0.4)
    if tp > 0:
        D.pill(L, cap, (bx, by + 250 * u), 40 * u, INK, WHITE, "sans-black", opacity=vis * tp, outline=col, shadow=int(14 * u))
    _over(fx, L)
