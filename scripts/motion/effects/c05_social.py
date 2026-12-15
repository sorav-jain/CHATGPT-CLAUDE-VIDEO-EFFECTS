"""041-050 Social and interfaces."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401

INK = (17, 17, 28)
LIME = (186, 255, 114)
WHITE = (255, 255, 255)
PANEL = (17, 17, 28, 238)
SOFT = (44, 44, 62)
MUTED = (165, 165, 185)
CORAL = (255, 86, 104)
ACCENTS = [(186, 255, 114), (255, 255, 255), (167, 139, 250), (94, 200, 255), (255, 138, 101), (255, 209, 102)]


# --------------------------------------------------------------------------
# helpers (private to this file)
# --------------------------------------------------------------------------

def _wrap(s, kind, size, max_w, max_lines=4):
    """Greedy word wrap. Returns a list of lines."""
    words = str(s).split()
    lines, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if not cur or D.text_size(t, kind, size)[0] <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,") + "…"
    return lines or [""]


def _place(fx, w, h, key="place", bias=0.35, prefer="side"):
    """Where a w x h (design px at 1080 wide) panel goes: beside the face on the roomier side,
    or under the face when there is no room. Computed once, so the panel stays put.
    Returns (x0, y0, k) where k is output px per design px."""
    if key in fx.state:
        return fx.state[key]
    S = fx.S
    x, y, fw, fh = fx.face
    m, gap = 30 * S, max(28 * S, 0.2 * fw)
    left = x - gap - m
    right = fx.W - (x + fw) - gap - m
    room = max(left, right)
    if prefer == "side" and room >= 0.74 * w * S:
        k = S * min(1.0, room / (w * S), fx.H * 0.8 / (h * S))
        ww, hh = w * k, h * k
        x0 = x + fw + gap + (right - ww) / 2 if right > left else m + (left - ww) / 2
        cy = y + fh * (0.5 + bias)
        y0 = clamp(cy - hh / 2, fx.H * 0.06, fx.H * 0.85 - hh)
    else:
        top = y + fh + 24 * S
        avail = max(fx.H * 0.85 - top, fx.H * 0.3)
        # a big close-up leaves little room: keep it readable and dip into the lower margin instead
        k = S * min(1.0, (fx.W - 2 * m) / (w * S), max(0.6, avail / (h * S)))
        ww, hh = w * k, h * k
        x0 = (fx.W - ww) / 2
        y0 = max(fx.H * 0.06, min(top, fx.H * (0.85 if hh <= avail else 0.94) - hh))
    fx.state[key] = (x0, y0, k)
    return fx.state[key]


def _card(w, h, r, fill=PANEL, edge=None, ew=2, glow=0, shadow=True):
    """A card sprite in output px with optional neon edge glow. Returns (image, pad)."""
    w, h = int(round(w)), int(round(h))
    pad = int(max(glow * 2.6, 22, min(w, h) * 0.06))
    im = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    box = (pad, pad, pad + w, pad + h)
    if shadow:
        D.drop_shadow(im, box, r, max(4, pad / 4), offset=(0, pad * 0.15), color=(0, 0, 0, 140))
    if glow and edge:
        g = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(g).rounded_rectangle(box, radius=r, outline=tuple(edge[:3]) + (255,), width=max(2, int(ew * 2.2)))
        g = g.filter(ImageFilter.GaussianBlur(glow))
        im.alpha_composite(g)
        im.alpha_composite(g)
    D.rounded(im, box, r, fill, edge, ew)
    return im, pad


def _pop(fx, L, spr, xy, delay=0.0, d_in=0.4, d_out=0.3, s0=0.82, anchor="mm", fade_out=True):
    """Paste a sprite with a springy pop in and a soft fade out."""
    a = clamp((fx.t - delay) / d_in)
    o = fx.outro(d_out) if fade_out else 1.0
    if a <= 0 or o <= 0:
        return
    sc = lerp(s0, 1.0, ease_back(a, 1.6)) * lerp(0.95, 1.0, o)
    if abs(sc - 1) < 0.004:
        sc = 1.0
    D.paste(L, spr, xy, anchor, min(1.0, ease_out(a * 1.7)) * o, sc)


def _glow_under(L, G, r, strength=2):
    """Composite a blurred copy of G under L (cheap neon: blur only G's bounding box)."""
    bb = G.getbbox()
    if not bb:
        return L
    p = int(r * 3) + 2
    x0, y0 = max(0, bb[0] - p), max(0, bb[1] - p)
    x1, y1 = min(G.width, bb[2] + p), min(G.height, bb[3] + p)
    crop = G.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(r))
    out = Image.new("RGBA", L.size, (0, 0, 0, 0))
    for _ in range(strength):
        out.alpha_composite(crop, (x0, y0))
    out.alpha_composite(L)
    return out


def _ov(img, fn, *a, **kw):
    """Run a draw helper on a scratch layer and alpha-composite it, so translucent fills blend
    with what is already on img instead of punching see-through holes in it."""
    tmp = Image.new("RGBA", img.size, (0, 0, 0, 0))
    r = fn(tmp, *a, **kw)
    img.alpha_composite(tmp)
    return r


def _circle_crop(img, size):
    """Square RGB(A) image -> round RGBA sprite of size x size."""
    im = img.convert("RGBA").resize((size, size), Image.LANCZOS)
    m = Image.new("L", (size * 3, size * 3), 0)
    ImageDraw.Draw(m).ellipse((0, 0, size * 3 - 1, size * 3 - 1), fill=255)
    m = m.resize((size, size), Image.LANCZOS)
    a = np.asarray(im).copy()
    a[..., 3] = (a[..., 3].astype(np.float32) * np.asarray(m, np.float32) / 255).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def _face_crop(fx, scale=1.5):
    """A square crop of the speaker's face from the current frame (PIL RGB)."""
    x, y, w, h = fx.face
    cx, cy = x + w / 2, y + h * 0.48
    s = max(w, h) * scale / 2
    x0, y0 = int(max(0, cx - s)), int(max(0, cy - s))
    x1, y1 = int(min(fx.W, cx + s)), int(min(fx.H, cy + s))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return Image.new("RGB", (64, 64), SOFT)
    return Image.fromarray(fx.src[y0:y1, x0:x1] if fx.src.shape == fx.frame.shape else fx.frame[y0:y1, x0:x1])


def _gradient(w, h, c0, c1, horizontal=False):
    """Linear gradient RGBA image."""
    t = np.linspace(0, 1, w if horizontal else h, dtype=np.float32)
    c0, c1 = np.array(c0[:3], np.float32), np.array(c1[:3], np.float32)
    row = c0[None] * (1 - t[:, None]) + c1[None] * t[:, None]
    if horizontal:
        arr = np.repeat(row[None], h, 0)
    else:
        arr = np.repeat(row[:, None], w, 1)
    a = np.full((h, w, 1), 255, np.float32)
    return Image.fromarray(np.concatenate([arr, a], 2).astype(np.uint8), "RGBA")


def _rounded_image(img, r):
    """Clip an RGBA image to a rounded rectangle."""
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius=int(r), fill=255)
    a = np.asarray(img.convert("RGBA")).copy()
    a[..., 3] = (a[..., 3].astype(np.float32) * np.asarray(m, np.float32) / 255).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def _cursor(size):
    """A white arrow cursor sprite with an ink outline and soft shadow."""
    s = size
    pad = int(s * 0.3)
    im = Image.new("RGBA", (int(s * 0.75) + pad * 2, int(s) + pad * 2), (0, 0, 0, 0))
    pts = [(0, 0), (0, .78), (.2, .6), (.34, .92), (.47, .86), (.33, .55), (.58, .55)]
    poly = [(pad + x * s, pad + y * s) for x, y in pts]
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(x + s * .04, y + s * .06) for x, y in poly], fill=(0, 0, 0, 150))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(s * 0.05)))
    d = ImageDraw.Draw(im)
    d.polygon(poly, fill=WHITE + (255,))
    d.line(poly + [poly[0]], fill=INK + (255,), width=max(2, int(s * 0.055)), joint="curve")
    return im, pad


def _ticker(fx, gaps, n, lead=0.5, tail=0.9, lo=0.4, hi=1.1):
    """Even spacing for n items that fits the effect length."""
    g = clamp((fx.dur - lead - tail) / max(1, n - 1 if n > 1 else 1), lo, hi)
    return [lead + i * g for i in range(n)], g


# --------------------------------------------------------------------------
# 041 DM Conversation
# --------------------------------------------------------------------------

@effect("dm-conversation", 41, "DM Conversation",
        text="Bro, how do you get so many leads?|One Reel a day + a comment keyword|Wait, that's literally it?|Yes. Comment AI and I'll DM you the system",
        opts={"name": "chat name in the header (default Sorav Jain)", "me": "which messages are yours: odd (2nd, 4th...) or even",
              "gap": "seconds between messages (default: fits the length)", "color": "your bubble colour"})
def dm_conversation(fx):
    """A DM chat thread pops up message by message"""
    msgs = fx.lines("Bro, how do you get so many leads?|One Reel a day + a comment keyword|Wait, that's literally it?|Yes. Comment AI and I'll DM you the system")[:6]
    col = fx.color("color", "#baff72")
    name = str(fx.opt("name", "Sorav Jain"))
    mine_odd = str(fx.opt("me", "odd")).lower() != "even"
    st = fx.state
    PW, HEAD, FS, LH, BW = 600, 128, 36, 46, 400
    if "lay" not in st:
        y, lay = HEAD + 26, []
        for i, m in enumerate(msgs):
            mine = (i % 2 == 1) if mine_odd else (i % 2 == 0)
            ls = _wrap(m, "sans", FS, BW)
            tw = max(D.text_size(l, "sans", FS)[0] for l in ls)
            bw, bh = tw + 56, len(ls) * LH + 40
            lay.append(dict(mine=mine, lines=ls, w=bw, h=bh, y=y))
            y += bh + 18
        st["lay"] = (lay, y + 24 + 100)
    lay, PH = st["lay"]
    x0, y0, k = _place(fx, PW, PH)
    if "base" not in st:
        base, pad = _card(PW * k, PH * k, 44 * k, PANEL, col + (150,), 2.5 * k, 16 * k)
        d = ImageDraw.Draw(base)
        o = pad
        # header: back chevron, avatar, name, status
        d.line([(o + 46 * k, o + 50 * k), (o + 30 * k, o + 66 * k), (o + 46 * k, o + 82 * k)], fill=WHITE, width=int(5 * k), joint="curve")
        ax, ay, ar = o + 106 * k, o + 66 * k, 38 * k
        d.ellipse((ax - ar - 4 * k, ay - ar - 4 * k, ax + ar + 4 * k, ay + ar + 4 * k), outline=col, width=int(3 * k))
        d.ellipse((ax - ar, ay - ar, ax + ar, ay + ar), fill=col)
        ini = "".join(p[0] for p in name.split()[:2]).upper() or "S"
        D.text(base, ini, (ax, ay + 1 * k), 32 * k, "sans-black", INK)
        D.text(base, name, (o + 162 * k, o + 50 * k), 36 * k, "sans-bold", WHITE, "lm", max_w=(PW - 200) * k)
        d.ellipse((o + 164 * k, o + 82 * k, o + 178 * k, o + 96 * k), fill=(70, 230, 120))
        D.text(base, "Active now", (o + 188 * k, o + 89 * k), 28 * k, "sans", MUTED, "lm")
        d.line([(o + 24 * k, o + HEAD * k), (o + (PW - 24) * k, o + HEAD * k)], fill=(255, 255, 255, 30), width=max(1, int(2 * k)))
        # message bar
        by = o + (PH - 62) * k
        _ov(base, D.rounded, (o + 26 * k, by - 38 * k, o + (PW - 26) * k, by + 38 * k), 38 * k, (255, 255, 255, 18), (255, 255, 255, 50), 2 * k)
        D.text(base, "Message...", (o + 62 * k, by), 30 * k, "sans", MUTED, "lm")
        D.badge(base, (o + (PW - 66) * k, by), 56 * k, col, "arrow", INK)
        st["base"] = (base, pad)
        st["bub"] = []
        for b in lay:
            fill = col if b["mine"] else SOFT
            fg = INK if b["mine"] else WHITE
            bw, bh = b["w"] * k, b["h"] * k
            im = Image.new("RGBA", (int(bw) + 2, int(bh) + 2), (0, 0, 0, 0))
            D.rounded(im, (0, 0, bw, bh), 30 * k, fill)
            cr = 10 * k  # a sharper corner on the speaker's side
            if b["mine"]:
                D.rounded(im, (bw - 40 * k, bh - 40 * k, bw, bh), cr, fill)
            else:
                D.rounded(im, (0, bh - 40 * k, 40 * k, bh), cr, fill)
            for j, l in enumerate(b["lines"]):
                D.text(im, l, (28 * k, (20 + LH * j + LH / 2) * k), FS * k, "sans", fg, "lm")
            st["bub"].append(im)
    base, pad = st["base"]
    times, gap = _ticker(fx, None, len(lay), 0.55, 0.9, 0.45, 1.2)
    P = base.copy()
    o = pad
    for i, b in enumerate(lay):
        tk = times[i]
        bx = o + (PW - 26) * k if b["mine"] else o + 26 * k
        by = o + (b["y"] + b["h"]) * k
        if not b["mine"] and gap > 0.6 and tk - 0.5 < fx.t < tk:
            # typing dots
            D.rounded(P, (bx, by - 64 * k, bx + 120 * k, by), 30 * k, SOFT)
            for j in range(3):
                bounce = max(0, math.sin((fx.t * 9 - j * 0.9))) * 8 * k
                cx = bx + (34 + j * 26) * k
                cy = by - 32 * k - bounce
                ImageDraw.Draw(P).ellipse((cx - 8 * k, cy - 8 * k, cx + 8 * k, cy + 8 * k), fill=(200, 200, 215))
        a = clamp((fx.t - tk) / 0.32)
        if a <= 0:
            continue
        sc = lerp(0.5, 1.0, ease_back(a, 2.0))
        D.paste(P, st["bub"][i], (bx, by), "rb" if b["mine"] else "lb", min(1, a * 2), 1.0 if sc > 0.995 else sc)
        if b["mine"] and i == max(j for j, c in enumerate(lay) if c["mine"]) and fx.t > tk + 0.5:
            D.text(P, "Seen", (bx - 4 * k, by + 4 * k), 24 * k, "sans", MUTED, "rt", opacity=ease_out((fx.t - tk - 0.5) / 0.3))
    L = fx.layer()
    _pop(fx, L, P, (x0 + PW * k / 2, y0 + PH * k / 2), 0.0, 0.42)
    fx.over(L)


# --------------------------------------------------------------------------
# 042 Search Journey
# --------------------------------------------------------------------------

@effect("search-journey", 42, "Search Journey", text="how to grow on instagram with AI",
        opts={"suggest": "dropdown suggestions joined with | (default: three related searches)",
              "speed": "typing speed, characters per second (default 17)", "color": "glow colour"})
def search_journey(fx):
    """A search bar types your query"""
    q = fx.text or "how to grow on instagram with AI"
    sug = [s.strip() for s in str(fx.opt("suggest", "free AI tools for creators|AI reel script generator|instagram growth strategy 2026")).split("|") if s.strip()][:4]
    col = fx.color("color", "#baff72")
    BW, BH = 920, 128
    PH = BH + 36 + len(sug) * 86 + 30
    x0, y0, k = _place(fx, BW, PH, prefer="below")
    cps = max(fx.opt("speed", 17.0), len(q) / max(0.6, fx.dur * 0.42))
    t_type = 0.45
    t_done = t_type + len(q) / cps
    n = int(clamp((fx.t - t_type) * cps, 0, len(q)))
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    L, G = fx.layer(), fx.layer()
    bw, bh = BW * k * lerp(0.6, 1, ease_back(a, 1.3)), BH * k
    cx = x0 + BW * k / 2
    by = y0 + bh / 2
    enter = clamp((fx.t - t_done - 0.15) / 0.3)
    flash = math.sin(enter * math.pi) if 0 < enter < 1 else 0
    box = (cx - bw / 2, by - bh / 2, cx + bw / 2, by + bh / 2)
    op = min(1, a * 1.6) * vis
    D.rounded(L, box, bh / 2, (17, 17, 28, 236), col, 4 * k, op, shadow=18 * k)
    D.rounded(G, box, bh / 2, None, col, (7 + 10 * flash) * k, op)
    D.icon(L, "search", (box[0] + 74 * k, by), 54 * k, col, op, 7 * k)
    # mic
    mx = box[2] - 74 * k
    d = ImageDraw.Draw(L)
    mc = D._rgba(WHITE, op)
    d.rounded_rectangle((mx - 13 * k, by - 34 * k, mx + 13 * k, by + 8 * k), radius=13 * k, fill=mc)
    d.arc((mx - 24 * k, by - 22 * k, mx + 24 * k, by + 20 * k), 0, 180, fill=mc, width=int(5 * k))
    d.line([(mx, by + 20 * k), (mx, by + 32 * k)], fill=mc, width=int(5 * k))
    d.line([(mx - 14 * k, by + 33 * k), (mx + 14 * k, by + 33 * k)], fill=mc, width=int(5 * k))
    tx = box[0] + 128 * k
    maxw = bw - 250 * k
    fs = D.fit_size(q, "sans", 44 * k, BW * k - 250 * k)
    shown = q[:n]
    while shown and D.text_size(shown, "sans", fs)[0] > maxw:
        shown = shown[1:]
    if n == 0 and fx.t < t_type:
        D.text(L, "Search", (tx + 18 * k, by), fs, "sans", MUTED, "lm", opacity=op)
    else:
        D.text(L, shown, (tx, by), fs, "sans", WHITE, "lm", opacity=op)
    tw = D.text_size(shown, "sans", fs)[0] if shown else 0
    if int(fx.t * 2.6) % 2 == 0 or n < len(q):
        d.rectangle((tx + tw + 6 * k, by - 28 * k, tx + tw + 11 * k, by + 28 * k), fill=D._rgba(col, op))
    # spark rays when the search is sent
    if 0 < enter < 1:
        for j, ang in enumerate((-60, -90, -120)):
            r0, r1 = 30 * k + 50 * k * enter, 60 * k + 60 * k * enter
            ox, oy = cx + (j - 1) * 120 * k, box[1] - 10 * k
            ra = math.radians(ang)
            d.line([(ox + r0 * math.cos(ra) * .4, oy + r0 * math.sin(ra) * .6), (ox + r1 * math.cos(ra) * .4, oy + r1 * math.sin(ra) * .6)],
                   fill=D._rgba(col, (1 - enter) * vis), width=int(7 * k))
    # suggestions dropdown
    if sug and fx.t > t_done + 0.25:
        dp = ease_out((fx.t - t_done - 0.25) / 0.35)
        top = box[3] + 18 * k
        hh = (len(sug) * 86 + 30) * k * dp
        D.rounded(L, (box[0] + 20 * k, top, box[2] - 20 * k, top + hh), 32 * k, (17, 17, 28, 230), (255, 255, 255, 40), 2 * k, vis, shadow=14 * k)
        for j, s in enumerate(sug):
            rp = fx.stagger(j, 0.1, 0.3, t_done + 0.35)
            if rp <= 0:
                continue
            ry = top + (15 + 43 + j * 86) * k
            if j == 0:
                _ov(L, D.rounded, (box[0] + 36 * k, ry - 38 * k, box[2] - 36 * k, ry + 38 * k), 24 * k, col + (40,), None, 0, rp * vis)
            D.icon(L, "search", (box[0] + 86 * k + (1 - rp) * 30 * k, ry), 34 * k, MUTED, rp * vis, 5 * k)
            D.text(L, s, (box[0] + 132 * k + (1 - rp) * 30 * k, ry), 36 * k, "sans", WHITE, "lm", opacity=rp * vis, max_w=bw - 260 * k)
            D.icon(L, "arrow", (box[2] - 84 * k, ry), 34 * k, col if j == 0 else MUTED, rp * vis, 5 * k)
    fx.over(_glow_under(L, G, 12 * k))


# --------------------------------------------------------------------------
# 043 AI Response
# --------------------------------------------------------------------------

@effect("ai-response", 43, "AI Response",
        text="Give me 3 Reel hooks about AI|Stop scrolling: AI just did my job|I tested 50 AI tools so you don't have to|This one prompt saves me 10 hours a week",
        opts={"title": "answer card title (default AI Answer)", "color": "accent colour"})
def ai_response(fx):
    """A prompt and an AI answer card appear beside you"""
    ls = fx.lines("Give me 3 Reel hooks about AI|Stop scrolling: AI just did my job|I tested 50 AI tools so you don't have to|This one prompt saves me 10 hours a week")
    prompt, ans = ls[0], ls[1:5] or ["Here is a clear, simple answer."]
    col = fx.color("color", "#baff72")
    title = str(fx.opt("title", "AI Answer"))
    st = fx.state
    PW = 600
    if "lay" not in st:
        pl = _wrap(prompt, "sans", 36, PW - 80, 3)
        ph = 30 + 46 + 16 + len(pl) * 46 + 30
        al = [_wrap(a, "sans", 34, PW - 140, 3) for a in ans]
        ah = 30 + 64 + 18 + sum(len(x) * 44 + 22 for x in al) + 12
        st["lay"] = (pl, ph, al, ah)
    pl, ph, al, ah = st["lay"]
    GAP = 70
    x0, y0, k = _place(fx, PW, ph + GAP + ah)
    if "cards" not in st:
        st["cards"] = (_card(PW * k, ph * k, 34 * k, PANEL, (255, 255, 255, 70), 2 * k),
                       _card(PW * k, ah * k, 34 * k, PANEL, col + (200,), 3 * k, 16 * k))
    (pc, pp), (ac, apad) = st["cards"]
    # timeline
    pcps = max(40.0, len(prompt) / 0.9)
    t_pd = 0.25 + len(prompt) / pcps
    t_a = t_pd + 0.3
    t_think = t_a + 0.45
    words = [w for x in al for l in x for w in l.split()]
    wps = max(9.0, len(words) / max(0.5, fx.dur - t_think - 0.8))
    nw = int(clamp((fx.t - t_think) * wps, 0, len(words)))
    L = fx.layer()
    # prompt card
    P = pc.copy()
    o = pp
    D.pill(P, "PROMPT", (o + 30 * k, o + (30 + 23) * k), 22 * k, col, INK, "mono", anchor="lm")
    n = int(clamp((fx.t - 0.25) * pcps, 0, len(prompt)))
    left = n
    for j, l in enumerate(pl):
        s = l[:max(0, left)]
        left -= len(l) + 1
        if s:
            D.text(P, s, (o + 30 * k, o + (30 + 46 + 16 + 46 * j + 23) * k), 36 * k, "sans", WHITE, "lm")
    _pop(fx, L, P, (x0 + PW * k / 2, y0 + ph * k / 2), 0.0, 0.38)
    # connector
    cp = clamp((fx.t - t_pd) / 0.3)
    vis = fx.outro(0.3)
    if cp > 0:
        ax = x0 + PW * k / 2
        D.dotted_line(L, (ax, y0 + ph * k + 10 * k), (ax, y0 + (ph + GAP) * k - 6 * k), col, 6 * k, 6 * k, 10 * k, cp, vis)
    # answer card
    if fx.t > t_a:
        A = ac.copy()
        o = apad
        D.badge(A, (o + 58 * k, o + (30 + 32) * k), 64 * k, col, "star", INK)
        D.text(A, title, (o + 106 * k, o + (30 + 32) * k), 38 * k, "sans-bold", col, "lm")
        y = 30 + 64 + 18
        if fx.t < t_think:
            for j in range(3):
                ph_ = 0.35 + 0.65 * max(0, math.sin(fx.t * 10 - j))
                cx = o + (60 + j * 30) * k
                ImageDraw.Draw(A).ellipse((cx - 9 * k, o + (y + 14) * k, cx + 9 * k, o + (y + 32) * k), fill=D._rgba(WHITE, ph_))
        left = nw
        for x in al:
            if left <= 0:
                break
            D.badge(A, (o + 52 * k, o + (y + 22) * k), 40 * k, col, "check", INK)
            for l in x:
                ws = l.split()
                s = " ".join(ws[:max(0, left)])
                left -= len(ws)
                if s:
                    D.text(A, s, (o + 92 * k, o + (y + 22) * k), 34 * k, "sans", WHITE, "lm")
                y += 44
            y += 22
        if nw < len(words) and fx.t > t_think and int(fx.t * 5) % 2 == 0:
            pass
        _pop(fx, L, A, (x0 + PW * k / 2, y0 + (ph + GAP + ah / 2) * k), t_a, 0.4)
    fx.over(L)


# --------------------------------------------------------------------------
# 044 Phone Showcase
# --------------------------------------------------------------------------

_APPS = [("play", (255, 86, 104)), ("chat", (94, 200, 255)), ("star", (255, 209, 102)), ("chart", (186, 255, 114)),
         ("mail", (167, 139, 250)), ("bulb", (255, 138, 101)), ("search", (255, 255, 255)), ("bell", (94, 200, 255)),
         ("user", (186, 255, 114)), ("cart", (255, 209, 102)), ("heart", (255, 86, 104)), ("gear", (200, 200, 215))]


@effect("phone-showcase", 44, "Phone Showcase", text="My AI toolkit",
        opts={"sub": "line under the title (default 12 apps I use daily)", "color": "glow colour"})
def phone_showcase(fx):
    """A phone screen with apps floats beside you"""
    title = fx.text or "My AI toolkit"
    sub = str(fx.opt("sub", "12 apps I use daily"))
    col = fx.color("color", "#baff72")
    st = fx.state
    PW, PH = 420, 860
    x0, y0, k = _place(fx, PW + 60, PH + 60, bias=0.45)
    if "phone" not in st:
        w, h = PW * k, PH * k
        body, pad = _card(w, h, 70 * k, (12, 12, 20, 255), col + (220,), 4 * k, 20 * k)
        sw, sh = w - 28 * k, h - 28 * k
        scr = _gradient(int(sw), int(sh), (52, 34, 110), (14, 14, 26))
        glowc = Image.new("RGBA", scr.size, (0, 0, 0, 0))
        ImageDraw.Draw(glowc).ellipse((-sw * .3, sh * .55, sw * 1.3, sh * 1.3), fill=col + (60,))
        scr.alpha_composite(glowc.filter(ImageFilter.GaussianBlur(60 * k)))
        scr = _rounded_image(scr, 58 * k)
        body.alpha_composite(scr, (int(pad + 14 * k), int(pad + 14 * k)))
        d = ImageDraw.Draw(body)
        o = pad + 14 * k
        # notch, status bar
        d.rounded_rectangle((pad + w / 2 - 70 * k, o + 16 * k, pad + w / 2 + 70 * k, o + 50 * k), radius=17 * k, fill=(0, 0, 0))
        D.text(body, "9:41", (o + 46 * k, o + 34 * k), 26 * k, "sans-bold", WHITE, "lm")
        for j in range(3):
            bx = pad + w - 110 * k + j * 12 * k
            d.rectangle((bx, o + (40 - 6 * j) * k - 8 * k, bx + 7 * k, o + 42 * k), fill=WHITE)
        d.rounded_rectangle((pad + w - 68 * k, o + 24 * k, pad + w - 36 * k, o + 42 * k), radius=4 * k, outline=WHITE, width=int(2 * k))
        d.rectangle((pad + w - 65 * k, o + 27 * k, pad + w - 45 * k, o + 39 * k), fill=WHITE)
        # home indicator
        d.rounded_rectangle((pad + w / 2 - 70 * k, pad + h - 34 * k, pad + w / 2 + 70 * k, pad + h - 26 * k), radius=4 * k, fill=(255, 255, 255, 200))
        st["phone"] = (body, pad)
    body, pad = st["phone"]
    P = body.copy()
    o = pad + 14 * k
    sw = PW * k - 28 * k
    # widget card
    wa = ease_out((fx.t - 0.3) / 0.4)
    if wa > 0:
        wy = o + 84 * k + (1 - wa) * 20 * k
        _ov(P, D.rounded, (o + 24 * k, wy, o + sw - 24 * k, wy + 150 * k), 34 * k, (255, 255, 255, int(34 * wa)), (255, 255, 255, int(70 * wa)), 2 * k)
        _ov(P, D.text, title, (o + 50 * k, wy + 56 * k), 42 * k, "sans-black", WHITE, "lm", opacity=wa, max_w=sw - 100 * k)
        _ov(P, D.text, sub, (o + 50 * k, wy + 108 * k), 28 * k, "sans", col, "lm", opacity=wa, max_w=sw - 100 * k)
    # app grid
    gw = 96 * k
    gx0 = o + (sw - 3 * gw - 2 * 34 * k) / 2
    gy0 = o + 274 * k
    tap_i, t_tap = 4, max(1.4, fx.dur * 0.5)
    d = ImageDraw.Draw(P)
    for i, (ic, c) in enumerate(_APPS[:9] + _APPS[9:12]):
        row, colm = divmod(i, 3)
        dock = i >= 9
        if dock:
            cx = o + (sw - 3 * gw - 2 * 34 * k) / 2 + (i - 9) * (gw + 34 * k) + gw / 2
            cy = o + (PH - 28) * k - 120 * k
        else:
            cx = gx0 + colm * (gw + 34 * k) + gw / 2
            cy = gy0 + row * (gw + 40 * k) + gw / 2
        a = fx.stagger(i, 0.06, 0.35, 0.45)
        if a <= 0:
            continue
        sz = gw * ease_back(a, 2.0)
        if i == tap_i and 0 < fx.t - t_tap < 0.35:
            sz *= 1 - 0.12 * math.sin((fx.t - t_tap) / 0.35 * math.pi)
        base = tuple(int(v * 0.3 + 24) for v in c)
        D.rounded(P, (cx - sz / 2, cy - sz / 2, cx + sz / 2, cy + sz / 2), 28 * k * sz / gw, base + (255,), c + (255,), max(1, int(3 * k)))
        D.icon(P, ic, (cx, cy), sz * 0.5, c, 1.0)
        if i == tap_i and fx.t > t_tap:
            r = (fx.t - t_tap) * 260 * k
            al = clamp(1 - (fx.t - t_tap) / 0.7)
            if al > 0:
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col + (int(255 * al),), width=int(5 * k))
    if fx.t < 0.6:
        pass
    # dock tray
    # float + entry
    a = clamp(fx.t / 0.6)
    o_ = fx.outro(0.35)
    if a <= 0 or o_ <= 0:
        return
    rise = (1 - spring(a, 0.3)) * 260 * k
    rot = 4 * math.sin(fx.t * 1.4) + (1 - ease_out(a)) * -14
    bob = 12 * k * math.sin(fx.t * 2.1)
    L = fx.layer()
    D.paste(L, P, (x0 + (PW + 60) * k / 2, y0 + (PH + 60) * k / 2 + rise + bob + (1 - o_) * 80 * k), "mm",
            min(1, a * 2.2) * o_, 1.0, rot)
    fx.over(L)


# --------------------------------------------------------------------------
# 045 Website Tour
# --------------------------------------------------------------------------

def _site(w, k, headline, url, col):
    """Render a tall landing page (output px) once."""
    h = int(1560 * k)
    pg = Image.new("RGBA", (int(w), h), (248, 248, 250, 255))
    d = ImageDraw.Draw(pg)
    m = 36 * k
    # nav
    d.rectangle((0, 0, w, 92 * k), fill=(255, 255, 255))
    D.rounded(pg, (m, 26 * k, m + 44 * k, 70 * k), 12 * k, INK)
    D.text(pg, "DS", (m + 22 * k, 48 * k), 22 * k, "sans-black", col)
    D.text(pg, url.split(".")[0].replace("www", "").title() or "Brand", (m + 60 * k, 48 * k), 28 * k, "sans-bold", INK, "lm", max_w=w * 0.35)
    for j in range(2):
        D.rounded(pg, (w * 0.56 + j * 78 * k, 42 * k, w * 0.56 + j * 78 * k + 56 * k, 54 * k), 6 * k, (205, 205, 215))
    D.pill(pg, "Join", (w - m, 48 * k), 24 * k, col, INK, "sans-bold", anchor="rm")
    # hero
    hero = _gradient(int(w), int(560 * k), (24, 22, 40), (40, 26, 80))
    hw, hh = hero.size
    blob = Image.new("RGBA", hero.size, (0, 0, 0, 0))
    ImageDraw.Draw(blob).ellipse((hw * .5, -hh * .3, hw * 1.3, hh * .6), fill=col + (70,))
    hero.alpha_composite(blob.filter(ImageFilter.GaussianBlur(50 * k)))
    pg.alpha_composite(hero, (0, int(92 * k)))
    hy = 92 * k
    _ov(pg, D.pill, "NEW  ·  2026 COHORT", (m, hy + 70 * k), 20 * k, col + (60,), col, "mono", anchor="lm")
    ls = _wrap(headline, "black", 56 * k, w - 2 * m, 3)
    for j, l in enumerate(ls):
        D.text(pg, l, (m, hy + (140 + 66 * j) * k), 56 * k, "black", WHITE, "lm")
    yy = hy + (140 + 66 * len(ls) + 10) * k
    D.text(pg, "Practical AI and growth playbooks for", (m, yy), 28 * k, "sans-regular", (205, 205, 220), "lm", max_w=w - 2 * m)
    D.text(pg, "creators, marketers and founders.", (m, yy + 38 * k), 28 * k, "sans-regular", (205, 205, 220), "lm", max_w=w - 2 * m)
    D.pill(pg, "Start free", (m, yy + 116 * k), 28 * k, col, INK, "sans-bold", anchor="lm", shadow=10 * k)
    _ov(pg, D.pill, "Watch demo", (m + 220 * k, yy + 116 * k), 28 * k, (255, 255, 255, 30), WHITE, "sans-bold", anchor="lm", outline=(255, 255, 255, 90))
    # image block: mountains at sunset
    iy = hy + 600 * k
    img = _gradient(int(w - 2 * m), int(300 * k), (255, 170, 120), (110, 80, 200))
    idr = ImageDraw.Draw(img)
    iw, ih = img.size
    idr.ellipse((iw * .62, ih * .16, iw * .78, ih * .16 + iw * .16), fill=(255, 236, 200))
    idr.polygon([(0, ih), (iw * .25, ih * .45), (iw * .45, ih * .75), (iw * .7, ih * .3), (iw, ih * .7), (iw, ih)], fill=(60, 40, 110))
    idr.polygon([(0, ih), (iw * .15, ih * .75), (iw * .4, ih * .9), (iw * .6, ih * .62), (iw * .85, ih * .88), (iw, ih * .8), (iw, ih)], fill=(30, 22, 60))
    pg.alpha_composite(_rounded_image(img, 26 * k), (int(m), int(iy)))
    # feature cards
    fy = iy + 340 * k
    D.text(pg, "What you'll learn", (m, fy + 20 * k), 38 * k, "sans-black", INK, "lm")
    cw = (w - 2 * m - 2 * 20 * k) / 3
    for j, (ic, lab) in enumerate((("bolt", "AI tools"), ("play", "Reels"), ("chart", "Growth"))):
        cx0 = m + j * (cw + 20 * k)
        D.rounded(pg, (cx0, fy + 64 * k, cx0 + cw, fy + 264 * k), 24 * k, WHITE, (225, 225, 235), 2 * k, shadow=8 * k)
        D.badge(pg, (cx0 + cw / 2, fy + 130 * k), 74 * k, INK, ic, col)
        D.text(pg, lab, (cx0 + cw / 2, fy + 210 * k), 30 * k, "sans-bold", INK, max_w=cw - 20 * k)
    # testimonial
    ty = fy + 300 * k
    D.rounded(pg, (m, ty, w - m, ty + 200 * k), 26 * k, INK)
    for j in range(5):
        D.icon(pg, "star", (m + 50 * k + j * 40 * k, ty + 50 * k), 32 * k, col)
    D.text(pg, '"Went from 2K to 60K followers"', (m + 30 * k, ty + 110 * k), 30 * k, "sans-bold", WHITE, "lm", max_w=w - 2 * m - 60 * k)
    D.text(pg, "Priya, content creator", (m + 30 * k, ty + 156 * k), 26 * k, "sans", MUTED, "lm")
    return pg


@effect("website-tour", 45, "Website Tour", text="Learn AI marketing that actually works",
        opts={"url": "address in the bar (default digitalscholar.in)", "color": "accent colour"})
def website_tour(fx):
    """A browser window shows a site you're talking about"""
    head = fx.text or "Learn AI marketing that actually works"
    url = str(fx.opt("url", "digitalscholar.in"))
    col = fx.color("color", "#baff72")
    st = fx.state
    WW, WH, BAR = 620, 820, 96
    x0, y0, k = _place(fx, WW, WH)
    if "win" not in st:
        win, pad = _card(WW * k, WH * k, 30 * k, (30, 30, 44, 255), col + (170,), 3 * k, 14 * k)
        d = ImageDraw.Draw(win)
        for j, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            cx = pad + (36 + j * 30) * k
            d.ellipse((cx - 10 * k, pad + 38 * k, cx + 10 * k, pad + 58 * k), fill=c)
        st["win"] = (win, pad)
        st["page"] = _site(WW * k - 4 * k, k, head, url, col)
    win, pad = st["win"]
    page = st["page"]
    W_ = win.copy()
    # url bar with typing
    ux0, ux1 = pad + 140 * k, pad + (WW - 28) * k
    D.rounded(W_, (ux0, pad + 26 * k, ux1, pad + 70 * k), 22 * k, (17, 17, 28), (255, 255, 255, 40), 1.5 * k)
    D.icon(W_, "lock", (ux0 + 30 * k, pad + 48 * k), 22 * k, col)
    n = int(clamp((fx.t - 0.3) * 24, 0, len(url)))
    D.text(W_, url[:n] + ("|" if n < len(url) else ""), (ux0 + 54 * k, pad + 48 * k), 26 * k, "sans", WHITE, "lm")
    # page: loads (fade) then scrolls
    t_load = 0.3 + len(url) / 24 + 0.1
    lp = ease_out((fx.t - t_load) / 0.35)
    vh = int((WH - BAR) * k - 2 * k)
    if lp > 0:
        span = page.height - vh
        s0 = t_load + 0.7
        s1 = max(s0 + 0.6, fx.dur - 0.7)
        sp = ease_in_out((fx.t - s0) / (s1 - s0))
        off = int(span * sp)
        view = page.crop((0, off, page.width, off + vh))
        view = _rounded_image(view, 26 * k)
        # square the top corners
        top = page.crop((0, off, page.width, off + int(30 * k)))
        view.alpha_composite(top.convert("RGBA"), (0, 0))
        if lp < 1:
            a = np.asarray(view).copy()
            a[..., 3] = (a[..., 3] * lp).astype(np.uint8)
            view = Image.fromarray(a, "RGBA")
        W_.alpha_composite(view, (int(pad + 2 * k), int(pad + BAR * k)))
        # scrollbar
        sbh = vh * vh / page.height
        sby = pad + BAR * k + (vh - sbh) * sp
        D.rounded(W_, (pad + (WW - 14) * k, sby + 6 * k, pad + (WW - 8) * k, sby + sbh - 6 * k), 3 * k, (17, 17, 28, int(120 * lp)))
    else:
        # loading bar
        lb = clamp((fx.t - 0.3) / max(0.2, t_load - 0.3))
        D.rounded(W_, (pad + 2 * k, pad + BAR * k, pad + 2 * k + (WW - 4) * k * lb, pad + BAR * k + 5 * k), 2 * k, col)
    L = fx.layer()
    _pop(fx, L, W_, (x0 + WW * k / 2, y0 + WH * k / 2), 0.0, 0.45, s0=0.7)
    fx.over(L)


# --------------------------------------------------------------------------
# 046 Audience Reactions
# --------------------------------------------------------------------------

_USERS = ["priya.creates", "rahul_builds", "the.ananya", "growwithkaran", "megha.markets", "arjun.ai", "sneha_designs", "vik.codes"]


@effect("audience-reactions", 46, "Audience Reactions",
        text="This changed my content game|Saving this for later|Finally someone explained it simply|Need part 2 please|Tried it, got 3 leads today",
        opts={"users": "usernames joined with |", "show": "cards on screen at once (default 4)", "color": "accent colour"})
def audience_reactions(fx):
    """Comment and like cards stream in"""
    cmts = fx.lines("This changed my content game|Saving this for later|Finally someone explained it simply|Need part 2 please|Tried it, got 3 leads today")[:8]
    users = [u.strip() for u in str(fx.opt("users", "|".join(_USERS))).split("|") if u.strip()] or _USERS
    col = fx.color("color", "#baff72")
    show = max(2, int(fx.opt("show", 4)))
    st = fx.state
    CW, CH, G = 580, 150, 20
    x0, y0, k = _place(fx, CW, show * (CH + G), bias=0.3)
    if "cards" not in st:
        cards = []
        for i, c in enumerate(cmts):
            im, pad = _card(CW * k, CH * k, 32 * k, (17, 17, 28, 232), (255, 255, 255, 50), 2 * k)
            o = pad
            ac = ACCENTS[(i + 2) % len(ACCENTS)]
            u = users[i % len(users)]
            D.badge(im, (o + 62 * k, o + CH * k / 2), 76 * k, ac, "user", INK)
            D.text(im, "@" + u.lstrip("@"), (o + 118 * k, o + 42 * k), 26 * k, "sans-bold", MUTED, "lm", max_w=(CW - 240) * k)
            ls = _wrap(c, "sans", 34 * k, (CW - 220) * k, 2)
            for j, l in enumerate(ls):
                D.text(im, l, (o + 118 * k, o + (88 + 42 * j - 21 * (len(ls) - 1)) * k + 10 * k), 34 * k, "sans", WHITE, "lm")
            cards.append((im, pad))
        st["cards"] = cards
    n = len(cmts)
    times, gap = _ticker(fx, None, n, 0.35, 0.9, 0.38, 1.0)
    L = fx.layer()
    vis = fx.outro(0.3)
    bottom = y0 + show * (CH + G) * k
    arrived = sum(1 for t in times if fx.t >= t)
    for i in range(n):
        a = clamp((fx.t - times[i]) / 0.38)
        if a <= 0:
            continue
        # how many cards arrived after this one, eased so the stack glides upward
        above = sum(ease_out((fx.t - times[j]) / 0.3) for j in range(i + 1, n))
        cy = bottom - (CH / 2 + above * (CH + G)) * k
        fade = clamp(show - above)  # fades as it leaves the top of the stack
        if fade <= 0:
            continue
        im, pad = st["cards"][i]
        slide = 0
        D.paste(L, im, (x0 + CW * k / 2, cy + (1 - ease_out(a)) * (CH + G) * 0.7 * k), "mm", min(1, a * 1.5) * fade * vis, lerp(0.9, 1, ease_back(a)))
        # heart that fills in
        hp = clamp((fx.t - times[i] - 0.3) / 0.25)
        hx, hy = x0 + (CW - 52) * k - slide, cy
        D.icon(L, "heart", (hx, hy), 40 * k * (1 + 0.35 * math.sin(hp * math.pi)), CORAL if hp > 0 else MUTED, fade * vis * min(1, a * 2))
    # floating hearts
    rng = D.noise_rng(fx)
    if "hearts" not in st:
        st["hearts"] = [(rng.uniform(0, max(0.5, fx.dur - 1.2)), rng.uniform(-40, 40), rng.uniform(0.7, 1.3), rng.integers(0, 3)) for _ in range(16)]
    top_card = bottom - min(arrived, show) * (CH + G) * k
    for t0, dx, sp, c in st["hearts"]:
        u = (fx.t - t0 - 0.4) / 1.5
        if not 0 < u < 1 or arrived == 0:
            continue
        hx = x0 + (CW - 70) * k + dx * k + 30 * k * math.sin(u * 6 + dx)
        hy = top_card - u * 330 * k * sp
        D.icon(L, "heart", (hx, hy), 58 * k * sp * (0.5 + 0.5 * ease_back(min(1, u * 5))), (CORAL, col, WHITE)[c], (1 - u) ** 0.7 * vis)
    fx.over(L)


# --------------------------------------------------------------------------
# 047 Notification Storm
# --------------------------------------------------------------------------

_NOTIF = [("mail", (94, 200, 255), "99+"), ("chat", (186, 255, 114), "47"), ("heart", (255, 86, 104), "1.2K"),
          ("user", (167, 139, 250), "12"), ("star", (255, 209, 102), "5"), ("cart", (255, 138, 101), "8"), ("play", (255, 255, 255), "3")]


@effect("notification-storm", 47, "Notification Storm", text="Your DMs after this Reel",
        opts={"counts": "badge numbers joined with | (default 99+|47|1.2K|12|5|8|3)", "color": "bell colour"})
def notification_storm(fx):
    """Notification badges burst in around a bell"""
    cap = fx.text
    col = fx.color("color", "#baff72")
    counts = [c.strip() for c in str(fx.opt("counts", "|".join(n[2] for n in _NOTIF))).split("|") if c.strip()]
    st = fx.state
    S = fx.S
    if "geo" not in st:
        x, y, fw, fh = fx.face
        left, right = x, fx.W - (x + fw)
        if max(left, right) > 520 * S:
            k = S * min(1.0, max(left, right) / (620 * S))
            side = -1 if left > right else 1
            cx = x / 2 if side < 0 else (x + fw + fx.W) / 2
            cy = y + fh * 0.75
            away = 180 if side < 0 else 0
            angs = [away + a for a in (-150, -110, -60, -20, 25, 70, 115)]
        else:
            k = S
            cx, cy = fx.W / 2, min(y + fh + 300 * S, fx.H * 0.62)
            away = 90
            angs = [away + a for a in (-118, -80, -40, 0, 40, 80, 118)]
        pts = []
        for j, a in enumerate(angs):
            r = (265 if j % 2 else 315) * k
            px = clamp(cx + r * math.cos(math.radians(a)), 80 * k, fx.W - 80 * k)
            py = clamp(cy + r * math.sin(math.radians(a)), fx.H * 0.07, fx.H * 0.82)
            # keep clear of the face
            if x - 70 * k < px < x + fw + 70 * k and y - 70 * k < py < y + fh + 70 * k:
                continue
            pts.append((px, py))
        st["geo"] = (cx, cy, k, pts)
    cx, cy, k, pts = st["geo"]
    vis = fx.outro(0.3)
    L, G = fx.layer(), fx.layer()
    d = ImageDraw.Draw(L)
    a = fx.intro(0.4)
    # shock rings
    for j in range(3):
        u = ((fx.t - 0.2 - j * 0.45) % 1.35) / 1.35
        if fx.t - 0.2 - j * 0.45 < 0:
            continue
        r = 110 * k + u * 260 * k
        ImageDraw.Draw(G).ellipse((cx - r, cy - r, cx + r, cy + r), outline=col + (int(200 * (1 - u) * vis),), width=int(4 * k))
        ImageDraw.Draw(L).ellipse((cx - r, cy - r, cx + r, cy + r), outline=col + (int(150 * (1 - u) * vis),), width=max(1, int(2 * k)))
    R = 112 * k * ease_back(a, 1.8)
    if R > 1:
        d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=D._rgba((17, 17, 28, 240), vis), outline=D._rgba(col, vis), width=int(4 * k))
        ImageDraw.Draw(G).ellipse((cx - R, cy - R, cx + R, cy + R), outline=col + (int(255 * vis),), width=int(10 * k))
        # swinging bell
        bell = Image.new("RGBA", (int(260 * k), int(260 * k)), (0, 0, 0, 0))
        D.icon(bell, "bell", (bell.width / 2, bell.height / 2), 150 * k, col)
        sw = 16 * math.sin(fx.t * 22) * (0.4 + 0.6 * abs(math.sin(fx.t * 2.2)))
        D.paste(L, bell, (cx, cy), "mm", vis * min(1, a * 2), ease_back(a, 1.8), sw)
    # badges
    for j, (px, py) in enumerate(pts):
        ic, c, _ = _NOTIF[j % len(_NOTIF)]
        cnt = counts[j % len(counts)] if counts else ""
        p = fx.stagger(j, 0.1, 0.45, 0.35)
        if p <= 0:
            continue
        e = ease_back(p, 1.5)
        fl = 8 * k * math.sin(fx.t * 2.5 + j * 1.7)
        bx, by = lerp(cx, px, e), lerp(cy, py, e) + fl
        s = 108 * k * lerp(0.4, 1, e)
        op = min(1, p * 3) * vis
        D.rounded(L, (bx - s / 2, by - s / 2, bx + s / 2, by + s / 2), 30 * k, (24, 24, 38, 240), c + (220,), 3 * k, op)
        ImageDraw.Draw(G).rounded_rectangle((bx - s / 2, by - s / 2, bx + s / 2, by + s / 2), radius=30 * k, outline=c + (int(200 * op),), width=int(8 * k))
        D.icon(L, ic, (bx, by), s * 0.5, c, op)
        if cnt:
            fs = 28 * k
            tw = D.text_size(cnt, "sans-black", fs)[0]
            bw = max(52 * k, tw + 26 * k)
            bxx, byy = bx + s / 2 - 8 * k, by - s / 2 + 6 * k
            D.rounded(L, (bxx - bw / 2, byy - 25 * k, bxx + bw / 2, byy + 25 * k), 25 * k, CORAL, WHITE, 3 * k, op)
            D.text(L, cnt, (bxx, byy + 1 * k), fs, "sans-black", WHITE, opacity=op)
    if cap:
        cp = ease_out((fx.t - 0.7) / 0.4)
        if cp > 0:
            ly = min(max([cy + 60 * k] + [p[1] for p in pts]) + 120 * k, fx.H * 0.84)
            D.pill(L, cap, (cx, ly + (1 - cp) * 20 * k), 38 * k, INK, WHITE, "sans-bold", opacity=cp * vis, outline=col, shadow=10 * k)
    fx.over(_glow_under(L, G, 14 * k))


# --------------------------------------------------------------------------
# 048 Cursor Demo
# --------------------------------------------------------------------------

@effect("cursor-demo", 48, "Cursor Demo", text="Get started",
        opts={"after": "button text after the click (default You're in!)", "color": "button colour"})
def cursor_demo(fx):
    """A cursor clicks a "Get started" button"""
    lab = (fx.text or "Get started").upper()
    after = str(fx.opt("after", "You're in!")).upper()
    col = fx.color("color", "#baff72")
    st = fx.state
    BW, BH = 640, 156
    x0, y0, k = _place(fx, BW + 120, BH + 260, prefer="below")
    cx, cy = x0 + (BW + 120) * k / 2, y0 + 110 * k + BH * k / 2
    if "cur" not in st:
        st["cur"] = _cursor(110 * k)
    t_c = clamp(fx.dur * 0.42, 0.9, 1.6)
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    # cursor path: from lower right into the button
    tx, ty = cx + BW * k * 0.36, cy + BH * k * 0.18
    sx, sy = min(fx.W - 40 * k, cx + BW * k * 0.75), cy + 330 * k
    mp = ease_in_out((fx.t - 0.25) / max(0.3, t_c - 0.35))
    qx, qy = sx + 120 * k, ty + 40 * k
    px = (1 - mp) ** 2 * sx + 2 * (1 - mp) * mp * qx + mp ** 2 * tx
    py = (1 - mp) ** 2 * sy + 2 * (1 - mp) * mp * qy + mp ** 2 * ty
    hover = clamp((mp - 0.75) / 0.25)
    dc = fx.t - t_c
    press = math.sin(clamp(dc / 0.22) * math.pi) if 0 < dc < 0.22 else 0
    done = clamp((dc - 0.25) / 0.3)
    sc = ease_back(a, 1.6) * (1 + 0.04 * hover - 0.07 * press)
    bw, bh = BW * k * sc, BH * k * sc
    L, G = fx.layer(), fx.layer()
    box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    if sc > 0.05:
        D.rounded(L, box, bh / 2, col, None, 0, vis * min(1, a * 2), shadow=22 * k)
        ImageDraw.Draw(G).rounded_rectangle(box, radius=bh / 2, outline=col + (int(255 * vis),), width=int((10 + 12 * hover + 20 * press) * k))
        s1 = lab if done < 0.5 else after
        swap = abs(done - 0.5) * 2 if 0 < done < 1 else 1
        fsz = D.fit_size(s1, "black", 64 * k * sc, bw - (150 if done >= 0.5 else 80) * k)
        if done >= 0.5:
            tw = D.text_size(s1, "black", fsz)[0]
            D.badge(L, (cx - tw / 2 - 20 * k, cy), 62 * k * sc, INK, "check", col, vis * swap)
            D.text(L, s1, (cx + 30 * k, cy + 2 * k), fsz, "black", INK, opacity=vis * swap)
        else:
            D.text(L, s1, (cx, cy + 2 * k + (1 - swap) * 0), fsz, "black", INK, opacity=vis * swap * min(1, a * 2))
    # ripple and sparks on click
    if 0 < dc < 0.8:
        d = ImageDraw.Draw(L)
        for j in range(2):
            u = clamp((dc - j * 0.12) / 0.6)
            if 0 < u < 1:
                r = 20 * k + u * 200 * k
                d.ellipse((tx - r, ty - r * 0.7, tx + r, ty + r * 0.7), outline=D._rgba(WHITE, (1 - u) * vis), width=int(6 * k))
        u = clamp(dc / 0.45)
        for j in range(8):
            ang = math.radians(-160 + j * 20)
            r0, r1 = (60 + 120 * u) * k, (90 + 170 * u) * k
            d.line([(tx + r0 * math.cos(ang), ty + r0 * math.sin(ang)), (tx + r1 * math.cos(ang), ty + r1 * math.sin(ang))],
                   fill=D._rgba(col, (1 - u) * vis), width=int(7 * k))
    # cursor
    if fx.t > 0.2:
        cur, pad = st["cur"]
        D.paste(L, cur, (px - pad, py - pad), "lt", min(1, (fx.t - 0.2) / 0.2) * vis, 1 - 0.15 * press)
    fx.over(_glow_under(L, G, 16 * k))


# --------------------------------------------------------------------------
# 049 Profile Transformation
# --------------------------------------------------------------------------

@effect("profile-transformation", 49, "Profile Transformation", text="230|48.2K",
        opts={"handle": "profile handle (default @yourbrand)", "labels": "card labels (default Before|After)",
              "stat": "what the number counts (default followers)", "color": "after-card colour"})
def profile_transformation(fx):
    """A before-and-after profile card comparison"""
    ls = fx.lines("230|48.2K")
    nb, na = (ls + ["230", "48.2K"])[:2] if len(ls) >= 2 else (ls[0] if ls else "230", "48.2K")
    handle = str(fx.opt("handle", "@yourbrand"))
    labs = (str(fx.opt("labels", "Before|After")).split("|") + ["Before", "After"])[:2]
    stat = str(fx.opt("stat", "followers"))
    col = fx.color("color", "#baff72")
    st = fx.state
    CW, CH, GAP = 430, 610, 90
    x0, y0, k = _place(fx, 2 * CW + GAP, CH + 40, prefer="below")
    vis = fx.outro(0.3)
    face = _face_crop(fx)
    L = fx.layer()
    AV = int(170 * k)
    for side in (0, 1):
        after = side == 1
        t0 = 0.0 if not after else 0.75
        a = clamp((fx.t - t0) / 0.45)
        if a <= 0:
            continue
        key = "card%d" % side
        if key not in st:
            if after:
                st[key] = _card(CW * k, CH * k, 38 * k, PANEL, col, 3.5 * k, 18 * k)
            else:
                st[key] = _card(CW * k, CH * k, 38 * k, (34, 34, 42, 236), (255, 255, 255, 60), 2 * k)
        base, pad = st[key]
        C = base.copy()
        o = pad
        cxl = o + CW * k / 2
        av = face.convert("L").convert("RGB") if not after else face
        if not after:
            av = Image.eval(av, lambda v: int(v * 0.75 + 20))
        av = _circle_crop(av, AV)
        ay = o + 46 * k
        ring = col if after else (120, 120, 130)
        ImageDraw.Draw(C).ellipse((cxl - AV / 2 - 8 * k, ay - 8 * k, cxl + AV / 2 + 8 * k, ay + AV + 8 * k), outline=ring, width=int(5 * k))
        C.alpha_composite(av, (int(cxl - AV / 2), int(ay)))
        D.text(C, handle, (cxl, ay + AV + 48 * k), 34 * k, "sans-bold", WHITE if after else (190, 190, 200), max_w=CW * k - 60 * k)
        num = na if after else nb
        if after:
            num = _count_like(num, ease_out((fx.t - t0 - 0.2) / 0.9))
        D.text(C, num, (cxl, ay + AV + 128 * k), 76 * k, "sans-black", col if after else (210, 210, 218), max_w=CW * k - 50 * k)
        D.text(C, stat, (cxl, ay + AV + 184 * k), 30 * k, "sans", MUTED)
        # post grid
        gw = (CW - 60 - 2 * 12) / 3 * k
        gy = ay + AV + 226 * k
        for j in range(3):
            gx = o + 30 * k + j * (gw + 12 * k)
            if after:
                c0, c1 = ACCENTS[(j * 2) % 6], ACCENTS[(j * 2 + 3) % 6]
                tile = _rounded_image(_gradient(int(gw), int(gw), tuple(int(v * 0.85) for v in c0), (60, 40, 120)), 16 * k)
                C.alpha_composite(tile, (int(gx), int(gy)))
                D.icon(C, ("play", "heart", "star")[j], (gx + gw / 2, gy + gw / 2), gw * 0.42, WHITE)
            else:
                D.rounded(C, (gx, gy, gx + gw, gy + gw), 16 * k, (70, 70, 80))
        D.pill(C, labs[side], (cxl, o + CH * k), 30 * k, col if after else (90, 90, 100), INK if after else WHITE, "sans-bold")
        px = x0 + (CW / 2 + side * (CW + GAP)) * k
        py = y0 + CH * k / 2
        slide = (1 - ease_out(a)) * (-140 if not after else 140) * k
        D.paste(L, C, (px + slide, py), "mm", min(1, a * 2) * vis, lerp(0.85, 1, ease_back(a, 1.4)) if a < 1 else 1.0)
    # arrow between
    ap = clamp((fx.t - 0.5) / 0.35)
    if ap > 0:
        ax = x0 + (CW + GAP / 2) * k
        ay = y0 + CH * k * 0.42
        D.badge(L, (ax, ay), 84 * k * ease_back(ap, 2), col, "arrow", INK, vis)
    # sparkles on the after card
    sp = clamp((fx.t - 1.1) / 0.8)
    if 0 < sp:
        for j, (dx, dy) in enumerate(((0.92, 0.04), (0.1, 0.1), (0.98, 0.55))):
            tw = 0.5 + 0.5 * math.sin(fx.t * 6 + j * 2)
            sx = x0 + (CW + GAP + dx * CW) * k
            sy = y0 + dy * CH * k
            D.icon(L, "star", (sx, sy), (34 + 14 * tw) * k * ease_back(min(1, sp * 2)), WHITE if j % 2 else col, vis)
    fx.over(L)


def _count_like(s, p):
    """Count a formatted number like '48.2K', '₹1,24,890' or '12%' up to p of its value, keeping its format."""
    import re
    m = re.match(r"^(\D*?)([\d,]*\.?\d+)(.*)$", str(s).strip())
    if not m:
        return s
    pre, num, suf = m.groups()
    dec = len(num.split(".")[1]) if "." in num else 0
    v = float(num.replace(",", "")) * clamp(p)
    if "," in num:
        body = D.money(v, "")
    else:
        body = f"{v:.{dec}f}"
    return pre + body + suf


# --------------------------------------------------------------------------
# 050 Carousel Preview
# --------------------------------------------------------------------------

@effect("carousel-preview", 50, "Carousel Preview",
        text="5 AI tools that save 10 hours a week|ChatGPT writes your scripts|Canva designs your carousels|CapCut edits your Reels|Save this for later",
        opts={"handle": "handle on the slides (default @soravjain)", "color": "accent colour"})
def carousel_preview(fx):
    """Carousel slides swipe beside you"""
    slides = fx.lines("5 AI tools that save 10 hours a week|ChatGPT writes your scripts|Canva designs your carousels|CapCut edits your Reels|Save this for later")[:7]
    handle = str(fx.opt("handle", "@soravjain"))
    col = fx.color("color", "#baff72")
    st = fx.state
    SW, SH = 460, 575
    n = len(slides)
    x0, y0, k = _place(fx, SW + 80, SH + 150, bias=0.4)
    if "spr" not in st:
        spr = []
        for i, s in enumerate(slides):
            cover = i == 0
            last = i == n - 1 and n > 1
            fill = col if cover else (24, 24, 38, 250)
            fg = INK if cover else WHITE
            im, pad = _card(SW * k, SH * k, 30 * k, fill, None if cover else (255, 255, 255, 60), 2 * k)
            o = pad
            D.text(im, f"{i + 1}/{n}", (o + 36 * k, o + 46 * k), 26 * k, "mono", INK if cover else col, "lm")
            D.text(im, handle, (o + SW * k - 36 * k, o + 46 * k), 24 * k, "sans-bold", INK if cover else MUTED, "rm")
            size = 64 * k if cover else 54 * k
            ls = _wrap(s, "black", size, SW * k - 80 * k, 5)
            lh = size * 1.18
            ty = o + SH * k * (0.47 if cover else 0.5) - lh * (len(ls) - 1) / 2
            if not cover:
                D.rounded(im, (o + 40 * k, ty - lh / 2 - 46 * k, o + 120 * k, ty - lh / 2 - 36 * k), 5 * k, col)
            for j, l in enumerate(ls):
                D.text(im, l, (o + 40 * k, ty + j * lh), size, "black", fg, "lm")
            if cover:
                D.pill(im, "Swipe  →", (o + SW * k - 36 * k, o + SH * k - 60 * k), 28 * k, INK, col, "sans-bold", anchor="rm")
            elif last:
                D.badge(im, (o + 70 * k, o + SH * k - 80 * k), 70 * k, col, "star", INK)
            else:
                D.icon(im, ("bolt", "play", "chart", "bulb", "heart")[i % 5], (o + SW * k - 80 * k, o + SH * k - 80 * k), 70 * k, col)
            spr.append(im)
        st["spr"] = spr
    times, gap = _ticker(fx, None, n, 0.7, 0.9, 0.5, 1.1)
    # how far we've swiped: 0 = first slide, n-1 = last
    pos = 0.0
    for i in range(1, n):
        pos += ease_in_out((fx.t - times[i] + 0.35) / 0.45)
    cur = int(pos)
    frac = pos - cur
    vis = fx.outro(0.3)
    a = fx.intro(0.45)
    L = fx.layer()
    cx = x0 + (SW + 80) * k / 2
    cy = y0 + SH * k / 2 + 20 * k
    # stack: draw back to front
    for depth in (2, 1, 0):
        i = cur + depth
        if i >= n:
            continue
        dd = depth - frac if depth > 0 else 0
        ox = dd * 26 * k
        oy = -dd * 22 * k
        scale = 1 - dd * 0.05
        rot = -dd * 3
        op = vis * min(1, a * 2)
        if depth == 0:
            # the front slide swipes away to the left
            ox -= ease_in_out(frac) * 520 * k
            rot = 10 * frac
            op *= 1 - clamp((frac - 0.55) / 0.45)
        sc = scale * lerp(0.85, 1, ease_back(a, 1.5))
        D.paste(L, st["spr"][i], (cx + ox, cy + oy), "mm", op, sc, rot)
    # dots and arrows
    dy = y0 + (SH + 110) * k
    dw = 16 * k
    total = n * dw + (n - 1) * 14 * k + 30 * k
    xx = cx - total / 2
    d = ImageDraw.Draw(L)
    av = round(pos)
    for i in range(n):
        w = dw + (30 * k if i == av else 0)
        d.rounded_rectangle((xx, dy - dw / 2, xx + w, dy + dw / 2), radius=dw / 2, fill=D._rgba(col if i == av else (255, 255, 255, 120), vis * a))
        xx += w + 14 * k
    for sgn, ic in ((-1, -1), (1, 1)):
        bx = cx + sgn * (total / 2 + 64 * k)
        d.ellipse((bx - 34 * k, dy - 34 * k, bx + 34 * k, dy + 34 * k), fill=D._rgba((17, 17, 28, 220), vis * a), outline=D._rgba(WHITE, vis * a * 0.6), width=int(3 * k))
        d.line([(bx - 6 * k * ic, dy - 12 * k), (bx + 6 * k * ic, dy), (bx - 6 * k * ic, dy + 12 * k)], fill=D._rgba(WHITE, vis * a), width=int(5 * k), joint="curve")
    fx.over(L)
