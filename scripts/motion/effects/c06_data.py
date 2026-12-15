"""051-060 Data visualisation."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401
from .c05_social import _count_like, _glow_under, _ov, _place, _wrap

INK = (17, 17, 28)
WHITE = (255, 255, 255)
MUTED = (165, 165, 185)
PALETTE = [(255, 255, 255), (167, 139, 250), (94, 200, 255), (255, 138, 101), (255, 209, 102), (255, 86, 104)]


def _colors(col, n):
    """Series colours: the accent first, then the rest of the palette."""
    return [col] + [c for c in PALETTE if c != tuple(col)][:max(0, n - 1)]


def _smooth(pts, per=16):
    """Catmull-Rom curve through pts."""
    if len(pts) < 3:
        return list(pts)
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(per):
            t = j / per
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[a] + (-p0[a] + p2[a]) * t + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2
                                    + (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t3) for a in (0, 1)))
    out.append(tuple(pts[-1]))
    return out


def _cut(pts, frac):
    """The first frac (0-1) of a polyline, by length. Returns (points, cumulative lengths of the input)."""
    seg = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(seg)
    want = total * clamp(frac)
    out = [pts[0]]
    acc = 0.0
    for i, L in enumerate(seg):
        if acc + L >= want:
            f = (want - acc) / max(L, 1e-6)
            out.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f))
            return out
        out.append(pts[i + 1])
        acc += L
    return out


def _dashed(d, pts, fill, width, dash, gap):
    """Dashed polyline that keeps its rhythm around corners."""
    on, left = True, dash
    cur = [pts[0]]
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while L - pos > 1e-6:
            step = min(left, L - pos)
            pos += step
            left -= step
            p = (x0 + (x1 - x0) * pos / L, y0 + (y1 - y0) * pos / L)
            if on:
                cur.append(p)
            if left <= 1e-6:
                if on and len(cur) > 1:
                    d.line(cur, fill=fill, width=int(width), joint="curve")
                on = not on
                left = dash if on else gap
                cur = [p]
    if on and len(cur) > 1:
        d.line(cur, fill=fill, width=int(width), joint="curve")


def _split_value(line, default_v):
    """'YouTube 76' -> ('YouTube', '76')."""
    parts = str(line).rsplit(" ", 1)
    if len(parts) == 2 and any(ch.isdigit() for ch in parts[1]):
        return parts[0].strip(), parts[1].strip()
    return str(line).strip(), str(default_v)


@effect("revenue-counter", 51, "Revenue Counter", text="124890",
        opts={"from": "starting number (default 0)", "label": "small caption above", "symbol": "currency sign (default ₹)", "color": "number colour"})
def revenue_counter(fx):
    """A rupee amount counts up from zero."""
    target = D.parse_number(fx.text or "124890", 124890)
    start = D.parse_number(fx.opt("from", "0"), 0)
    sym = fx.opt("symbol", "₹")
    col = fx.color("color", "#baff72")
    label = fx.opt("label", "")
    p = ease_out(fx.t / max(0.6, min(1.6, fx.dur * 0.6)))
    vis = fx.vis(0.25, 0.3)
    val = D.money(lerp(start, target, p), sym)
    L = fx.layer()
    cy = D.below_face(fx, 0.6)
    size = D.fit_size(D.money(target, sym), "sans-black", 150 * fx.S, fx.W * 0.78)
    tw, th = D.text_size(D.money(target, sym), "sans-black", size)
    box = (fx.W / 2 - tw / 2 - 50 * fx.S, cy - 105 * fx.S, fx.W / 2 + tw / 2 + 50 * fx.S, cy + 105 * fx.S)
    D.rounded(L, box, 34 * fx.S, (17, 17, 28, 225), col + (160,), 4 * fx.S, vis, shadow=24 * fx.S)
    D.text(L, val, (fx.W / 2, cy + 4 * fx.S), size, "sans-black", col, opacity=vis)
    if label:
        D.pill(L, label, (fx.W / 2, box[1] - 10 * fx.S), 30 * fx.S, col, (17, 17, 28), opacity=vis)
    if p > 0.98:
        D.icon(L, "up", (box[2] - 20 * fx.S, box[1] + 10 * fx.S), 70 * fx.S, col, ease_back((fx.t - 1) / 0.3) * vis)
    fx.over(D.glow(L, 14 * fx.S, 0.5))


@effect("percentage-ring", 59, "Percentage Ring", text="82", opts={"label": "caption under the number", "color": "ring colour"})
def percentage_ring(fx):
    """A ring fills to your percentage."""
    n = clamp(D.parse_number(fx.text or "82", 82), 0, 100)
    col = fx.color("color", "#baff72")
    label = fx.opt("label", "")
    p = ease_out(fx.t / max(0.7, min(1.5, fx.dur * 0.55)))
    vis = fx.vis(0.25, 0.3)
    L = fx.layer()
    cx, cy = fx.W / 2, D.below_face(fx, 0.75)
    R = 150 * fx.S
    D.ImageDraw.Draw(L).ellipse((cx - R - 40 * fx.S, cy - R - 40 * fx.S, cx + R + 40 * fx.S, cy + R + 40 * fx.S), fill=D._rgba((17, 17, 28, 200), vis))
    D.arc(L, (cx, cy), R, 0, 360, (255, 255, 255, 40), 26 * fx.S, vis)
    D.arc(L, (cx, cy), R, -90, -90 + 360 * n / 100 * p, col, 26 * fx.S, vis)
    D.text(L, f"{round(n * p)}%", (cx, cy + (0 if not label else -14 * fx.S)), 96 * fx.S, "sans-black", (255, 255, 255), opacity=vis)
    if label:
        D.text(L, label, (cx, cy + 62 * fx.S), 30 * fx.S, "sans", (200, 200, 210), opacity=vis, max_w=R * 1.6)
    fx.over(D.glow(L, 12 * fx.S, 0.45))


# --------------------------------------------------------------------------
# 052 Growth Curve
# --------------------------------------------------------------------------

@effect("growth-curve", 52, "Growth Curve", text="Followers",
        opts={"points": "values joined with commas (default 12,18,15,27,24,38,46,58,72,95)",
              "value": "label at the end of the line (default +320%)", "sub": "small caption (default Last 12 months)",
              "color": "line colour"})
def growth_curve(fx):
    """A glowing line chart climbs upward"""
    title = fx.text or "Followers"
    vals = [D.parse_number(v, 0) for v in str(fx.opt("points", "12,18,15,27,24,38,46,58,72,95")).split(",") if v.strip()]
    if len(vals) < 2:
        vals = [10, 20, 40, 80]
    val = str(fx.opt("value", "+320%"))
    sub = str(fx.opt("sub", "Last 12 months"))
    col = fx.color("color", "#baff72")
    CW, CH = 940, 580
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    yo = (1 - a) * 40 * k
    L, G = fx.layer(), fx.layer()
    box = (x0, y0 + yo, x0 + CW * k, y0 + CH * k + yo)
    D.rounded(L, box, 38 * k, (17, 17, 28, 215), (255, 255, 255, 45), 2 * k, vis * a, shadow=20 * k)
    D.text(L, title, (x0 + 44 * k, y0 + 62 * k + yo), 44 * k, "sans-black", WHITE, "lm", opacity=vis * a, max_w=CW * k * 0.55)
    D.text(L, sub, (x0 + 44 * k, y0 + 108 * k + yo), 28 * k, "sans", MUTED, "lm", opacity=vis * a)
    px0, px1 = x0 + 60 * k, x0 + (CW - 60) * k
    py0, py1 = y0 + 170 * k + yo, y0 + (CH - 50) * k + yo
    d = ImageDraw.Draw(L)
    for j in range(4):
        gy = py0 + (py1 - py0) * j / 3
        _ov(L, D.dotted_line, (px0, gy), (px1, gy), (255, 255, 255, 40), 2 * k, 10 * k, 10 * k, 1.0, vis * a)
    lo, hi = min(vals), max(vals)
    rng = max(1e-6, hi - lo)
    pts = [(px0 + (px1 - px0) * i / (len(vals) - 1), py1 - (py1 - py0) * (0.04 + 0.92 * (v - lo) / rng)) for i, v in enumerate(vals)]
    curve = _smooth(pts, 14)
    p = ease_in_out((fx.t - 0.35) / max(0.8, min(2.2, fx.dur * 0.55)))
    if p > 0:
        drawn = _cut(curve, p)
        # area under the line, fading downward
        A = Image.new("RGBA", L.size, (0, 0, 0, 0))
        ImageDraw.Draw(A).polygon(drawn + [(drawn[-1][0], py1), (drawn[0][0], py1)], fill=col + (255,))
        y_a, y_b = int(max(0, py0 - 20 * k)), int(min(fx.H, py1 + 2))
        arr = np.asarray(A).copy()
        ramp = np.linspace(0.42, 0.0, max(1, y_b - y_a), dtype=np.float32)[:, None]
        arr[y_a:y_b, :, 3] = (arr[y_a:y_b, :, 3] * ramp * vis).astype(np.uint8)
        arr[:y_a, :, 3] = 0
        arr[y_b:, :, 3] = 0
        L.alpha_composite(Image.fromarray(arr, "RGBA"))
        ImageDraw.Draw(G).line(drawn, fill=col + (int(255 * vis),), width=int(16 * k), joint="curve")
        d.line(drawn, fill=D._rgba(col, vis), width=int(8 * k), joint="curve")
        hx, hy = drawn[-1]
        pr = 14 * k + 10 * k * (0.5 + 0.5 * math.sin(fx.t * 8))
        d.ellipse((hx - pr * 1.8, hy - pr * 1.8, hx + pr * 1.8, hy + pr * 1.8), outline=D._rgba(col, vis * 0.5), width=int(3 * k))
        d.ellipse((hx - 14 * k, hy - 14 * k, hx + 14 * k, hy + 14 * k), fill=D._rgba(WHITE, vis), outline=D._rgba(col, vis), width=int(5 * k))
        # data points already passed
        for (x, y) in pts[1:-1]:
            if x <= hx:
                d.ellipse((x - 7 * k, y - 7 * k, x + 7 * k, y + 7 * k), fill=D._rgba(INK, vis), outline=D._rgba(col, vis), width=int(3 * k))
    # value badge pops when the line lands
    vp = clamp((fx.t - 0.35 - max(0.8, min(2.2, fx.dur * 0.55)) + 0.15) / 0.35)
    if vp > 0:
        e = ease_back(vp, 2.0)
        bx, by = x0 + (CW - 44) * k, y0 + 72 * k + yo
        fs = 52 * k * e
        tw = D.text_size(val, "sans-black", fs)[0]
        D.rounded(L, (bx - tw - 100 * k * e, by - 44 * k * e, bx, by + 44 * k * e), 44 * k * e, col, None, 0, vis)
        D.icon(L, "up", (bx - tw - 56 * k * e, by), 50 * k * e, INK, vis, 6 * k)
        D.text(L, val, (bx - 22 * k * e, by + 2 * k), fs, "sans-black", INK, "rm", opacity=vis)
        ImageDraw.Draw(G).rounded_rectangle((bx - tw - 100 * k * e, by - 44 * k * e, bx, by + 44 * k * e), radius=44 * k * e, outline=col + (int(200 * vis),), width=int(8 * k))
    fx.over(_glow_under(L, G, 14 * k))


# --------------------------------------------------------------------------
# 053 Bar Race
# --------------------------------------------------------------------------

@effect("bar-race", 53, "Bar Race", text="Instagram 92|YouTube 76|LinkedIn 64|X 48|Threads 37",
        opts={"title": "heading (default Where my audience is)", "suffix": "after each value, e.g. % or K", "color": "leader colour"})
def bar_race(fx):
    """Ranked bars grow and race to their values"""
    rows = [_split_value(l, 50) for l in fx.lines("Instagram 92|YouTube 76|LinkedIn 64|X 48|Threads 37")[:7]]
    names = [r[0] for r in rows]
    finals = [D.parse_number(r[1], 50) for r in rows]
    n = len(rows)
    title = str(fx.opt("title", "Where my audience is"))
    suffix = str(fx.opt("suffix", ""))
    col = fx.color("color", "#baff72")
    RH, HEAD = 96, 100
    CW, CH = 960, HEAD + n * RH + 30
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    order = sorted(range(n), key=lambda i: -finals[i])
    cols = _colors(col, n)
    colour = {i: cols[r] for r, i in enumerate(order)}
    # slower start for the eventual leaders, so the order shuffles on the way up
    gam = {i: lerp(1.8, 0.5, r / max(1, n - 1)) for r, i in enumerate(order)}
    u = ease_in_out((fx.t - 0.3) / max(0.9, min(2.6, fx.dur * 0.62)))
    cur = [finals[i] * (u ** gam[i]) for i in range(n)]
    mx = max(finals) or 1
    L = fx.layer()
    D.rounded(L, (x0, y0, x0 + CW * k, y0 + CH * k), 36 * k, (17, 17, 28, 215), (255, 255, 255, 40), 2 * k, vis * a, shadow=20 * k)
    D.text(L, title, (x0 + 44 * k, y0 + 58 * k), 42 * k, "sans-black", WHITE, "lm", opacity=vis * a, max_w=CW * k - 90 * k)
    namew = 220
    bx0 = x0 + (110 + namew) * k
    bw = (CW - 110 - namew - 150) * k
    for slot in range(n):
        sy = y0 + (HEAD + slot * RH + RH / 2) * k
        sa = fx.stagger(slot, 0.06, 0.3, 0.1)
        br = 28 * k * ease_back(sa)
        if br > 0:
            ImageDraw.Draw(L).ellipse((x0 + 62 * k - br, sy - br, x0 + 62 * k + br, sy + br), fill=D._rgba(col if slot == 0 else (44, 44, 62), vis))
        D.text(L, str(slot + 1), (x0 + 62 * k, sy + 1 * k), 30 * k, "sans-black", INK if slot == 0 else WHITE, opacity=vis * sa)
    span = 0.02 * mx
    # before the bars have grown, keep the input order
    eff = [cur[i] + 0.35 * mx * (n - 1 - i) / max(1, n - 1) * (1 - u) ** 3 for i in range(n)]
    for i in range(n):
        rank = sum(1 / (1 + math.exp(-(eff[j] - eff[i]) / span)) for j in range(n) if j != i)
        cy = y0 + (HEAD + rank * RH + RH / 2) * k
        ia = fx.stagger(i, 0.06, 0.35, 0.15)
        if ia <= 0:
            continue
        op = vis * ia
        D.text(L, names[i], (x0 + 110 * k, cy), 34 * k, "sans-bold", WHITE, "lm", opacity=op, max_w=namew * k - 16 * k)
        ln = max(bw * cur[i] / mx, 18 * k)
        c = colour[i]
        _ov(L, D.rounded, (bx0, cy - 26 * k, bx0 + bw, cy + 26 * k), 26 * k, (255, 255, 255, 18), None, 0, op)
        D.rounded(L, (bx0, cy - 26 * k, bx0 + ln, cy + 26 * k), 26 * k, c, None, 0, op)
        hl = Image.new("RGBA", L.size, (0, 0, 0, 0))
        D.rounded(hl, (bx0 + 8 * k, cy - 20 * k, bx0 + max(ln - 8 * k, 12 * k), cy - 6 * k), 7 * k, (255, 255, 255, 70), None, 0, op)
        L.alpha_composite(hl)
        D.text(L, f"{round(cur[i])}{suffix}", (bx0 + ln + 16 * k, cy + 1 * k), 38 * k, "sans-black", c, "lm", opacity=op)
    fx.over(L)


# --------------------------------------------------------------------------
# 054 Donut Breakdown
# --------------------------------------------------------------------------

@effect("donut-breakdown", 54, "Donut Breakdown", text="Reels 62|Carousels 18|Stories 12|Posts 8",
        opts={"title": "caption under the centre number (default: first label)", "color": "first slice colour"})
def donut_breakdown(fx):
    """A donut chart fills in with percentages"""
    rows = [_split_value(l, 25) for l in fx.lines("Reels 62|Carousels 18|Stories 12|Posts 8")[:6]]
    vals = [max(0.0, D.parse_number(r[1], 25)) for r in rows]
    tot = sum(vals) or 1
    pct = [v / tot * 100 for v in vals]
    col = fx.color("color", "#baff72")
    cols = _colors(col, len(rows))
    cap = str(fx.opt("title", rows[0][0] if rows else ""))
    CW, CH = 960, 480
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    L, G = fx.layer(), fx.layer()
    D.rounded(L, (x0, y0, x0 + CW * k, y0 + CH * k), 38 * k, (17, 17, 28, 215), (255, 255, 255, 40), 2 * k, vis * a, shadow=20 * k)
    cx, cy = x0 + 250 * k, y0 + CH * k / 2
    R, Wd = 168 * k * lerp(0.7, 1, ease_back(a)), 52 * k
    _ov(L, D.arc, (cx, cy), R, 0, 359.9, (255, 255, 255, 22), Wd, vis)
    sweep = 360 * ease_in_out((fx.t - 0.3) / max(0.8, min(1.6, fx.dur * 0.45)))
    ang = -90.0
    for i, pc in enumerate(pct):
        span = 360 * pc / 100
        s0, s1 = ang + 1.2, ang + span - 1.2
        e = min(s1, -90 + sweep)
        if e > s0:
            w = Wd + (14 * k if i == 0 else 0)
            D.arc(L, (cx, cy), R, s0, e, cols[i], w, vis)
            if i == 0:
                D.arc(G, (cx, cy), R, s0, e, cols[i], w + 6 * k, vis)
        ang += span
    shown = pct[0] * clamp(sweep / max(1e-6, 360 * pct[0] / 100)) if pct else 0
    D.text(L, f"{round(shown)}%", (cx, cy - 12 * k), 80 * k, "sans-black", WHITE, opacity=vis * a)
    D.text(L, cap, (cx, cy + 50 * k), 30 * k, "sans", MUTED, opacity=vis * a, max_w=R * 1.3)
    # legend
    lx = x0 + 500 * k
    lh = min(86, (CH - 80) / max(1, len(rows)))
    ly0 = cy - lh * k * (len(rows) - 1) / 2
    for i, (name, _) in enumerate(rows):
        p = fx.stagger(i, 0.15, 0.35, 0.45)
        if p <= 0:
            continue
        yy = ly0 + i * lh * k
        dx = (1 - ease_out(p)) * 40 * k
        D.rounded(L, (lx + dx, yy - 17 * k, lx + dx + 34 * k, yy + 17 * k), 9 * k, cols[i], None, 0, vis * p)
        D.text(L, name, (lx + dx + 56 * k, yy), 36 * k, "sans-bold", WHITE, "lm", opacity=vis * p, max_w=260 * k)
        D.text(L, f"{round(pct[i])}%", (x0 + (CW - 44) * k + dx, yy), 38 * k, "sans-black", cols[i], "rm", opacity=vis * p)
    fx.over(_glow_under(L, G, 14 * k, 1))


# --------------------------------------------------------------------------
# 055 Conversion Funnel
# --------------------------------------------------------------------------

def _funnel_icon(name):
    n = name.lower()
    for key, ic in (("lead", "user"), ("visit", "user"), ("view", "play"), ("click", "arrow"), ("cart", "cart"),
                    ("sale", "check"), ("buy", "check"), ("call", "chat"), ("sign", "mail"), ("mail", "mail")):
        if key in n:
            return ic
    return "bolt"


@effect("conversion-funnel", 55, "Conversion Funnel", text="Leads 10000|Clicks 2500|Carts 750|Sales 300",
        opts={"rates": "show conversion % between steps (default yes)", "color": "bottom (sales) colour"})
def conversion_funnel(fx):
    """A funnel narrows from leads to sales, with numbers"""
    rows = [_split_value(l, 100) for l in fx.lines("Leads 10000|Clicks 2500|Carts 750|Sales 300")[:6]]
    n = len(rows)
    vals = [D.parse_number(r[1], 100) for r in rows]
    col = fx.color("color", "#baff72")
    show_rates = fx.opt("rates", True, bool)
    LH, GAP = 120, 16
    CW, CH = 1000, n * LH + (n - 1) * GAP
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    cx = x0 + CW * k / 2
    wt, wb = 740, 330
    widths = [lerp(wt, wb, i / n) for i in range(n + 1)]
    vis = fx.outro(0.3)
    L, G = fx.layer(), fx.layer()
    d, g = ImageDraw.Draw(L), ImageDraw.Draw(G)
    for i, (name, raw) in enumerate(rows):
        p = fx.stagger(i, 0.2, 0.4, 0.1)
        if p <= 0:
            continue
        e = ease_out(p)
        top = y0 + i * (LH + GAP) * k - (1 - e) * 50 * k
        w0, w1 = widths[i] * k, widths[i + 1] * k
        f = i / max(1, n - 1)
        fill = tuple(int(lerp(c0, c1, f ** 1.4)) for c0, c1 in zip((44, 44, 66), col))
        last = i == n - 1
        poly = [(cx - w0 / 2, top), (cx + w0 / 2, top), (cx + w1 / 2, top + LH * k), (cx - w1 / 2, top + LH * k)]
        d.polygon(poly, fill=D._rgba(fill + (240,), vis * min(1, p * 2)))
        d.line(poly + [poly[0]], fill=D._rgba(col + (int(lerp(90, 255, f)),), vis * min(1, p * 2)), width=int(3 * k))
        g.line(poly + [poly[0]], fill=col + (int(lerp(60, 230, f) * vis * min(1, p * 2)),), width=int(8 * k))
        _ov(L, lambda im: ImageDraw.Draw(im).line([(cx - w0 / 2 + 14 * k, top + 6 * k), (cx + w0 / 2 - 14 * k, top + 6 * k)], fill=D._rgba((255, 255, 255, 60), vis * p), width=int(3 * k)))
        fg = INK if f > 0.6 else WHITE
        cnt = _count_like(raw if any(ch == "," for ch in raw) or vals[i] < 1000 else D.money(vals[i], ""), ease_out((fx.t - 0.1 - i * 0.2) / 0.9))
        ny = top + LH * k / 2
        fs = D.fit_size(cnt + "  " + name, "sans-black", 50 * k, min(w0, w1) - 120 * k)
        nw = D.text_size(cnt, "sans-black", fs)[0]
        lw = D.text_size(name, "sans", fs * 0.72)[0]
        tot = 54 * k + nw + 16 * k + lw
        sx = cx - tot / 2
        D.badge(L, (sx + 20 * k, ny), 44 * k, INK if f > 0.6 else col, _funnel_icon(name), col if f > 0.6 else INK, vis * p)
        D.text(L, cnt, (sx + 54 * k, ny + 2 * k), fs, "sans-black", fg, "lm", opacity=vis * p)
        D.text(L, name, (sx + 54 * k + nw + 16 * k, ny + 3 * k), fs * 0.72, "sans", fg, "lm", opacity=vis * p)
        if show_rates and i > 0 and vals[i - 1] > 0:
            rp = fx.stagger(i, 0.2, 0.35, 0.45)
            if rp > 0:
                rate = vals[i] / vals[i - 1] * 100
                rs = f"{rate:.0f}%" if rate >= 1 else f"{rate:.1f}%"
                jy = top - GAP * k / 2
                jx = cx + widths[i] * k / 2 + 30 * k
                D.pill(L, rs, (jx, jy), 28 * k, (17, 17, 28, 235), col, "sans-black", opacity=vis * rp, outline=col, anchor="lm")
    fx.over(_glow_under(L, G, 12 * k, 1))


# --------------------------------------------------------------------------
# 056 Metric Dashboard
# --------------------------------------------------------------------------

def _metric_icon(label):
    n = label.lower()
    for key, ic in (("view", "play"), ("watch", "play"), ("reach", "search"), ("impress", "search"), ("follow", "user"),
                    ("subscri", "user"), ("revenue", "rupee"), ("sale", "cart"), ("lead", "mail"), ("like", "heart"),
                    ("comment", "chat"), ("share", "arrow"), ("save", "star")):
        if key in n:
            return ic
    return "chart"


@effect("metric-dashboard", 56, "Metric Dashboard", text="432K Views +18%|1.2M Reach +27%|78K Followers +12%|₹9.6L Revenue +35%",
        opts={"title": "heading above the tiles (default This month)", "color": "accent colour"})
def metric_dashboard(fx):
    """A dashboard of four key stats appears"""
    items = []
    for l in fx.lines("432K Views +18%|1.2M Reach +27%|78K Followers +12%|₹9.6L Revenue +35%")[:4]:
        tok = l.split()
        if not tok:
            continue
        v = tok[0]
        delta = tok[-1] if len(tok) > 1 and tok[-1][:1] in "+-−" else ""
        label = " ".join(tok[1:-1] if delta else tok[1:]) or "Metric"
        items.append((v, label, delta))
    col = fx.color("color", "#baff72")
    title = str(fx.opt("title", "This month"))
    TW, TH, GP, HEAD = 450, 240, 24, 84
    CW, CH = 2 * TW + GP, HEAD + 2 * TH + GP
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    vis = fx.outro(0.3)
    L, G = fx.layer(), fx.layer()
    ha = fx.intro(0.35)
    D.pill(L, title.upper(), (x0 + 4 * k, y0 + 34 * k), 26 * k, (17, 17, 28, 230), col, "mono", anchor="lm", opacity=vis * ha, outline=col)
    D.ImageDraw.Draw(L).ellipse((x0 + CW * k - 40 * k, y0 + 24 * k, x0 + CW * k - 20 * k, y0 + 44 * k), fill=D._rgba(col, vis * ha * (0.5 + 0.5 * math.sin(fx.t * 6))))
    D.text(L, "LIVE", (x0 + CW * k - 52 * k, y0 + 35 * k), 26 * k, "mono", WHITE, "rm", opacity=vis * ha)
    T = fx.layer()  # translucent pill backs, blended in one go
    for i, (v, label, delta) in enumerate(items):
        r, c = divmod(i, 2)
        p = fx.stagger(i, 0.14, 0.45, 0.15)
        if p <= 0:
            continue
        e = ease_out(p)
        bx = x0 + c * (TW + GP) * k
        by = y0 + (HEAD + r * (TH + GP)) * k + (1 - e) * 60 * k
        box = (bx, by, bx + TW * k, by + TH * k)
        op = vis * min(1, p * 1.6)
        D.glass(fx, box, 32 * k, 12, (17, 17, 28, 150), (255, 255, 255, 70), op)
        G_d = ImageDraw.Draw(G)
        G_d.rounded_rectangle(box, radius=32 * k, outline=col + (int(110 * op),), width=int(5 * k))
        D.badge(L, (bx + 56 * k, by + 58 * k), 64 * k, (255, 255, 255, 30), _metric_icon(label), col, op)
        D.text(L, label, (bx + 102 * k, by + 58 * k), 32 * k, "sans", (215, 215, 228), "lm", opacity=op, max_w=TW * k - 130 * k)
        cnt = _count_like(v, ease_out((fx.t - 0.3 - i * 0.14) / 1.0))
        D.text(L, cnt, (bx + 30 * k, by + 150 * k), 80 * k, "sans-black", WHITE, "lm", opacity=op * clamp((p - 0.4) / 0.6), max_w=TW * k - 60 * k)
        if delta:
            dp = clamp((fx.t - 0.9 - i * 0.14) / 0.3)
            if dp > 0:
                up = not delta.startswith(("-", "−"))
                dcol = col if up else (255, 110, 120)
                fs = 30 * k
                tw = D.text_size(delta, "sans-black", fs)[0]
                px = bx + TW * k - 28 * k
                py = by + 205 * k
                D.rounded(T, (px - tw - 62 * k, py - 22 * k, px, py + 22 * k), 22 * k, dcol + (45,), None, 0, op * dp)
                D.text(T, delta, (px - 14 * k, py + 1 * k), fs, "sans-black", dcol, "rm", opacity=op * dp)
                D.icon(T, "up" if up else "cross", (px - tw - 36 * k, py), 30 * k, dcol, op * dp, 4 * k)
    L.alpha_composite(T)
    fx.over(_glow_under(L, G, 12 * k, 1))


# --------------------------------------------------------------------------
# 057 Global Reach
# --------------------------------------------------------------------------

_LAND = [(48, -100, 14), (35, -92, 10), (60, -115, 13), (20, -100, 6), (66, -150, 7), (72, -42, 7),
         (-10, -60, 12), (-30, -64, 8), (5, -68, 7), (50, 12, 9), (60, 25, 8), (42, 0, 5), (64, 15, 4),
         (8, 20, 13), (22, 12, 10), (-18, 26, 9), (25, 30, 6), (55, 90, 16), (42, 100, 12), (62, 130, 12),
         (32, 70, 7), (21, 78, 6), (15, 102, 5), (26, 46, 7), (-3, 115, 5), (-25, 134, 9), (37, 138, 3), (65, 170, 7)]
_CITIES = [("London", 51.5, -0.1), ("Dubai", 25.2, 55.3), ("Singapore", 1.3, 103.8), ("Sydney", -33.9, 151.2),
           ("Tokyo", 35.7, 139.7), ("Nairobi", -1.3, 36.8)]
_HUB = (13.1, 80.3)  # Chennai


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], -1)


def _rot(v, lon0, tilt):
    """Turn world vectors so lon0 faces the viewer, then tilt the north pole toward us."""
    a, t = np.radians(lon0), np.radians(tilt)
    x = v[..., 0] * np.cos(a) - v[..., 2] * np.sin(a)
    z = v[..., 0] * np.sin(a) + v[..., 2] * np.cos(a)
    y = v[..., 1]
    y2 = y * np.cos(t) - z * np.sin(t)
    z2 = y * np.sin(t) + z * np.cos(t)
    return np.stack([x, y2, z2], -1)


@effect("global-reach", 57, "Global Reach", text="Students in 40+ countries",
        opts={"color": "glow colour"})
def global_reach(fx):
    """A globe lights up with connections"""
    cap = fx.text
    col = fx.color("color", "#baff72")
    st = fx.state
    GW, GH = 620, 720
    x0, y0, k = _place(fx, GW, GH, bias=0.55)
    R = 255 * k
    if "pts" not in st:
        n = 5200
        i = np.arange(n) + 0.5
        lat = np.degrees(np.arcsin(1 - 2 * i / n))
        lon = (np.degrees(np.pi * (1 + 5 ** 0.5) * i) % 360) - 180
        v = _xyz(lat, lon)
        land = np.zeros(n)
        for la, lo, sg in _LAND:
            c = _xyz(la, lo)
            ang = np.degrees(np.arccos(np.clip(v @ c, -1, 1)))
            land = np.maximum(land, np.exp(-(ang / sg) ** 2 / 2))
        rng = np.random.default_rng(3)
        land = land * (0.85 + 0.3 * rng.random(n))
        st["pts"] = v[land > 0.5]
        # sphere body sprite
        s = int(R * 2 + 120 * k)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        rr = np.hypot(xx - s / 2, yy - s / 2) / R
        body = np.zeros((s, s, 4), np.float32)
        inside = rr <= 1
        shade = np.clip(1 - np.hypot(xx - s / 2 + R * 0.35, yy - s / 2 + R * 0.4) / (R * 2.1), 0, 1)
        base = np.array([14, 22, 44], np.float32)
        hi = np.array([38, 60, 110], np.float32)
        body[..., :3] = base + (hi - base) * shade[..., None]
        body[..., 3] = inside * 245
        # atmosphere rim
        rim = np.exp(-((rr - 1.0) / 0.05) ** 2) * 0.9 + np.clip((rr - 1) * -1, 0, 1) * 0
        halo = np.exp(-np.clip(rr - 1, 0, None) / 0.07) * (rr > 1) * 0.55
        ca = np.array(col, np.float32)
        a_rim = np.clip(rim + halo, 0, 1)
        body[..., :3] = body[..., :3] * (1 - a_rim[..., None] * inside[..., None]) + ca * a_rim[..., None] * inside[..., None]
        out_a = np.where(inside, body[..., 3], a_rim * 255)
        body[..., :3] = np.where(inside[..., None], body[..., :3], ca)
        body[..., 3] = out_a
        st["body"] = Image.fromarray(body.clip(0, 255).astype(np.uint8), "RGBA")
    a = fx.intro(0.5)
    vis = fx.outro(0.35)
    gx, gy = x0 + GW * k / 2, y0 + R + 60 * k
    lon0 = 62 + 26 * ease_in_out(fx.p)
    tilt = 18
    L, G = fx.layer(), fx.layer()
    sc = lerp(0.6, 1, ease_back(a, 1.3))
    D.paste(L, st["body"], (gx, gy), "mm", vis * min(1, a * 2), sc if sc < 0.999 else 1.0)
    Rs = R * sc
    v = _rot(st["pts"], lon0, tilt)
    vis_m = v[:, 2] > 0.02
    d = ImageDraw.Draw(L)
    wave = clamp((fx.t - 0.15) / 0.8)  # dots light up from left to right
    for x, y, z in v[vis_m]:
        if (x + 1) / 2 > wave * 1.2:
            continue
        r = (1.6 + 1.6 * z) * k
        px, py = gx + x * Rs, gy - y * Rs
        al = (0.35 + 0.65 * z) * vis
        c = tuple(int(lerp(200, cc, z)) for cc in col)
        d.ellipse((px - r, py - r, px + r, py + r), fill=D._rgba(c, al))
    # arcs from the hub
    hub = _xyz(*_HUB)
    g = ImageDraw.Draw(G)
    hv = _rot(hub, lon0, tilt)
    for j, (name, la, lo) in enumerate(_CITIES):
        p = ease_in_out((fx.t - 0.7 - j * 0.22) / 0.8)
        if p <= 0:
            continue
        c = _xyz(la, lo)
        om = math.acos(float(np.clip(hub @ c, -1, 1)))
        ss = np.linspace(0, p, 40)
        so = math.sin(om) or 1e-6
        path = (np.sin((1 - ss) * om)[:, None] * hub + np.sin(ss * om)[:, None] * c) / so
        lift = 1 + 0.22 * np.sin(np.pi * ss) * (om / math.pi + 0.3)
        path = path * lift[:, None]
        pr = _rot(path, lon0, tilt)
        seen = (pr[:, 2] > 0) | (np.hypot(pr[:, 0], pr[:, 1]) > 1)
        xy = [(gx + x * Rs, gy - y * Rs) for x, y, _ in pr]
        seg = []
        for q, ok in zip(xy, seen):
            if ok:
                seg.append(q)
            else:
                if len(seg) > 1:
                    d.line(seg, fill=D._rgba(col, vis), width=int(4 * k), joint="curve")
                    g.line(seg, fill=col + (int(255 * vis),), width=int(10 * k), joint="curve")
                seg = []
        if len(seg) > 1:
            d.line(seg, fill=D._rgba(col, vis), width=int(4 * k), joint="curve")
            g.line(seg, fill=col + (int(255 * vis),), width=int(10 * k), joint="curve")
        # landing ping
        if p >= 1 and seen[-1]:
            ex, ey = xy[-1]
            u = ((fx.t - 1.5 - j * 0.22) % 1.2) / 1.2
            rr = 8 * k + u * 26 * k
            d.ellipse((ex - rr, ey - rr, ex + rr, ey + rr), outline=D._rgba(WHITE, (1 - u) * vis), width=int(3 * k))
            d.ellipse((ex - 8 * k, ey - 8 * k, ex + 8 * k, ey + 8 * k), fill=D._rgba(WHITE, vis))
        elif 0 < p < 1:
            ex, ey = xy[-1]
            d.ellipse((ex - 7 * k, ey - 7 * k, ex + 7 * k, ey + 7 * k), fill=D._rgba(WHITE, vis))
    if hv[2] > 0:
        hx, hy = gx + hv[0] * Rs, gy - hv[1] * Rs
        pu = 0.5 + 0.5 * math.sin(fx.t * 5)
        d.ellipse((hx - (14 + 8 * pu) * k, hy - (14 + 8 * pu) * k, hx + (14 + 8 * pu) * k, hy + (14 + 8 * pu) * k), outline=D._rgba(col, vis), width=int(4 * k))
        d.ellipse((hx - 10 * k, hy - 10 * k, hx + 10 * k, hy + 10 * k), fill=D._rgba(col, vis * min(1, a * 2)))
    if cap:
        cp = ease_out((fx.t - 0.6) / 0.4)
        if cp > 0:
            D.pill(L, cap, (gx, gy + R + 70 * k + (1 - cp) * 20 * k), 38 * k, INK, WHITE, "sans-bold", opacity=vis * cp, outline=col, shadow=10 * k)
    fx.over(_glow_under(L, G, 10 * k, 1))


# --------------------------------------------------------------------------
# 058 Journey Timeline
# --------------------------------------------------------------------------

@effect("journey-timeline", 58, "Journey Timeline", text="Started on YouTube|First 10K followers|Launched Digital Scholar|1M+ community",
        opts={"labels": "small tags per stop joined with |, e.g. 2010|2014|2018|2024 (default Phase 1, Phase 2...)",
              "color": "path colour"})
def journey_timeline(fx):
    """A map path shows your journey phase by phase"""
    stops = fx.lines("Started on YouTube|First 10K followers|Launched Digital Scholar|1M+ community")[:6]
    n = len(stops)
    tags = [t.strip() for t in str(fx.opt("labels", "")).split("|") if t.strip()]
    tags = [(tags[i] if i < len(tags) else f"Phase {i + 1}").upper() for i in range(n)]
    col = fx.color("color", "#baff72")
    st = fx.state
    CW, CH = 600, 1180 if n > 3 else 900
    x0, y0, k = _place(fx, CW, CH, bias=0.25)
    if k < 0.8 * fx.S:
        # no room beside the face: a wider, shorter path under it
        CW, CH = 1000, 760
        x0, y0, k = _place(fx, CW, CH, key="place_wide", prefer="below")
    if "geo" not in st:
        nodes = []
        for i in range(n):
            fy = 1 - i / max(1, n - 1)
            nodes.append((x0 + (110 if i % 2 == 0 else CW - 110) * k, y0 + (70 + (CH - 200) * fy) * k + 60 * k))
        curve = _smooth(nodes, 24)
        seg = [math.hypot(curve[j + 1][0] - curve[j][0], curve[j + 1][1] - curve[j][1]) for j in range(len(curve) - 1)]
        cum = [0.0]
        for sgl in seg:
            cum.append(cum[-1] + sgl)
        node_f = [cum[min(len(cum) - 1, i * 24)] / max(cum[-1], 1e-6) for i in range(n)]
        cards = []
        for i, s in enumerate(stops):
            ls = _wrap(s, "sans-bold", 34 * k, 330 * k, 2)
            cards.append(ls)
        st["geo"] = (nodes, curve, node_f, cards)
    nodes, curve, node_f, cards = st["geo"]
    vis = fx.outro(0.35)
    a = fx.intro(0.4)
    L, G = fx.layer(), fx.layer()
    d, g = ImageDraw.Draw(L), ImageDraw.Draw(G)
    _dashed(d, curve, D._rgba((255, 255, 255, 110), vis * a), 6 * k, 14 * k, 12 * k)
    p = ease_in_out((fx.t - 0.3) / max(0.8, fx.dur - 1.3))
    if p > 0:
        drawn = _cut(curve, p)
        g.line(drawn, fill=col + (int(255 * vis),), width=int(16 * k), joint="curve")
        d.line(drawn, fill=D._rgba(col, vis), width=int(9 * k), joint="curve")
        hx, hy = drawn[-1]
        if p < 1:
            d.ellipse((hx - 12 * k, hy - 12 * k, hx + 12 * k, hy + 12 * k), fill=D._rgba(WHITE, vis))
    for i, (nx, ny) in enumerate(nodes):
        reached = p >= node_f[i] - 1e-3
        q = clamp((p - node_f[i] + 0.06) / 0.08)
        reached = q > 0
        if i == 0:
            q = clamp((fx.t - 0.3) / 0.35)
        rr = 16 * k
        d.ellipse((nx - rr, ny - rr, nx + rr, ny + rr), fill=D._rgba(INK, vis * a), outline=D._rgba(col if reached else (255, 255, 255, 140), vis * a), width=int(5 * k))
        if q <= 0:
            continue
        e = ease_back(q, 1.8)
        last = i == n - 1 and n > 1
        if last:
            # finish flag
            fh = 70 * k * e
            d.line([(nx, ny), (nx, ny - fh * 1.4)], fill=D._rgba(WHITE, vis), width=int(5 * k))
            d.polygon([(nx, ny - fh * 1.4), (nx + fh * 0.9, ny - fh * 1.15), (nx, ny - fh * 0.9)], fill=D._rgba(col, vis))
        else:
            D.icon(L, "pin", (nx, ny - 40 * k * e), 58 * k * e, col, vis)
            D.ImageDraw.Draw(L).ellipse((nx - 7 * k, ny - 48 * k * e, nx + 7 * k, ny - 34 * k * e), fill=D._rgba(INK, vis))
        # label card toward the middle of the column
        ls = cards[i]
        ch = (58 + 42 * len(ls) + 18) * k
        cw = max(D.text_size(l, "sans-bold", 34 * k)[0] for l in ls)
        cw = max(cw, D.text_size(tags[i], "mono", 24 * k)[0]) + 56 * k
        left_node = nx < x0 + CW * k / 2
        cxl = nx + 46 * k if left_node else nx - 46 * k - cw
        cyl = ny - ch - 34 * k
        cyl = max(fx.H * 0.04, cyl)
        dx = (1 - ease_out(q)) * (-30 if left_node else 30) * k
        box = (cxl + dx, cyl, cxl + dx + cw, cyl + ch)
        op = vis * min(1, q * 2)
        D.rounded(L, box, 24 * k, (17, 17, 28, 235), col if (i == n - 1) else (255, 255, 255, 60), 2.5 * k, op, shadow=12 * k)
        D.text(L, tags[i], (box[0] + 28 * k, box[1] + 36 * k), 24 * k, "mono", col, "lm", opacity=op)
        for j, l in enumerate(ls):
            D.text(L, l, (box[0] + 28 * k, box[1] + (78 + 42 * j) * k), 34 * k, "sans-bold", WHITE, "lm", opacity=op)
    fx.over(_glow_under(L, G, 12 * k, 1))


# --------------------------------------------------------------------------
# 060 Comparison Table
# --------------------------------------------------------------------------

@effect("comparison-table", 60, "Comparison Table", text="Free|Pro|Elite",
        opts={"rows": "rows as Label:1,0,1 joined with ; (1 = check, 0 = cross, other text shown as is)",
              "best": "column number to highlight (default 2)", "tag": "badge over the highlighted column (default Popular)",
              "color": "highlight colour"})
def comparison_table(fx):
    """A pricing or feature table with check marks"""
    cols_ = fx.lines("Free|Pro|Elite")[:4]
    nc = len(cols_)
    spec = str(fx.opt("rows", "AI prompt library:1,1,1;Reel templates:0,1,1;Weekly live calls:0,1,1;1:1 mentoring:0,0,1"))
    rows = []
    for r in spec.split(";"):
        if ":" not in r:
            continue
        lab, vals = r.rsplit(":", 1)
        vs = [v.strip() for v in vals.split(",")]
        rows.append((lab.strip(), (vs + ["0"] * nc)[:nc]))
    rows = rows[:6]
    best = int(clamp(fx.opt("best", 2, int), 1, nc)) - 1
    tag = str(fx.opt("tag", "Popular"))
    col = fx.color("color", "#baff72")
    COLW = 170 if nc <= 3 else 140
    HEAD, RH = 120, 94
    CW = 980
    LABW = CW - nc * COLW - 30
    CH = HEAD + len(rows) * RH + 26 + 50
    x0, y0, k = _place(fx, CW, CH, prefer="below")
    y0 += 50 * k  # room for the badge above the table
    vis = fx.outro(0.3)
    a = fx.intro(0.4)
    L, G = fx.layer(), fx.layer()
    th = (CH - 50) * k
    D.rounded(L, (x0, y0, x0 + CW * k, y0 + th), 34 * k, (17, 17, 28, 225), (255, 255, 255, 40), 2 * k, vis * a, shadow=20 * k)
    # highlighted column
    hx0 = x0 + (LABW + best * COLW) * k
    hp = ease_back(clamp((fx.t - 0.25) / 0.45), 1.4)
    if hp > 0:
        hb = (hx0 + 6 * k, y0 - 26 * k * hp, hx0 + (COLW - 6) * k, y0 + th + 14 * k * hp)
        _ov(L, D.rounded, hb, 26 * k, col + (34,), col, 3 * k, vis * min(1, hp))
        ImageDraw.Draw(G).rounded_rectangle(hb, radius=26 * k, outline=col + (int(220 * vis),), width=int(8 * k))
        if tag:
            D.pill(L, tag.upper(), ((hb[0] + hb[2]) / 2, hb[1] - 4 * k), 22 * k, col, INK, "sans-black", opacity=vis * min(1, hp))
            D.icon(L, "star", ((hb[0] + hb[2]) / 2, hb[1] - 52 * k), 40 * k * hp, (255, 209, 102), vis)
    # header
    D.text(L, "Features", (x0 + 40 * k, y0 + HEAD * k / 2), 30 * k, "mono", MUTED, "lm", opacity=vis * a)
    for c, name in enumerate(cols_):
        cx = x0 + (LABW + c * COLW + COLW / 2) * k
        D.text(L, name, (cx, y0 + HEAD * k / 2), 40 * k, "black", col if c == best else WHITE, opacity=vis * a, max_w=(COLW - 20) * k)
    seps = Image.new("RGBA", L.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(seps)
    for r, (lab, vs) in enumerate(rows):
        p = fx.stagger(r, 0.22, 0.4, 0.45)
        if p <= 0:
            continue
        ry = y0 + (HEAD + r * RH + RH / 2) * k
        d.line([(x0 + 30 * k, ry - RH * k / 2), (x0 + (CW - 30) * k, ry - RH * k / 2)], fill=D._rgba((255, 255, 255, 30), vis), width=max(1, int(2 * k)))
        D.text(L, lab, (x0 + 40 * k - (1 - ease_out(p)) * 30 * k, ry), 34 * k, "sans-bold", WHITE, "lm", opacity=vis * p, max_w=(LABW - 60) * k)
        for c, v in enumerate(vs):
            cp = clamp((fx.t - 0.45 - r * 0.22 - 0.1 - c * 0.08) / 0.3)
            if cp <= 0:
                continue
            cx = x0 + (LABW + c * COLW + COLW / 2) * k
            e = ease_back(cp, 2.2)
            if v == "1":
                D.badge(L, (cx, ry), 50 * k * e, col if c == best else (255, 255, 255, 235), "check", INK, vis)
            elif v == "0":
                D.icon(L, "cross", (cx, ry), 34 * k * e, (120, 120, 140), vis, 5 * k)
            else:
                D.text(L, v, (cx, ry), 32 * k * e, "sans-bold", col if c == best else WHITE, opacity=vis * min(1, cp * 2), max_w=(COLW - 20) * k)
    L.alpha_composite(seps)
    fx.over(_glow_under(L, G, 12 * k, 1))
