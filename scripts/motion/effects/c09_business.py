"""081-090 Business and marketing."""
import math
import re

from .. import draw as D
from ..core import blend, clamp, ease_back, ease_in, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


@effect("salary-ladder", 81, "Salary Ladder", text="₹20,000|₹50,000|₹1,00,000",
        opts={"at": "video seconds for each step, joined with | (default: evenly spaced)", "color": "top step colour"})
def salary_ladder(fx):
    """Three salary cards climb like steps."""
    vals = fx.lines("₹20,000|₹50,000|₹1,00,000")[:4]
    col = fx.color("color", "#baff72")
    n = len(vals)
    times = [float(x) - fx.start for x in str(fx.opt("at", "")).split("|") if x.strip()] if fx.opt("at") else []
    if len(times) < n:
        times = [k * min(0.55, fx.dur / (n + 1)) for k in range(n)]
    vis = fx.outro(0.3)
    L = fx.layer()
    S = fx.S
    w, h = 520 * S, 112 * S
    base_y = min(fx.H * 0.82, D.below_face(fx, 1.3) + (n - 1) * 70 * S)
    x0 = fx.W / 2 - w / 2 - (n - 1) * 30 * S
    for k, v in enumerate(vals):
        p = ease_back((fx.t - times[k]) / 0.38, 1.4)
        if p <= 0:
            continue
        top = k == n - 1
        x = x0 + k * 60 * S - (1 - p) * 700 * S
        y = base_y - k * (h + 22 * S)
        fill = col if top else (17, 17, 28, 235)
        fg = (17, 17, 28) if top else (255, 255, 255)
        D.rounded(L, (x, y - h / 2, x + w, y + h / 2), 26 * S, fill, None if top else (255, 255, 255, 46), 2 * S, vis, shadow=18 * S)
        D.text(L, f"0{k + 1}", (x + 54 * S, y), 28 * S, "mono", (17, 17, 28) if top else col, opacity=vis)
        D.text(L, v, (x + w / 2 + 40 * S, y + 2 * S), 62 * S, "sans-black", fg, opacity=vis, max_w=w - 150 * S)
    if n and fx.t > times[-1] + 0.2:
        a = ease_out((fx.t - times[-1] - 0.2) / 0.4)
        top_y = base_y - (n - 1) * (h + 22 * S)
        D.icon(L, "up", (x0 + (n - 1) * 60 * S + w + 10 * S, top_y - h * 0.7), 110 * S, col, a * vis)
    fx.over(L)


# --------------------------------------------------------------------------
# Shared helpers for 082-090 (kept local to this file)
# --------------------------------------------------------------------------

INK = (17, 17, 28)
WHITE = (255, 255, 255)
GREY = (196, 198, 212)
RED = (255, 84, 96)


def _fit_below(fx, w, h, gap=46, bottom=0.86):
    """Centre (cx, cy) and shrink factor k for a w x h box under the face, above the subtitle zone."""
    x, y, fw, fh = fx.face
    top = y + fh + gap * fx.S
    avail = fx.H * bottom - top
    k = clamp(avail / max(h, 1), 0.55, 1.0)
    k = min(k, (fx.W - 40 * fx.S) / max(w, 1))
    cy = top + max(h * k / 2, avail / 2)
    cy = min(cy, fx.H * bottom - h * k / 2)
    cx = clamp(fx.W / 2, w * k / 2 + 20 * fx.S, fx.W - w * k / 2 - 20 * fx.S)
    return cx, cy, k


def _mix(a, b, t):
    """Blend two RGB colours (t=0 -> a, t=1 -> b). Use on opaque cards instead of alpha,
    because PIL drawing replaces pixels instead of blending them."""
    t = clamp(t)
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _over(fx, L, opacity=1.0):
    """fx.over, but blended only inside the drawn area (much faster than a full-frame blend)."""
    bb = L.getbbox()
    if not bb or opacity <= 0.003:
        return
    x0, y0, x1, y1 = bb
    if not fx.frame.flags.writeable:
        fx.frame = fx.frame.copy()
    fx.frame[y0:y1, x0:x1] = blend(fx.frame[y0:y1, x0:x1], L.crop(bb), opacity)


def _blur(L, r):
    """Gaussian blur of a frame-sized layer, done only around what was drawn."""
    bb = L.getbbox()
    if not bb:
        return L
    pad = int(r * 3) + 2
    x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
    x1, y1 = min(L.width, bb[2] + pad), min(L.height, bb[3] + pad)
    out = D.Image.new("RGBA", L.size, (0, 0, 0, 0))
    out.paste(L.crop((x0, y0, x1, y1)).filter(D.ImageFilter.GaussianBlur(r)), (x0, y0))
    return out


def _glow(L, r, s=1.0):
    """D.glow, but blurred only around what was drawn (much faster on big frames)."""
    bb = L.getbbox()
    if not bb:
        return L
    pad = int(r * 3) + 2
    x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
    x1, y1 = min(L.width, bb[2] + pad), min(L.height, bb[3] + pad)
    g = D.glow(L.crop((x0, y0, x1, y1)), r, s)
    out = D.Image.new("RGBA", L.size, (0, 0, 0, 0))
    out.paste(g, (x0, y0))
    return out


def _count(tpl, p):
    """'₹50,000' at p=0.5 -> '₹25,000'; keeps prefix, suffix, decimals and comma style."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(tpl))
    if not m:
        return str(tpl)
    num = m.group(0)
    pre, suf = tpl[:m.start()], tpl[m.end():]
    v = float(num.replace(",", "")) * clamp(p)
    if "." in num:
        s = f"{v:.{len(num.split('.')[1])}f}"
    elif "," in num:
        groups = num.split(",")
        s = D.money(v, "", indian=any(len(g) == 2 for g in groups[1:-1]) or len(groups[0]) == 2 and len(groups) > 2)
    else:
        s = str(int(round(v)))
    return pre + s + suf


def _wrap(s, kind, size, max_w):
    words, lines, cur = str(s).split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cur and D.text_size(t, kind, size)[0] > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines or [""]


def _circle(L, c, r, fill=None, outline=None, width=0, opacity=1.0):
    if r <= 0.5:
        return
    D.ImageDraw.Draw(L).ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r),
                                fill=D._rgba(fill, opacity) if fill is not None else None,
                                outline=D._rgba(outline, opacity) if outline is not None else None, width=int(width))


def _catmull(pts, n=20):
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[a] + (-p0[a] + p2[a]) * t + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2
                                    + (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t3) for a in (0, 1)))
    out.append(tuple(pts[-1]))
    return out


def _cumlen(pts):
    c = [0.0]
    for a, b in zip(pts, pts[1:]):
        c.append(c[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return c


def _gear(L, c, r, ang, fill, hole, opacity=1.0, teeth=8):
    pts = []
    n = teeth * 4
    for i in range(n):
        a = ang + i * 2 * math.pi / n
        rr = r if i % 4 in (0, 1) else r * 0.76
        pts.append((c[0] + rr * math.cos(a), c[1] + rr * math.sin(a)))
    d = D.ImageDraw.Draw(L)
    d.polygon(pts, fill=D._rgba(fill, opacity))
    _circle(L, c, r * 0.34, hole, opacity=opacity)


def _arrow_head(L, tip, ang, size, col, opacity=1.0):
    a1, a2 = ang + math.pi * 0.82, ang - math.pi * 0.82
    D.ImageDraw.Draw(L).polygon([tip, (tip[0] + size * math.cos(a1), tip[1] + size * math.sin(a1)),
                                 (tip[0] + size * math.cos(a2), tip[1] + size * math.sin(a2))], fill=D._rgba(col, opacity))


# --------------------------------------------------------------------------
# 082 Ad Spend Simulator
# --------------------------------------------------------------------------

@effect("ad-spend-simulator", 82, "Ad Spend Simulator", text="₹50,000|3.8%|₹6.20",
        opts={"labels": "row names joined with | (default Budget|CTR|CPC)", "title": "dashboard title",
              "color": "accent colour"})
def ad_spend_simulator(fx):
    """An ad dashboard shows budget, CTR and CPC."""
    vals = fx.lines("₹50,000|3.8%|₹6.20")[:4]
    labels = [x.strip() for x in str(fx.opt("labels", "Budget|CTR|CPC|ROAS")).split("|")]
    labels += ["Metric"] * (len(vals) - len(labels))
    title = fx.opt("title", "Meta Ads Manager")
    col = fx.color("color", "#baff72")
    fills = [0.84, 0.62, 0.36, 0.7]
    n = len(vals)
    cw, rh = 820, 118
    ch = 40 + 120 + n * rh + 150
    cx, cy, k = _fit_below(fx, cw * fx.S, ch * fx.S)
    u = fx.S * k
    a = fx.intro(0.45)
    vis = fx.outro(0.35)
    gop = a * vis
    op = 1.0
    cy += (1 - a) * 90 * u
    L = fx.layer()
    x0, y0, x1, y1 = cx - cw / 2 * u, cy - ch / 2 * u, cx + cw / 2 * u, cy + ch / 2 * u
    D.rounded(L, (x0, y0, x1, y1), 40 * u, (17, 17, 28, 240), _mix(INK, WHITE, 0.2), 2 * u, op, shadow=26 * u)
    # header
    hy = y0 + 40 * u + 50 * u
    D.rounded(L, (x0 + 36 * u, hy - 42 * u, x0 + 160 * u, hy + 42 * u), 18 * u, col, None, 0, op)
    D.icon(L, "play", (x0 + 98 * u, hy), 46 * u, INK, op)
    D.text(L, "AD", (x0 + 52 * u, hy - 26 * u), 20 * u, "sans-black", INK, "lm", opacity=op)
    D.text(L, title, (x0 + 186 * u, hy - 16 * u), 38 * u, "sans-bold", WHITE, "lm", opacity=op, max_w=430 * u)
    D.text(L, "Campaign · Reels", (x0 + 186 * u, hy + 26 * u), 28 * u, "sans", GREY, "lm", opacity=op)
    blink = 0.45 + 0.55 * (0.5 + 0.5 * math.cos(fx.t * 6))
    pb = D.pill(L, "LIVE", (x1 - 40 * u, hy), 26 * u, _mix(INK, RED, 0.28), (255, 130, 140), "sans-black", 20 * u, op, anchor="rm")
    _circle(L, (pb[0] - 18 * u, hy), 9 * u, _mix(INK, RED, blink))
    D.ImageDraw.Draw(L).line((x0 + 36 * u, y0 + 172 * u, x1 - 36 * u, y0 + 172 * u), fill=_mix(INK, WHITE, 0.14), width=max(1, int(2 * u)))
    # rows
    for i, (lab, v) in enumerate(zip(labels, vals)):
        ry = y0 + 175 * u + rh * u * i + 46 * u
        pk = ease_out((fx.t - 0.35 - 0.18 * i) / 1.2)
        rk = fx.stagger(i, 0.12, 0.35, 0.2)
        D.text(L, lab.upper(), (x0 + 40 * u, ry), 28 * u, "sans-bold", _mix(INK, GREY, rk), "lm", spacing=int(2 * u))
        D.text(L, _count(v, pk), (x1 - 40 * u, ry + 2 * u), 50 * u, "sans-black", _mix(INK, WHITE, rk), "rm")
        ty = ry + 44 * u
        D.rounded(L, (x0 + 40 * u, ty - 6 * u, x1 - 40 * u, ty + 6 * u), 6 * u, _mix(INK, WHITE, 0.14 * rk), None, 0)
        fw = (x1 - x0 - 80 * u) * fills[i % 4] * pk
        D.rounded(L, (x0 + 40 * u, ty - 6 * u, x0 + 40 * u + fw, ty + 6 * u), 6 * u, _mix(INK, col, rk), None, 0)
        _circle(L, (x0 + 40 * u + fw, ty), 15 * u, _mix(INK, WHITE, rk), _mix(INK, col, rk), 4 * u)
    # sparkline
    sy0 = y1 - 140 * u
    sp = ease_in_out((fx.t - 0.6) / 1.3)
    D.text(L, "CLICKS", (x0 + 40 * u, sy0 + 10 * u), 24 * u, "sans-bold", GREY, "lm", opacity=op, spacing=int(2 * u))
    D.text(L, _count("+218%", sp), (x1 - 40 * u, sy0 + 10 * u), 32 * u, "sans-black", col, "rm", opacity=op)
    ys = [0.15, 0.22, 0.18, 0.35, 0.3, 0.45, 0.42, 0.6, 0.55, 0.78, 0.74, 0.95]
    pts = [(x0 + 40 * u + (x1 - x0 - 80 * u) * j / (len(ys) - 1), y1 - 32 * u - 70 * u * v) for j, v in enumerate(ys)]
    if sp > 0:
        cut = x0 + 40 * u + (x1 - x0 - 80 * u) * sp
        poly = [p for p in pts if p[0] <= cut]
        j = len(poly)
        if j < len(pts):
            pa, pb2 = pts[j - 1], pts[j]
            f = (cut - pa[0]) / max(1e-6, pb2[0] - pa[0])
            poly.append((cut, pa[1] + (pb2[1] - pa[1]) * f))
        if len(poly) >= 2:
            D.ImageDraw.Draw(L).polygon(poly + [(poly[-1][0], y1 - 30 * u), (poly[0][0], y1 - 30 * u)], fill=_mix(INK, col, 0.2))
            D.polyline(L, poly, col, 6 * u, 1.0, op)
            _circle(L, poly[-1], 11 * u, WHITE, opacity=op)
    _over(fx, _glow(L, 10 * u, 0.35), gop)


# --------------------------------------------------------------------------
# 083 ROI Calculator
# --------------------------------------------------------------------------

@effect("roi-calculator", 83, "ROI Calculator", text="₹1,00,000|₹4,20,000",
        opts={"label": "screen label (default ROI)", "color": "accent colour"})
def roi_calculator(fx):
    """A calculator card works out return on investment."""
    lines = fx.lines("₹1,00,000|₹4,20,000")
    inv_s = lines[0]
    ret_s = lines[1] if len(lines) > 1 else "₹4,20,000"
    inv = D.parse_number(inv_s, 100000) or 1
    ret = D.parse_number(ret_s, 420000)
    roi = (ret - inv) / inv * 100
    col = fx.color("color", "#baff72")
    label = fx.opt("label", "ROI")
    ts = clamp(fx.dur / 4.0, 0.55, 1.0)
    cw, ch = 600, 840
    cx, cy, k = _fit_below(fx, cw * fx.S, ch * fx.S)
    u = fx.S * k
    a = ease_back(fx.t / 0.5, 1.2)
    vis = fx.outro(0.35)
    gop = clamp(fx.t / 0.25) * vis
    op = 1.0
    sc = 0.85 + 0.15 * a
    P = lambda x, y: (cx + x * u * sc, cy + y * u * sc + (1 - clamp(a)) * 60 * u)  # noqa: E731
    v = u * sc
    L = fx.layer()
    x0, y0 = P(-cw / 2, -ch / 2)
    x1, y1 = P(cw / 2, ch / 2)
    D.rounded(L, (x0, y0, x1, y1), 50 * v, (17, 17, 28, 244), _mix(INK, col, 0.45), 3 * v, op, shadow=28 * v)
    # screen
    s0, s1 = P(-262, -382), P(262, -150)
    D.rounded(L, (s0[0], s0[1], s1[0], s1[1]), 28 * v, (30, 44, 26), _mix((30, 44, 26), col, 0.3), 2 * v, op)
    D.text(L, label, (s0[0] + 26 * v, s0[1] + 38 * v), 30 * v, "mono", col, "lm", opacity=op)
    pc = ease_out((fx.t - 1.5 * ts) / 1.1)
    big = f"{int(round(roi * pc))}%" if pc > 0 else "0%"
    D.text(L, big, (s1[0] - 26 * v, s1[1] - 82 * v), 118 * v, "sans-black", col, "rm", opacity=op,
           max_w=470 * v)
    D.text(L, "RETURN ON INVESTMENT", (s1[0] - 26 * v, s0[1] + 38 * v), 22 * v, "sans-bold", _mix((30, 44, 26), (190, 230, 170), clamp((fx.t - 1.1 * ts) / 0.3)), "rm", spacing=int(2 * v))
    # rows
    for i, (lab, val) in enumerate((("Invested", inv_s), ("Returned", ret_s))):
        rk = ease_out((fx.t - (0.35 + 0.3 * i) * ts) / 0.35)
        ry = P(0, -100 + 62 * i)[1]
        D.text(L, lab, (s0[0] + 6 * v - (1 - rk) * 30 * v, ry), 32 * v, "sans", _mix(INK, GREY, rk), "lm")
        D.text(L, val, (s1[0] - 6 * v, ry), 40 * v, "sans-black", _mix(INK, WHITE, rk), "rm")
    # keypad
    keys = ["7", "8", "9", "÷", "4", "5", "6", "×", "1", "2", "3", "−", "C", "0", "=", "+"]
    seq = [12, 8, 13, 13, 15, 2, 13, 13, 3, 8, 13, 13, 14]
    press_t0, press_gap = 0.4 * ts, 0.085 * ts
    j = int((fx.t - press_t0) / press_gap)
    pressed = seq[j] if 0 <= j < len(seq) else (14 if 0 <= fx.t - 1.5 * ts < 0.25 else -1)
    kw, kh, gx, gy = 112, 82, 18, 18
    for idx, kname in enumerate(keys):
        r, c = divmod(idx, 4)
        kx = -262 + c * (kw + gx)
        ky = -2 + r * (kh + gy)
        pk = fx.stagger(idx, 0.025, 0.3, 0.15)
        if pk <= 0:
            continue
        down = idx == pressed
        q0, q1 = P(kx, ky + (4 if down else 0)), P(kx + kw, ky + kh + (4 if down else 0))
        op_ = idx % 4 == 3
        if kname == "=":
            fill, fg = col, INK
        elif op_:
            fill, fg = _mix(INK, col, 0.22), col
        else:
            fill, fg = _mix(INK, WHITE, 0.1), WHITE
        if down:
            fill, fg = WHITE, INK
        D.rounded(L, (q0[0], q0[1], q1[0], q1[1]), 20 * v, _mix(INK, fill, pk), None, 0)
        D.text(L, kname, ((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2 + 2 * v), 40 * v, "sans-bold", _mix(INK, fg, pk))
    # result badge once the number lands
    if pc > 0.9:
        ra = ease_back((pc - 0.9) / 0.1, 2)
        D.pill(L, f"{ret / inv:.1f}x RETURN", P(0, -ch / 2 - 46), 32 * v * clamp(ra, 0.01, 1.2), col, INK, "sans-black")
    _over(fx, _glow(L, 12 * v, 0.4), gop)


# --------------------------------------------------------------------------
# 084 Customer Journey
# --------------------------------------------------------------------------

@effect("customer-journey", 84, "Customer Journey", text="Search|Discover|Add to cart|Buy",
        opts={"icons": "icon per stop joined with | (search, play, cart, heart, check, star, chat...)", "color": "path colour"})
def customer_journey(fx):
    """A winding path maps the steps from seeing to buying."""
    stops = fx.lines("Search|Discover|Add to cart|Buy")[:5]
    icons = [x.strip() for x in str(fx.opt("icons", "search|play|cart|heart|check")).split("|")]
    col = fx.color("color", "#baff72")
    n = len(stops)
    bw, bh = 960, 760
    cx, cy, k = _fit_below(fx, bw * fx.S, bh * fx.S)
    u = fx.S * k
    vis = fx.outro(0.35)
    op = clamp(fx.t / 0.3) * vis
    ys = [lerp(270, -250, j / max(1, n - 1)) for j in range(n)]
    xs = [(-200 if j % 2 == 0 else 200) for j in range(n)]
    ctrl = [(-470, 350)] + list(zip(xs, ys))
    key = ("cj", n, round(u, 4), round(cx), round(cy))
    if fx.state.get("key") != key:
        pts = [(cx + x * u, cy + y * u) for x, y in _catmull(ctrl, 22)]
        cum = _cumlen(pts)
        fx.state.update(key=key, pts=pts, cum=cum, stop_d=[cum[22 * (j + 1)] for j in range(n)])
    pts, cum, stop_d = fx.state["pts"], fx.state["cum"], fx.state["stop_d"]
    total = cum[-1]
    pr = ease_in_out((fx.t - 0.15) / max(1.0, min(2.4, fx.dur * 0.55)))
    dist = total * pr
    m = 1
    while m < len(pts) and cum[m] <= dist:
        m += 1
    drawn = pts[:m]
    if m < len(pts) and m > 0:
        a_, b_ = pts[m - 1], pts[m]
        f = (dist - cum[m - 1]) / max(1e-6, cum[m] - cum[m - 1])
        drawn = drawn + [(a_[0] + (b_[0] - a_[0]) * f, a_[1] + (b_[1] - a_[1]) * f)]
    G = fx.layer()
    L = fx.layer()
    if len(drawn) >= 2:
        D.ImageDraw.Draw(G).line(drawn, fill=D._rgba(col, op * 0.9), width=int(64 * u), joint="curve")
        d = D.ImageDraw.Draw(L)
        d.line(drawn, fill=D._rgba((22, 22, 36), op), width=int(52 * u), joint="curve")
        acc = 0.0
        dash = 26 * u
        for a_, b_ in zip(drawn, drawn[1:]):
            seg = math.hypot(b_[0] - a_[0], b_[1] - a_[1])
            if int(acc / dash) % 2 == 0:
                d.line((a_, b_), fill=D._rgba((255, 255, 255, 210), op), width=max(2, int(5 * u)))
            acc += seg
        _circle(L, drawn[-1], 14 * u, WHITE, opacity=op * clamp(pr * 12) * (1 - clamp((pr - 0.97) / 0.03)))
    for j, (lab, sd) in enumerate(zip(stops, stop_d)):
        pk = ease_back((dist - sd + 30 * u) / (160 * u), 2.0) if total else 0
        if pk <= 0:
            continue
        sx, sy = cx + xs[j] * u, cy + ys[j] * u
        last = j == n - 1
        R = (50 if last else 42) * u * pk
        hx, hy = sx, sy - 78 * u * pk
        d = D.ImageDraw.Draw(L)
        d.polygon([(hx - R * 0.78, hy + R * 0.6), (hx + R * 0.78, hy + R * 0.6), (sx, sy - 6 * u)], fill=D._rgba(col if last else WHITE, op))
        _circle(L, (hx, hy), R, col if last else WHITE, opacity=op)
        _circle(L, (hx, hy), R * 0.78, INK if last else col, opacity=op)
        D.icon(L, icons[j % len(icons)], (hx, hy), R * 0.95, col if last else INK, op)
        # label to the outside of the bend
        side = 1 if xs[j] < 0 else -1
        lx = hx - side * (R + 22 * u)
        tk = clamp(pk)
        D.pill(L, lab, (lx, hy), 34 * u, col if last else (17, 17, 28, 235), INK if last else WHITE, "sans-bold",
               opacity=op * tk, anchor="rm" if side > 0 else "lm", outline=None if last else (255, 255, 255, 60), shadow=int(12 * u))
    G = _blur(G, 14 * u)
    G.alpha_composite(_glow(L, 8 * u, 0.4))
    _over(fx, G)


# --------------------------------------------------------------------------
# 085 Automation Flow
# --------------------------------------------------------------------------

@effect("automation-flow", 85, "Automation Flow", text="New lead|Send email|Update CRM|Book call",
        opts={"icons": "icon per step joined with | (default bolt|mail|chart|check)", "color": "accent colour"})
def automation_flow(fx):
    """Connected app icons show an automated workflow."""
    steps = fx.lines("New lead|Send email|Update CRM|Book call")[:6]
    icons = [x.strip() for x in str(fx.opt("icons", "bolt|mail|chart|check|chat|cart")).split("|")]
    col = fx.color("color", "#baff72")
    n = len(steps)
    rx, ry = 320, 235
    bw, bh = 2 * rx + 300, 2 * ry + 230
    cx, cy, k = _fit_below(fx, bw * fx.S, bh * fx.S)
    cy -= 10 * fx.S * k
    u = fx.S * k
    vis = fx.outro(0.35)
    L = fx.layer()
    angs = [math.pi + j * 2 * math.pi / n for j in range(n)]
    node = [(cx + rx * u * math.cos(a), cy + ry * u * math.sin(a)) for a in angs]
    build = 0.35 + 0.3 * n
    # connectors
    for j in range(n):
        a0, a1 = angs[j] + 0.36, angs[j] + 2 * math.pi / n - 0.36
        pk = ease_in_out((fx.t - 0.35 - 0.3 * j) / 0.4)
        if pk <= 0:
            continue
        pts = [(cx + rx * u * math.cos(lerp(a0, a1, s / 24)), cy + ry * u * math.sin(lerp(a0, a1, s / 24))) for s in range(25)]
        D.polyline(L, pts, (255, 255, 255, 70), 6 * u, 1.0, vis)
        end = D.polyline(L, pts, col, 6 * u, pk, vis)
        if pk > 0.95:
            p2, p1 = pts[-1], pts[-3]
            _arrow_head(L, (p2[0] + (p2[0] - p1[0]) * 0.6, p2[1] + (p2[1] - p1[1]) * 0.6), math.atan2(p2[1] - p1[1], p2[0] - p1[0]), 26 * u, col, vis)
        elif end:
            _circle(L, end, 9 * u, WHITE, opacity=vis)
    # travelling pulse once built
    active = -1
    if fx.t > build:
        lap = 0.6 * n
        q = ((fx.t - build) % lap) / lap
        a = angs[0] + q * 2 * math.pi
        pp = (cx + rx * u * math.cos(a), cy + ry * u * math.sin(a))
        for g in range(6):
            aa = a - g * 0.05
            _circle(L, (cx + rx * u * math.cos(aa), cy + ry * u * math.sin(aa)), (13 - g * 1.6) * u, col, opacity=vis * (1 - g / 6))
        _circle(L, pp, 8 * u, WHITE, opacity=vis)
        f = q * n
        if f % 1 < 0.28:
            active = int(f) % n
    # centre gear
    gp = ease_back(fx.t / 0.45)
    if gp > 0:
        _circle(L, (cx, cy), 92 * u * gp, (17, 17, 28, 235), col, 3 * u, vis)
        _gear(L, (cx, cy), 62 * u * gp, fx.t * 1.4, col, INK, vis)
        D.text(L, "AUTO", (cx, cy + 124 * u), 26 * u, "sans-black", col, opacity=vis * clamp(gp), spacing=int(4 * u))
    # nodes
    for j, (lab, (nx, ny)) in enumerate(zip(steps, node)):
        pk = ease_back((fx.t - 0.15 - 0.3 * j) / 0.4, 1.8)
        if pk <= 0:
            continue
        hs = 66 * u * pk
        on = j == active
        D.rounded(L, (nx - hs, ny - hs, nx + hs, ny + hs), 30 * u * pk, col if on else (17, 17, 28, 240),
                  col, 4 * u, vis, shadow=int(14 * u))
        D.icon(L, icons[j % len(icons)], (nx, ny), 64 * u * pk, INK if on else col, vis)
        tk = clamp(pk)
        ly = ny - hs - 40 * u if j == 0 and n % 2 == 0 and False else ny + hs + 38 * u
        D.pill(L, lab, (nx, ly), 28 * u, (17, 17, 28, 230), WHITE, "sans-bold", opacity=vis * tk, pad=18 * u)
    _over(fx, _glow(L, 12 * u, 0.55))


# --------------------------------------------------------------------------
# 086 Brand Positioning
# --------------------------------------------------------------------------

@effect("brand-positioning", 86, "Brand Positioning", text="Premium|Trust|Unique|Value",
        opts={"color": "accent colour"})
def brand_positioning(fx):
    """A target with brand values around it."""
    vals = fx.lines("Premium|Trust|Unique|Value")[:4]
    col = fx.color("color", "#baff72")
    bw, bh = 980, 560
    cx, cy, k = _fit_below(fx, bw * fx.S, bh * fx.S)
    u = fx.S * k
    vis = fx.outro(0.35)
    L = fx.layer()
    R0 = 205
    rings = [(R0, (17, 17, 28, 240)), (R0 * 0.78, WHITE), (R0 * 0.56, (17, 17, 28)), (R0 * 0.34, WHITE), (R0 * 0.16, col)]
    for i, (r, c) in enumerate(rings):
        pk = ease_back((fx.t - 0.06 * i) / 0.4, 1.6)
        if pk > 0:
            _circle(L, (cx, cy), r * u * pk, c, col if i == 0 else None, 4 * u if i == 0 else 0, vis)
    # arrow flies in
    t_hit = 0.75
    tip_end = (cx + 8 * u, cy - 6 * u)
    dirx, diry = math.cos(math.radians(-22)), math.sin(math.radians(-22))
    fly = ease_in((fx.t - 0.3) / (t_hit - 0.3))
    if fly > 0:
        back = (1 - fly) * 900 * u
        tip = (tip_end[0] + dirx * back, tip_end[1] + diry * back)
        wob = 0.0
        if fx.t > t_hit:
            wob = math.sin((fx.t - t_hit) * 40) * math.exp(-(fx.t - t_hit) * 5) * 0.12
        ang = math.atan2(diry, dirx) + wob
        tail = (tip[0] + math.cos(ang) * 250 * u, tip[1] + math.sin(ang) * 250 * u)
        d = D.ImageDraw.Draw(L)
        d.line((tip, tail), fill=D._rgba(INK, vis), width=int(20 * u))
        d.line((tip, tail), fill=D._rgba(col, vis), width=int(11 * u))
        if fx.t < t_hit:
            _arrow_head(L, (tip[0] - math.cos(ang) * 22 * u, tip[1] - math.sin(ang) * 22 * u), ang + math.pi, 56 * u, col, vis)
        else:
            _circle(L, tip, 16 * u, INK, col, 4 * u, vis)
        for f in (0, 1):
            bx, by = tail[0] - math.cos(ang) * (34 + 40 * f) * u, tail[1] - math.sin(ang) * (34 + 40 * f) * u
            for s in (1, -1):
                pa = ang + s * 2.5
                d.polygon([(bx, by), (bx + math.cos(ang) * 46 * u, by + math.sin(ang) * 46 * u),
                           (bx + math.cos(ang) * 46 * u + math.cos(pa) * 40 * u, by + math.sin(ang) * 46 * u + math.sin(pa) * 40 * u)],
                          fill=D._rgba(WHITE, vis))
    if fx.t > t_hit:
        q = clamp((fx.t - t_hit) / 0.5)
        _circle(L, tip_end, (40 + 260 * ease_out(q)) * u, None, col, max(1, 8 * u * (1 - q)), vis * (1 - q))
    # values
    pos = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    for j, lab in enumerate(vals):
        pk = ease_back((fx.t - 0.95 - 0.16 * j) / 0.4, 1.7)
        if pk <= 0:
            continue
        sx, sy = pos[j]
        px, py = cx + sx * 330 * u, cy + sy * 175 * u
        ex, ey = cx + sx * R0 * 0.72 * u, cy + sy * R0 * 0.62 * u
        D.dotted_line(L, (ex, ey), (px - sx * 60 * u, py), col, 6 * u, 6 * u, 10 * u, clamp(pk), vis)
        _circle(L, (ex, ey), 9 * u, col, opacity=vis * clamp(pk))
        tw, _ = D.text_size(lab.upper(), "sans-black", 36 * u)
        w = (tw / 2 + 30 * u) * pk
        D.rounded(L, (px - w, py - 34 * u * pk, px + w, py + 34 * u * pk), 34 * u, (17, 17, 28, 240), col, 3 * u, vis, shadow=int(12 * u))
        D.text(L, lab.upper(), (px, py + 2 * u), 36 * u * pk, "sans-black", WHITE, opacity=vis * clamp(pk))
    _over(fx, _glow(L, 12 * u, 0.5))


# --------------------------------------------------------------------------
# 087 Pricing Reveal
# --------------------------------------------------------------------------

@effect("pricing-reveal", 87, "Pricing Reveal", text="₹999",
        opts={"label": "line above the price (default Launch price)", "was": "old price to strike through, e.g. ₹4,999",
              "color": "accent colour"})
def pricing_reveal(fx):
    """A box opens to reveal the price."""
    price = fx.text or "₹999"
    label = fx.opt("label", "Launch price")
    was = fx.opt("was", "")
    col = fx.color("color", "#baff72")
    ts = clamp(fx.dur / 3.5, 0.6, 1.0)
    t_open = 1.0 * ts
    bw, bh = 760, 700
    cx, cy, k = _fit_below(fx, bw * fx.S, bh * fx.S)
    u = fx.S * k
    vis = fx.outro(0.35)
    L = fx.layer()
    base_y = cy + 330 * u
    drop = ease_back(fx.t / 0.45, 1.3)
    shake = 0.0
    if 0.45 * ts < fx.t < t_open:
        s_ = (fx.t - 0.45 * ts) / max(1e-3, t_open - 0.45 * ts)
        shake = math.sin(fx.t * 55) * 8 * u * s_
    by = base_y - (1 - drop) * 260 * u
    fw, fh = 380, 230
    op = clamp(fx.t / 0.2) * vis
    oq = clamp((fx.t - t_open) / 0.6)
    # light rays behind the price
    if oq > 0:
        R = fx.layer()
        d = D.ImageDraw.Draw(R)
        ox, oy = cx, by - fh * u
        rot = fx.t * 0.5
        ln = 560 * u * ease_out(oq * 1.6)
        gold = (255, 214, 110)
        for i in range(18):
            a = rot + i * 2 * math.pi / 18
            if math.sin(a) > 0.1:
                continue
            w_ = 0.05 if i % 2 else 0.085
            d.polygon([(ox, oy), (ox + ln * math.cos(a - w_), oy + ln * math.sin(a - w_)),
                       (ox + ln * math.cos(a + w_), oy + ln * math.sin(a + w_))], fill=D._rgba(gold + (110,), vis))
        _circle(R, (ox, oy), 170 * u * ease_out(oq), (255, 236, 170, 190), opacity=vis)
        _over(fx, _blur(R, 16 * u))
    # price card rises
    if oq > 0:
        rise = spring(oq, 0.4, 2.2)
        py = by - fh * u - 40 * u - 250 * u * rise
        txt_size = D.fit_size(price, "sans-black", 140 * u, 560 * u)
        tw, th = D.text_size(price, "sans-black", txt_size)
        w = tw / 2 + 60 * u
        sc = clamp(0.4 + 0.6 * rise, 0, 1.2)
        D.rounded(L, (cx - w * sc, py - 100 * u * sc, cx + w * sc, py + 100 * u * sc), 36 * u, col, None, 0, vis, shadow=int(24 * u))
        D.text(L, price, (cx, py + 4 * u), txt_size * sc, "sans-black", INK, opacity=vis)
        _circle(L, (cx - w * sc + 34 * u, py - 64 * u * sc), 11 * u * sc, INK, opacity=vis)
        if label:
            D.pill(L, label.upper(), (cx, py - 100 * u * sc - 36 * u), 28 * u, INK, col, "sans-black",
                   opacity=vis * clamp((oq - 0.3) / 0.3))
        if was:
            wq = clamp((oq - 0.45) / 0.3)
            wy = py + 100 * u * sc + 46 * u
            D.text(L, was, (cx, wy), 46 * u, "sans-bold", (230, 230, 236), opacity=vis * wq, stroke=int(4 * u), stroke_fill=INK)
            ww, _ = D.text_size(was, "sans-bold", 46 * u)
            D.ImageDraw.Draw(L).line((cx - ww / 2 - 8 * u, wy, cx - ww / 2 - 8 * u + (ww + 16 * u) * wq, wy),
                                     fill=D._rgba(RED, vis), width=int(6 * u))
    # box body
    bx = cx + shake
    d = D.ImageDraw.Draw(L)
    dep = 46 * u
    d.polygon([(bx + fw / 2 * u - 2 * u, by - fh * u), (bx + fw / 2 * u + dep, by - fh * u - dep * 0.6),
               (bx + fw / 2 * u + dep, by - dep * 0.6), (bx + fw / 2 * u - 2 * u, by)], fill=D._rgba((14, 14, 22), op))
    if oq > 0:
        d.polygon([(bx - fw / 2 * u, by - fh * u), (bx - fw / 2 * u + dep, by - fh * u - dep * 0.6),
                   (bx + fw / 2 * u + dep, by - fh * u - dep * 0.6), (bx + fw / 2 * u, by - fh * u)], fill=D._rgba((255, 226, 150), op))
    D.rounded(L, (bx - fw / 2 * u, by - fh * u, bx + fw / 2 * u, by), 18 * u, (28, 28, 42), _mix(INK, col, 0.5), 3 * u, op, shadow=int(22 * u))
    D.rounded(L, (bx - fw / 2 * u, by - fh * u, bx + fw / 2 * u, by - fh * u + 40 * u), 10 * u, (12, 12, 20, 200), None, 0, op)
    d.rectangle((bx - 30 * u, by - fh * u, bx + 30 * u, by), fill=D._rgba(col, op))
    D.icon(L, "rupee", (bx, by - fh * u * 0.45), 70 * u, INK, op)
    # lid
    lw, lh = 420, 70
    if oq <= 0:
        lx, ly, rot = bx, by - fh * u - lh / 2 * u + 2 * u, shake * 0.3 / u
        hop = abs(math.sin(fx.t * 27)) * 10 * u if fx.t > 0.45 * ts else 0
        ly -= hop
    else:
        e = ease_out(oq * 1.4)
        lx, ly, rot = bx + 300 * u * e, by - fh * u - lh / 2 * u - 360 * u * e + 500 * u * e * e * 0.6, -70 * e
    lid = D.Image.new("RGBA", (int(lw * u) + 4, int(lh * u) + 4), (0, 0, 0, 0))
    D.rounded(lid, (2, 2, lw * u + 2, lh * u + 2), 16 * u, (36, 36, 54), col + (140,), 3 * u)
    D.ImageDraw.Draw(lid).rectangle((lw * u / 2 - 30 * u, 2, lw * u / 2 + 30 * u, lh * u + 2), fill=D._rgba(col))
    lop = op * (1 - clamp((oq - 0.5) / 0.3))
    D.paste(L, lid, (lx, ly), opacity=lop, rotate=rot)
    _over(fx, _glow(L, 12 * u, 0.5))
    # sparkles (own layer so they never punch holes in the price card)
    L = fx.layer()
    if oq > 0:
        rng = D.noise_rng(fx)
        if "sp" not in fx.state:
            fx.state["sp"] = [(rng.uniform(-2.8, -0.35), rng.uniform(0.5, 1.2), rng.uniform(6, 14)) for _ in range(22)]
        for a, sp, r in fx.state["sp"]:
            dd = 420 * u * sp * ease_out(oq)
            D.icon(L, "star", (cx + dd * math.cos(a), by - fh * u + dd * math.sin(a)), r * 3.6 * u * (1 - oq * 0.5),
                   (255, 236, 150), vis * (1 - oq * 0.8))
    _over(fx, L)


# --------------------------------------------------------------------------
# 088 Product Callout
# --------------------------------------------------------------------------

def _headphones(size, col):
    """A clean vector pair of headphones, used when no product image is given."""
    s = int(size)
    im = D.Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = D.ImageDraw.Draw(im)
    w = s * 0.075
    d.arc((s * 0.14, s * 0.08, s * 0.86, s * 0.86), 180, 360, fill=(40, 40, 58, 255), width=int(w * 1.5))
    d.arc((s * 0.14, s * 0.08, s * 0.86, s * 0.86), 195, 345, fill=col + (255,), width=max(2, int(w * 0.35)))
    for x in (0.2, 0.8):
        cx = s * x
        d.rounded_rectangle((cx - s * 0.06, s * 0.42, cx + s * 0.06, s * 0.56), radius=s * 0.03, fill=(60, 60, 80, 255))
        d.ellipse((cx - s * 0.15, s * 0.5, cx + s * 0.15, s * 0.92), fill=(26, 26, 40, 255), outline=col + (255,), width=max(2, int(s * 0.012)))
        d.ellipse((cx - s * 0.085, s * 0.6, cx + s * 0.085, s * 0.82), fill=(48, 48, 66, 255))
    return im


@effect("product-callout", 88, "Product Callout", text="40h battery|Noise cancelling|Fast charge|Studio sound",
        opts={"image": "product PNG/JPG (default: a pair of headphones)", "x": "product centre, 0-1 across",
              "y": "product centre, 0-1 down", "color": "line colour"})
def product_callout(fx):
    """Callout lines label a product's features."""
    feats = fx.lines("40h battery|Noise cancelling|Fast charge|Studio sound")[:5]
    col = fx.color("color", "#baff72")
    S = fx.S
    vis = fx.outro(0.35)
    fx_, fy_, fw, fh = fx.face
    n = len(feats)
    gap = 116 * S
    span = n * gap
    ax = fx.opt("x", None, float)
    ay = fx.opt("y", None, float)
    ax = ax * fx.W if ax is not None else fx.W * 0.27
    ay = ay * fx.H if ay is not None else clamp(max(fy_ + fh + 60 * S + max(span, 380 * S) / 2, fx.H * 0.62), 0,
                                                fx.H * 0.84 - max(span, 380 * S) / 2)
    pr = 160 * S
    if "img" not in fx.state:
        im = None
        path = fx.opt("image", "")
        if path:
            try:
                im = D.Image.open(path).convert("RGBA")
                sc = 2 * pr / max(im.width, im.height)
                im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), D.Image.LANCZOS)
            except Exception:
                im = None
        fx.state["img"] = im or _headphones(2 * pr, col)
    im = fx.state["img"]
    right = ax < fx.W / 2
    side = 1 if right else -1
    # holo platform + product
    pp = ease_out(fx.t / 0.5)
    P = fx.layer()
    d = D.ImageDraw.Draw(P)
    ey = ay + pr * 1.05
    for rw, a in ((1.05, 220), (0.78, 140), (0.5, 90)):
        w = pr * rw * pp
        d.ellipse((ax - w, ey - w * 0.22, ax + w, ey + w * 0.22), outline=D._rgba(col + (a,), vis), width=max(2, int(5 * S)))
    for i in range(14):
        a = fx.t * 1.3 + i * math.pi / 7
        w = pr * 1.05 * pp
        _circle(P, (ax + w * math.cos(a), ey + w * 0.22 * math.sin(a)), 4 * S, WHITE, opacity=vis * (0.35 + 0.65 * (math.sin(a) > 0)))
    beam = D.Image.new("RGBA", P.size, (0, 0, 0, 0))
    D.ImageDraw.Draw(beam).polygon([(ax - pr * pp, ey), (ax + pr * pp, ey), (ax + pr * 0.7 * pp, ay + pr * 0.2), (ax - pr * 0.7 * pp, ay + pr * 0.2)],
                                   fill=D._rgba(col + (40,), vis))
    beam = _blur(beam, 20 * S)
    beam.alpha_composite(P)
    _over(fx, _glow(beam, 10 * S, 0.8))
    L = fx.layer()
    pk = ease_back(fx.t / 0.55, 1.4)
    bob = math.sin(fx.t * 2.2) * 8 * S
    D.paste(L, im, (ax, ay + bob), opacity=vis * clamp(pk * 2), scale=max(0.02, 0.6 + 0.4 * pk))
    # callouts: one column on the open side
    col_x = ax + side * (pr + 70 * S)
    for j, lab in enumerate(feats):
        ly = ay - span / 2 + gap * (j + 0.5)
        hx, hy = ((0.15, -0.78), (0.62, 0.18), (-0.6, 0.3), (0.62, 0.62), (0.0, -0.2))[j % 5]
        dx_ = ax + side * pr * hx
        dy_ = ay + pr * hy + bob
        p_ = fx.stagger(j, 0.2, 0.5, 0.45)
        if p_ <= 0:
            continue
        pulse = 1 + 0.25 * math.sin(fx.t * 6 + j)
        _circle(L, (dx_, dy_), 11 * S * clamp(p_ * 3), WHITE, col, 4 * S, vis)
        _circle(L, (dx_, dy_), 22 * S * pulse, None, col, 2 * S, vis * 0.6 * clamp(p_ * 3))
        elbow = (col_x - side * 30 * S, ly)
        D.polyline(L, [(dx_, dy_), elbow, (col_x, ly)], col, 4 * S, clamp(p_ * 1.6), vis)
        tk = clamp((p_ - 0.45) * 2.2)
        if tk <= 0:
            continue
        fs = 34 * S
        room = (fx.W - 24 * S - col_x) if right else (col_x - 24 * S)
        tw = min(D.text_size(lab, "sans-bold", fs)[0], room - 100 * S)
        bw = (tw + 100 * S) * (0.6 + 0.4 * tk)
        bx0 = col_x if right else col_x - bw
        D.rounded(L, (bx0, ly - 40 * S, bx0 + bw, ly + 40 * S), 40 * S, (17, 17, 28, 240), col, 3 * S, vis * tk, shadow=int(12 * S))
        D.badge(L, (bx0 + 40 * S, ly), 50 * S, col, "check", INK, vis * tk)
        D.text(L, lab, (bx0 + 76 * S, ly + 1 * S), fs, "sans-bold", WHITE, "lm", opacity=vis * tk, max_w=bw - 100 * S)
    _over(fx, _glow(L, 8 * S, 0.35))


# --------------------------------------------------------------------------
# 089 Case Study
# --------------------------------------------------------------------------

@effect("case-study", 89, "Case Study", text="3x more leads|Cost per lead down 42%|ROAS 5.2x in 60 days",
        opts={"title": "header (default CASE STUDY)", "client": "client line", "color": "accent colour"})
def case_study(fx):
    """A case study report card with a results graph."""
    items = fx.lines("3x more leads|Cost per lead down 42%|ROAS 5.2x in 60 days")[:4]
    title = fx.opt("title", "CASE STUDY")
    client = fx.opt("client", "D2C skincare brand · 60 days")
    col = fx.color("color", "#baff72")
    n = len(items)
    cw, ch = 640, 500 + 84 * n
    cx, cy, k = _fit_below(fx, (cw + 60) * fx.S, (ch + 80) * fx.S)
    u = fx.S * k
    vis = fx.outro(0.35)
    a = ease_back(fx.t / 0.5, 1.3)
    sp = D.Image.new("RGBA", (int(cw * u) + 2, int((ch + 50) * u) + 2), (0, 0, 0, 0))
    o = 50 * u  # clip overhang
    D.rounded(sp, (0, o, cw * u, o + ch * u), 34 * u, (250, 250, 246), None, 0)
    # clip
    D.rounded(sp, (cw * u / 2 - 120 * u, 6 * u, cw * u / 2 + 120 * u, o + 46 * u), 20 * u, (40, 40, 56), None, 0)
    D.rounded(sp, (cw * u / 2 - 90 * u, 24 * u, cw * u / 2 + 90 * u, o + 28 * u), 14 * u, (150, 152, 168), None, 0)
    D.rounded(sp, (36 * u, o + 70 * u, cw * u - 36 * u, o + 160 * u), 22 * u, INK, None, 0)
    D.text(sp, title, (cw * u / 2, o + 117 * u), 52 * u, "display", WHITE, max_w=cw * u - 120 * u, spacing=int(3 * u))
    D.text(sp, client, (cw * u / 2, o + 196 * u), 28 * u, "sans", (90, 92, 110), max_w=cw * u - 80 * u)
    # chart
    gx0, gy1, gw, gh = 56 * u, o + 440 * u, cw * u - 112 * u, 200 * u
    D.ImageDraw.Draw(sp).line((gx0, gy1, gx0 + gw, gy1), fill=(200, 200, 210, 255), width=max(1, int(3 * u)))
    hs = [0.22, 0.3, 0.28, 0.45, 0.62, 0.95]
    gp = ease_out((fx.t - 0.45) / 1.0)
    bw = gw / len(hs) * 0.56
    tops = []
    for i, h in enumerate(hs):
        bp = ease_out((fx.t - 0.45 - 0.1 * i) / 0.5)
        x = gx0 + gw / len(hs) * (i + 0.22)
        top = gy1 - gh * h * bp
        tops.append((x + bw / 2, gy1 - gh * h * bp - 18 * u))
        last = i == len(hs) - 1
        if bp > 0:
            D.rounded(sp, (x, top, x + bw, gy1), 8 * u, col if last else INK, INK if last else None, 3 * u if last else 0)
    if gp > 0.3:
        D.polyline(sp, tops, (34, 150, 80), 6 * u, clamp((gp - 0.3) / 0.7))
        if gp > 0.95:
            tx, ty = tops[-1]
            D.icon(sp, "up", (tx + 6 * u, ty - 34 * u), 70 * u, (34, 150, 80))
    # checklist
    for i, it in enumerate(items):
        ip = ease_out((fx.t - 1.1 - 0.3 * i) / 0.35)
        if ip <= 0:
            continue
        y = o + 500 * u + 84 * i * u
        x = 56 * u + (1 - ip) * 40 * u
        D.rounded(sp, (x, y - 26 * u, x + 52 * u, y + 26 * u), 12 * u, INK, None, 0, ip)
        cp = ease_back((fx.t - 1.3 - 0.3 * i) / 0.3, 2)
        if cp > 0:
            D.icon(sp, "check", (x + 26 * u, y), 46 * u * clamp(cp, 0, 1.2), col, ip, width=7 * u)
        D.text(sp, it, (x + 76 * u, y + 1 * u), 36 * u, "sans-bold", INK, "lm", opacity=ip, max_w=cw * u - 190 * u)
    rot = -3 * a + 3
    D.drop_shadow(sp, (0, 0, 0, 0), 0, 0) if False else None
    L = fx.layer()
    sh = D.Image.new("RGBA", sp.size, (0, 0, 0, 0))
    D.drop_shadow(sh, (4, o + 4, cw * u - 4, o + ch * u - 4), 34 * u, 20 * u, 1.0)
    D.paste(L, sh, (cx, cy + (1 - clamp(a)) * 120 * u), opacity=vis * clamp(fx.t / 0.25), scale=0.8 + 0.2 * a, rotate=-2.5 * clamp(a) - rot * 0)
    D.paste(L, sp, (cx, cy + (1 - clamp(a)) * 120 * u), opacity=vis * clamp(fx.t / 0.25), scale=max(0.05, 0.8 + 0.2 * a), rotate=-2.5 * clamp(a))
    _over(fx, L)


# --------------------------------------------------------------------------
# 090 Business Ecosystem
# --------------------------------------------------------------------------

@effect("business-ecosystem", 90, "Business Ecosystem", text="Customers|Sales|Marketing|Data|Operations|Partners",
        opts={"icons": "icon per node joined with | (default user|cart|bolt|chart|gear|heart)", "center": "centre label",
              "color": "accent colour"})
def business_ecosystem(fx):
    """Linked icons show how a business fits together."""
    names = fx.lines("Customers|Sales|Marketing|Data|Operations|Partners")[:8]
    icons = [x.strip() for x in str(fx.opt("icons", "user|cart|bolt|chart|gear|heart|chat|mail")).split("|")]
    center = fx.opt("center", "YOUR BRAND")
    col = fx.color("color", "#baff72")
    n = len(names)
    rx, ry = 340, 250
    bw, bh = 2 * rx + 250, 2 * ry + 200
    cx, cy, k = _fit_below(fx, bw * fx.S, bh * fx.S)
    cy -= 14 * fx.S * k
    u = fx.S * k
    vis = fx.outro(0.35)
    L = fx.layer()
    d = D.ImageDraw.Draw(L)
    rot = fx.t * 0.18
    gp = ease_back(fx.t / 0.5)
    pos = []
    for j in range(n):
        a = -math.pi / 2 + j * 2 * math.pi / n + rot
        pk = ease_out((fx.t - 0.3 - 0.12 * j) / 0.5)
        pos.append((cx + rx * u * math.cos(a) * pk, cy + ry * u * math.sin(a) * pk, pk))
    # orbit + links
    if gp > 0:
        d.ellipse((cx - rx * u, cy - ry * u, cx + rx * u, cy + ry * u), outline=D._rgba((255, 255, 255, 50), vis * clamp(gp)), width=max(1, int(3 * u)))
    for j, (x, y, pk) in enumerate(pos):
        if pk <= 0:
            continue
        lk = clamp((fx.t - 0.6 - 0.12 * j) / 0.4)
        D.dotted_line(L, (cx, cy), (x, y), col, 5 * u, 10 * u, 10 * u, lk, vis * 0.8)
        nx, ny, nk = pos[(j + 1) % n]
        if nk > 0:
            D.ImageDraw.Draw(L).line((x, y, x + (nx - x) * lk, y + (ny - y) * lk), fill=D._rgba(col + (120,), vis), width=max(1, int(3 * u)))
        # packet flowing from node to centre
        if lk >= 1:
            q = ((fx.t * 0.7 + j * 0.37) % 1)
            _circle(L, (x + (cx - x) * q, y + (cy - y) * q), 8 * u, WHITE, opacity=vis)
    # globe
    if gp > 0:
        R = 105 * u * gp
        _circle(L, (cx, cy), R + 14 * u, (17, 17, 28, 240), col, 4 * u, vis)
        _circle(L, (cx, cy), R, _mix(INK, col, 0.16), opacity=vis)
        for f in (-0.5, 0, 0.5):
            yy = cy + f * R
            hw = R * math.sqrt(max(0, 1 - f * f))
            d.line((cx - hw, yy, cx + hw, yy), fill=D._rgba(col, vis), width=max(1, int(3 * u)))
        for m in range(3):
            ph = (fx.t * 0.8 + m / 3) % 1
            w = R * abs(math.cos(ph * math.pi))
            d.ellipse((cx - w, cy - R, cx + w, cy + R), outline=D._rgba(col, vis), width=max(1, int(3 * u)))
        D.pill(L, center, (cx, cy + R + 56 * u), 26 * u, col, INK, "sans-black", opacity=vis * clamp(gp), pad=18 * u)
    T = fx.layer()
    for j, (lab, (x, y, pk)) in enumerate(zip(names, pos)):
        if pk <= 0:
            continue
        sc = ease_back((fx.t - 0.3 - 0.12 * j) / 0.45, 1.8)
        r = 58 * u * sc
        hi = (int(fx.t * 1.6) % n) == j and fx.t > 1.2
        _circle(L, (x, y), r, col if hi else (17, 17, 28, 245), col, 4 * u, vis)
        D.icon(L, icons[j % len(icons)], (x, y), 60 * u * sc, INK if hi else WHITE, vis)
        D.text(T, lab, (x, y + r + 26 * u), 30 * u, "sans-bold", WHITE, opacity=vis * clamp((pk - 0.6) / 0.4), stroke=int(4 * u),
               stroke_fill=INK)
    L = _glow(L, 12 * u, 0.5)
    L.alpha_composite(T)
    _over(fx, L)
