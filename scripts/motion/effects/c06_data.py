"""051-060 Data visualisation."""
import math

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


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
