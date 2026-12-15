"""081-090 Business and marketing."""
import math

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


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
