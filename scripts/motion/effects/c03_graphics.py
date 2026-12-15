"""021-030 Motion graphics."""
import math

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


@effect("dotted-explainer", 26, "Dotted Explainer", text="Your offer",
        opts={"x": "point to explain, 0-1 across (default: beside the face)", "y": "0-1 down", "color": "line colour"})
def dotted_explainer(fx):
    """Dotted lines point to labels like "Voice" and "Style"."""
    labels = fx.lines("Your offer")
    col = fx.color("color", "#baff72")
    L = fx.layer()
    fx_, fy_, fw, fh = fx.face
    vis = fx.outro(0.3)
    anchors = []
    for k, lab in enumerate(labels[:3]):
        if fx.opt("x") is not None and k == 0:
            px, py = fx.opt("x", 0.5) * fx.W, fx.opt("y", 0.6) * fx.H
        else:
            side = -1 if k % 2 else 1
            px = fx_ + fw / 2 + side * fw * 0.75
            py = fy_ + fh * (1.25 + 0.45 * k)
        anchors.append((px, py, lab))
    for k, (px, py, lab) in enumerate(anchors):
        p = fx.stagger(k, 0.3, 0.45)
        side = 1 if px > fx.W / 2 else -1
        if k % 2:
            side = -side
        lx = clamp(px + side * 230 * fx.S, 200 * fx.S, fx.W - 200 * fx.S)
        ly = py + (140 if k == 0 else -60) * fx.S
        r = 11 * fx.S * ease_back(p)
        D.ImageDraw.Draw(L).ellipse((px - r, py - r, px + r, py + r), fill=D._rgba(col, vis))
        D.dotted_line(L, (px, py), (lx, ly), col, 7 * fx.S, 7 * fx.S, 11 * fx.S, ease_out(p * 1.3), vis)
        tp = fx.stagger(k, 0.3, 0.35, 0.25)
        if tp > 0:
            size = 46 * fx.S
            tw, _ = D.text_size(lab, "sans-bold", size)
            box = (lx - tw / 2 - 28 * fx.S, ly - 40 * fx.S, lx + tw / 2 + 28 * fx.S, ly + 40 * fx.S)
            D.rounded(L, box, 22 * fx.S, (17, 17, 28, 235), col, 3 * fx.S, tp * vis, shadow=14 * fx.S)
            D.text(L, lab, (lx, ly + 2 * fx.S), size, "sans-bold", col, opacity=tp * vis)
    fx.over(L)
