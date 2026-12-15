"""091-100 Storytelling."""
import math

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
