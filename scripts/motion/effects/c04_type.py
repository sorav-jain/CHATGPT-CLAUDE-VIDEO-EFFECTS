"""031-040 Kinetic typography."""
import math

from .. import draw as D
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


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
