"""001-010 Camera and movement."""
import math

from .. import draw as D  # noqa: F401
from ..core import clamp, ease_back, ease_in_out, ease_out, effect, lerp, spring  # noqa: F401


@effect("impact-zoom", 1, "Impact Zoom", opts={"zoom": "how far to punch in (default 1.35)"})
def impact_zoom(fx):
    """A fast punch-in lands on your key word, then eases back."""
    z = fx.opt("zoom", 1.35)
    hit = ease_back(fx.t / 0.22, 2.2)          # fast in, slight overshoot
    out = ease_in_out(fx.left / 0.45)          # ease back before the end
    k = 1 + (z - 1) * min(hit, out)
    blur = 22 * fx.S * max(0.0, 1 - fx.t / 0.12)
    fx.camera(zoom=k, blur=blur)


@effect("cinematic-drift", 2, "Cinematic Drift", opts={"zoom": "framing scale (default 1.12)", "drift": "side drift in px at 1080p (default 40)"})
def cinematic_drift(fx):
    """A slow, steady camera drift adds film-like movement."""
    z = fx.opt("zoom", 1.12)
    d = fx.opt("drift", 40.0) * fx.S
    v = ease_in_out(fx.p)
    fx.camera(zoom=lerp(1.0, z, min(1, fx.t / 0.6)) + 0.03 * v, dx=lerp(-d, d, v), cx=fx.W / 2, cy=fx.H * 0.42)
