"""Motion 100 rendering engine.

Reads a video with ffmpeg, finds the speaker's face and body, runs the
planned effects frame by frame and writes an MP4 that keeps the original
audio. Effects live in motion/effects/ and register themselves with
@effect. See effects/README.md for how to write one.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(ROOT, "models")

# --------------------------------------------------------------------------
# Effect registry
# --------------------------------------------------------------------------

REGISTRY: dict[str, "EffectSpec"] = {}


@dataclass
class EffectSpec:
    slug: str
    id: int
    name: str
    fn: object
    text: str = ""            # default text when the user gives none
    opts: dict = field(default_factory=dict)   # option -> help text
    needs_mask: bool = False  # needs the person cut-out
    describe: str = ""


def effect(slug, id, name, text="", opts=None, mask=False, describe=""):
    """Register an effect function. The function receives one FX object per frame."""
    def wrap(fn):
        REGISTRY[slug] = EffectSpec(slug, id, name, fn, text, opts or {}, mask, describe or (fn.__doc__ or "").strip())
        return fn
    return wrap


# --------------------------------------------------------------------------
# Easing
# --------------------------------------------------------------------------

def clamp(v, a=0.0, b=1.0):
    return a if v < a else b if v > b else v


def ease_out(v):
    v = clamp(v)
    return 1 - (1 - v) ** 3


def ease_in(v):
    v = clamp(v)
    return v ** 3


def ease_in_out(v):
    v = clamp(v)
    return 4 * v ** 3 if v < .5 else 1 - (-2 * v + 2) ** 3 / 2


def ease_back(v, s=1.7):
    """Overshoots a little, then settles. Good for pops."""
    v = clamp(v) - 1
    return 1 + (s + 1) * v ** 3 + s * v ** 2


def spring(v, bounce=0.35, freq=3.2):
    """A springy settle from 0 to 1."""
    v = clamp(v)
    return 1 - math.exp(-6 * v) * math.cos(freq * math.pi * v * (1 - bounce * 0.3))


def lerp(a, b, v):
    return a + (b - a) * v


# --------------------------------------------------------------------------
# Video input and analysis
# --------------------------------------------------------------------------

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames:stream_side_data=rotation:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den or 1)
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    has_audio = bool(json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", path],
        capture_output=True, text=True).stdout or "{}").get("streams"))
    return dict(w=w, h=h, fps=fps if 1 < fps < 121 else 30.0,
                duration=float(d.get("format", {}).get("duration", 0) or 0), audio=has_audio)


def read_frames(path, W, H, fps, start=0.0, end=None):
    """Yield RGB frames scaled and centre-cropped to W x H."""
    vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={fps}"
    cmd = ["ffmpeg", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if end is not None:
        cmd += ["-t", f"{max(0.04, end - start):.3f}"]
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


class FaceTracker:
    """Finds the main face with OpenCV YuNet and smooths it over time."""

    def __init__(self):
        self.det = None
        self.box = None   # x, y, w, h in frame pixels
        self.missing = 0

    def __call__(self, frame):
        H, W = frame.shape[:2]
        s = 480 / max(W, H)
        sw, sh = int(W * s), int(H * s)
        if self.det is None:
            self.det = cv2.FaceDetectorYN.create(os.path.join(MODELS, "face_detection_yunet_2023mar.onnx"),
                                                 "", (sw, sh), 0.6, 0.3, 50)
        self.det.setInputSize((sw, sh))
        _, faces = self.det.detect(cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_RGB2BGR))
        if faces is not None and len(faces):
            f = max(faces, key=lambda r: r[2] * r[3])
            new = np.array(f[:4], float) / s
            if self.box is None:
                self.box = new
            else:
                jump = np.abs(new[:2] - self.box[:2]).max() > 0.25 * W
                a = 0.6 if jump else 0.25
                self.box = self.box * (1 - a) + new * a
            self.missing = 0
        else:
            self.missing += 1
            if self.box is None:
                fw = W * 0.28
                self.box = np.array([W / 2 - fw / 2, H * 0.22, fw, fw * 1.25])
        return self.box.copy()


class PersonMasker:
    """Cuts the speaker out of the background with OpenCV's PP-HumanSeg model."""

    def __init__(self):
        self.net = None
        self.prev = None

    def __call__(self, frame):
        H, W = frame.shape[:2]
        if self.net is None:
            self.net = cv2.dnn.readNet(os.path.join(MODELS, "human_segmentation_pphumanseg_2023mar.onnx"))
        inp = cv2.resize(frame, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp = (inp - 0.5) / 0.5
        self.net.setInput(inp.transpose(2, 0, 1)[None])
        out = self.net.forward()[0]
        e = np.exp(out - out.max(0, keepdims=True))
        prob = (e[1] / e.sum(0)).astype(np.float32)
        prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
        prob = cv2.GaussianBlur(prob, (0, 0), max(1.5, W / 400))
        prob = np.clip((prob - 0.35) / 0.3, 0, 1)
        if self.prev is not None and self.prev.shape == prob.shape:
            prob = 0.55 * prob + 0.45 * self.prev
        self.prev = prob
        return prob


# --------------------------------------------------------------------------
# Per-frame context handed to every effect
# --------------------------------------------------------------------------

class FX:
    """Everything an effect needs for one frame.

    fx.frame  current frame, RGB uint8 numpy array (H, W, 3). Effects edit it.
    fx.W, fx.H, fx.time (s), fx.t (s since effect start), fx.dur, fx.p (0..1),
    fx.left (s until end), fx.i (frame index inside the effect), fx.fps
    fx.text, fx.opt(name, default), fx.lines(), fx.color(name, default)
    fx.face   (x, y, w, h) of the speaker's face in the current view
    fx.mask() person alpha, float32 (H, W) in 0..1, for the current view
    """

    def __init__(self, frame, src, time, fps, spec, item, face_fn, mask_fn, state, words):
        self.frame = frame
        self.src = src             # untouched source frame
        self.H, self.W = frame.shape[:2]
        self.time = time
        self.fps = fps
        self.spec = spec
        self.item = item
        self.start = float(item["start"])
        self.end = float(item["end"])
        self.dur = max(1e-3, self.end - self.start)
        self.t = time - self.start
        self.p = clamp(self.t / self.dur)
        self.left = self.end - time
        self.i = int(round(self.t * fps))
        self.text = str(item.get("text") or spec.text or "")
        self.state = state          # dict kept for the whole effect, for things like particles
        self.words = words or []
        self._face_fn = face_fn
        self._mask_fn = mask_fn
        self.M = np.eye(3)           # camera transform applied so far, source -> view
        self.S = min(self.W, self.H) / 1080.0   # scale factor: design at 1080 wide

    # ---- inputs -----------------------------------------------------------
    def opt(self, name, default=None, cast=None):
        """An option from the plan (top level or under "opts"), cast to the default's type."""
        v = self.item.get(name, (self.item.get("opts") or {}).get(name))
        if v is None:
            return default
        kind = cast or (type(default) if default is not None and not isinstance(default, str) else None)
        if kind is bool and isinstance(v, str):
            return v.lower() in ("1", "true", "yes", "on")
        if kind:
            try:
                return kind(v)
            except (TypeError, ValueError):
                return default
        return v

    def lines(self, default=None):
        s = self.text if self.text else (default or "")
        return [x.strip() for x in str(s).split("|") if x.strip()]

    def color(self, name="color", default="#baff72"):
        return hex_rgb(self.opt(name, default))

    # ---- timing helpers ---------------------------------------------------
    def intro(self, d=0.35, delay=0.0):
        """0 -> 1 over the first d seconds (after delay), eased."""
        return ease_out((self.t - delay) / max(d, 1e-3))

    def outro(self, d=0.3):
        """1 -> 0 over the last d seconds."""
        return ease_in_out(self.left / max(d, 1e-3))

    def vis(self, d_in=0.35, d_out=0.3):
        return min(self.intro(d_in), self.outro(d_out))

    def stagger(self, k, gap=0.18, d=0.35, delay=0.0):
        """Eased 0 -> 1 for the k-th item of a sequence."""
        return ease_out((self.t - delay - k * gap) / max(d, 1e-3))

    def at(self, sec):
        """Seconds since an absolute video time (negative before it)."""
        return self.time - float(sec)

    # ---- speaker ----------------------------------------------------------
    @property
    def face(self):
        x, y, w, h = self._face_fn()
        pts = self._apply(np.array([[x, y], [x + w, y + h]], float))
        (x0, y0), (x1, y1) = pts
        return float(x0), float(y0), float(x1 - x0), float(y1 - y0)

    @property
    def face_center(self):
        x, y, w, h = self.face
        return x + w / 2, y + h / 2

    def mask(self):
        m = self._mask_fn()
        if not np.allclose(self.M, np.eye(3)):
            m = cv2.warpAffine(m, self.M[:2], (self.W, self.H), flags=cv2.INTER_LINEAR, borderValue=0)
        return m

    def _apply(self, pts):
        p = np.hstack([pts, np.ones((len(pts), 1))]) @ self.M.T
        return p[:, :2]

    # ---- camera -----------------------------------------------------------
    def camera(self, zoom=1.0, cx=None, cy=None, dx=0.0, dy=0.0, rot=0.0, blur=0.0):
        """Zoom and move the picture. cx, cy is the point that stays fixed (default: the face)."""
        if cx is None or cy is None:
            fcx, fcy = self.face_center
            cx = fcx if cx is None else cx
            cy = fcy if cy is None else cy
        A = cv2.getRotationMatrix2D((float(cx), float(cy)), float(rot), float(zoom))
        A[0, 2] += dx
        A[1, 2] += dy
        M = np.vstack([A, [0, 0, 1]])
        # keep the frame covered: never show empty borders
        if zoom >= 1 and abs(rot) < 1e-6:
            M = _cover(M, self.W, self.H)
        self.frame = cv2.warpAffine(self.frame, M[:2], (self.W, self.H), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        if blur > 0.3:
            self.frame = motion_blur(self.frame, blur)
        self.M = M @ self.M

    # ---- drawing ----------------------------------------------------------
    def layer(self):
        """A new transparent RGBA layer the size of the frame."""
        return Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))

    def over(self, layer, opacity=1.0):
        """Put a layer on top of everything."""
        self.frame = blend(self.frame, layer, opacity)

    def behind(self, layer, opacity=1.0, person=None):
        """Put a layer behind the speaker (in front of the background)."""
        m = self.mask() if person is None else person
        top = blend(self.frame, layer, opacity)
        self.frame = (self.frame * m[..., None] + top * (1 - m[..., None])).astype(np.uint8)

    def person_only(self):
        """The speaker cut out as an RGBA PIL image."""
        m = (self.mask() * 255).astype(np.uint8)
        return Image.fromarray(np.dstack([self.frame, m]), "RGBA")

    def grade(self, look="moody", amount=1.0):
        self.frame = grade(self.frame, look, amount)

    def word_time(self, word, default=None):
        """Start time of the first spoken word that matches, if a words.json was given."""
        w = word.lower().strip(".,!?\"' ")
        for x in self.words:
            if x.get("w", "").lower().strip(".,!?\"' ") == w and x["s"] >= self.start - 0.05:
                return float(x["s"])
        return default


def _cover(M, W, H):
    """Shift M so the warped image still covers the whole W x H frame."""
    inv = np.linalg.inv(M)
    corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float) @ inv.T
    dx = dy = 0.0
    if corners[:, 0].min() < 0:
        dx = corners[:, 0].min()
    if corners[:, 0].max() > W:
        dx = corners[:, 0].max() - W
    if corners[:, 1].min() < 0:
        dy = corners[:, 1].min()
    if corners[:, 1].max() > H:
        dy = corners[:, 1].max() - H
    if dx or dy:
        zoom = math.sqrt(abs(np.linalg.det(M[:2, :2])))
        M = M.copy()
        M[0, 2] += dx * zoom
        M[1, 2] += dy * zoom
    return M


# --------------------------------------------------------------------------
# Pixel helpers
# --------------------------------------------------------------------------

def hex_rgb(v):
    if isinstance(v, (tuple, list)):
        return tuple(int(x) for x in v[:3])
    v = str(v).lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    try:
        return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (186, 255, 114)


def blend(frame, layer, opacity=1.0):
    """Alpha-composite an RGBA PIL layer (or numpy RGBA) over an RGB numpy frame."""
    a = np.asarray(layer)
    if a.shape[2] != 4:
        return frame
    alpha = a[..., 3:4].astype(np.float32) * (opacity / 255.0)
    if not alpha.any():
        return frame
    out = frame.astype(np.float32) * (1 - alpha) + a[..., :3].astype(np.float32) * alpha
    return out.astype(np.uint8)


def motion_blur(frame, amount, angle=0):
    k = int(max(3, amount)) | 1
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0 / k
    if angle:
        R = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), angle, 1)
        kern = cv2.warpAffine(kern, R, (k, k))
        kern /= max(kern.sum(), 1e-6)
    return cv2.filter2D(frame, -1, kern)


def grade(frame, look="moody", amount=1.0):
    f = frame.astype(np.float32) / 255.0
    if look == "bw":
        g = f @ np.array([0.299, 0.587, 0.114], np.float32)
        out = np.repeat(g[..., None], 3, 2)
        out = np.clip((out - 0.5) * 1.15 + 0.5, 0, 1)
    elif look == "warm":
        out = np.clip(f * np.array([1.08, 1.0, 0.88]) + np.array([0.02, 0.01, 0]), 0, 1)
    elif look == "cool":
        out = np.clip(f * np.array([0.9, 1.0, 1.1]), 0, 1)
    elif look == "pop":
        g = f.mean(2, keepdims=True)
        out = np.clip(g + (f - g) * 1.35, 0, 1)
        out = np.clip((out - 0.5) * 1.12 + 0.5, 0, 1)
    elif look == "film":
        out = np.clip(f * 0.92 + 0.04, 0, 1)
        out = out * np.array([1.04, 1.0, 0.94])
        out = np.clip(out, 0, 1)
    else:  # moody
        g = f.mean(2, keepdims=True)
        out = g + (f - g) * 0.75
        out = np.clip((out - 0.5) * 1.2 + 0.46, 0, 1) * np.array([0.95, 0.98, 1.05])
        H, W = f.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        v = 1 - 0.55 * (((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.75)) ** 2)
        out = np.clip(out * v[..., None], 0, 1)
    out = f + (out - f) * amount
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def load_effects():
    from . import effects  # noqa: F401  (imports every effect module)
    return REGISTRY


def render(plan, src, out=None, width=1080, stills=None, words=None, log=print):
    """Render a plan. With stills=[seconds], writes one PNG contact sheet instead of a video."""
    reg = load_effects()
    info = probe(src)
    W = int(width) // 2 * 2
    H = int(round(W * info["h"] / info["w"])) // 2 * 2
    fps = info["fps"]
    items = []
    for raw in plan["effects"]:
        name = raw.get("fx") or raw.get("effect")
        name = resolve(name)
        if name not in reg:
            raise SystemExit(f"Unknown effect '{raw.get('fx')}'. Run: python scripts/fx.py --list")
        it = dict(raw)
        it["fx"] = name
        it.setdefault("start", 0.0)
        it.setdefault("end", info["duration"] or (float(it["start"]) + 3))
        items.append(it)
    need_mask = any(reg[i["fx"]].needs_mask for i in items)
    if words is None and plan.get("words"):
        words = json.load(open(plan["words"]))

    tracker = FaceTracker()
    masker = PersonMasker() if need_mask else None
    states = [dict() for _ in items]

    def process(frame, time):
        cache = {}

        def face_fn():
            if "face" not in cache:
                cache["face"] = tracker(src_frame)
            return cache["face"]

        def mask_fn():
            if "mask" not in cache:
                cache["mask"] = (masker or PersonMasker())(src_frame)
            return cache["mask"]

        src_frame = frame
        face_fn()  # keep the tracker warm on every frame so it stays smooth
        cur = frame.copy()
        for it, st in zip(items, states):
            if float(it["start"]) - 1e-6 <= time < float(it["end"]):
                spec = reg[it["fx"]]
                fx = FX(cur, src_frame, time, fps, spec, it, face_fn, mask_fn, st, words)
                spec.fn(fx)
                cur = fx.frame
        return cur

    if stills:
        shots = []
        for s in stills:
            states[:] = [dict() for _ in items]
            t0 = max(0.0, s - 1.2)
            frames = list(read_frames(src, W, H, fps, t0, s + 0.5 / fps))
            for k, f in enumerate(frames):  # warm up trackers and per-effect state
                img = process(f, t0 + k / fps)
            shots.append(img)
            log(f"still at {s:.2f}s")
        sheet = np.hstack(shots) if len(shots) > 1 else shots[0]
        Image.fromarray(sheet).save(out)
        return out

    tmp = out + ".video.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264",
                            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    n = 0
    total = int((info["duration"] or 0) * fps)
    for n, f in enumerate(read_frames(src, W, H, fps)):
        enc.stdin.write(process(f, n / fps).tobytes())
        if total and n % max(1, int(fps * 2)) == 0:
            log(f"rendering {100 * n / total:4.0f}%")
    enc.stdin.close()
    enc.wait()
    if info["audio"]:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-i", src, "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)
        os.remove(tmp)
    else:
        shutil.move(tmp, out)
    log(f"saved {out}")
    return out


def resolve(name):
    """Accept a slug, an ID like 81 or '081', or a name like 'Salary Ladder'."""
    reg = REGISTRY
    s = str(name).strip().lower().lstrip("/")
    if s in reg:
        return s
    if s.isdigit():
        for k, v in reg.items():
            if v.id == int(s):
                return k
    slug = "".join(c if c.isalnum() else "-" for c in s).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    if slug in reg:
        return slug
    for k, v in reg.items():
        if v.name.lower() == s:
            return k
    return s
