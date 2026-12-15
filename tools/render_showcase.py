"""Render the showcase images from a real clip.

  python3 tools/render_showcase.py path/to/talking-head.mp4 [--only 1,26,81] [--jobs 4]

For every effect it writes:
  assets/effects/NNN-slug.webp   a looping animated preview (270 x 480, 12 fps)
  assets/effects/NNN-slug.jpg    a still from the middle of the effect
and for every category:
  assets/real/NN-category.webp   ten labelled stills, 5 x 2
Use a vertical clip of you talking to camera, at least 4 seconds long.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from motion import core  # noqa: E402

CATS = ["camera-movement", "subject-depth", "motion-graphics", "kinetic-typography", "social-interfaces",
        "data-visualisation", "transitions", "visual-effects", "business-marketing", "storytelling"]
START, END, W = 0.3, 3.6, 360


def render_one(args):
    slug, eid, clip = args
    out_dir = os.path.join(ROOT, "assets", "effects")
    base = os.path.join(out_dir, f"{eid:03d}-{slug}")
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = os.path.join(tmp, "fx.mp4")
        plan = {"effects": [{"fx": slug, "start": START, "end": END}]}
        core.render(plan, clip, mp4, W, log=lambda *_: None)
        frames = os.path.join(tmp, "f%03d.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{START - 0.1:.2f}", "-t", f"{END - START + 0.3:.2f}",
                        "-i", mp4, "-vf", "fps=12,scale=270:-2", frames], check=True)
        names = sorted(f for f in os.listdir(tmp) if f.startswith("f") and f.endswith(".png"))
        ims = [Image.open(os.path.join(tmp, n)).convert("RGB") for n in names]
        ims[0].save(base + ".webp", save_all=True, append_images=ims[1:], duration=83, loop=0, quality=62, method=5)
        mid = ims[min(len(ims) - 1, int(len(ims) * 0.62))]
        mid.save(base + ".jpg", quality=84)
    return slug


def sheets(reg):
    font = ImageFont.truetype(os.path.join(ROOT, "fonts", "Inter.ttf"), 15)
    try:
        font.set_variation_by_name("Bold")
    except Exception:
        pass
    by_id = {s.id: s for s in reg.values()}
    os.makedirs(os.path.join(ROOT, "assets", "real"), exist_ok=True)
    tw, th, lab = 270, 480, 30
    for c, cat in enumerate(CATS):
        sheet = Image.new("RGB", (tw * 5, (th + lab) * 2), (17, 17, 22))
        d = ImageDraw.Draw(sheet)
        for k in range(10):
            s = by_id.get(c * 10 + k + 1)
            if not s:
                continue
            p = os.path.join(ROOT, "assets", "effects", f"{s.id:03d}-{s.slug}.jpg")
            if not os.path.exists(p):
                continue
            x, y = (k % 5) * tw, (k // 5) * (th + lab)
            sheet.paste(Image.open(p).resize((tw, th)), (x, y))
            text = f"{s.id:03d} · {s.name}"
            w = d.textlength(text, font=font)
            d.text((x + (tw - w) / 2, y + th + 7), text, font=font, fill=(186, 255, 114))
        sheet.save(os.path.join(ROOT, "assets", "real", f"{c + 1:02d}-{cat}.webp"), quality=80)
    # all 100 in one grid, and a six-effect hero for the website
    stills = {s.id: os.path.join(ROOT, "assets", "effects", f"{s.id:03d}-{s.slug}.jpg") for s in reg.values()}
    gw, gh = 135, 240
    grid = Image.new("RGB", (gw * 10, gh * 10), (17, 17, 22))
    for i in range(1, 101):
        if os.path.exists(stills.get(i, "")):
            grid.paste(Image.open(stills[i]).resize((gw, gh)), (((i - 1) % 10) * gw, ((i - 1) // 10) * gh))
    grid.save(os.path.join(ROOT, "assets", "real", "all-100.webp"), quality=78)
    hero = Image.new("RGB", (tw * 3, th * 2), (17, 17, 22))
    for k, i in enumerate((81, 75, 71, 41, 40, 92)):
        if os.path.exists(stills.get(i, "")):
            hero.paste(Image.open(stills[i]).resize((tw, th)), ((k % 3) * tw, (k // 3) * th))
    hero.save(os.path.join(ROOT, "assets", "real", "hero.webp"), quality=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?")
    ap.add_argument("--sheets-only", action="store_true", help="rebuild the sheets from existing previews")
    ap.add_argument("--only", help="comma-separated IDs")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    reg = core.load_effects()
    if a.sheets_only:
        sheets(reg)
        print("sheets written")
        return
    if not a.clip:
        ap.error("give a clip")
    os.makedirs(os.path.join(ROOT, "assets", "effects"), exist_ok=True)
    todo = sorted(reg.values(), key=lambda s: s.id)
    if a.only:
        ids = {int(x) for x in a.only.split(",")}
        todo = [s for s in todo if s.id in ids]
    with ProcessPoolExecutor(a.jobs) as ex:
        for slug in ex.map(render_one, [(s.slug, s.id, os.path.abspath(a.clip)) for s in todo]):
            print("done", slug, flush=True)
    sheets(reg)
    print("sheets written")


if __name__ == "__main__":
    main()
