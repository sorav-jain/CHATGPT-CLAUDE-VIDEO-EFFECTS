#!/usr/bin/env python3
"""Motion 100: add effects to a talking-head video.

  List effects       python scripts/fx.py --list
  One effect         python scripts/fx.py salary-ladder in.mp4 out.mp4 --start 2 --end 5 --text "₹20K|₹50K|₹1L"
  A plan             python scripts/fx.py --plan plan.json in.mp4 out.mp4
  Check frames       python scripts/fx.py --plan plan.json in.mp4 check.png --still 2.5,6.1
  4K                 add --width 2160
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motion import core  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Motion 100 video effects")
    ap.add_argument("args", nargs="*", help="[effect] input output")
    ap.add_argument("--plan", help="JSON plan: {\"effects\": [{\"fx\": \"impact-zoom\", \"start\": 1, \"end\": 2}]}")
    ap.add_argument("--list", action="store_true", help="list every effect")
    ap.add_argument("--json", action="store_true", help="with --list, print JSON")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--text")
    ap.add_argument("--opt", action="append", default=[], help="key=value, repeatable")
    ap.add_argument("--still", help="seconds, comma separated: write a PNG of these moments instead of a video")
    ap.add_argument("--width", type=int, default=1080, help="output width in px (default 1080)")
    ap.add_argument("--words", help="words.json from scripts/words.py, for word-timed effects")
    a = ap.parse_args()

    reg = core.load_effects()
    if a.list:
        rows = sorted(reg.values(), key=lambda s: s.id)
        if a.json:
            print(json.dumps([{"id": s.id, "fx": s.slug, "name": s.name, "what": s.describe, "text": s.text,
                               "options": s.opts, "cutout": s.needs_mask} for s in rows], ensure_ascii=False, indent=1))
        else:
            for s in rows:
                print(f"{s.id:03d}  {s.slug:24s} {s.describe}")
            print(f"\n{len(rows)} effects")
        return

    if a.plan:
        if len(a.args) != 2:
            ap.error("with --plan give: input output")
        plan = json.load(open(a.plan, encoding="utf-8"))
        src, out = a.args
    else:
        if len(a.args) != 3:
            ap.error("give: effect input output   (or --plan plan.json input output)")
        name, src, out = a.args
        item = {"fx": name, "start": a.start}
        if a.end is not None:
            item["end"] = a.end
        if a.text is not None:
            item["text"] = a.text
        for kv in a.opt:
            k, _, v = kv.partition("=")
            item[k.strip()] = v.strip()
        plan = {"effects": [item]}
    words = json.load(open(a.words, encoding="utf-8")) if a.words else None
    stills = [float(x) for x in a.still.split(",")] if a.still else None
    if stills and not out.lower().endswith((".png", ".jpg")):
        out = os.path.splitext(out)[0] + ".png"
    core.render(plan, src, out, a.width, stills, words)


if __name__ == "__main__":
    main()
