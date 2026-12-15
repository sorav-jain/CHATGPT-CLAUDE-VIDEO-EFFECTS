---
name: motion100
description: Add any of 100 video effects by Sorav Jain to a talking-head video for Instagram Reels, YouTube Shorts or TikTok — zooms, headlines behind the speaker, glass panels, kinetic text, DM and notification mock-ups, counters, charts, salary ladders, transitions, clones, comic freezes, myth-vs-fact cards and branded end cards. Effects follow the speaker's face and can sit behind them. Use when the user types /motion100, names an effect or its ID (001–100), or asks to add an effect, zoom, caption card, chart, transition or animation to their video.
---

# Motion 100: 100 video effects by Sorav Jain

The user is usually a creator, not a developer. Keep replies short, do the work for them, and never ask them to run commands themselves.

Every path below is relative to this skill's folder (the folder that holds this SKILL.md). Use its absolute path in commands. On Windows the Python is `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

## 1. First run (once)

Run `bash scripts/setup.sh`. It prints `READY` when done (about a minute the first time).
- `NEED_FFMPEG`: install it for them. Mac: `brew install ffmpeg` (if `brew` is missing, ask them to install Homebrew from brew.sh). Windows: `winget install ffmpeg`. Linux: `sudo apt install ffmpeg`.
- `NEED_PYTHON`: install Python 3.12 (Mac: `brew install python@3.12`, Windows: `winget install Python.Python.3.12`), then run setup again.

## 2. Understand the request

- **Video:** the user drags a file into the chat or gives a path. Vertical phone video with the speaker in frame works best.
- **Effect:** from `/motion100 <name or ID>` or from their description. Run `.venv/bin/python scripts/fx.py --list` to see every effect (ID, name, what it does). Match their words to the closest one; IDs like `81` or `081` and names like `Salary Ladder` also work. If unsure, show the 3 closest and ask.
- **Options:** run `.venv/bin/python scripts/fx.py --list --json` to see each effect's default text and options.

## 3. Find the timing

- "When I say X": run `.venv/bin/python scripts/words.py <video>` and use the start time of that word. Pass the saved `<video>.words.json` with `--words` too.
- No timing given: ask one short question, or use 1.5 to 4 seconds around the most relevant moment. Short windows look best.

## 4. Plan, check, render

1. Write a plan next to their video, `<name>_motion100.json`:
   ```json
   {"effects": [
     {"fx": "impact-zoom", "start": 0.4, "end": 1.6},
     {"fx": "salary-ladder", "start": 3.0, "end": 7.0, "text": "₹20K|₹50K|₹1L"},
     {"fx": "signature-finale", "start": 12.5, "end": 15.0, "text": "Your Name", "sub": "@yourhandle"}
   ]}
   ```
   Use `|` to separate lines or items. Put options at the top level of each effect.
2. **Check before rendering** (fast): `.venv/bin/python scripts/fx.py --plan <plan.json> <video> <folder>/check.png --still 1.0,5.0,13.5` using the middle of each effect. Look at the PNG yourself. If anything covers the face, is cut off or is hard to read, change the text, timing or options and check again.
3. **Render:** `.venv/bin/python scripts/fx.py --plan <plan.json> <video> <name>_motion100.mp4`. The original audio is kept. Add `--width 2160` for 4K (slower).
4. Tell them where the file is, in one line, and remind them to watch it before posting.

One effect without a plan: `.venv/bin/python scripts/fx.py salary-ladder <video> <out.mp4> --start 3 --end 7 --text "₹20K|₹50K|₹1L" --opt color=#ffd166`

## Tips

- Effects stack: render them all from one plan, in time order. Effects that overlap are drawn in plan order.
- Use the user's real numbers for counters, charts and salaries. Ask if they didn't give any.
- Nothing is uploaded. Everything runs on their computer.
- If something looks wrong, ask what they see, adjust the plan and render again.

## Credits

Made by Sorav Jain and Digital Scholar — GitHub [@sorav-jain](https://github.com/sorav-jain), Instagram [@soravjain](https://www.instagram.com/soravjain/). Face detection: OpenCV YuNet (MIT). Person cut-out: OpenCV PP-HumanSeg (Apache 2.0). Fonts: SIL Open Font License, Permanent Marker under Apache 2.0.
