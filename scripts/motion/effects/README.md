# Writing a Motion 100 effect

Each category file (`c01_camera.py` … `c10_story.py`) holds ten effects. An effect is one function, called once per frame while it is active:

```python
@effect("word-impact", 31, "Word Impact", text="CREATE",
        opts={"color": "word colour"}, mask=False)
def word_impact(fx):
    """One bold word slams in with sparks."""     # docstring = the one-line description
    L = fx.layer()                                 # transparent RGBA layer, frame-sized
    D.text(L, fx.text, (fx.W / 2, D.below_face(fx)), 200 * fx.S, "display", (186, 255, 114))
    fx.over(L)                                     # composite on top
```

- The slug, ID and name must match `data/effects.tsv`.
- `text=` is the default text. Every effect must look good with no options at all.
- Set `mask=True` when the effect uses `fx.mask()`, `fx.behind()` or `fx.person_only()`.

## The `fx` object (see `core.py`)

| | |
|---|---|
| `fx.frame` | current frame, RGB uint8 numpy (H, W, 3); you may replace it |
| `fx.src` | untouched source frame |
| `fx.W`, `fx.H`, `fx.S` | size, and scale (1.0 at 1080 px wide). **Multiply every design size by `fx.S`.** |
| `fx.t`, `fx.p`, `fx.dur`, `fx.left`, `fx.time`, `fx.i`, `fx.fps` | seconds since start, progress 0–1, length, seconds left, absolute time, frame number, fps |
| `fx.text`, `fx.lines(default)`, `fx.opt(name, default)`, `fx.color(name, default)` | inputs; `|` separates lines |
| `fx.intro(d)`, `fx.outro(d)`, `fx.vis()`, `fx.stagger(k, gap, d)` | eased timing helpers |
| `fx.face`, `fx.face_center` | speaker's face box in the current view |
| `fx.mask()` | person alpha, float32 (H, W) |
| `fx.camera(zoom, cx, cy, dx, dy, rot, blur)` | move the picture; face and mask follow |
| `fx.layer()`, `fx.over(L)`, `fx.behind(L)` | draw on top, or behind the speaker |
| `fx.person_only()` | the speaker as an RGBA cut-out |
| `fx.grade(look, amount)` | `moody`, `bw`, `warm`, `cool`, `pop`, `film` |
| `fx.state` | dict kept for the whole effect (particles, random seeds) |

## Drawing helpers (`draw.py`, imported as `D`)

`D.text`, `D.text_size`, `D.fit_size`, `D.rounded`, `D.card`, `D.paste`, `D.glass`, `D.pill`, `D.badge`, `D.icon` (check, cross, play, heart, bell, star, plus, arrow, up, bulb, search, user, chat, gear, mail, chart, rupee, lock, pin, cart, bolt, question, exclaim), `D.dotted_line`, `D.polyline`, `D.arc`, `D.glow`, `D.drop_shadow`, `D.safe_side`, `D.below_face`, `D.above_head`, `D.noise_rng`, `D.money`, `D.parse_number`.

Fonts: `display` (Anton), `black` (Archivo Black), `sans`, `sans-bold`, `sans-black`, `sans-regular` (Inter), `serif` (Playfair italic), `marker`, `mono`.

## House rules

1. Never cover the face. Place things with `fx.face`, `D.below_face`, `D.above_head` or `D.safe_side`, or put them behind the speaker.
2. Keep the bottom 15% clear for subtitles unless the effect is full-frame.
3. Animate in (0.2–0.5 s) and out (0.25–0.4 s). Nothing pops on or off.
4. Brand palette: ink `#11111c`, lime `#baff72`, white. Accept a `color` option.
5. Readable on a phone: body text at least 34 px at 1080 wide, headlines 80 px or more.
6. Test with stills: `python scripts/fx.py <slug> clip.mp4 check.png --start 0.5 --end 5 --still 0.8,2.5,4.6`
