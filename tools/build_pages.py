"""Build one search-friendly page per effect, plus sitemap.xml and llms.txt.

  python3 tools/build_pages.py

Writes effects/<slug>/index.html for all 100 effects. Run it after adding or
renaming an effect, and after re-rendering the previews.
"""
import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from motion import core  # noqa: E402

BASE = "https://sorav-jain.github.io/CHATGPT-CLAUDE-VIDEO-EFFECTS/"
REPO = "https://github.com/sorav-jain/CHATGPT-CLAUDE-VIDEO-EFFECTS"
IG = "https://www.instagram.com/soravjain/"
GH = "https://github.com/sorav-jain"
TODAY = "2026-12-15"

# category: (title, slug, who it's for, search phrase, example timing)
CATS = [
    ("Camera and movement", "camera-movement",
     "hooks, punchlines and any moment you want viewers to feel", "camera movement effect", "on the word you stress"),
    ("Subject and depth", "subject-depth",
     "talking-head Reels where you want depth, with graphics behind you", "behind the speaker effect", "for 2 to 4 seconds"),
    ("Motion graphics", "motion-graphics",
     "explaining tools, workflows and frameworks while you talk", "motion graphics for Reels", "while you list the ideas"),
    ("Kinetic typography", "kinetic-typography",
     "hooks and key phrases you want people to remember", "kinetic typography for Reels", "on your key phrase"),
    ("Social media and interfaces", "social-interfaces",
     "creator, marketing and AI tutorials that show apps and screens", "social media mockup animation", "while you describe the screen"),
    ("Data visualisation", "data-visualisation",
     "results, growth numbers, case studies and reports", "animated chart for Reels", "as you say the number"),
    ("Transitions", "transitions",
     "moving between sections, reveals and part two moments", "transition effect for Reels", "between two sections"),
    ("Visual effects", "visual-effects",
     "scroll-stopping moments, skits and pattern interrupts", "visual effect for Reels", "for a 1 to 3 second beat"),
    ("Business and marketing", "business-marketing",
     "marketers, founders and coaches explaining money, funnels and offers", "business explainer animation", "as you explain the numbers"),
    ("Storytelling", "storytelling",
     "myths, comparisons, decisions and personal stories", "storytelling animation for Reels", "as the story turns"),
]

CSS = """:root{--bg:#111116;--card:#1c1c24;--line:#33333d;--ink:#fafafa;--mute:#aaaabb;--lime:#baff72}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
a{color:var(--lime);text-underline-offset:4px}.wrap{width:min(1040px,92vw);margin:0 auto}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:20px 0;flex-wrap:wrap;font-size:14px}
.crumbs a{color:var(--mute);text-decoration:none}.crumbs a:hover{color:var(--lime)}
.top{display:grid;grid-template-columns:300px 1fr;gap:40px;align-items:start;padding:12px 0 40px}
.top img{width:100%;height:auto;border-radius:18px;border:1px solid var(--line);background:var(--card)}
.eyebrow{color:var(--lime);letter-spacing:2px;font-size:13px;font-weight:700;text-transform:uppercase}
h1{font-size:clamp(34px,5.5vw,58px);line-height:1.04;letter-spacing:-.03em;margin:10px 0 16px}
h2{font-size:clamp(24px,3.4vw,32px);letter-spacing:-.02em;margin:0 0 12px}.lede{font-size:19px;color:#d6d6e0}
.mute{color:var(--mute)}section{padding:36px 0;border-top:1px solid #23232b}
pre{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;overflow-x:auto;font-size:14px;line-height:1.6;white-space:pre-wrap;word-break:break-word}
code{color:var(--lime)}table{width:100%;border-collapse:collapse;font-size:15px}td,th{text-align:left;padding:10px 8px;border-bottom:1px solid #2a2a33;vertical-align:top}th{color:var(--mute)}
.btn{display:inline-block;padding:13px 20px;border-radius:12px;font-weight:700;text-decoration:none;border:1px solid var(--line);color:var(--ink);background:var(--card);margin:6px 8px 0 0}
.btn.primary{background:var(--lime);color:#121218;border-color:var(--lime)}
.rel{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:16px;list-style:none;padding:0;margin:18px 0 0}
.rel a{text-decoration:none;color:var(--ink);font-size:14px;font-weight:600}.rel img{width:100%;height:auto;aspect-ratio:9/16;border-radius:12px;border:1px solid var(--line);display:block;margin-bottom:6px}
footer{padding:30px 0 50px;color:var(--mute);font-size:14px;border-top:1px solid #23232b}
@media(max-width:760px){.top{grid-template-columns:1fr}.top img{max-width:320px}.rel{grid-template-columns:repeat(2,1fr)}}"""


def esc(s):
    return html.escape(str(s), quote=True)


def example_command(s, cat):
    t = s.text.replace("|", ", ") if s.text else ""
    timing = "from 3 to 6 seconds"
    if t:
        return f'/motion100 {s.slug} {timing} with "{t}"'
    return f"/motion100 {s.slug} {timing}"


def plan_json(s):
    item = {"fx": s.slug, "start": 3.0, "end": 6.0}
    if s.text:
        item["text"] = s.text
    return json.dumps({"effects": [item]}, ensure_ascii=False, indent=2)


def page(s, cat, siblings, prev, nxt):
    title, cslug, who, phrase, when = cat
    n = f"{s.id:03d}"
    url = f"{BASE}effects/{s.slug}/"
    what = s.describe.rstrip(".")
    img = f"../../assets/effects/{n}-{s.slug}.webp"
    still = f"{BASE}assets/effects/{n}-{s.slug}.jpg"
    page_title = f"{s.name} Effect for Reels & Shorts (Free) · Motion 100"
    desc = f"{what}. Free {s.name} effect for Reels, Shorts and TikTok: one command in Claude Code or Codex."
    opts = "".join(f"<tr><td><code>{esc(k)}</code></td><td>{esc(v)}</td></tr>" for k, v in s.opts.items())
    if s.text:
        opts = f'<tr><td><code>text</code></td><td>The words or values shown. Default: <code>{esc(s.text)}</code>. Separate items with <code>|</code>.</td></tr>' + opts
    opts += '<tr><td><code>start</code>, <code>end</code></td><td>When the effect plays, in seconds, or "when I say …".</td></tr>'
    rel = "".join(
        f'<li><a href="../{o.slug}/"><img src="../../assets/effects/{o.id:03d}-{o.slug}.jpg" width="270" height="480" loading="lazy" '
        f'alt="{esc(o.name)} effect preview">{o.id:03d} · {esc(o.name)}</a></li>' for o in siblings if o.slug != s.slug)
    cut = ("It cuts you out of the background, so it works best when there is a little space between you and the wall. "
           if s.needs_mask else "")
    ld = {
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "BreadcrumbList", "itemListElement": [
                {"@type": "ListItem", "position": 1, "name": "Motion 100", "item": BASE},
                {"@type": "ListItem", "position": 2, "name": title, "item": f"{BASE}#{cslug}"},
                {"@type": "ListItem", "position": 3, "name": s.name, "item": url}]},
            {"@type": "HowTo", "name": f"How to add the {s.name} effect to a Reel",
             "description": desc, "image": still, "totalTime": "PT2M",
             "tool": [{"@type": "HowToTool", "name": "Claude Code or OpenAI Codex"}, {"@type": "HowToTool", "name": "Motion 100 (free)"}],
             "step": [
                 {"@type": "HowToStep", "name": "Install Motion 100", "text": f"Run: git clone {REPO} ~/.claude/skills/motion100"},
                 {"@type": "HowToStep", "name": "Add your video", "text": "Open Claude Code or Codex and drag your talking-head video into the chat."},
                 {"@type": "HowToStep", "name": "Type the command", "text": example_command(s, cat)},
                 {"@type": "HowToStep", "name": "Review and post", "text": "Watch the rendered MP4, which keeps your original audio, then post it."}]},
        ]}
    return f"""<!doctype html>
<html lang="en-IN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(page_title)}</title>
<meta name="description" content="{esc(desc)}">
<link rel="canonical" href="{url}">
<meta name="robots" content="index,follow,max-image-preview:large">
<meta name="author" content="Sorav Jain">
<meta name="theme-color" content="#111116">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Motion 100 by Sorav Jain">
<meta property="og:title" content="{esc(s.name)} · free Reel effect · Motion 100">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{still}">
<meta property="og:image:width" content="270"><meta property="og:image:height" content="480">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="{esc(s.name)} · free Reel effect">
<meta name="twitter:image" content="{still}">
<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False)}</script>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <nav class="crumbs" aria-label="Breadcrumb"><a href="../../">Motion 100</a> › <a href="../../#{cslug}">{esc(title)}</a> › {esc(s.name)}</nav>
  <nav class="crumbs"><a href="../../#install">Install</a> · <a href="../../studio.html">Browser studio</a></nav>
</header>
<main>
<div class="top">
  <img src="{img}" width="270" height="480" alt="{esc(s.name)} effect rendered on a talking-head video: {esc(what.lower())}">
  <div>
    <span class="eyebrow">Effect {n} · {esc(title)}</span>
    <h1>{esc(s.name)} effect for Reels and Shorts</h1>
    <p class="lede">{esc(what)}. Add it to your own Instagram Reel, YouTube Short or TikTok with one command in Claude Code or OpenAI Codex. Free, and it renders on your computer.</p>
    <pre><code>{esc(example_command(s, cat))}</code></pre>
    <a class="btn primary" href="../../#install">Install Motion 100</a><a class="btn" href="{REPO}">View on GitHub</a>
  </div>
</div>

<section>
  <h2>When to use {esc(s.name)}</h2>
  <p>{esc(s.name)} is a {esc(phrase)} made for {esc(who)}. Use it {esc(when)}, and keep it short: 1.5 to 4 seconds looks best. {cut}It follows your face, so it stays clear of it.</p>
</section>

<section>
  <h2>How to add it</h2>
  <ol>
    <li>Install Motion 100 once: <code>git clone {REPO} ~/.claude/skills/motion100</code> (for Codex, use <code>~/.codex/skills/motion100</code>).</li>
    <li>Open Claude Code or Codex and drag your video into the chat.</li>
    <li>Type <code>{esc(example_command(s, cat))}</code>, or describe it in your own words.</li>
    <li>It checks a few frames, then saves <code>yourvideo_motion100.mp4</code> with your original audio.</li>
  </ol>
  <p class="mute">Prefer a plan file? This is what it writes for you:</p>
  <pre><code>{esc(plan_json(s))}</code></pre>
</section>

<section>
  <h2>Options</h2>
  <table><thead><tr><th scope="col">Option</th><th scope="col">What it does</th></tr></thead><tbody>{opts}</tbody></table>
</section>

<section>
  <h2>More {esc(title.lower())} effects</h2>
  <ul class="rel">{rel}</ul>
  <p style="margin-top:22px">{'<a href="../' + prev.slug + '/">← ' + f"{prev.id:03d} " + esc(prev.name) + '</a>' if prev else ''}{' · ' if prev and nxt else ''}{'<a href="../' + nxt.slug + '/">' + f"{nxt.id:03d} " + esc(nxt.name) + ' →</a>' if nxt else ''} · <a href="../../#effects">All 100 effects</a></p>
</section>
</main>
<footer>
  <p>Motion 100 is a free, independent Digital Scholar project by Sorav Jain. It has no affiliation with OpenAI or Anthropic.</p>
  <p>Created by <a href="{GH}" rel="author">@sorav-jain on GitHub</a> · Follow <a href="{IG}" target="_blank" rel="noopener">@soravjain on Instagram</a> for the upcoming AI video editing course.</p>
</footer>
</div>
</body>
</html>
"""


def main():
    reg = core.load_effects()
    effects = sorted(reg.values(), key=lambda s: s.id)
    for k, s in enumerate(effects):
        cat = CATS[(s.id - 1) // 10]
        sib = [o for o in effects if (o.id - 1) // 10 == (s.id - 1) // 10]
        d = os.path.join(ROOT, "effects", s.slug)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "index.html"), "w", encoding="utf-8") as f:
            f.write(page(s, cat, sib, effects[k - 1] if k else None, effects[k + 1] if k + 1 < len(effects) else None))
    urls = [BASE, BASE + "studio.html"] + [f"{BASE}effects/{s.slug}/" for s in effects]
    with open(os.path.join(ROOT, "sitemap.xml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n')
        for u in urls:
            f.write(f"  <url><loc>{u}</loc><lastmod>{TODAY}</lastmod></url>\n")
        f.write("</urlset>\n")
    lines = ["# Motion 100: 100 free AI video effects for Claude Code and OpenAI Codex", "",
             "> Free, open video effects for Instagram Reels, YouTube Shorts and TikTok by Sorav Jain (GitHub @sorav-jain, Instagram @soravjain) and Digital Scholar. "
             "Install once, drop a talking-head video into Claude Code or Codex, and type /motion100 with an effect name or ID. "
             "It renders a finished MP4 on the user's computer, keeps the original audio, tracks the face and can place graphics behind the speaker.", "",
             f"Install: `git clone {REPO} ~/.claude/skills/motion100` (Codex: `~/.codex/skills/motion100`).", "",
             "## Pages", "", f"- [Home and all 100 effects]({BASE})", f"- [Browser studio: 10 live previews]({BASE}studio.html)",
             f"- [Source code and README]({REPO})", "", "## Effects", ""]
    for c, cat in enumerate(CATS):
        lines.append(f"### {cat[0]}")
        for s in effects[c * 10:c * 10 + 10]:
            lines.append(f"- [{s.id:03d} {s.name}]({BASE}effects/{s.slug}/): {s.describe} Command: `/motion100 {s.slug}`")
        lines.append("")
    with open(os.path.join(ROOT, "llms.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {len(effects)} effect pages, sitemap.xml and llms.txt")


if __name__ == "__main__":
    main()
