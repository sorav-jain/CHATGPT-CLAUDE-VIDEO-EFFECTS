"""Regenerate the effect lists in README.md and index.html from data/effects.tsv.

Run from the repository root:  python3 tools/build.py
"""
import html
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIVE = {1, 2, 26, 31, 33, 37, 51, 59, 81, 100}
CATEGORIES = [
    ("Camera and movement", "camera-movement"),
    ("Subject and depth", "subject-depth"),
    ("Motion graphics", "motion-graphics"),
    ("Kinetic typography", "kinetic-typography"),
    ("Social media and interfaces", "social-interfaces"),
    ("Data visualisation", "data-visualisation"),
    ("Transitions", "transitions"),
    ("Visual effects", "visual-effects"),
    ("Business and marketing", "business-marketing"),
    ("Storytelling", "storytelling"),
]

effects = []
for line in (ROOT / "data/effects.tsv").read_text(encoding="utf-8").splitlines():
    num, name, what = line.split("\t")
    effects.append((int(num), name, what))
assert [e[0] for e in effects] == list(range(1, 101)), "effects.tsv must list IDs 1 to 100 in order"


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def readme_block():
    out = []
    for c, (title, s) in enumerate(CATEGORIES):
        first = c * 10 + 1
        out.append(f"### {first:03d}–{first + 9:03d} · {title}\n")
        out.append(f"![{title} effects {first:03d} to {first + 9:03d}: concept art of Sorav Jain]"
                   f"(assets/categories/{c + 1:02d}-{s}.webp)\n")
        out.append("| ID | Effect | What happens | Status |")
        out.append("|---|---|---|---|")
        for num, name, what in effects[c * 10:c * 10 + 10]:
            status = "**Live preview**" if num in LIVE else "Planned"
            out.append(f"| {num:03d} | `{slug(name)}` | **{name}**: {what} | {status} |")
        out.append("")
    return "\n".join(out)


def html_block():
    out = []
    for c, (title, s) in enumerate(CATEGORIES):
        first = c * 10 + 1
        items = []
        for num, name, what in effects[c * 10:c * 10 + 10]:
            tag = ' <span class="live">Live preview</span>' if num in LIVE else ""
            items.append(f'<li id="e{num:03d}"><b>{num:03d} · {html.escape(name)}</b>{tag}'
                         f'<br><span>{html.escape(what)}</span></li>')
        out.append(
            f'    <article class="cat" id="{s}"><h3>{first:03d}–{first + 9:03d} · {title}</h3>'
            f'<img src="assets/categories/{c + 1:02d}-{s}.webp" width="825" height="538" loading="lazy" '
            f'alt="{title} effects {first:03d} to {first + 9:03d}, shown as concept art of Sorav Jain">'
            f'<ol>{"".join(items)}</ol></article>')
    return "\n".join(out)


def splice(path, block):
    p = ROOT / path
    text = p.read_text(encoding="utf-8")
    new, n = re.subn(r"(<!-- effects:start -->\n).*?(<!-- effects:end -->)",
                     lambda m: m.group(1) + block.rstrip("\n") + "\n" + m.group(2), text, flags=re.S)
    assert n == 1, f"{path}: effects markers not found"
    p.write_text(new, encoding="utf-8")


splice("README.md", readme_block())
splice("index.html", html_block())
print("Updated README.md and index.html")
