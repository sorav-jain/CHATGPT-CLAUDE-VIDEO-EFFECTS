"""Regenerate the effect lists in README.md and index.html from data/effects.tsv.

Run from the repository root:  python3 tools/build.py
"""
import html
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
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
        out.append(f"![{title} effects {first:03d} to {first + 9:03d}, rendered by Motion 100 on a talking-head clip]"
                   f"(assets/real/{c + 1:02d}-{s}.webp)\n")
        out.append("| ID | Type this | What happens | Preview |")
        out.append("|---|---|---|---|")
        for num, name, what in effects[c * 10:c * 10 + 10]:
            sl = slug(name)
            out.append(f"| {num:03d} | `/motion100 {sl}` | **[{name}](https://sorav-jain.github.io/CHATGPT-CLAUDE-VIDEO-EFFECTS/effects/{sl}/)**: {what} | [Watch](assets/effects/{num:03d}-{sl}.webp) |")
        out.append("")
    return "\n".join(out)


def html_block():
    out = []
    for c, (title, s) in enumerate(CATEGORIES):
        first = c * 10 + 1
        items = []
        for num, name, what in effects[c * 10:c * 10 + 10]:
            sl = slug(name)
            items.append(
                f'<li id="e{num:03d}"><a href="effects/{sl}/"><img src="assets/effects/{num:03d}-{sl}.webp" width="270" height="480" loading="lazy" '
                f'alt="{html.escape(name)} effect rendered on a talking-head video">'
                f'<b>{num:03d} · {html.escape(name)}</b><span>{html.escape(what)}</span></a>'
                f'<code>/motion100 {sl}</code></li>')
        out.append(
            f'    <article class="cat" id="{s}"><h3>{first:03d}–{first + 9:03d} · {title}</h3>'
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
