#!/usr/bin/env python3
"""The README's speed picture (docs/assets/pareto.svg) follows the tables of docs/performance-curves.md.

    readme_picture.py [--page PAGE] [--picture PICTURE]            redraws the picture in its place
    readme_picture.py --check [--page PAGE] [--picture PICTURE]    writes nothing; 1 and the panel's name where the picture is not the page's

A panel whose measurement has a table on the page gets from it Coral's points and their labels, the range of the work per GPU, the highest answer tokens a
second, and the words 'No difference found' only if the page has that verdict on these answers. All else stays byte for byte: the axes, vLLM's points, and the panels of H100s, whose numbers are in no table there.

Exit 0, or 1 with the fault's name first: NO PANEL, NO TABLE, NO RANGE, NOT SAID, ANOTHER RANGE, OUTSIDE THE AXES, vLLM MOVED, STALE."""
import argparse
import math
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[5] / "docs"
USERS = [1, 3, 8, 12, 24, 32]
CORAL, VLLM = "#1d7854", "#b86b14"
SPEED, TOKENS = "tokens/s one user", "answer tokens/s per GPU"  # the names of the two columns, without the comma
VERDICT = "No difference found"  # a panel's corner, where its section says so of these very answers
NUMBER = r"([\d.]+) to ([\d.]+) times"
WORK = r"\*\*Work per GPU\*\*(?:(?!\*\*).)*?"  # the sentence behind these words; the next bold ones speak of something else
# The panel's title; the heading of its tables; the page's words for the work per GPU, Coral's over vLLM's: its numbers are not rounded twice.
PANELS = [
    ("Llama 3.1 8B", "Llama 3.1 8B Instruct, 2 MI210s", WORK + NUMBER + " vLLM's with Llama"),
    ("Gemma 3 27B Text", "Gemma 3 27B Instruct, 2 MI210s", WORK + NUMBER + " with Gemma"),
    ("Gemma 3 27B Images", "Gemma 3 27B Instruct, pictures, 2 MI210s", r"\*\*With images[^\n]*?[Ww]ork per GPU (?:is )?" + NUMBER + r"|\*\*With images[^\n]*?" + NUMBER + " vLLM's work per GPU"),
]
LABELS = {1: (5, -4), 8: (3, -6.5), 32: (4, -6.5)}  # where a label stands beside its point


class Fault(Exception):
    pass


def section(page, heading):
    part = page.split("\n## %s\n" % heading)
    if len(part) != 2:
        raise Fault("NO TABLE: the page has no heading '%s'" % heading)
    return part[1].split("\n## ")[0]


def table(text, heading):
    """{server: [(tokens a second for one user, answer tokens a second a GPU), ..]}, a pair for each number of users."""
    found, speed, work = {}, 0, 0
    for line in text.splitlines():
        cells = [c.strip().replace("*", "").replace(",", "") for c in line.strip().strip("|").split("|")]
        if SPEED in cells and TOKENS in cells:
            speed, work = cells.index(SPEED), cells.index(TOKENS)
        elif speed and len(cells) > work and cells[1].isdigit():
            found.setdefault("coral" if cells[0].startswith("Coral") else cells[0].lower(), {})[int(cells[1])] = (float(cells[speed]), float(cells[work]))
        elif not line.strip():
            speed = 0  # the table is over
    if any(sorted(found.get(s, {})) != USERS for s in ("coral", "vllm")):
        raise Fault("NO TABLE: '%s' has no row of plain speeds for both servers at %s users" % (heading, USERS))
    return {s: [found[s][u] for u in USERS] for s in ("coral", "vllm")}


def axes(panel):
    """The panel's own axes, read off its first and last marks: where a speed and a GPU's tokens stand."""
    def value(word):
        return float(word[:-1]) * 1000 if word.endswith("k") else float(word)
    up = [(value(w), float(y) - 3) for y, w in re.findall(r'<text x="37" y="([\d.]+)"[^>]*>([\d.]+k?)<', panel)]
    along = [(value(w), float(x)) for x, w in re.findall(r'<text x="([\d.]+)" y="159"[^>]*>([\d.]+k?)<', panel)]
    (v0, y0), (v1, y1), (s0, x0), (s1, x1) = up[0], up[-1], along[0], along[-1]

    def place(speed, tokens):
        x = x0 + (x1 - x0) * math.log(speed / s0) / math.log(s1 / s0)
        y = y0 + (y1 - y0) * (tokens - v0) / (v1 - v0)
        if not (42 <= x <= 258 and 10 <= y <= 148):
            raise Fault("OUTSIDE THE AXES: %s tokens a second for one user, %s a GPU" % (speed, tokens))
        return round(x, 1), round(y, 1)
    return place


def swap(pattern, words, text, times=1):
    text, n = re.subn(pattern, lambda _: words, text)
    if n != times:
        raise Fault("NO PANEL: /%s/ stands there %d times, not %d" % (pattern, n, times))
    return text


def redraw(panel, heading, words, page):
    text, place = section(page, heading), axes(panel)
    speeds = table(text, heading)
    scored = re.findall(r"Answers (were not )?scored against the reference model((?:[^.]|\.(?=\d))*)", text)  # to the sentence's end; the first one is of the table's own answers
    if not scored:
        raise Fault("NOT SAID: '%s' does not say whether its answers were scored" % heading)
    # A verdict with a date is another build's than the one that is drawn: "(29 December build)".
    found_none = not scored[0][0] and "no difference between the servers was found" in scored[0][1] and not re.search(r"\d+ [A-Z][a-z]+ build\b", scored[0][1])
    coral, vllm = ([place(*pair) for pair in speeds[s]] for s in ("coral", "vllm"))
    drawn = [tuple(map(float, p.split(","))) for p in re.search(r'<path d="M([^"]*)"[^>]*stroke="%s"' % VLLM, panel)[1].split(" L")]
    if any(max(abs(a - c), abs(b - d)) > 0.15 for (a, b), (c, d) in zip(drawn, vllm)):  # the marks of the axes are rounded to a tenth
        raise Fault("vLLM MOVED: the page's vLLM is not the one that is drawn")
    work = [(a[1] / b[1], 0.005 + a[1] / b[1] * 0.05 * (1 / a[1] + 1 / b[1])) for a, b in zip(speeds["coral"], speeds["vllm"])]  # and what rounding leaves open
    said = [tuple(filter(None, s)) for s in re.findall(words, page)]
    if len(said) != 1:
        raise Fault("NO RANGE: the page says /%s/ %d times" % (words, len(said)))
    if any(abs(float(w) - r) > off for w, (r, off) in zip(said[0], (min(work), max(work)))):
        raise Fault("ANOTHER RANGE: the page says %s to %s, its table has %.3f to %.3f" % (*said[0], min(work)[0], max(work)[0]))
    top = ["%.1f" % max(b for _, b in speeds[s]) for s in ("coral", "vllm")]

    panel = swap(r'(?<=<path d=")M[^"]*(?="[^>]*stroke="%s")' % CORAL, "M" + " L".join("%s,%s" % p for p in coral), panel)
    dots = iter(coral)
    panel, n = re.subn(r'<circle cx="[\d.]+" cy="[\d.]+"(?=[^>]*fill="%s")' % CORAL, lambda _: '<circle cx="%s" cy="%s"' % next(dots), panel)
    if n != len(USERS):
        raise Fault("NO PANEL: Coral has %d points there" % n)
    for users, (right, down) in LABELS.items():
        x, y = coral[USERS.index(users)]
        panel = swap(r'<text x="[\d.]+" y="[\d.]+"(?=[^>]*>%du<)' % users, '<text x="%.1f" y="%.1f"' % (x + right, y + down), panel)
    panel = swap(r"(?<=>)[\d.]+-[\d.]+×(?=<)", "%s-%s×" % said[0], panel)
    panel = swap(r"(?<=>)Peak [\d.,]+ vs [\d.,]+ tok/s(?=<)", "Peak %s vs %s tok/s" % tuple(top), panel)
    return swap(r'(<text x="278" y="240"[^>]*>)[^<]*(?=<)', re.search(r'<text x="278" y="240"[^>]*>', panel)[0] + (VERDICT if found_none else ""), panel)


def picture_of(page, picture):
    """The picture as the page has it, and the titles of the panels that changed."""
    parts, changed = re.split(r'(?=<g transform="translate\(\d+,\d+\)"><rect x="0" y="0" width="290")', picture), []
    for title, heading, words in PANELS:
        at = [i for i, p in enumerate(parts) if ">%s<" % title in p]
        if len(at) != 1:
            raise Fault("NO PANEL: the picture has %d panels '%s'" % (len(at), title))
        new = redraw(parts[at[0]], heading, words, page)
        if new != parts[at[0]]:
            changed.append(title)
        parts[at[0]] = new
    return "".join(parts), changed


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--check", action="store_true")
    ask.add_argument("--page", type=Path, default=DOCS / "performance-curves.md")
    ask.add_argument("--picture", type=Path, default=DOCS / "assets/pareto.svg")
    a = ask.parse_args()
    new, changed = picture_of(a.page.read_text(), a.picture.read_text())
    if a.check and changed:
        raise Fault("STALE: %s: the page has other numbers; tests/hardware/bench/repro/lib/readme_picture.py redraws it" % ", ".join(changed))
    if changed:
        a.picture.write_text(new)
    print("the picture is the page's" + ("; redrawn: " + ", ".join(changed) if changed else ""))


if __name__ == "__main__":
    try:
        main()
    except Fault as e:
        sys.exit(str(e))
