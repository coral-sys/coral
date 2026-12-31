#!/usr/bin/env python3
"""The README's speed picture (docs/assets/pareto.svg) follows the numbers of readme_picture.json beside this program.

    readme_picture.py [--data DATA] [--picture PICTURE]            redraws the picture in its place
    readme_picture.py --check [--data DATA] [--picture PICTURE]    writes nothing; 1 and the panel's name where the picture has other numbers

A panel that DATA names gets from it Coral's points and their labels, the range of the work per GPU, the highest answer tokens a second, and the words
'No difference found' only if the answers of this very build were scored and none was found. All else stays byte for byte: the axes, vLLM's points, and the
panels of H100s, whose numbers are not in DATA. DATA has them as score.py's scores.md gives them, rounded; the range is taken before that.

Exit 0, or 1 with the fault's name first: NO DATA, NO PANEL, ANOTHER RANGE, OUTSIDE THE AXES, vLLM MOVED, STALE."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
DATA, PICTURE = HERE.with_suffix(".json"), HERE.parents[5] / "docs/assets/pareto.svg"
USERS = [1, 3, 8, 12, 24, 32]
CORAL, VLLM = "#1d7854", "#b86b14"
SPEED, TOKENS, RANGE, SCORED = "tokens/s, one user", "tokens/s per GPU", "work per GPU over vLLM", "scored, no difference found"
VERDICT = "No difference found"
LABELS = {1: (5, -4), 8: (3, -6.5), 32: (4, -6.5)}  # where a label stands beside its point


class Fault(Exception):
    pass


def numbers(title, row):
    """({server: [(tokens a second for one user, tokens a second a GPU), ..]}, the range's two ends, whether the corner has its words) of one panel's row."""
    def list_of(values, n):
        if not (isinstance(values, list) and len(values) == n and all(type(v) in (int, float) and v > 0 for v in values)):
            raise Fault("NO DATA: '%s' needs %d numbers over 0, not %s" % (title, n, values))
        return values
    try:
        if row["users"] != USERS or type(row[SCORED]) is not bool:
            raise Fault("NO DATA: '%s' is not of %s users, or does not say whether its answers were scored" % (title, USERS))
        speeds = {s: list(zip(list_of(row[s][SPEED], len(USERS)), list_of(row[s][TOKENS], len(USERS)))) for s in ("Coral", "vLLM")}
        return speeds, list_of(row[RANGE], 2), row[SCORED]
    except (KeyError, TypeError) as e:
        raise Fault("NO DATA: '%s' lacks %s" % (title, e)) from None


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


def redraw(panel, title, row):
    place, (speeds, ends, found_none) = axes(panel), numbers(title, row)
    coral, vllm = ([place(*pair) for pair in speeds[s]] for s in ("Coral", "vLLM"))
    drawn = [tuple(map(float, p.split(","))) for p in re.search(r'<path d="M([^"]*)"[^>]*stroke="%s"' % VLLM, panel)[1].split(" L")]
    if any(max(abs(a - c), abs(b - d)) > 0.15 for (a, b), (c, d) in zip(drawn, vllm)):  # the marks of the axes are rounded to a tenth
        raise Fault("vLLM MOVED: the data's vLLM is not the one that is drawn in '%s'" % title)
    work = [(a[1] / b[1], 0.005 + a[1] / b[1] * 0.05 * (1 / a[1] + 1 / b[1])) for a, b in zip(speeds["Coral"], speeds["vLLM"])]  # and what rounding leaves open
    if any(abs(w - r) > off for w, (r, off) in zip(ends, (min(work), max(work)))):
        raise Fault("ANOTHER RANGE: '%s' says %s to %s, its speeds have %.3f to %.3f" % (title, *ends, min(work)[0], max(work)[0]))
    top = ["%.1f" % max(b for _, b in speeds[s]) for s in ("Coral", "vLLM")]

    panel = swap(r'(?<=<path d=")M[^"]*(?="[^>]*stroke="%s")' % CORAL, "M" + " L".join("%s,%s" % p for p in coral), panel)
    dots = iter(coral)
    panel, n = re.subn(r'<circle cx="[\d.]+" cy="[\d.]+"(?=[^>]*fill="%s")' % CORAL, lambda _: '<circle cx="%s" cy="%s"' % next(dots), panel)
    if n != len(USERS):
        raise Fault("NO PANEL: Coral has %d points there" % n)
    for users, (right, down) in LABELS.items():
        x, y = coral[USERS.index(users)]
        panel = swap(r'<text x="[\d.]+" y="[\d.]+"(?=[^>]*>%du<)' % users, '<text x="%.1f" y="%.1f"' % (x + right, y + down), panel)
    panel = swap(r"(?<=>)[\d.]+-[\d.]+×(?=<)", "%.2f-%.2f×" % tuple(ends), panel)
    panel = swap(r"(?<=>)Peak [\d.,]+ vs [\d.,]+ tok/s(?=<)", "Peak %s vs %s tok/s" % tuple(top), panel)
    return swap(r'(<text x="278" y="240"[^>]*>)[^<]*(?=<)', re.search(r'<text x="278" y="240"[^>]*>', panel)[0] + (VERDICT if found_none else ""), panel)


def picture_of(data, picture):
    """The picture as DATA has it, and the titles of the panels that changed."""
    if not data:
        raise Fault("NO DATA: no panel is named")
    parts, changed = re.split(r'(?=<g transform="translate\(\d+,\d+\)"><rect x="0" y="0" width="290")', picture), []
    for title, row in data.items():
        at = [i for i, p in enumerate(parts) if ">%s<" % title in p]
        if len(at) != 1:
            raise Fault("NO PANEL: the picture has %d panels '%s'" % (len(at), title))
        new = redraw(parts[at[0]], title, row)
        if new != parts[at[0]]:
            changed.append(title)
        parts[at[0]] = new
    return "".join(parts), changed


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--check", action="store_true")
    ask.add_argument("--data", type=Path, default=DATA)
    ask.add_argument("--picture", type=Path, default=PICTURE)
    a = ask.parse_args()
    new, changed = picture_of(json.loads(a.data.read_text()), a.picture.read_text())
    if a.check and changed:
        raise Fault("STALE: %s: the data has other numbers; tests/hardware/bench/repro/lib/readme_picture.py redraws it" % ", ".join(changed))
    if changed:
        a.picture.write_text(new)
    print("the picture has the data's numbers" + ("; redrawn: " + ", ".join(changed) if changed else ""))


if __name__ == "__main__":
    try:
        main()
    except Fault as e:
        sys.exit(str(e))
