#!/usr/bin/env python3
"""plot_grid.py OUT [--svg FILE] [--html FILE] [--md FILE] [--cols 3]: one panel a deployment, out of every OUT/<deployment>/scores.json.

Tokens a second for one user, on a log scale since one user sees some fifty times what 32 see, against answer tokens a second of one GPU: a point for each number of active users, a line
for each server. Beneath it, small, the prompt tokens that a server computed a second a GPU. A point is the mean of the starts, and its thin lines reach from the lowest start to the highest. Under
a panel stand the number of starts and what `deployments/` has as its "note". A
Coral that is not a verified build is named so and drawn with dashes and hollow points. No level is left out: a server
without a number at a level is refused. The HTML page holds the same picture and the table of its points. The files go
to OUT/grid.svg and OUT/grid.html unless named; --md writes the tables and their words as Markdown. What accuracy.py found of a deployment (accuracy.json beside its
scores) stands over its table; where nobody asked, the page says that. Python 3 standard library only.
"""

import argparse
import glob
import html
import json
import math
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

SCHEMA = score.SCHEMA
X, Y = "user_tokens_per_s", "window_gpu_answer_tokens_per_s"
PROMPTS = "level_gpu_computed_prompt_tokens_per_s"
X_LABEL, Y_LABEL = "Speed for one user (tokens/s, log scale)", ("Answer tokens/s per GPU",)
PROMPTS_LABEL = ("Computed prompt", "tokens/s per GPU")
COLORS = {"coral": "#d1495b", "vllm": "#1f6fb5"}  # told apart with each common colour weakness too
WIDTH, HEIGHT = 520, 606
LEFT, RIGHT, TOP = 72, 16, 60  # above the plot: the title, and under it the legend, where no point can lie
HIGH, GAP, SMALL = 280, 34, 110  # the plot, the small plot under it, and what is between them
STYLE = ("text{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;fill:#222}"
         ".title{font-size:14px;font-weight:600}.tick{font-size:11px;fill:#555}.label{font-size:12px;fill:#333}"
         ".users{font-size:10px}.under{font-size:10.5px;fill:#555}.legend{font-size:12px}.grid{stroke:#e5e5e5;stroke-width:1}"
         ".axis{stroke:#888;stroke-width:1}.level{fill:none;stroke-width:2;stroke-linejoin:round}")
NOTE = ("Each dot is one number of active users, written beside it. At every number both servers play the same requests. X: "
        "the tokens behind the first packet over the seconds they took. Y: answer tokens per second per GPU while all "
        "users are busy. The small plot: the prompt tokens per second per GPU that a server computed and did not find in its "
        "prefix cache, over the whole level. An answer ends where the model ends it or at the recorded length. A dot is the mean of the "
        "starts, its thin lines reach from the lowest start to the highest. Up and to the right is better. Dashes and "
        "hollow dots: an unverified test build.")


def load(path):
    """The scores of one deployment, whole."""
    with open(path) as f:
        scores = json.load(f)
    if scores.get("schema") != SCHEMA:
        raise ValueError("%s is not a %s file (schema=%r)" % (path, SCHEMA, scores.get("schema")))
    for level in scores["levels"]:
        for server in COLORS:
            for start in level[server]["starts"]:
                if start[X] is None or start[Y] is None:
                    raise ValueError("%s: %s has a start without a number at %d users" % (
                        scores["deployment"], server, level["users"]))
    beside = os.path.join(os.path.dirname(path), "accuracy.json")
    if os.path.exists(beside):
        with open(beside) as f:
            scores["accuracy"] = json.load(f)
    return scores


def accuracy(scores):
    """What is known of the answers, in a sentence."""
    a = scores.get("accuracy")
    if not a:
        return "Nobody has scored these answers against the reference model yet."
    tokens = {server: a["limits"][0][server]["tokens"] for server in COLORS}
    over = {x["limit"]: x for x in a["limits"]}[1.0]
    word = {"GREEN": "no difference between the servers was found", "RED": "RED: " + ", ".join(a["red"]),
            "NOT ASKED": "too few sessions to judge"}[a["word"]]
    return ("Answers scored against the reference model, {:,} tokens of Coral and {:,} of vLLM: {}. Tokens over 1 nat under its "
            "best: {} and {}; the furthest {:.2f} and {:.2f}.").format(
                tokens["coral"], tokens["vllm"], word, over["coral"]["over"], over["vllm"]["over"], a["furthest"]["coral"],
                a["furthest"]["vllm"])


def is_test_build(scores):
    return scores["build"]["coral"] != "served"


def name(scores, server):
    if server == "vllm":
        return "vLLM"
    return "Coral, unverified test build" if is_test_build(scores) else "Coral, verified"


def behind(scores):
    """Every number of the table in which Coral's mean is worse than vLLM's, by a hundredth or more."""
    out = []
    for field, words, more_is_better in (
            (X, "speed for one user", True), (Y, "answer tokens/s per GPU", True), ("first_token_s_mean", "mean first token", False),
            ("first_token_s_median", "median first token", False), ("first_token_s_p99", "99th of 100 first tokens", False),
            ("token_s_p99", "99th of 100 times a token", False), ("request_s_mean", "mean whole answer", False),
            ("request_s_p99", "99th of 100 whole answers", False)):
        for level in scores["levels"]:
            ours, theirs = (level[server]["mean"][field] for server in ("coral", "vllm"))
            if (theirs / ours if more_is_better else ours / theirs) >= 1.01:
                show, scale = ("{:,.1f} for {:,.1f}", 1) if more_is_better else (
                    "{:,.0f} ms for {:,.0f} ms", 1e3) if field.startswith("token_s") else ("{:,.2f} s for {:,.2f} s", 1)
                out.append("%s at %d user%s (%s)" % (words, level["users"], "" if level["users"] == 1 else "s", show.format(
                    ours * scale, theirs * scale)))
    return "Coral is behind in: %s." % "; ".join(out) if out else "Coral is behind in no number of this table."


def title(scores):
    return "%s, %d %s%s" % (scores["model"], scores["gpus"], scores["gpu_kind"] + ("" if scores["gpus"] == 1 else "s"),
                            " (DRY RUN, stand-in servers)" if scores["dry_run"] else "")


def ratio(scores):
    """How much of the work is prompts, in a sentence; None where a server does not count what it finds in its cache."""
    each = [level[server]["mean"]["computed_prompt_tokens_an_answer_token"] for level in scores["levels"] for server in COLORS]
    if None in each:
        return None
    low, high = ("%.0f" % f(each) if f(each) >= 10 else "%.1f" % f(each) for f in (min, max))
    return "The servers compute %s prompt tokens for one answer token." % (low if low == high else low + " to " + high)


def under(scores):
    """What the picture has to say beside its points."""
    each = {len(level[server]["starts"]) for level in scores["levels"] for server in COLORS}
    starts = "One start a side." if each == {1} else "Mean of %s starts a side." % " or ".join(map(str, sorted(each)))
    lines = textwrap.wrap(" ".join(filter(None, (starts, ratio(scores), scores.get("note")))), 92)
    if len(lines) > 5:
        raise ValueError("%s: its note does not fit into five lines" % scores["deployment"])
    return lines


def ticks(most, count=5):
    """Round values from 0 to the first that is not under `most`."""
    raw = (most or 1) / count
    size = 10 ** math.floor(math.log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw)
    return [round(i * step, 10) for i in range(math.ceil(round(most / step, 9)) + 1)] if most else [0, 1]


def log_ticks(low, high):
    """The 1, 2 and 5 of every power of ten from low to high; more where that is under four."""
    powers = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    for steps in ((1, 2, 5), (1, 1.5, 2, 3, 4, 5, 7)):
        out = [t * 10.0**p for p in powers for t in steps if low <= t * 10.0**p <= high]
        if len(out) > 3:
            break
    return out


def line(a, b, c, d, more):
    return '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" %s/>' % (a, b, c, d, more)


def text(x, y, words, more):
    return '<text x="%.1f" y="%.1f" %s>%s</text>' % (x, y, more, html.escape(words))


def apart(places, least=14):
    """Where labels stand whose points lie at `places`: neighbours closer than `least` are moved apart, each by half."""
    out = sorted(places)
    for _ in range(50):
        for i, (a, b) in enumerate(zip(out, out[1:])):
            if b - a < least:
                out[i], out[i + 1] = (a + b - least) / 2, (a + b + least) / 2
    return dict(zip(sorted(places), out))


def chart(scores, field, label, x0, top, high):
    """One plot of `field` over the speed for one user, between `top` and `top + high`: (its elements, its middle)."""
    starts = [s for level in scores["levels"] for server in COLORS for s in level[server]["starts"]]
    ys = ticks(1.05 * max(s[field] for s in starts), 5 if high > 150 else 2)
    low, most = min(s[X] for s in starts) / 1.3, max(s[X] for s in starts) * 1.3
    left, right, floor = x0 + LEFT, x0 + WIDTH - RIGHT, top + high
    at_x = lambda v: left + (right - left) * math.log(v / low) / math.log(most / low)
    at_y = lambda v: floor - high * v / ys[-1]
    out = []
    for v in log_ticks(low, most):
        out += [line(at_x(v), floor, at_x(v), top, 'class="grid"'),
                text(at_x(v), floor + 16, "{:,g}".format(v), 'class="tick" text-anchor="middle"')]
    for v in ys:
        out += [line(left, at_y(v), right, at_y(v), 'class="grid"'),
                text(left - 6, at_y(v) + 4, "{:,.0f}".format(v) if v >= 10 else "%g" % v, 'class="tick" text-anchor="end"')]
    out += [line(left, floor, right, floor, 'class="axis"'), line(left, floor, left, top, 'class="axis"')]
    for i, words in enumerate(label):
        x, y = x0 + 14 + 13 * i, (floor + top) / 2
        out.append(text(x, y, words, 'class="label" text-anchor="middle" transform="rotate(-90 %.1f %.1f)"' % (x, y)))
    for k, (server, color) in enumerate(COLORS.items()):
        hollow = server == "coral" and is_test_build(scores)
        dashes = ' stroke-dasharray="6 4"' if hollow else ""
        points = [(level["users"], level[server]["mean"], level[server]["starts"]) for level in scores["levels"]]
        out.append('<polyline class="level" stroke="%s"%s points="%s"/>' % (color, dashes, " ".join(
            "%.1f,%.1f" % (at_x(m[X]), at_y(m[field])) for _, m, _ in points)))
        label_at = apart([at_x(m[X]) for _, m, _ in points])
        for users, mean, each in points:
            x, y = at_x(mean[X]), at_y(mean[field])
            thin = 'stroke="%s" stroke-width="1"' % color
            out += [line(at_x(min(s[X] for s in each)), y, at_x(max(s[X] for s in each)), y, thin),
                    line(x, at_y(min(s[field] for s in each)), x, at_y(max(s[field] for s in each)), thin),
                    '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="1.5"><title>%s</title></circle>' % (
                        x, y, "white" if hollow else color, color, html.escape("%s, %d users: %s tokens/s for one user, "
                        "%s: %s" % (name(scores, server), users, "{:,.1f}".format(mean[X]), " ".join(label),
                                    "{:,.1f}".format(mean[field]))))]
            # vLLM's labels stand below its line, so that two close lines keep theirs apart.
            out.append(text(label_at[x], y + (17 if k else -9), str(users), 'class="users" text-anchor="middle"'))
    return out, (left + right) / 2


def panel(scores, x0, y0):
    """One deployment's panel: the plot, a small one of the prompt tokens beneath it, and words."""
    out = ['<g class="panel">', text(x0 + LEFT, y0 + 22, title(scores), 'class="title"')]
    out += chart(scores, Y, Y_LABEL, x0, y0 + TOP, HIGH)[0]
    for k, (server, color) in enumerate(COLORS.items()):
        x, y = x0 + LEFT + 215 * k, y0 + 40
        dashes = ' stroke-dasharray="6 4"' if server == "coral" and is_test_build(scores) else ""
        out += [line(x, y, x + 18, y, 'stroke="%s" stroke-width="2"%s' % (color, dashes)),
                text(x + 24, y + 4, name(scores, server), 'class="legend"')]
    floor = y0 + TOP + HIGH
    if ratio(scores) is not None:
        out += chart(scores, PROMPTS, PROMPTS_LABEL, x0, floor + GAP, SMALL)[0]
        floor += GAP + SMALL
    out.append(text(x0 + (LEFT + WIDTH - RIGHT) / 2, floor + 36, X_LABEL, 'class="label" text-anchor="middle"'))
    out += [text(x0 + 24, floor + 54 + 14 * i, words, 'class="under"') for i, words in enumerate(under(scores))]
    return out + ["</g>"]


def svg(every, cols):
    cols = min(cols, len(every))
    wide, high = cols * WIDTH, math.ceil(len(every) / cols) * HEIGHT
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (wide, high, wide, high),
           "<style>%s</style>" % STYLE, '<rect width="100%" height="100%" fill="white"/>']
    for i, scores in enumerate(every):
        out += panel(scores, i % cols * WIDTH, i // cols * HEIGHT)
    return "\n".join(out + ["</svg>"]) + "\n"


HEAD = ("Server", "users", "tokens/s, one user", "lowest to highest start", "answer tokens/s per GPU", "lowest to highest start",
        "computed prompt tokens/s per GPU", "first token, s, mean", "median", "99th of 100", "time a token, ms, 99th of 100",
        "whole answer, s, mean", "99th of 100", "answer tokens",
        "answers that ended before the recorded length")


def rows(scores):
    """The table's cells, as texts."""
    for server in COLORS:
        for level in scores["levels"]:
            m, each = level[server]["mean"], level[server]["starts"]
            span = lambda k: "%s to %s" % tuple("{:,.1f}".format(f(s[k] for s in each)) for f in (min, max))
            yield (name(scores, server), str(level["users"]), "{:,.1f}".format(m[X]), span(X), "{:,.1f}".format(m[Y]), span(Y),
                   "-" if m[PROMPTS] is None else "{:,.0f}".format(m[PROMPTS]), "%.2f" % m["first_token_s_mean"],
                   "%.2f" % m["first_token_s_median"], "%.2f" % m["first_token_s_p99"], "{:,.0f}".format(1e3 * m["token_s_p99"]),
                   "%.2f" % m["request_s_mean"], "%.2f" % m["request_s_p99"], "{:,.0f}".format(m["answer_tokens"]),
                   "%.0f of %d" % (m["ended_sooner"], m["requests"]))


def words(scores):
    return " ".join([*under(scores), behind(scores), accuracy(scores)])


def table(scores):
    row = lambda tag, cells: "<tr>%s</tr>" % "".join("<%s>%s</%s>" % (tag, html.escape(c), tag) for c in cells)
    return "<h2>%s</h2>\n<p>%s</p>\n<div class=\"wide\"><table>\n%s\n</table></div>\n" % (html.escape(title(scores)), html.escape(words(scores)), "\n".join(
        [row("th", HEAD), *(row("td", cells) for cells in rows(scores))]))


def markdown(every):
    """Every table with its words, for a page of a repository that holds no picture. No commit is named: a page outlives the repository that has it; scores.json has it."""
    out = []
    for scores in every:
        out.append("%s## %s\n\n%s vLLM %s.\n\n| %s |\n|---|%s\n" % (
            "\n" if out else "", title(scores), words(scores), scores["version"]["vllm"], " | ".join(HEAD),
            "---:|" * (len(HEAD) - 1)))
        out += ["| %s |\n" % " | ".join(cells) for cells in rows(scores)]
        out.append("\n[The bar](performance.md#the-bar), each metric over vLLM's, 1.00 or more: %s" % score.bar_table([(x["users"], x["bar"]) for x in scores["levels"]]))
    return "".join(out)


def page(every, cols, heading):
    return ('<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>%s</title>\n<style>body{font-family:-apple-system,'
            "'Segoe UI',Helvetica,Arial,sans-serif;margin:24px;color:#222;background:#fff}p{max-width:60em}svg{max-width:100%%;"
            "height:auto}.wide{overflow-x:auto}table{border-collapse:collapse;font-size:12px}th,td{padding:4px 7px;text-align:right;border-bottom:"
            "1px solid #e5e5e5;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}</style></head>"
            "<body>\n<h1>%s</h1>\n<p>%s</p>\n%s\n%s</body></html>\n" % (
                html.escape(heading), html.escape(heading), html.escape(NOTE), svg(every, cols), "".join(map(table, every))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--svg")
    ap.add_argument("--html")
    ap.add_argument("--md")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--title", default="Coral and vLLM 0.34.0 at 1 to 32 active users")
    args = ap.parse_args(argv)
    every = [load(p) for p in sorted(glob.glob(os.path.join(args.out, "*", "scores.json")))]
    if not every:
        sys.exit("no scores.json under %s" % args.out)
    if len({title(s) for s in every}) != len(every):
        sys.exit("two deployments have one title: %s" % ", ".join(s["deployment"] for s in every))
    with open(args.svg or os.path.join(args.out, "grid.svg"), "w") as f:
        f.write(svg(every, args.cols))
    with open(args.html or os.path.join(args.out, "grid.html"), "w") as f:
        f.write(page(every, args.cols, args.title))
    if args.md:
        with open(args.md, "w") as f:
            f.write(markdown(every))
    print("drew %d deployments at %s users" % (len(every), ", ".join(sorted({str(x["users"]) for s in every for x in s["levels"]}, key=int))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
