#!/usr/bin/env python3
"""Is the pre-merge bar (tools/bar.sh) within its time budget? Reads recent bar timings, prints the p50 and p90 of the
bars' total seconds and the slowest step, and exits 1 with one `BREACH: <step> <secs>s` line per breach.

  bar_health.py [--hours H] [--last N] [--total-p50 S] [--total-p90 S] [--total-max S] [--step-p90 S] [--min-bars N] PATH...

PATH is a timing log (one line per bar, as bar.sh appends to BAR_TIME_LOG, bar-times.log beside CARGO_TARGET_DIR, for
every pre-merge run, and to BAR_SLOW_LOG, slow-bars.log, for each run over budget), a bar log directory or its
summary.txt, a directory holding any of them (a slot's target directory: its bar-times.log and bar/*/summary.txt, or,
with neither, its slow-bars.log, which holds only the slow bars), or `-` for log lines on stdin (`ssh HOST cat
.../bar-times.log | bar_health.py -`). A bar seen twice (the same head at the same minute) counts once.

A log line: `<UTC time> head=<sha> base=<sha> host=<name> total=<s> overhead=<s> <step>=<s> ...`.

Breaches, over the bars of the last H hours (default 24), at most the newest N (default 200):
  - the bars' total p90 over --total-p90 (default 180 s, the bar's p90 target): `BREACH: <step> <secs>s`, naming the
    step with the highest p90 (the top culprit) and its p90;
  - the bars' total p50 over --total-p50 (default 90 s) or their slowest total over --total-max (default 240 s, the
    ceiling): `BREACH: total p50|max <secs>s`;
  - a non-Verus step whose p90 over the bars that ran it (more than 0 s) is over --step-p90 (default 60 s):
    `BREACH: <step> <secs>s`, one line each, slowest first. The Verus steps (verus, dependents-check, cost, controls)
    verify the edited crates and are judged by the total alone.
Percentiles are nearest-rank. Fewer than --min-bars bars (default 3) is no verdict: exit 0, said so.
Exit 0: healthy (or too few bars); 1: a breach; 2: no bar timing found, or a usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import sys
from pathlib import Path

VERUS_STEPS = frozenset({"verus", "dependents-check", "cost", "controls"})
LINE_KEYS = frozenset({"head", "base", "host", "total", "overhead"})
SUMMARY_HEAD = re.compile(r"^bar\.sh summary \(pre-merge\) for ([0-9a-f]{40})")
SUMMARY_ROW = re.compile(r"^(\S+)\s+(-|\d+)\s+(\d+)(?:\s|$)")
SUMMARY_TIME = re.compile(r"^time: total (\d+) s")
LOG_TIME = re.compile(r"/(?:[0-9a-f]{12})-(\d{8}T\d{6}Z)-\d+(?:/summary\.txt)?$")


def parse_line(line: str) -> dict | None:
    """One timing-log line as {"time", "head", "total", "steps": {step: secs}}; None for anything else."""
    parts = line.split()
    if len(parts) < 3:
        return None
    try:
        when = dt.datetime.strptime(parts[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
    if not kv.get("total", "").isdigit():
        return None
    steps = {k: int(v) for k, v in kv.items() if k not in LINE_KEYS and v.isdigit()}
    return {"time": when, "head": kv.get("head", ""), "total": int(kv["total"]), "steps": steps}


def parse_summary(path: Path) -> dict | None:
    """A bar.sh pre-merge summary.txt: its step rows and total; its time from the log directory's name, else the file's
    mtime. None when it is not a finished pre-merge summary."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    head, total, steps, in_table = "", None, {}, False
    for ln in text.splitlines():
        if m := SUMMARY_HEAD.match(ln):
            head, in_table = m[1], True
        elif m := SUMMARY_TIME.match(ln):
            total, in_table = int(m[1]), False
        elif in_table and not ln.startswith("step ") and (m := SUMMARY_ROW.match(ln)):
            steps[m[1]] = int(m[3])
    if not head or total is None:
        return None
    m = LOG_TIME.search(str(path))
    when = (dt.datetime.strptime(m[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc) if m else
            dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc))
    return {"time": when, "head": head, "total": total, "steps": steps}


def read(paths: list[str], stdin=None) -> list[dict]:
    """Every bar timing in `paths` (see the module doc), each bar once; `-` reads `stdin` (default: sys.stdin)."""
    bars: list[dict] = []

    def lines(text: str) -> None:
        bars.extend(b for b in map(parse_line, text.splitlines()) if b)

    for p in paths:
        if p == "-":
            lines((stdin or sys.stdin).read())
            continue
        path = Path(p)
        if path.is_dir():
            if (path / "summary.txt").is_file():
                b = parse_summary(path / "summary.txt")
                bars.extend([b] if b else [])
                continue
            # bar-times.log and the summaries hold every bar; slow-bars.log only the slow ones (a biased sample), so
            # it is read only when neither is there
            sums = sorted(path.glob("bar/*/summary.txt"))
            if (path / "bar-times.log").is_file():
                lines((path / "bar-times.log").read_text(errors="replace"))
            elif not sums and (path / "slow-bars.log").is_file():
                lines((path / "slow-bars.log").read_text(errors="replace"))
            for s in sums:
                b = parse_summary(s)
                bars.extend([b] if b else [])
        elif path.name == "summary.txt":
            b = parse_summary(path)
            bars.extend([b] if b else [])
        elif path.is_file():
            lines(path.read_text(errors="replace"))
    seen, out = set(), []
    for b in sorted(bars, key=lambda b: b["time"]):
        key = (b["head"], b["time"].replace(second=0))
        if key not in seen:
            seen.add(key)
            out.append(b)
    return out


def p(values: list[int], q: float) -> int:
    """The nearest-rank q-quantile (0 < q <= 1) of `values` (not empty)."""
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def verdict(bars: list[dict], total_p90: int, step_p90: int, total_p50: int = 90,
            total_max: int = 240) -> tuple[list[str], list[str]]:
    """The report lines and the BREACH lines (most important first) for `bars`."""
    totals = [b["total"] for b in bars]
    per: dict[str, list[int]] = {}
    for b in bars:
        for k, v in b["steps"].items():
            if v > 0:
                per.setdefault(k, []).append(v)
    p90s = {k: p(v, 0.9) for k, v in per.items()}
    culprit = max(p90s, key=lambda k: (p90s[k], k)) if p90s else "none"
    span = f"{bars[0]['time']:%Y-%m-%dT%H:%MZ}..{bars[-1]['time']:%Y-%m-%dT%H:%MZ}"
    report = [f"bar_health: {len(bars)} bars ({span}): total p50 {p(totals, 0.5)} s, p90 {p(totals, 0.9)} s; "
              f"top culprit: {culprit} (p90 {p90s.get(culprit, 0)} s)",
              "bar_health: step p90 (bars that ran it): "
              + ", ".join(f"{k} {v} s ({len(per[k])})" for k, v in sorted(p90s.items(), key=lambda kv: -kv[1]))]
    breaches = []
    if p(totals, 0.9) > total_p90:
        breaches.append(f"BREACH: {culprit} {p90s.get(culprit, 0)}s (total p90 {p(totals, 0.9)} s over {total_p90} s; "
                        f"top culprit)")
    if p(totals, 0.5) > total_p50:
        breaches.append(f"BREACH: total p50 {p(totals, 0.5)}s (over {total_p50} s)")
    if max(totals) > total_max:
        breaches.append(f"BREACH: total max {max(totals)}s (over the {total_max} s ceiling)")
    for k, v in sorted(p90s.items(), key=lambda kv: (-kv[1], kv[0])):
        if k not in VERUS_STEPS and v > step_p90 and not (breaches and breaches[0].startswith(f"BREACH: {k} ")):
            breaches.append(f"BREACH: {k} {v}s (non-Verus step p90 over {step_p90} s, {len(per[k])} bars)")
    return report, breaches


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", metavar="PATH")
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--total-p50", type=int, default=90)
    ap.add_argument("--total-p90", type=int, default=180)
    ap.add_argument("--total-max", type=int, default=240)
    ap.add_argument("--step-p90", type=int, default=60)
    ap.add_argument("--min-bars", type=int, default=3)
    ap.add_argument("--now", help=argparse.SUPPRESS)  # tests: the clock, as YYYY-MM-DDTHH:MM:SSZ
    a = ap.parse_args(argv)
    now = (dt.datetime.strptime(a.now, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc) if a.now
           else dt.datetime.now(dt.timezone.utc))
    every = read(a.paths)
    if not every:
        print("bar_health: no bar timing found in " + " ".join(a.paths), file=sys.stderr)
        return 2
    bars = [b for b in every if now - b["time"] <= dt.timedelta(hours=a.hours)][-a.last:]
    if len(bars) < a.min_bars:
        print(f"bar_health: {len(bars)} bars in the last {a.hours:g} h (of {len(every)} read), fewer than "
              f"{a.min_bars}: no verdict")
        return 0
    report, breaches = verdict(bars, a.total_p90, a.step_p90, a.total_p50, a.total_max)
    print("\n".join(breaches + report))
    return 1 if breaches else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
