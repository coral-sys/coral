#!/usr/bin/env python3
"""Decides whether a Nightly trigger should run the full suite, and reports when the last full green Nightly is overdue. (Python 3.11 standard library; no git needed.)

  nightly_when.py --github-output FILE [--summary FILE]      writes works=true|false and day=N (UTC day) for nightly_run.py plan

GitHub can delay scheduled runs on public repositories by hours or drop them, so nightly.yml uses two schedules and calls this script first. A run's night is the UTC day it was created, regardless of queue delay. A
scheduled trigger skips only when another run on main of this workflow for the same UTC day is already active, or finished (green or red) after uploading its plan artifact. Cancelled runs, runs that failed before
planning, and unreadable API responses never cause a skip. Manual runs and reruns always run in full.

Because GitHub marks skipped runs as successful, only a full green run uploads the `nightly-<commit>` artifact as its last step, and `late` counts nothing else."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

WORKFLOW = "nightly.yml"
FULL = re.compile(r"nightly-([0-9a-f]{40})")
AT_WORK = {"queued", "in_progress", "pending", "waiting", "requested"}
ENDED = {"success": "green", "failure": "red", "timed_out": "red"}
LATE_H = 40  # two full runs stood up to 37 hours apart in repositories like ours, by GitHub's lateness alone
LOOKS = 12  # so many runs are looked at for their artifacts: each is a question of its own to GitHub
WITHIN = 60.0  # seconds


def asked(url: str) -> dict:
    ask = urllib.request.Request(f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/{url}",
                                 headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
    with urllib.request.urlopen(ask, timeout=10) as r:
        return json.load(r)


def second(r: dict) -> float:
    """When GitHub created the run. A run that is started again keeps it."""
    at = datetime.fromisoformat(r["created_at"])
    if at.tzinfo is None:
        raise ValueError("a time without its zone")
    return at.timestamp()


def night(r: dict) -> int:
    return int(second(r)) // 86400


def ours(ask) -> list[dict]:
    """The newest runs of this workflow for main of this repository, by timer or by hand, the newest first."""
    here = os.environ["GITHUB_REPOSITORY"]
    return sorted((r for r in ask(f"workflows/{WORKFLOW}/runs?branch=main&per_page=50")["workflow_runs"]
                   if r["event"] in ("schedule", "workflow_dispatch") and r["head_branch"] == "main" and r["path"].split("@")[0] == f".github/workflows/{WORKFLOW}"
                   and {r["repository"]["full_name"], r["head_repository"]["full_name"]} == {here}), key=lambda r: -r["id"])


def artifacts(r: dict, ask) -> list[dict]:
    return [a for a in ask(f"runs/{r['id']}/artifacts?per_page=100")["artifacts"] if a["workflow_run"]["id"] == r["id"]]


def by_hand(r: dict) -> bool:
    return r["event"] == "workflow_dispatch" or r["run_attempt"] > 1


def link(r: dict) -> str:
    return f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{r['id']}"


def state(r: dict, ask) -> str:
    """`at work`, `green` or `red` of a run that does its night or did it; empty: it does not count."""
    if r["status"] in AT_WORK and r["conclusion"] is None:
        return "at work"
    if r["status"] == "completed" and r["conclusion"] in ENDED and any(a["name"] == "plan" for a in artifacts(r, ask)):
        return ENDED[r["conclusion"]]
    return ""


def decide(own: int, attempt: int, event: str, ask=asked, now: float | None = None) -> tuple[bool, int, str, list[str]]:
    """Whether the run OWN works; its night; how loud that is said, in GitHub's words; and what is said."""
    day = int(time.time() if now is None else now) // 86400
    try:
        day = night(ask(f"runs/{own}"))
        if event != "schedule" or attempt > 1:
            return True, day, "notice", ["Manual run: running the full Nightly."]
        for r in ours(ask):
            # Of two timed starts the earlier one works, whichever GitHub lets in first: else each could leave it to the other.
            if r["id"] == own or night(r) != day or r["status"] != "completed" and not by_hand(r) and r["id"] > own:
                continue
            if how := state(r, ask):
                loud, says = {"red": ("error", f"Tonight's full Nightly FAILED: {link(r)}"), "green": ("notice", f"Tonight's full Nightly passed: {link(r)}"),
                              "at work": ("notice", f"Tonight's full Nightly is still running (result pending): {link(r)}")}[how]
                return False, day, loud, [says, "This trigger ran nothing and does not report a pass or failure of its own."]
    except Exception as e:  # whatever it is: only a clear yes leaves the night to another run
        return True, day, "warning", [f"Could not read GitHub workflow runs ({type(e).__name__}); running the full Nightly."]
    return True, day, "notice", ["No other run has covered tonight: running the full Nightly."]


def overdue(ask, now: float) -> list[str]:
    red = ""
    looked = 0
    for r in ours(ask):
        if r["status"] != "completed" or r["conclusion"] not in ENDED or red and ENDED[r["conclusion"]] == "red":
            continue
        if looked == LOOKS:
            break
        looked += 1
        had = artifacts(r, ask)
        if ENDED[r["conclusion"]] == "red":
            red = f" A newer full run FAILED: {link(r)}" if any(a["name"] == "plan" for a in had) else ""
            continue
        full = [a for a in had if (m := FULL.fullmatch(a["name"])) and m[1] == r["head_sha"]]
        if any(a["expired"] is not False for a in full):
            return [f"Nightly: last full green run is unknown because its artifact has expired.{red}"]
        if full:
            hours = (now - second(r)) / 3600
            return [f"Nightly: no full green run in the last {hours:.0f} hours (last full green run: {link(r)}).{red}"] if hours > LATE_H else []
    return [f"Nightly: no full green run found in the last {looked} completed runs.{red.replace('A newer', 'A')}"]  # newer than what, when none is known


def late(ask=asked, now: float | None = None, within: float = WITHIN) -> list[str]:
    """One line when no full Nightly has been green for LATE_H hours, or when that is not known; else nothing. It stands in the last job of Verify: so it never raises, and it ends WITHIN seconds whatever GitHub does."""
    said: list[list[str]] = []
    unknown = lambda e: [f"Nightly: last full green run is unknown because GitHub's run list could not be read ({e})."]

    def look() -> None:
        try:
            said.append(overdue(ask, time.time() if now is None else now))
        except Exception as e:
            said.append(unknown(type(e).__name__))
    # Beside this thread: the time limit of a question counts from byte to byte, so an answer that trickles in could last for ever.
    by = threading.Thread(target=look, daemon=True)
    by.start()
    by.join(within)
    return said[0] if said else unknown("TimeoutError")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--github-output", type=Path, required=True)
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    works, day, loud, lines = decide(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]), os.environ["GITHUB_EVENT_NAME"])
    print("\n".join(lines))
    print(f"::{loud} title=Nightly::{' '.join(lines)}")  # GitHub shows it at the top of the run's page, and a red one as an error without making this start red
    if a.summary:
        with a.summary.open("a") as f:
            f.write("\n\n".join(lines) + "\n")
    with a.github_output.open("a") as f:
        f.write(f"day={day}\nworks={str(works).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
