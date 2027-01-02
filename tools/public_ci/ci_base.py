#!/usr/bin/env python3
"""What a push run has to look at: the files that differ since the last commit of that branch whose run was green, and never less than what the push itself brought.

  of_push(event, workflow)  -> (paths, or why they are not known; the range in words)

The base is the last green commit on the same branch that stands before this one, so a red is asked again until it is cured. Where that one is newer than the push's `before`, the base is `before`. Without a green one it is `before` too.
Where `before` cannot be used (missing, zero, not here, no ancestor), the first parent stands for it only when the event proves that the push has exactly one commit. In every other case everything is asked."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

WS = Path(__file__).resolve().parents[2]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(WS), *args], capture_output=True, text=True, check=True).stdout


def ancestor(a: str, b: str) -> bool:
    """Whether commit A is here and is B or stands before it. A shallow history that does not reach A says no."""
    kind = subprocess.run(["git", "-C", str(WS), "cat-file", "-t", a], capture_output=True, text=True)
    return kind.returncode == 0 and kind.stdout.strip() == "commit" and subprocess.run(["git", "-C", str(WS), "merge-base", "--is-ancestor", a, b], capture_output=True).returncode == 0


def branch_of(event: dict | None = None, env: dict[str, str] | None = None) -> str | None:
    """The branch name for this run from event['ref'] or GITHUB_REF; None when the ref is not a branch."""
    src = os.environ if env is None else env
    ref = (event.get("ref") if isinstance(event, dict) else None) or src.get("GITHUB_REF") or ""
    if ref:
        return ref.removeprefix("refs/heads/") if ref.startswith("refs/heads/") and len(ref) > len("refs/heads/") else None
    if name := src.get("GITHUB_REF_NAME"):
        return name if src.get("GITHUB_REF_TYPE", "branch") in ("", "branch") else None
    return "main"


def green_runs(workflow: str, branch: str = "main") -> list[str]:
    """The commits of BRANCH on which WORKFLOW ended green, by GitHub's own list; an error when it cannot be read."""
    if not branch:
        return []
    url = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/{workflow}/runs?branch={urllib.parse.quote(branch, safe='')}&status=success&per_page=100"
    ask = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
    for left in (2, 1, 0):
        try:
            with urllib.request.urlopen(ask, timeout=30) as r:
                runs = json.load(r)["workflow_runs"]
            break
        except (OSError, ValueError):
            if not left:
                raise
            time.sleep(5)
    return [x["head_sha"] for x in runs if x["conclusion"] == "success" and x["head_branch"] == branch and x["event"] in ("push", "workflow_dispatch") and x["path"] == f".github/workflows/{workflow}"]


def pushed_from(event: dict, after: str) -> tuple[str | None, str]:
    """The commit that this push stands on, and how that is known; None: it is not."""
    before = event.get("before") or ""
    if before.strip("0") and ancestor(before, after) and before != after:
        return before, f"the push's own `before` {before[:12]}"
    commits = event.get("commits")
    if event.get("forced") is False and event.get("after") == after and isinstance(commits, list) and len(commits) == 1 and commits[0].get("id") == after:
        parents = git("rev-list", "--parents", "-n", "1", after).split()[1:]
        if parents and ancestor(parents[0], after):
            return parents[0], f"the first parent {parents[0][:12]}, for the push has one commit and its `before` cannot be used"
    return None, "the push's `before` cannot be used, and the event does not prove that it has one commit"


def of_push(event: dict, workflow: str, greens=green_runs) -> tuple[list[str] | str, str]:
    after = git("rev-parse", "HEAD").strip()
    branch = branch_of(event)
    try:
        start, how = pushed_from(event, after)
        if start is None:
            return how, f"everything at {after[:12]}"
        if branch is None:
            known, how = [], f"{how}; push ref is not a branch"
        else:
            try:
                known = [g for g in dict.fromkeys(greens(workflow, branch)) if ancestor(g, after)]
            except (OSError, KeyError, ValueError, TypeError) as e:
                known, how = [], f"{how}; the green runs cannot be read ({type(e).__name__})"
        last = min(known, key=lambda g: int(git("rev-list", "--count", f"{g}..{after}")), default=None)
        base = last if last and ancestor(last, start) else start
        why = f"the last green commit of {branch} {last[:12]}" if base == last else f"{how}; the last green commit {last[:12]} is newer" if last else f"{how}; no green commit is known"
        paths = {p for b in {base, start} for p in git("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", b, after).split("\0") if p}
    except (subprocess.CalledProcessError, UnicodeDecodeError, OSError, ValueError) as e:
        return f"git does not say what changed ({type(e).__name__})", f"everything at {after[:12]}"
    return sorted(paths) or "git names no changed file", f"{base[:12]}..{after[:12]}: {why}"
