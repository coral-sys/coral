#!/usr/bin/env python3
"""What the text of a request lacks, asked of all such rules together in the first seconds of its check.

  text_lines.py --workspace WS --base REV   (body: as cap_delta.read_pr_body)
        one line with every line that the text lacks, each in its rule's own words, for the author to add at once; nothing when none is missing. It judges nothing: the gates of lint.sh ask the same rules later. Of the planted
        controls it knows by the texts alone which are gone or have another edit, not which one is refused at another place now.

On 29 December 2026 18 of 741 red checks were red by such lines and nothing else: 12 by a planted control without its line, 3 by `driver-run:`.
Exit status: 0, or 2 when it cannot read what it needs."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_delta  # noqa: E402

ASK_S = 20  # an asker that takes longer is left to its gate
# The findings that a line of the text answers, by their rule and the words with which they begin. A new such rule has a line here, or it is said only by its gate.
RULES = {"driver-runs": "", "could-be-proved": "", "stop-list": "the pull request adds ", "prsize": "the pull request "}
FINDING = re.compile(r"^error(?:\[(?P<rule>[\w-]+)\])?: ?(?P<what>.*)")
NAMED = re.compile(r"^[\s`>*-]*control-(?:changed|retired):(.*)$", re.M)


def controls(top: Path, base: str, body: str) -> str:
    """The planted controls that the change takes away or edits and that the text does not name (a `*` at the end stands for the rest of a name)."""
    sys.path.insert(0, str(top / "ci/hooks"))
    import early_lint  # noqa: PLC0415
    changed = early_lint.git(top, "diff", "--name-only", "--no-renames", base, "HEAD").splitlines()
    names = [w.strip("`,") for m in NAMED.finditer(body) for w in m[1].split() if w.strip("`").startswith("PF-")]
    said = lambda i: any(i == n or n.endswith("*") and i.startswith(n[:-1]) for n in names)  # noqa: E731
    out = [(word, missing) for word, ids in early_lint.control_lines(top, base, changed).items() if (missing := [i for i in ids if not said(i)])]
    return "; ".join(f"`{word}: <id>, <why>` for {', '.join(ids[:12])}{f' and {len(ids) - 12} more' if len(ids) > 12 else ''}" for word, ids in out)


def lacks(ws: Path, base: str) -> list[str]:
    body, _ = cap_delta.read_pr_body()
    if body is None:
        return []
    top = Path(subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    since = subprocess.run(["git", "-C", str(ws), "merge-base", base, "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def ask(tool: str) -> list[str]:
        try:
            p = subprocess.run([sys.executable, str(HERE / tool), "--workspace", str(ws), "--base", base], capture_output=True, text=True, errors="replace", timeout=ASK_S)
        except (subprocess.TimeoutExpired, OSError):
            return []
        return [f"{m['rule']}: {m['what']}" for ln in p.stdout.splitlines() + p.stderr.splitlines() if (m := FINDING.match(ln)) and m["rule"] in RULES and m["what"].startswith(RULES[m["rule"]])]

    def kept() -> list[str]:
        try:
            return [f"sites: {x}" for x in [controls(top, since, body)] if x]
        except Exception as e:  # noqa: BLE001 (the gate asks it)
            print(f"text_lines: the planted controls are not known: {str(e)[:200]}", file=sys.stderr)
            return []

    with ThreadPoolExecutor() as ex:
        parts = [ex.submit(ask, t) for t in ("driver_runs.py", "pr_size.py", "stop_list.py", "could_be_proved.py")] + [ex.submit(kept)]
        return list(dict.fromkeys(x for p in parts for x in p.result()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", type=Path, default=HERE.parent)
    ap.add_argument("--base", required=True)
    a = ap.parse_args(argv)
    try:
        print(" || ".join(x[:700] for x in lacks(a.workspace.resolve(), a.base)), end="")
    except (OSError, subprocess.SubprocessError) as e:
        print(f"text_lines: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
