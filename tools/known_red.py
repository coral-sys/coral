#!/usr/bin/env python3
"""The lint controls main fails today, by name: lint_controls.sh reports them as known-red instead of failing.

  known_red.py check [--list FILE] [--no-expiry]
  known_red.py judge --suite SUITE --rc RC --log LOG [--list FILE] [--no-stale] [ID...]

The list (lint_tests/known_red.toml) has one [[red]] table per failing test:

  [[red]]
  id = "coral/tools/test_lint.py::Class.test_name"   # suite path :: unittest id, as lint_controls.sh runs it
  reason = "what is wrong (a control planting into a deleted crate)"
  owner = "who fixes it"
  expires = 2026-12-18T12:00:00-08:00               # a TOML date-time with its offset

This is a label in CI, not a skip: every listed test still runs on every lint_controls.sh run and its output is
printed in full. Only the verdict changes, and only for that test: a run fails when a test fails that the list does
not name, and, with `check`, when an entry is past its expiry or malformed. A listed test that ran and passes (a stale
entry) is reported with a warning annotation naming its owner, never failed: the fix usually lands in another PR, and
failing every later run on it would block unrelated PRs; the entry's expiry still forces its removal.

`check` validates the list and, unless --no-expiry, refuses entries past their expiry. `judge` reads one suite run's
output (LOG, its exit code RC and the ids it was given, none for the whole suite) and exits 0 when the run's only
failures are listed tests, and reports listed tests that ran and passed (not with --no-stale: lint_controls.sh passes it on a
pre-merge run, whose CORAL_CONTROLS_BASE excuses cap findings the tree inherits, so a test main fails can pass there);
it prints one `known-red:` line per excused test. A run
whose failures cannot be read test by test (a crash, no `Ran N tests` line, fewer FAIL/ERROR blocks than counted, a
-j label marked FAIL with no block) fails whatever the list says.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_controls_basediff as basediff  # noqa: E402

LIST = HERE / "lint_tests" / "known_red.toml"
ID = re.compile(r"^(?P<suite>(?:coral/tools|ci)/test_\w+\.py)::(?P<test>[A-Za-z_]\w*\.test\w*)$")
RAN = re.compile(r"^Ran \d+ tests? in ")
FIELDS = ("id", "reason", "owner", "expires")


def load(path: Path) -> tuple[list[dict], list[str]]:
    """(the entries, the problems with the list's form)."""
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as err:
        return [], [f"{path.name}: unreadable ({err})"]
    problems, seen, entries = [], set(), []
    extra = sorted(set(data) - {"red"})
    if extra:
        problems.append(f"{path.name}: only [[red]] tables are read, not {', '.join(extra)}")
    for n, e in enumerate(data.get("red", []), 1):
        where = f"{path.name} entry {n}"
        if not isinstance(e, dict) or sorted(e) != sorted(FIELDS):
            problems.append(f"{where}: needs exactly the fields {', '.join(FIELDS)}")
            continue
        if not isinstance(e["id"], str) or not ID.match(e["id"]):
            problems.append(f"{where}: id {e['id']!r} is not SUITE::Class.test_name")
            continue
        where = f"{path.name} {e['id']}"
        if e["id"] in seen:
            problems.append(f"{where}: listed twice")
        seen.add(e["id"])
        for f in ("reason", "owner"):
            if not isinstance(e[f], str) or not e[f].strip():
                problems.append(f"{where}: empty {f}")
        if not isinstance(e["expires"], datetime.datetime) or e["expires"].tzinfo is None:
            problems.append(f"{where}: expires must be a TOML date-time with an offset, not {e['expires']!r}")
            continue
        entries.append(e)
    return entries, problems


def check(path: Path, expiry: bool, now: datetime.datetime | None = None, out=print) -> int:
    entries, problems = load(path)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    for p in problems:
        out(f"known-red: {p}")
    late = [e for e in entries if expiry and e["expires"] <= now]
    for e in late:
        out(f"known-red: {e['id']} expired at {e['expires'].isoformat()} (owner {e['owner']}): fix the test or "
            f"delete the entry; a new date needs its owner's reason")
    return 1 if problems or late else 0


def ran(test: str, ids: list[str]) -> bool:
    """Did a run given `ids` (none: the whole suite) run `test`? An id may name a test, a looped case of it or a
    class."""
    return not ids or any(i.split(" ")[0] in (test, test.split(".")[0]) for i in ids)


def judge(suite: str, rc: int, log: str, ids: list[str], path: Path, stale: bool = True, out=print) -> int:
    entries, problems = load(path)
    if problems:
        for p in problems:
            out(f"known-red: {p}")
        return rc or 1
    listed = {e["id"].split("::", 1)[1]: e for e in entries if e["id"].split("::", 1)[0] == suite}
    if not listed and rc == 0:
        return rc
    s = basediff.parse(log, suite)[0]
    if rc != 0:
        if not any(RAN.match(ln) or basediff.JOBS_END.match(ln) for ln in log.splitlines()):
            out(f"known-red: {suite} printed no `Ran N tests` line (rc {rc}): a crash, not judged by the list")
            return rc
        if not s.blocks or len(s.blocks) < s.failed_count or s.bare:
            out(f"known-red: {suite} failed (rc {rc}) with {len(s.blocks)} FAIL/ERROR block(s) for "
                f"{s.failed_count} counted and {len(s.bare)} with no block: not judged by the list")
            return rc
    failed = {b.key.split(" ", 1)[0] for b in s.blocks}
    ok = True
    for t in sorted(failed):
        if t in listed:
            e = listed[t]
            out(f"known-red: {suite}::{t} failed as listed (owner {e['owner']}, expires "
                f"{e['expires'].isoformat()}): {e['reason']}")
        else:
            ok = False
            out(f"known-red: {suite}::{t} failed and is not on {path.name}: a new failure")
    for t, e in sorted(listed.items()):
        if stale and t not in failed and ran(t, ids):  # reported, never failed: a fix on main must not block others
            out(f"known-red: {suite}::{t} is listed but passed (stale entry, not a failure): delete it from "
                f"{path.name} (owner {e['owner']})")
            out(f"::warning title=known-red stale entry::{suite}::{t} passes; delete its entry from {path.name}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--list", type=Path, default=LIST)
    c.add_argument("--no-expiry", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--list", type=Path, default=LIST)
    j.add_argument("--suite", required=True)
    j.add_argument("--rc", type=int, required=True)
    j.add_argument("--log", type=Path, required=True)
    j.add_argument("--no-stale", action="store_true")
    j.add_argument("ids", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.list, not a.no_expiry)
    return judge(a.suite, a.rc, a.log.read_text(errors="replace"), a.ids, a.list, stale=not a.no_stale)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
