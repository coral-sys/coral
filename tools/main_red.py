#!/usr/bin/env python3
"""The build gates and tests that are red on main itself, from tools/main_red.toml: tools/lint_basediff.py reads its
`gate =` rows for lint-rest's steps that have no finding lines to compare (builds, such as mutate), and
tools/cargo_test_basediff.py --main-red JOB its `test = "JOB:CRATE::NAME"` rows (coral-main-tests' hourly
release-claim-tests: a known red there, owned and dated, is printed but does not fail the job). A finding gate's
findings take no row (lint_basediff.py judges them against the merge base); a `gate =` row for a finding gate excuses
only its crash (no finding line, rc 2 or more, a traceback). lint-tests take no row: lint_controls_basediff.py judges
them against the merge base.

  main_red.py check [TABLE]   exit 0 when every entry is well formed (expired ones are printed, not failed); else 1.
"""
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("gate", "test")
# A test row: the job, the crate and libtest's full test name.
TEST = re.compile(r"^[a-z][a-z-]*:[A-Za-z0-9_-]+::[A-Za-z_][\w:]*$")


def entries(path: Path, now: dt.datetime) -> tuple[dict[str, dict], list[str]]:
    """Unexpired entries keyed by `gate:<name>` or `test:<step>:<crate>::<name>`, and one line per expired or malformed
    entry."""
    import tomllib  # 3.11+: loaded here so cargo_test_basediff --same-on-base runs on coral-main-tests' host 3.10
    out, bad = {}, []
    for e in tomllib.loads(path.read_text(encoding="utf-8")).get("red", []):
        kinds = [k for k in KINDS if k in e]
        kind = kinds[0] if len(kinds) == 1 else None
        if (kind is None or not e.get("owner") or not e.get("until") or not e.get("why")
                or (kind == "test" and not TEST.match(str(e["test"])))):
            bad.append(f"main_red: malformed entry (needs one of gate or test (JOB:CRATE::NAME), owner, until, why): {e}")
            continue
        try:
            until = dt.datetime.fromisoformat(e["until"])
        except ValueError:
            bad.append(f"main_red: bad until {e['until']!r} in {e}")
            continue
        if until.tzinfo is None:
            bad.append(f"main_red: until needs a UTC offset: {e}")
            continue
        if until <= now:
            bad.append(f"main_red: expired {until.isoformat()}: {kind} {e[kind]} (owner {e['owner']}); fix or renew")
            continue
        out[f"{kind}:{e[kind]}"] = e
    return out, bad


def note(key: str, e: dict) -> str:
    return f"NOTE: {key} is red on main ({e['why']}; owner {e['owner']}, until {e['until']}): not judged here"


def main(argv: list[str] | None = None, now: dt.datetime | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] != "check" or len(args) > 2:
        print(__doc__, file=sys.stderr)
        return 2
    _, bad = entries(Path(args[1]) if len(args) == 2 else HERE / "main_red.toml",
                     now or dt.datetime.now(dt.timezone.utc))
    for line in bad:
        print(line)
    return 1 if any("malformed" in b or "bad until" in b or "needs a UTC offset" in b for b in bad) else 0


if __name__ == "__main__":
    sys.exit(main())
