#!/usr/bin/env python3
"""Reads the cost logs in docs/kernel-onboarding, prints one line a kernel, and says which trigger of the onboard-kernel skill holds.

A kernel's log is one file, `<entry>.toml`. A repair a trigger asked for is a file of its own, `fix-<what>.toml`, with `date`, `change` (its
pull request) and `fixes = ["<entry>:<trigger>", ..]`. So a kernel's log cannot clear its own trigger: a log with `fixes` is refused.

Usage: onboarding_report.py [DIR]
- Exit 0: no trigger holds. Exit 1: one holds and no repair names it.
- Exit 2: a log or a repair is malformed.
"""
import argparse
import pathlib
import statistics
import sys
import tomllib

BUDGET = {"build": 20, "known": 60, "new": 180}
WINDOW = 5
KINDS = {"scaffold", "language", "part", "build", "oracle", "skill", "infra"}
CAUGHT = {"compile", "check", "dry-run", "hardware", "review"}


def kernel_problems(t: dict) -> list[str]:
    bad = [k for k in ("entry", "date", "case", "minutes", "lines", "scaffold") if k not in t]
    if t.get("case") not in BUDGET:
        bad.append("case")
    for part in ("minutes", "lines", "scaffold"):
        bad += [f"{part}.{k}" for k, v in t.get(part, {}).items() if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0]
    bad += [f"scaffold.{k}" for k in ("slots", "filled", "corrected") if k not in t.get("scaffold", {})]
    bad += [f"friction kind {x.get('kind')}" for x in t.get("friction", []) if x.get("kind") not in KINDS]
    bad += [f"caught {x.get('caught')}" for x in t.get("fault", []) if x.get("caught") not in CAUGHT]
    bad += ["outside without path and why"] if any(not (x.get("path") and x.get("why")) for x in t.get("outside", [])) else []
    if "fixes" in t:
        bad.append("fixes: a repair has a file of its own, fix-<what>.toml")
    return bad


def load(d: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """The kernels' logs, oldest first, and the repairs."""
    logs, repairs = [], []
    for f in sorted(d.glob("*.toml")):
        t = tomllib.loads(f.read_text(encoding="utf-8"))
        repair = f.name.startswith("fix-")
        bad = [k for k in ("date", "change", "fixes") if not t.get(k)] if repair else kernel_problems(t)
        if bad:
            raise ValueError(f"{f.name}: missing or wrong: {', '.join(bad)}")
        (repairs if repair else logs).append(t | {"file": f.name})
    logs.sort(key=lambda t: (str(t["date"]), t["file"]))
    names = [t["entry"] for t in logs]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"two logs for {', '.join(twice)}")
    return logs, repairs


def triggers(logs: list[dict]) -> dict[str, tuple[str, str]]:
    """Every trigger that was ever met: `<entry>:<trigger>` -> (the log's date, what happened). A log is judged by the logs before it, so
    a later one changes nothing about it."""
    out = {}
    for i, t in enumerate(logs):
        found = [("hardware", x.get("what", "")) for x in t.get("fault", []) if x["caught"] == "hardware"]
        if t["scaffold"]["corrected"]:
            found.append(("scaffold", f"{t['scaffold']['corrected']} slots corrected"))
        found += [("outside", x["path"]) for x in t.get("outside", [])]
        same = [sum(s["minutes"].values()) for s in logs[:i] if s["case"] == t["case"]][-WINDOW:]
        budget = statistics.median(same) if len(same) == WINDOW else BUDGET[t["case"]]
        total = sum(t["minutes"].values())
        if total > 2 * budget:
            found.append(("budget", f"{total:g} min, budget {budget:g}"))
        kinds = {x["kind"] for x in t.get("friction", [])}
        found += [("skill", x.get("note", "")) for x in t.get("friction", []) if x["kind"] == "skill"]
        recent = {x["kind"] for s in logs[max(0, i - 2):i] for x in s.get("friction", [])}
        found += [(f"twice-{k}", "this friction is in two of three logs in a row") for k in sorted(kinds & recent)]
        for k, why in found:
            key = f"{t['entry']}:{k}"
            out[key] = (str(t["date"]), f"{out[key][1]}; {why}" if key in out else why)
    return out


def unanswered(met: dict[str, tuple[str, str]], repairs: list[dict]) -> dict[str, str]:
    """The triggers no repair names. A repair that names none, or is older than what it repairs, is malformed."""
    done = set()
    for r in repairs:
        for key in r["fixes"]:
            if key not in met:
                raise ValueError(f"{r['file']}: no log ever met {key}")
            if str(r["date"])[:10] < met[key][0][:10]:
                raise ValueError(f"{r['file']}: is older than {key}")
            done.add(key)
    return {k: why for k, (_, why) in met.items() if k not in done}


LOGS = pathlib.Path(__file__).resolve().parents[1] / "docs/kernel-onboarding"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(LOGS))
    a = ap.parse_args(argv)
    try:
        logs, repairs = load(pathlib.Path(a.dir))
        todo = unanswered(triggers(logs), repairs)
    except (ValueError, tomllib.TOMLDecodeError) as e:
        print(f"onboarding_report: {e}", file=sys.stderr)
        return 2
    print(f"{'entry':32}{'case':7}{'min':>5}{'lines':>7}{'slots':>7}{'filled':>8}")
    for t in logs:
        s = t["scaffold"]
        print(f"{t['entry']:32}{t['case']:7}{sum(t['minutes'].values()):5g}{sum(t['lines'].values()):7g}{s['slots']:7}{s['filled']:8}")
    print("fix before the next kernel:" if todo else "no trigger holds")
    for k, why in todo.items():
        print(f"  {k}  {why}")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
