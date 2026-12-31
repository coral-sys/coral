#!/usr/bin/env python3
"""What Verus says of a run with --output-json, read in one place: the bar (bar.sh's driver wrapper) and main's sweeps (ci/main_verus_plan.py `verified`,
ci/prove_crates.sh) both ask here whether a crate is proved.

  verus_results.py lines FILE   prints Verus's results line for each result in FILE (the driver's stdout) and appends it to FILE. A run whose result is not a
                                success although it counts no error gets a line that no reader takes for a results line. Exit 1 when FILE cannot be read as JSON.

A result is the object under `verification-results` at the top of a JSON value that starts a line. What lies deeper (`--time-expanded` writes a `"success"` for each
function) says nothing of the crate."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def results(text: str) -> list[dict]:
    """The result of each compiler run that wrote `text`. ValueError when a JSON value in it is cut or is no JSON, or a result is no object: such a run said nothing."""
    out, at = [], 0
    while m := re.compile(r"^\{", re.M).search(text, at):
        value, at = json.JSONDecoder().raw_decode(text, m.start())
        if text[at:].split("\n", 1)[0].strip():
            raise ValueError(f"something stands behind a JSON value on its line: {text[at:at + 40]!r}")
        if "verification-results" in value:
            if not isinstance(r := value["verification-results"], dict):
                raise ValueError(f"verification-results is {r!r}")
            out.append(r)
    return out


def count(r: dict, key: str) -> int:
    """The number under `key`, or -1 when there is none (`true` is no number)."""
    return n if type(n := r.get(key)) is int else -1


def whole(r: dict) -> bool:
    """Whether the result `r` is a success of a whole crate, with every word of it that could say otherwise. It may be one of 0 functions."""
    return (r.get("success") is True and count(r, "errors") == 0 and count(r, "verified") >= 0 and r.get("is-verifying-entire-crate") is True
            and not r.get("encountered-error") and not r.get("encountered-vir-error"))


def functions(runs: list[str]) -> int:
    """How many functions Verus proved in a crate whose compiler runs (the library, a program) wrote `runs`; 0 when it is not proved: each run has to
    tell a success of the whole crate, and one of them has to have proved a function (with --no-verify Verus reports a success of 0)."""
    try:
        told = [results(t) for t in runs]
    except ValueError:
        return 0
    return sum(count(r, "verified") for rs in told for r in rs) if all(rs and all(map(whole, rs)) for rs in told) else 0


def line(r: dict) -> str:
    """Verus's own results line for `r`, as it prints it without --output-json."""
    said = f"verification results:: {count(r, 'verified')} verified, {count(r, 'errors')} errors"
    if r.get("is-verifying-entire-crate") is not True:  # a run of some modules has no `success`
        said += " (partial verification with `--verify-*`)"
        good = r.get("success", True) is True and not r.get("encountered-error") and not r.get("encountered-vir-error")
    else:
        good = whole(r)
    return said if good or count(r, "errors") > 0 else f"{said}, and yet no success: {json.dumps(r)}"


SAID = re.compile(r"^verification results:: (\d+) verified, (\d+) errors(?: \(partial verification with `--verify-\*`\))?$")


def said(text: str) -> tuple[int, int] | None:
    """(functions verified, errors) over all results of `text`, a run with --output-json or without, of a whole crate or of some modules. None when there is no
    result, or one that is no success although it counts no error, or `text` cannot be read."""
    lines = [ln for ln in text.splitlines() if ln.startswith("verification results::")]
    try:
        found = [SAID.match(ln) for ln in lines or map(line, results(text))]
    except ValueError:
        return None
    return (sum(int(m[1]) for m in found if m), sum(int(m[2]) for m in found if m)) if found and all(found) else None


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "lines":
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[1])
    try:
        said = [line(r) for r in results(path.read_text(encoding="utf-8"))]
    except ValueError as e:
        print(f"verus_results.py: {path.name} is not what Verus writes: {e}", file=sys.stderr)
        return 1
    with path.open("a", encoding="utf-8") as f:
        for s in said:
            print(s)
            f.write(f"\n{s}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
