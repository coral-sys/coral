#!/usr/bin/env python3
"""A request that grows the trusted code says how much of the growth could be proved, and why the rest is not. Its text has one line of its own:

    could-be-proved: <N> lines, why not: <words>

N is of the lines by which the count of non-test lines grows (cap_delta.py measures it): from 0 to that number. The reason is asked for 0 too: a vendor's call, a kernel's contract that people read. A shrink, and tests
alone, ask nothing. Whether the line is true the Core lead judges, who reads it with the `tcb-growth:` line; here its form is judged, in one place (cap_delta.trusted_code, with the standing of `tcb-growth:`: an
error, but in the check before the merge a note, so that a text that is mended starts no second check). text_lines.py says a missing one in the first seconds of a check. A request whose own head does not have this
file is older than the rule and is not asked.

  could_be_proved.py --workspace WS --base REV   (body: as cap_delta.read_pr_body)
        what the text lacks, from git and the texts alone. How far the code grows is counted roughly here (code lines of the files on the list, tests left out), so a number in the line is not held against it.
Exit status: 0 nothing is missing, 1 the line is, 2 a tool error."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PREFIX, FORM = "could-be-proved:", "could-be-proved: <N> lines, why not: <words>"
LINE = re.compile(r"could-be-proved:\s*(?P<n>\d+) lines?, why not:\s*(?P<why>.*)")
TESTS, TEST_FILE = re.compile(r"#\[cfg\(test\)\]"), re.compile(r"/tests/|[/_]tests?\.\w+\Z")
VERUS = re.compile(r"\bverus\s*!\s*\{")
HUNK = re.compile(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@")


def git(ws: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, errors="replace", check=True).stdout


def is_asked(ws: Path, base: str) -> bool:
    """Whether the request's own head has this rule. That head is HEAD, or in the merge of a head into `base` that a check makes the other parent."""
    base = git(ws, "rev-parse", f"{base}^{{commit}}").strip()
    head, *parents = git(ws, "rev-list", "--parents", "-n", "1", "HEAD").split()
    own = [p for p in parents if p != base] if len(parents) > 1 and base in parents else [head]
    return any(subprocess.run(["git", "-C", str(ws), "cat-file", "-e", f"{h}:./tools/{Path(__file__).name}"], capture_output=True).returncode == 0 for h in own)


def verdict(grows: int | None, body: str, source: str) -> tuple[bool, list[str]]:
    """Whether `body` has the line in its form, for a growth of `grows` lines (None: more than none, not measured). What follows a `late-sign:` line is of another merge."""
    import cap_delta  # noqa: PLC0415 -- cap_delta imports this module
    copy = f"Put it into the text, no push is needed: `{FORM}`" + (f", N from 0 to {grows}" if grows is not None else "")
    got = cap_delta.growth_lines(body, PREFIX)
    if len(got) != 1:
        what = f"has {len(got)} lines that say" if got else "does not say"
        return False, [f"error[could-be-proved]: the trusted code grows, and the text ({source}) {what} how much of that could be proved. {'Keep one' if got else copy}"]
    m = LINE.fullmatch(got[0])
    if not m:
        return False, [f"error[could-be-proved]: `{got[0]}` does not have the form of the line. {copy}"]
    if len(re.findall(r"[^\W\d_]{2,}", m["why"])) < 2:
        return False, [f"error[could-be-proved]: `{got[0]}` gives no reason why the lines are not proved; 0 lines need one too. {copy}"]
    if grows is not None and int(m["n"]) > grows:
        return False, [f"error[could-be-proved]: {m['n']} lines are more than the {grows} by which the trusted code grows. {copy}"]
    return True, [f"could-be-proved: {m['n']} lines{f' of {grows}' if grows is not None else ''}, why not: {m['why']}"]


def shape(text: str) -> tuple[list[bool], list[bool]]:
    """For each line of a Rust file: whether it is a code line outside tests, and whether it stands inside a `verus!`."""
    import claim_reach  # noqa: PLC0415
    clean = claim_reach.blank(text)
    close = claim_reach.braces(clean)

    def lines(spans: list[tuple[int, int]]) -> set[int]:
        return {n for a, b in spans for n in range(clean.count("\n", 0, a), clean.count("\n", 0, b) + 1)}

    tests = []
    for m in TESTS.finditer(clean):
        opens, ends = clean.find("{", m.end()), clean.find(";", m.end())
        end = ends if 0 <= ends and not 0 <= opens < ends else close.get(opens, len(clean) - 1)
        tests.append((m.start(), end))
    out, inside = lines(tests), lines([(m.end(), close.get(m.end() - 1, len(clean) - 1)) for m in VERUS.finditer(clean)])
    each = clean.split("\n")
    return [bool(ln.strip()) and i not in out for i, ln in enumerate(each)], [i in inside for i in range(len(each))]


def grown(ws: Path, base: str) -> tuple[int, dict[str, tuple[int, int]]]:
    """(by how many code lines the files of the trusted code grow, tests left out; {file: its added code lines, and those of them inside a `verus!`}), since the merge base."""
    import needs_sign  # noqa: PLC0415
    top = Path(git(ws, "rev-parse", "--show-toplevel").strip())
    since = git(ws, "merge-base", base, "HEAD").strip()
    listed = {rev: needs_sign.trusted_paths(top, rev) for rev in (since, "HEAD")}
    net, files = 0, {}
    for path in git(top, "diff", "--no-renames", "--no-relative", "--name-only", "-z", since, "HEAD").split("\0"):
        was, now = (needs_sign.trusted(path, *listed[rev]) and not TEST_FILE.search(path) for rev in (since, "HEAD"))
        if was and (text := needs_sign.text_at(top, since, path)) is not None:
            net -= sum(shape(text)[0])
        if not now or (text := needs_sign.text_at(top, "HEAD", path)) is None:
            continue
        code, inside = shape(text)
        net += sum(code)
        new = [n for m in HUNK.finditer(git(top, "diff", "--no-renames", "--no-relative", "-U0", since, "HEAD", "--", path)) for n in range(int(m[1]) - 1, int(m[1]) - 1 + int(m[2] or 1))]
        if (n := sum(code[i] for i in new if i < len(code))):
            files[path] = (n, sum(code[i] and inside[i] for i in new if i < len(code)))
    return net, files


def inside_lines(files: dict[str, tuple[int, int]]) -> list[str]:
    """What is printed beside the growth and judged by nothing: a proved line on the list is a question, no fault (what is read as a definition, a trust row that nobody holds)."""
    if not (hit := sorted(((v, n, f) for f, (n, v) in files.items() if v), reverse=True)):
        return ["could-be-proved: of the added lines none stands inside a `verus!`"]
    return [f"could-be-proved: {sum(v for v, _, _ in hit)} of {sum(n for n, _ in files.values())} added lines stand inside a `verus!` in files that the list of trusted code counts:",
            *(f"  {v} of {n} in {f}" for v, n, f in hit)]


def main(argv: list[str] | None = None) -> int:
    import cap_delta  # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", type=Path, default=HERE.parent)
    ap.add_argument("--base", required=True)
    a = ap.parse_args(argv)
    try:
        body, source = cap_delta.read_pr_body()
        if body is None or not is_asked(a.workspace, a.base) or grown(a.workspace, a.base)[0] <= 0:
            return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        print(f"could_be_proved: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        return 2
    ok, lines = verdict(None, body, source)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
