#!/usr/bin/env python3
"""lost_names_of_main.py LOG BASE: whether a compiler's errors are main's own, by their text alone (bar.sh: programs and crates that the request does not edit).

Main can be broken in a crate that few checks compile, and each request that has it compiled would then be red for it. A build of main beside the request's takes minutes, for its tree is another folder. So this
says main's only where the text settles it. Of every error: the request edits no file that it points at, and nothing that the request changes is said in it. What a request changes is each name that its
lines bring or take away, and each function whose head, or type whose body, such a line stands in: a caller says these. What an error says is, for a name that is not found, that name; for any other error every name between
backticks and in the lines of source that it shows. It prints each error with its place and exits 0. One error that may be the request's, or that it cannot read, or none: exit 1. Run in the workspace; BASE is
the merge base."""

import bisect
import collections
import functools
import posixpath
import re
import subprocess
import sys
from pathlib import Path

# "cannot find", "unresolved import", "no field", "no method", "no variant": the message has the name between backticks.
NOT_FOUND = {"E0405", "E0407", "E0412", "E0422", "E0423", "E0425", "E0432", "E0433", "E0437", "E0438", "E0531", "E0559", "E0560", "E0599", "E0609"}
ERROR = re.compile(r"^error(?:\[(E\d+)\])?: (.*)$")
PLACE = re.compile(r"^ *(?:-->|:::) (.+?):(\d+):\d+$")
SHOWN = re.compile(r"^ *\d+ +\| (.*)$")
SUMS_UP = re.compile(r"(?:could not compile|aborting due to|build failed|failed to run)\b")
ITEM = re.compile(r"^(\s*)(?:[\w()]+(?:\([^)]*\))? )*?(?:fn|struct|enum|union|trait|type|const|static|mod|macro_rules!)\s+(\w+)|^(\s*)(?:unsafe )?impl\b")
# Words that every Rust text has: two texts that share one of them share nothing.
PLAIN = set("as async await bool box break char const continue crate dyn else enum extern false fn for i32 i64 if impl in let loop match mod move mut pub ref return self Self static str struct super trait true type "
            "u8 u32 u64 unsafe use usize where while Box Err None Ok Option Result Some String Vec".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[A-Za-z_]\w+\b", text) if w not in PLAIN}


def errors(log: str) -> list[tuple[str, set[str], list[str], str]] | None:
    """(what it is, the names that it says, the files that it points at, its place) of each error of a cargo log, once each; None when one has no code or no place."""
    out: dict[tuple[str, str], tuple[str, set[str], list[str], str]] = {}
    lines = log.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"(?:error|warning)(?:\[|:)", line)] + [len(lines)]
    for i, end in zip(starts, starts[1:]):
        m = ERROR.match(lines[i])
        if not m or SUMS_UP.match(m[2]):
            continue
        block = lines[i:end]
        at = [p for x in block if (p := PLACE.match(x))]
        name = re.search(r"`(?:[\w:]+::)?(\w+)`", m[2])
        if not (m[1] and at):
            return None
        # Verus reads `x->rows` and `x->Fed_0` by methods of its own, `arrow_rows` and `arrow_Fed_0`: a change says the field and the variant.
        plain = re.sub(r"^arrow_(\w+?)(?:_\d+)?$", r"\1", name[1]) if name else ""
        said = {name[1], plain} if m[1] in NOT_FOUND and name else words(" ".join(re.findall(r"`([^`]*)`", "\n".join(block)) + [s[1] for x in block if (s := SHOWN.match(x))]))
        if not said:
            return None
        where = f"{posixpath.normpath(at[0][1])}:{at[0][2]}"
        out[m[1], where] = (name[1] if m[1] in NOT_FOUND and name else m[1], said, [posixpath.normpath(p[1]) for p in at], where)
    return list(out.values())


def items(text: str) -> list[tuple[int, int, int, str]]:
    """(first line, last line that callers see, indentation, name) of each item of a Rust file, in order; an `impl` has no name. Of a function callers see what stands before its body, of any other item all of it."""
    lines, out = text.splitlines(), []
    for n, line in enumerate(lines, 1):
        if m := ITEM.match(line):
            seen = len(lines)
            if re.search(r"\bfn\s+\w+", line):
                seen = next((k for k in range(n, min(n + 60, len(lines)) + 1) if re.search(r"[{;]\s*(?://.*)?$|\{.*\}\s*$", lines[k - 1])), n)
            elif m[2]:  # to its closing brace in the same column, or on its one line
                wide = m[1] or ""
                seen = n if re.search(r"[;}]\s*(?://.*)?$", line) else next((k for k in range(n + 1, len(lines) + 1) if re.match(rf"{wide}[}})\]]", lines[k - 1])), len(lines))
            out.append((n, seen, len(m[1] or m[3] or ""), m[2] or ""))
    return out


def around(text: str, rows: set[int], known: list[tuple[int, int, int, str]]) -> set[str]:
    """The items of which one of these lines (from 1) is a part that callers see."""
    out, lines, starts = set(), text.splitlines(), [i[0] for i in known]
    for n in (n for n in rows if n <= len(lines)):
        left = len(lines[n - 1]) - len(lines[n - 1].lstrip())
        for first, seen, wide, name in reversed(known[:bisect.bisect_right(starts, n)]):
            if first == n or wide < left:
                out |= {name} if name and n <= seen else set()
                left = min(left, wide)
                if not wide:
                    break
    return out


def changed(diff: str, old, new) -> set[str]:
    """Every name that a change of `git diff -U0` brings, takes away, or stands in where callers see it. A name that both sides of a change say as often is none: a line in which something else is renamed. `old` and
    `new` give a file's text by its name."""
    out: set[str] = set()
    file, minus, plus = "", collections.Counter(), collections.Counter()

    @functools.lru_cache(maxsize=2)
    def read(side: str, f: str):
        text = (old if side == "-" else new)(f)
        return text, items(text)

    for ln in [*diff.splitlines(), "@@ end"]:
        if ln.startswith("@@") or ln.startswith("diff "):
            out |= {w for w in minus.keys() | plus.keys() if minus[w] != plus[w]}
            minus, plus = collections.Counter(), collections.Counter()
        if m := re.match(r"\+\+\+ b/(.*)|--- a/(.*)", ln):
            file = m[1] or m[2]
        elif m := re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln):
            for side, at, n in (("-", m[1], m[2]), ("+", m[3], m[4])):
                if file.endswith(".rs") and n != "0":
                    out |= around(read(side, file)[0], set(range(int(at), int(at) + int(n or 1))), read(side, file)[1])
        elif ln[:1] in ("+", "-") and ln[:3] not in ("+++", "---"):
            (plus if ln[0] == "+" else minus).update(w for w in re.findall(r"\b[A-Za-z_]\w+\b", ln[1:]) if w not in PLAIN)
    return out


def mains(log: str, touched: set[str], names: set[str]) -> list[str] | None:
    """The errors as `name at file:line` when all are main's own; None when one may be the request's."""
    found = errors(log)
    if not found or any(said & names or touched & set(files) for _, said, files, _ in found):
        return None
    return [f"{what} at {where}" for what, _, _, where in found]


def old_texts(git, base: str) -> dict[str, str]:
    """The Rust files of `base` that the change edits or takes away, read by one process: one a file takes a tenth of a second each."""
    files = git("diff", "--name-only", "--no-renames", "--diff-filter=d", "-R", base, "--", ":/*.rs").splitlines()
    top = git("rev-parse", "--show-toplevel").strip()
    said = subprocess.run(["git", "-C", top, "cat-file", "--batch"], input="".join(f"{base}:{f}\n" for f in files).encode(), capture_output=True, check=True).stdout
    out, i = {}, 0
    for f in files:
        head, _, _ = said[i:i + 400].partition(b"\n")
        size = int(head.split()[2])
        i += len(head) + 1
        out[f] = said[i:i + size].decode("utf-8", "replace")
        i += size + 1
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    git = lambda *a, check=True: subprocess.run(["git", *a], capture_output=True, text=True, check=check, errors="replace").stdout  # noqa: E731
    top = Path(git("rev-parse", "--show-toplevel").strip())
    diff = ("diff", "--no-renames", argv[1], "--", ":/")
    old = old_texts(git, argv[1])
    names = changed(git(diff[0], "-U0", *diff[1:]), lambda f: old.get(f, ""), lambda f: (top / f).read_text(encoding="utf-8", errors="replace") if (top / f).is_file() else "")
    with open(argv[0], encoding="utf-8", errors="replace") as f:
        got = mains(f.read(), set(git("diff", "--name-only", "--relative", *diff[1:]).splitlines()), names)
    print("\n".join(got or []), end="\n" if got else "")
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
