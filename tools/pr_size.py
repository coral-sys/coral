#!/usr/bin/env python3
"""The pull request size limit: tools/lint.sh gate prsize. One chain of work is one pull request.

A pull request that adds more than MAX_ADDED_LINES lines to .rs, .rs.txt (Rust kept as text: drafts, planted cases) and
.py files, or touches more than MAX_FILES files,
fails unless its body has one line `large-pr-ok: Orchestrator, <reason>`. A lead cannot waive the limit: a line with a
lead's name is refused. Over the file limit alone (a mechanical change across many files) the line is enough.
Over the line limit it only acknowledges the limit: the waiver itself is the Orchestrator's sign for the PR, kept with
the Velocity tools (large_pr_sign.py) where a PR author cannot write it, and the arm script refuses such a PR without
it (a later head within 10% of the signed size carries the sign). Ask the Orchestrator (mailbox orchestrator-v2).
Multi-day branches merged as one pull request conflict with everything that
lands meanwhile and cannot be reviewed; split them into pull requests that each land on their own.

What is measured: the landing delta, HEAD merged into the base minus the base (cap_delta.landing_tree, the same
quantity the trusted-code growth check measures), over the whole repository, with git's rename detection, on
committed trees only (when HEAD already contains the base, HEAD; uncommitted edits are not counted). Exempt:
  - deleted files (a file the change removes counts nowhere);
  - pure moves: a rename with no line added or removed. A moved file with edits counts as one touched file and only
    its added lines count (git diff -M --numstat counts the edit, not the move);
  - generated files: ci/generated_refresh.py's is_generated with include_unrefreshed (contracts.json, certs/*.seed.json
    and *.litmus.json, the kernel binding fixtures, the kernel manifests and the recorded litmus run logs).
Without a base (main, the main watcher) there is no pull request, and the gate prints that and passes.

Usage: pr_size.py --workspace WS [--base REV]
  The body (read only when a limit is passed): CORAL_PR=<number> with gh or GH_TOKEN, else CORAL_PR_BODY
  (cap_delta.read_pr_body).
Exit status: 0 within the limits or signed, 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_delta  # noqa: E402

MAX_ADDED_LINES = 5700
MAX_FILES = 150
COUNTED_SUFFIXES = (".rs", ".rs.txt", ".py")
COUNTED_NAMES = "/".join(COUNTED_SUFFIXES)
SIGN_LINE = re.compile(r"^large-pr-ok:\s*orchestrator\s*,\s*\S.*$", re.IGNORECASE)
SIGN_FORM = "large-pr-ok: Orchestrator, <reason>"
ARM_RULE = ("Over the line limit the body line does not land it: the arm script refuses the PR unless the Orchestrator "
            "signed it (the Velocity tools' large_pr_sign.py; ask in mailbox orchestrator-v2 with the PR, the full head "
            "sha and why it cannot be split; a later head more than 10% larger needs a new sign).")


def load_is_generated(repo: Path):
    """ci/generated_refresh.py (its is_generated): the one list of generated paths, no second copy here. Read from
    the repository this script is in (`repo`), the same tree in CI and bar.sh."""
    ci = repo / "ci"
    if not (ci / "generated_refresh.py").is_file():
        return None
    sys.path.insert(0, str(ci))
    import generated_refresh  # noqa: PLC0415
    return generated_refresh


@dataclass
class Size:
    added: int = 0  # lines added to counted, non-generated files
    files: int = 0  # touched files: not deleted, not generated, not a pure move
    deleted: int = 0
    moved: int = 0
    generated: int = 0
    generated_added: int = 0
    big: list[tuple[int, str]] = field(default_factory=list)  # (added lines, path) of the counted files


@dataclass
class Entry:
    status: str  # A, M, D, R, T (git's letter, without a rename score)
    path: str  # the new path (the old one for a deletion)
    old: str | None  # the old path of a rename
    old_blob: str
    new_blob: str
    added: int | None = None  # None: a binary file
    removed: int | None = None


def parse_diff_tree(out: str) -> list[Entry]:
    """`git diff-tree -r -z --raw --numstat -M`: every raw record (":<modes> <blobs> <status>", then one path, or two
    for a rename), then every numstat record ("<added>\t<removed>\t<path>", or "<added>\t<removed>\t" and two
    paths for a rename), in the same order."""
    toks, i, entries = out.split("\0"), 0, []
    while i < len(toks) and toks[i].startswith(":"):
        f = toks[i][1:].split()
        letter = f[4][0]
        if letter in "RC":
            entries.append(Entry(letter, toks[i + 2], toks[i + 1], f[2], f[3]))
            i += 3
        else:
            entries.append(Entry(letter, toks[i + 1], None, f[2], f[3]))
            i += 2
    for e in entries:
        add, rem, path = toks[i].split("\t", 2)
        i += 3 if path == "" else 1
        e.added = None if add == "-" else int(add)
        e.removed = None if rem == "-" else int(rem)
    return entries


def measure(top: Path, base: str, tree: str | None, env: dict | None, is_gen) -> Size:
    """The size of `tree` (None: HEAD) minus `base`: one `git diff-tree` call with rename detection; no file text is
    read."""
    return count(diff_entries(top, base, tree, env), is_gen)


def diff_entries(top: Path, base: str, tree: str | None, env: dict | None) -> list[Entry]:
    """The parsed `git diff-tree -M` of `tree` (None: HEAD) against `base`."""
    args = ["git", "-C", str(top), "-c", "diff.renameLimit=100000", "diff-tree", "-r", "-z", "--raw", "--numstat",
            "-M", base, tree or "HEAD", "--"]
    p = subprocess.run(args, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(args[3:])} failed (exit {p.returncode}): {p.stderr.strip()}")
    return parse_diff_tree(p.stdout)


def count(entries: list[Entry], is_gen) -> Size:
    """The size of a parsed diff (parse_diff_tree's entries): the one counting rule, shared with the git hooks
    (ci/hooks/size_freeze.py), which parse `git diff --cached` output in the same format."""
    s = Size()
    for e in entries:
        if e.status == "D":
            s.deleted += 1
            continue
        if is_gen.is_generated(e.path, include_unrefreshed=True):
            s.generated += 1
            s.generated_added += e.added or 0
            continue
        if e.status == "R" and not e.added and not e.removed:
            s.moved += 1
            continue
        s.files += 1
        if e.path.endswith(COUNTED_SUFFIXES) and e.added:
            s.added += e.added
            s.big.append((e.added, e.path))
    s.big.sort(reverse=True)
    return s


def sign_lines(body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        t = line.strip().strip("`").strip()
        if t.lower().startswith("large-pr-ok:"):
            out.append(t)
    return out


def verdict(s: Size, basis: str, read_body=cap_delta.read_pr_body) -> tuple[bool, list[str]]:
    lines = [f"prsize: {basis}",
             f"prsize: {s.added} added {COUNTED_NAMES} lines (limit {MAX_ADDED_LINES}), {s.files} touched files "
             f"(limit {MAX_FILES})",
             f"prsize: exempt: {s.deleted} deleted, {s.moved} pure moves, {s.generated} generated files "
             f"({s.generated_added} lines added to them)"]
    over = []
    if s.added > MAX_ADDED_LINES:
        top = ", ".join(f"{p} +{n}" for n, p in s.big[:5])
        over.append(f"adds {s.added} {COUNTED_NAMES} lines, over the limit of {MAX_ADDED_LINES} (largest: {top})")
    if s.files > MAX_FILES:
        over.append(f"touches {s.files} files, over the limit of {MAX_FILES}")
    if not over:
        return True, lines + ["prsize: within the limits"]
    body, source = read_body()
    fix = (f"Split it into pull requests that each land on their own, or, if it cannot be split, ask the "
           f"Orchestrator to sign its head and add one line to the pull request body: `{SIGN_FORM}`. {ARM_RULE}")
    what = "; ".join(over)
    if body is None:
        return False, lines + [f"error[prsize]: the pull request {what}, and its body cannot be read ({source}). CI "
                               "sets CORAL_PR and GH_TOKEN; before merge run with CORAL_PR=<number> GH_TOKEN=$(gh "
                               f"auth token), or CORAL_PR_BODY set to the body. {fix}"]
    got = sign_lines(body)
    if not got:
        return False, lines + [f"error[prsize]: the pull request {what}. {fix}"]
    if len(got) > 1:
        return False, lines + [f"error[prsize]: the body ({source}) has {len(got)} large-pr-ok lines; keep exactly "
                               "one:\n  " + "\n  ".join(got)]
    m = SIGN_LINE.match(got[0])
    if not m:
        return False, lines + [f"error[prsize]: the body's line `{got[0]}` is not in the form `{SIGN_FORM}` (only the "
                               f"Orchestrator can waive the limit, not a lead). {fix}"]
    return True, lines + [f"prsize: the pull request {what}; accepted by `{got[0]}` in {source}. {ARM_RULE}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: no pull request, nothing to measure")
    a = ap.parse_args(argv)
    if not a.base:
        print("prsize: no base revision (not a pull request); nothing to measure")
        return 0
    top = Path(subprocess.run(["git", "-C", str(a.workspace), "rev-parse", "--show-toplevel"], capture_output=True,
                              text=True, check=True).stdout.strip())
    is_gen = load_is_generated(Path(__file__).resolve().parents[2])
    if is_gen is None:
        print("prsize: cannot read the generated-file list: no ci/generated_refresh.py beside coral/")
        return 2
    with tempfile.TemporaryDirectory(prefix="pr-size-objects-", dir=cap_delta.scratch_dir()) as objdir:
        try:
            tree, base_rev, basis, env = cap_delta.landing_tree(a.workspace, a.base, objdir)
            entries = diff_entries(top, base_rev, tree, env)
        except (cap_delta.LandingError, RuntimeError) as e:
            print(f"prsize: cannot measure the landing delta against {a.base}: {e}")
            return 2
    ok, lines = verdict(count(entries, is_gen), basis)
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a crash is a tool error (2), never a refusal (1)
        import traceback
        traceback.print_exc()
        print(f"prsize: tool error: {e!r}")
        sys.exit(2)
