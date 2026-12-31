#!/usr/bin/env python3
"""A new or a stricter lint rule is tried on the open requests that are about to land, before it stops them.

  try_rules.py --vla VERUS_LINT_AST --workspace WS --base REV --on N:SHA[,N:SHA ..]

29 December: a rule of config/lint-rules reached main and stopped a request that was signed three times and first in line; its author had done nothing wrong. So the request that brings a rule names the places itself. The lander hands over
the open requests whose check has passed or that are signed (CORAL_TRY_ON); tools/bar.sh asks this when the change touches config/lint-rules.

For each of them: the tree of HEAD and that request joined, as git joins them, under HEAD's rules. Asked are the rules (level deny) that HEAD defines otherwise than BASE, or alone. A finding that HEAD's own tree does not have is one that the
rule would refuse to that request: it is printed, and the exit is 1. The cure is in the request that brings the rule: the place goes into the rule's `allow`, or the rule is made not to mean it.

A request that git does not join with HEAD, that cannot be fetched, or that stands past MOST is named as not asked, and stops nothing. The rules that are no verus-lint instance (Python gates) are not asked. The image of a check has no way to
GitHub: the pool fetches the commits before it starts the image. Where not one is there, the rule was tried on nobody: that is a fault of the tool, said so, and no word on the request. Exit 0 clean, 1 findings, 2 a tool error."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cap_delta

MOST, AT_ONCE = 24, 4
TREE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?(?:\n|\Z)")


def git(ws: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, env=env)


def changed_rules(ws: Path, base: str, tmp: Path) -> list[str]:
    """The rule instances of level deny that the workspace's config has otherwise than BASE's, or alone."""
    now = cap_delta.config_instances(ws / "verus-lint.toml")
    arch = subprocess.run(["git", "-C", str(ws), "archive", "--format=tar", base, "--", "verus-lint.toml", "config/lint-rules"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=arch.stdout, check=True)
    was = cap_delta.config_instances(tmp / "verus-lint.toml")
    return sorted(r for r, x in now.items() if x != was.get(r) and x.get("level", "deny") == "deny")


def key(d: dict) -> tuple[str, str, str]:
    """A finding without its line, which moves in a joined file."""
    return d.get("rule", ""), d.get("file") or "", cap_delta.QUOTED_LOCATION.sub(r"\g<path>", d.get("message", ""))


def findings(vla: str, ws: Path, rules: list[str]) -> list[dict]:
    rc, found, err = cap_delta.run_vla(vla, ws / "verus-lint.toml", ws, rules)
    if rc not in (0, 1):
        raise RuntimeError(f"verus-lint exit {rc}: {err.strip()[-300:]}")
    return [d for d in found if d.get("level") == "deny"]


def there(ws: Path, sha: str, env: dict[str, str]) -> bool:
    """Whether git has the commit: it has to name its kind. An exit code alone says less, and not the same in every version of git."""
    said = git(ws, "cat-file", "-t", sha, env=env)
    return said.returncode == 0 and said.stdout.strip() == "commit"


def absent(ws: Path, sha: str, env: dict[str, str]) -> str:
    """"" when the commit is there or can be fetched, else why not."""
    if there(ws, sha, env):
        return ""
    url = git(ws, "config", "--get", "remote.origin.url").stdout.strip()
    got = git(ws, "fetch", "-q", "--no-write-fetch-head", "--no-tags", url, sha, env=env)
    if there(ws, sha, env):
        return ""
    return f"its commit cannot be fetched ({got.stderr.strip()[-120:] or f'the fetch ended with exit {got.returncode} and brought none'})"


def tried(vla: str, ws: Path, rules: list[str], own: Counter, sha: str, env: dict[str, str]) -> tuple[str, list[dict]]:
    """("" or why the request at `sha` was not asked, the findings that it alone brings)."""
    m = git(ws, "merge-tree", "--write-tree", "--no-messages", "HEAD", sha, env=env)
    if m.returncode == 1 and TREE.match(m.stdout):  # a conflict: git names the tree that it came to, with the clash in it
        return "git does not join the two", []
    if m.returncode or not TREE.match(m.stdout):
        raise RuntimeError(f"git merge-tree of HEAD and {sha[:12]}: exit {m.returncode}, {m.stderr.strip()[-200:] or 'and no tree'}")
    with tempfile.TemporaryDirectory(prefix="try-rules-", dir=cap_delta.scratch_dir()) as tmp:
        tree, why = cap_delta.archived(ws, m.stdout.split()[0], tmp, env)
        if tree is None:
            return why, []
        left, out = Counter(own), []
        for d in findings(vla, tree, rules):
            if left[key(d)] > 0:
                left[key(d)] -= 1
            else:
                out.append(d)
        return "", out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--vla", required=True)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", required=True)
    ap.add_argument("--on", default="", help="N:SHA of each request, with commas between")
    a = ap.parse_args(argv)
    ws, asked = a.workspace.resolve(), re.findall(r"(\d+):([0-9a-f]{40})", a.on)
    objects = git(ws, "rev-parse", "--path-format=absolute", "--git-path", "objects").stdout.strip()
    try:
        with tempfile.TemporaryDirectory(prefix="try-rules-objects-") as made, tempfile.TemporaryDirectory(prefix="try-rules-base-") as was:
            rules = changed_rules(ws, a.base, Path(was))
            if not rules or not asked:
                print(f"try-rules: {'no rule of level deny is new or changed' if not rules else 'no request to try it on'}")
                return 0
            env = dict(os.environ, GIT_OBJECT_DIRECTORY=made, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)  # the repository may be read-only
            with ThreadPoolExecutor(AT_ONCE) as ex:
                gone = list(ex.map(lambda x: absent(ws, x[1], env), asked[:MOST]))
                own = Counter() if all(gone) else Counter(map(key, findings(a.vla, ws, rules)))  # nobody to try it on: HEAD's own tree need not be read
                got = list(ex.map(lambda x: (x[1], []) if x[1] else tried(a.vla, ws, rules, own, x[0][1], env), zip(asked, gone)))
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"try-rules: not asked: {e}")
        return 2
    hit = 0
    for (n, sha), (why, found) in zip(asked, got):
        if why:
            print(f"try-rules: #{n} {sha[:8]} NOT ASKED: {why}")
        for d in found:
            hit += 1
            print(f"try-rules: #{n} would be refused: {cap_delta.render(d)}")
    for n, sha in asked[MOST:]:
        print(f"try-rules: #{n} {sha[:8]} NOT ASKED: past the first {MOST}")
    print(f"try-rules: {', '.join(rules)} on {sum(not w for w, _ in got)} of {len(asked)} requests that have passed or are signed: {hit} finding(s) that they would meet on main")
    if all(gone):
        print("try-rules: TOOL FAULT: no commit of these requests is here, so the rule was tried on nobody; the pool fetches them before the check starts (run.sh, TRY-ON). It says nothing of this request")
        return 2
    if hit:
        print("  help: put these places into the rule's `allow` in this same request, or say in the rule what it does not mean; they had passed before it")
    return 1 if hit else 0


if __name__ == "__main__":
    sys.exit(main())
