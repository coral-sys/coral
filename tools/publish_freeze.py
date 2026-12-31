#!/usr/bin/env python3
"""The crates.io freeze: a pull request adds no crate to the crates.io set without the Core lead's signature.

  publish_freeze.py --workspace WS --base REV   (lint.sh step `publish`; body: CORAL_PR with gh or GH_TOKEN, else
                                                 CORAL_PR_BODY)

The crates.io set is every workspace crate whose Cargo.toml says `publish = true` or has no `publish` key (Cargo's
default publishes). A pull request (compared against the
merge base of REV and HEAD) that adds a crate to it, a new crate with `publish = true` or an existing one flipped to
true, passes only if its body carries, for each such crate, one line

    publish-new: <crate>, signed: Core lead

A new crate that sets `publish = false`, and any flip to false, always pass. Why: the crates.io scope is the SDK
facades and clean reusable plugins; a crate made only to stay under the 20,000-line crate cap carries
unpublished code, so it belongs in a `publish = false` crate, or the crate gets a signed line-cap exception with every
file still under 1,500 lines. Without a base (main) there is nothing to compare and the check passes.

The workspace's crate count and its new crates are printed (`crate-count:`) and ask no line of anybody.

Exit status: 0 pass, 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SIGN = re.compile(r"^publish-new:\s*(?P<crate>[A-Za-z0-9_-]+),\s*signed: Core lead$")


def packages(manifests: dict[str, str]) -> set[str]:
    """The package names of every manifest with a [package] table (path -> text); an unreadable manifest names none
    here (published() reports it)."""
    out = set()
    for text in manifests.values():
        try:
            pkg = tomllib.loads(text).get("package")
        except tomllib.TOMLDecodeError:
            continue
        if isinstance(pkg, dict) and isinstance(pkg.get("name"), str):
            out.add(pkg["name"])
    return out


def crate_count(base: dict[str, str], head: dict[str, str]) -> str:
    before, after = packages(base), packages(head)
    new = ", ".join(sorted(after - before))
    return f"crate-count: {len(before)} -> {len(after)} crates in the workspace" + (f"; new: {new}" if new else "")


def published(manifests: dict[str, str]) -> set[str]:
    """The package names whose manifest text (path -> text) publishes the crate: `publish = true`, or no `publish` key
    (Cargo's default is to publish)."""
    out = set()
    for path, text in manifests.items():
        try:
            pkg = tomllib.loads(text).get("package")
        except tomllib.TOMLDecodeError as e:
            raise RuntimeError(f"{path}: {e}") from e
        if isinstance(pkg, dict) and pkg.get("publish", True) is True and isinstance(pkg.get("name"), str):
            out.add(pkg["name"])
    return out


def git(ws: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)


def manifests_at(ws: Path, rev: str) -> dict[str, str]:
    p = git(ws, "ls-tree", "-r", "--name-only", rev, "--", ".")
    if p.returncode != 0:
        raise RuntimeError(f"git ls-tree {rev} failed: {p.stderr.strip()}")
    out = {}
    for name in p.stdout.split("\n"):
        if name == "Cargo.toml" or name.endswith("/Cargo.toml"):
            s = git(ws, "show", f"{rev}:./{name}")
            if s.returncode == 0:
                out[name] = s.stdout
    return out


def manifests_head(ws: Path) -> dict[str, str]:
    p = git(ws, "ls-files", "--cached", "--others", "--exclude-standard", "--", "Cargo.toml", "*/Cargo.toml")
    if p.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {p.stderr.strip()}")
    return {n: (ws / n).read_text(encoding="utf-8") for n in p.stdout.split("\n") if n and (ws / n).is_file()}


def verdict(ws: Path, base: str, read_body) -> tuple[bool, list[str]]:
    mb = git(ws, "merge-base", base, "HEAD")
    if mb.returncode != 0:
        raise RuntimeError(f"no merge base of {base} and HEAD: {mb.stderr.strip()}")
    head, base_m = manifests_head(ws), manifests_at(ws, mb.stdout.strip())
    new = sorted(published(head) - published(base_m))
    body_read: list = []

    def body() -> tuple[str | None, str]:
        if not body_read:
            body_read.append(read_body())
        return body_read[0]

    ok_p, lines_p = publish_verdict(new, body)
    if not ok_p:  # CORAL_LINT_SIGNS=advisory (tools/bar.sh): a missing publish-new sign is disclosed, never a failure
        from cap_delta import disclose  # noqa: PLC0415
        signed = {m.group("crate") for ln in (body()[0] or "").splitlines() if (m := SIGN.match(ln.strip().strip("`")))}
        ok_p, lines_p = disclose(ok_p, lines_p, [("publish-new", c, "joins the crates.io set (publish = true); no "
                                                  "`publish-new: <crate>, signed: Core lead` line")
                                                 for c in new if c not in signed])
    return ok_p, [crate_count(base_m, head), *lines_p]


def publish_verdict(new: list[str], read_body) -> tuple[bool, list[str]]:
    if not new:
        return True, ["publish-freeze: no crate joins the crates.io set"]
    body, source = read_body()
    signed = {m.group("crate") for ln in (body or "").splitlines()
              if (m := SIGN.match(ln.strip().strip("`")))}
    missing = [c for c in new if c not in signed]
    if not missing:
        return True, [f"publish-freeze: {', '.join(new)} join the crates.io set, signed ({source})"]
    lines = [f"error[publish-freeze]: this change adds {', '.join(missing)} to the crates.io set (publish = true) and "
             f"the body ({source}) does not sign it. The crates.io set is the SDK facades and reusable plugins: "
             "a crate made to stay under the crate line cap carries unpublished code, so set `publish = false`, or "
             "ask Core for a line-cap exception. If Core agrees the crate belongs on crates.io, put in the body:"]
    lines += [f"  publish-new: {c}, signed: Core lead" for c in missing]
    return False, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: nothing to compare, passes")
    a = ap.parse_args(argv)
    if not a.base:
        print("publish-freeze: no base; nothing to compare")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cap_delta import read_pr_body  # noqa: PLC0415
    try:
        ok, lines = verdict(a.workspace, a.base, read_pr_body)
    except RuntimeError as e:
        print(f"publish-freeze: {e}")
        return 2
    for ln in lines:
        print(ln)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
