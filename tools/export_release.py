#!/usr/bin/env python3
"""The release scan: no private host name, private path, private IPv4 address or credential in coral's files.

  export_release.py --scan-files [--root DIR] [--repo DIR] [--ssh-config FILE] < paths
                                                        (the scan of the files named; lint.sh's scan step)

github.com/coral-sys/coral is Coral's standalone release repository: code only, with coral/ as its root. Every file that
ships there must hold none of

  - a private host name or a private path: the pattern list of llm-eq's ci/public_text_check.py, the check coral-next
    runs on every pull request's public text (host names are kept there only as hashes, so none is written here),
    plus, as an extra local source, each one-word Host alias in the given ssh config (`--ssh-config`; dotted names
    such as public domains are left out), matched the same way;
  - a private IPv4 address (10/8, 172.16/12, 192.168/16);
  - a credential (GitHub, AWS, Slack or OpenAI-style tokens, a private key block);
  - a link into the private repository;
  - a person's mail address, but in a licence or in a vendored file (below an UPSTREAM.toml), whose authors published it.

lint.sh's scan step runs this on the files a change adds or edits, so a finding is refused before the merge. The files
in PLANTED plant fake paths, links and addresses on purpose (they are negative controls) and skip these three rules only.
This script holds the scan alone. release_prepare.py runs it over the whole tree that it stages, and over the archives.
Python 3 standard library.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import re
import sys
import zlib
from pathlib import Path

# Negative-control tests that plant fake private paths, links and mail addresses by design; they skip these rules only.
PLANTED = ("tools/test_hygiene.py", "tools/test_lint.py", "tools/test_export_release.py")
PLANTED_DIRS = ("tools/lint_tests/",)  # test_lint.py's control files

# Not right after `==`: a pinned version (a requirements line `name==` and four dotted numbers) is no address; an
# address after a single `=` (an assignment) still counts.
IPV4 = re.compile(r"(?<!==)\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")
CREDENTIAL = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}"
                        r"|xox[abprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----")
PRIVATE_LINK = re.compile(r"github\.com[/:]uw-syfi/llm-eq")
# A person's address. An example's (RFC 2606), a git remote's and GitHub's own for a person who hides theirs are none.
MAIL = re.compile(r"(?<![\w.%+-])(?!noreply@)[A-Za-z0-9._%+-]+@(?!(?:[A-Za-z0-9-]+\.)*example\.|github\.com|users\.noreply\.github\.com|noreply\.)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|edu|net|io|dev|ai|cn|de|gov|uk)\b")


def public_text(repo: Path):
    """llm-eq's ci/public_text_check.py: the one pattern list for private host names and paths."""
    path = repo / "ci" / "public_text_check.py"
    if not path.is_file():
        raise SystemExit(f"export: {path} not found; the release tree is checked with llm-eq's public-text patterns")
    spec = importlib.util.spec_from_file_location("public_text_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ssh_alias_hashes(ptext, config: Path) -> set[str]:
    """`ptext.word_hash` of each one-word Host alias in an ssh config (no wildcard, no dot, not localhost)."""
    if not config.is_file():
        return set()
    out: set[str] = set()
    for line in config.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].lower() == "host":
            out |= {ptext.word_hash(a.lower()) for a in parts[1:]
                    if re.fullmatch(r"[A-Za-z0-9]+", a) and a.lower() != "localhost"}
    return out


def vendored(tree: Path, rel: str) -> bool:
    """Whether REL is somebody else's published text: a licence, or a file below a list of origins (UPSTREAM.toml)."""
    return "LICENSE" in rel or any((tree / d / "UPSTREAM.toml").is_file() for d in Path(rel).parents if d != Path("."))


def search(tree: Path, ptext, hashes=None, only: list[str] | None = None) -> dict[str, list[str] | None]:
    """The findings `path:line: reason` in each file under `tree`, by its path; None for one that holds no text and was not read; a gzip file's text is read (`ptext`: the public-text check module, or None where
    llm-eq is not there; `hashes` replaces its host list, for tests; `only`: just these paths relative to `tree`, a missing one skipped)."""
    hashes = ptext.HOST_HASHES if ptext and hashes is None else hashes
    out: dict[str, list[str] | None] = {}
    files = (tree.rglob("*") if only is None else (tree / r for r in only))
    for f in sorted(p for p in files if p.is_file() and not p.is_symlink()):
        rel = f.relative_to(tree).as_posix()
        if rel.startswith(".git/"):  # a clone's own, where the tree is the top of its repository
            continue
        data, packed = f.read_bytes(), False
        if data[:2] == b"\x1f\x8b":
            try:
                data, packed = gzip.decompress(data), True
            except (OSError, EOFError, zlib.error):
                pass
        if b"\0" in data:
            out[rel] = None
            continue
        text = data.decode("utf-8", errors="replace")
        planted = rel in PLANTED or rel.startswith(PLANTED_DIRS)
        theirs = packed and vendored(tree, rel)  # a public model's list of word pieces has each short word there is
        found = [(n, reason) for n, reason in (ptext.findings(text, hashes) if ptext else ()) if not (planted and reason == "names a private path" or theirs and reason == "names a private host")]
        rules = [("holds a credential", CREDENTIAL), ("names a private IPv4 address", IPV4)]
        rules += [] if planted else [("links into the private repository", PRIVATE_LINK)]
        rules += [] if planted or vendored(tree, rel) else [("names a mail address", MAIL)]
        for n, line in enumerate(text.splitlines(), 1):
            found += [(n, reason) for reason, rx in rules if rx.search(line)]
        out[rel] = [f"{rel}:{n}: {reason}" for n, reason in found]
    return out


def scan(tree: Path, ptext, hashes=None, only: list[str] | None = None) -> list[str]:
    """All that `search` finds."""
    return [f for found in search(tree, ptext, hashes, only).values() for f in found or ()]


def scan_files(argv: list[str]) -> int:
    """`--scan-files [--root DIR]`: the release scan of the files named on stdin (paths relative to DIR, default this
    workspace), with the shared host list; lint.sh's scan step runs it on a change's files, so a private address, host,
    path or credential is refused before the merge, not when the release is exported."""
    ap = argparse.ArgumentParser(prog="export_release.py --scan-files")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--ssh-config", help="an ssh config whose one-word Host aliases count as private hosts too")
    a = ap.parse_args(argv)
    rels = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    ptext = public_text(Path(a.repo))
    hashes = set(ptext.HOST_HASHES) | (ssh_alias_hashes(ptext, Path(a.ssh_config)) if a.ssh_config else set())
    findings = scan(Path(a.root), ptext, hashes, only=rels)
    for f in findings:
        print(f"scan: {f}")
    print(f"scan: {len(rels)} file(s), {len(findings)} finding(s)")
    return 1 if findings else 0


def main(argv: list[str]) -> int:
    if argv[:1] != ["--scan-files"]:
        print("usage: export_release.py --scan-files [--root DIR] [--repo DIR] [--ssh-config FILE] < paths",
              file=sys.stderr)
        return 2
    return scan_files(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
