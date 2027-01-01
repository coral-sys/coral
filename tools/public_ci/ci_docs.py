#!/usr/bin/env python3
"""The short path of a pull request that changes pages alone: whether it is one, and its check. (Python 3.11 standard library; git, curl, npm. No Rust.)

  ci_docs.py scope < PATHS          one path a line: `docs`, or `code` and why (to try it by hand; ci_stages.py imports docs_only)
  ci_docs.py check --answer FILE    HEAD is GitHub's merge of the request, HEAD^1 its base; the answer holds every fault
  ci_docs.py outside                the links to other sites, for the nightly: a red here is most often of the other site

The check: `git diff --check` over the change; lychee over every page, so that a page, a picture or a heading that goes is found where an untouched page links it; markdownlint-cli2 and the fences on the changed pages.
Links to other sites are not asked: a request does not wait for them."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
LYCHEE = ("https://github.com/lycheeverse/lychee/releases/download/lychee-v0.24.2/lychee-x86_64-unknown-linux-musl.tar.gz", "73657a111819a30c47c08352896796f23d64e4eb2b3ed39b6d32149241566fc5")
NPM = {"package.json": "ci_docs_package.json", "package-lock.json": "ci_docs_package-lock.json"}  # the lock has the checksum of each package
RULES = HERE / "ci_docs.markdownlint-cli2.jsonc"
# Their tables have rows that go over several lines, for a tool reads them so; the rule on cells counts each line as a row, and so does GitHub.
ROWS_OVER_LINES = ("trust/assumptions/kernel-declarations.md", "trust/assumptions/std/backends/gpu.md", "trust/assumptions/std/drivers/cuda.md", "trust/assumptions/std/drivers/ffi.md", "trust/assumptions/std/drivers/hip.md")
PAGE = re.compile(r"\.md\Z|\Adocs/assets/[^/]+\.(?:svg|png|jpg|gif|webp)\Z")
TEXT = re.compile(r'"((?:[^"\\\n]|\\.)*)"')  # a string of a Rust line
DECLARED = re.compile(r"#\s*bar-reads:\s*(.*)|^\"([^\"]+)\"\s*=")  # what a Python suite, or config/consumers, says that a test reads


class Fault(Exception):
    pass


def git(ws: Path, *args: str, ok=(0,)) -> str:
    p = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, errors="replace")
    if p.returncode not in ok:
        raise Fault(f"git {args[0]} ended with {p.returncode}: {p.stderr.strip()[:300]}")
    return p.stdout


def said_in(ws: Path, words: str, *where: str) -> dict[str, list[str]]:
    """{file: its lines that hold WORDS, a fixed text} among the tracked files of WHERE."""
    out: dict[str, list[str]] = {}
    for ln in git(ws, "grep", "-I", "-F", "-z", "-e", words, "--", *where, ok=(0, 1)).split("\n"):
        if "\0" in ln:
            file, line = ln.split("\0", 1)
            out.setdefault(file, []).append(line)
    return out


def strings(lines: list[str]) -> list[str]:
    return [s for ln in lines if not ln.lstrip().startswith("//") for s in TEXT.findall(ln)]


def home_of(ws: Path, file: str) -> str:
    """The folder of the crate that holds FILE."""
    at = posixpath.dirname(file)
    while at and not (ws / at / "Cargo.toml").is_file():
        at = posixpath.dirname(at)
    return at


def places(ws: Path, file: str, said: str) -> set[str]:
    """Where the path SAID in FILE leads: from its own folder, or from its crate's."""
    return {posixpath.normpath(posixpath.join(base, said.lstrip("/"))) for base in (posixpath.dirname(file), home_of(ws, file))}


def readers(ws: Path, paths: list[str]) -> dict[str, str]:
    """{page: which program reads its words}. A program reads a page when a string of its Rust text is the page's path, when it takes files by `.md` out of a folder that it names, or when a suite
    declares the very page. It does not when it is only packed, linked or swept with all others by a lint: main and the nightly ask those."""
    links = {}  # a page may be read by the name of a link to it
    for ln in git(ws, "ls-files", "-s", "-z").split("\0"):
        if ln.startswith("120000 ") and (ws / (at := ln.split("\t", 1)[1])).is_symlink():
            links[at] = posixpath.normpath(posixpath.join(posixpath.dirname(at), os.readlink(ws / at)))
    found: dict[str, str] = {}
    opens: dict[str, str] = {}  # a path that a string of a Rust file names -> the file
    takes = []  # (file, the folders that it names, the forms of the names that it takes)
    for kind in {posixpath.splitext(p)[1] for p in paths}:
        for file, lines in said_in(ws, kind, "*.rs").items():
            names = [x for x in strings(lines) if x.endswith(kind)]
            for x in names:
                opens |= dict.fromkeys(places(ws, file, x), file)
            if names:
                folders = {p for x in strings((ws / file).read_text(encoding="utf-8", errors="replace").split("\n")) if re.match(r"/?\.\./|/?\.\.\Z", x) for p in places(ws, file, x)}
                forms = {re.sub(r"\{[^}]*\}", "*", x).rsplit("/", 1)[-1] for x in names}
                takes.append((file, folders, {"*" + f if f.startswith(".") else f for f in forms}))
    declared = {w for lines in (*said_in(ws, "bar-reads:", "*.py", "*.sh").values(), *said_in(ws, " = ", "config/consumers/*.toml").values())
                for ln in lines if (m := DECLARED.search(ln)) for w in (m[1] or m[2]).split()}
    for page in paths:
        names = {page, *(a for a, to in links.items() if to == page), *(a + page[len(to):] for a, to in links.items() if page.startswith(to + "/"))}
        for name in names:
            if name in opens:
                found.setdefault(page, f"{opens[name]} opens it")
            for file, folders, forms in takes:
                if posixpath.dirname(name) in folders and any(fnmatchcase(posixpath.basename(name), f) for f in forms):
                    found.setdefault(page, f"{file} takes pages out of its folder")
            if name in declared or f"coral/{name}" in declared:
                found.setdefault(page, "a suite declares that it reads it")
    return found


def why_code(paths: list[str], ws: Path = WS, base: str = "HEAD^1") -> list[str]:
    """Why a change of PATHS since BASE is more than pages; nothing when it is pages alone. What is not known is code."""
    if not paths:
        return ["no changed file is named"]
    if other := [p for p in paths if not PAGE.search(p) or p != posixpath.normpath(p) or p.startswith(("/", "../"))]:
        return [f"{p} is no page" for p in other]
    try:
        for commit in ["HEAD", *([base] if subprocess.run(["git", "-C", str(ws), "rev-parse", "-q", "--verify", f"{base}^{{commit}}"], capture_output=True).returncode == 0 else [])]:
            for ln in git(ws, "--literal-pathspecs", "ls-tree", "-z", commit, "--", *paths).split("\0"):
                if ln and not ln.startswith("100644 blob "):
                    return [f"{ln.split(chr(9), 1)[1]} is no plain file in {commit}: a link, a folder or a program"]
        return [f"{p}: {why}" for p, why in readers(ws, paths).items()]
    except (Fault, OSError, IndexError) as e:
        return [f"it is not known who reads the pages: {e}"]


def docs_only(paths: list[str]) -> bool:
    return not why_code(paths)


def fetch_lychee(to: Path) -> Path:
    url, sha = LYCHEE
    p = subprocess.run(["curl", "--proto", "=https", "--tlsv1.2", "--retry", "2", "--max-time", "60", "-sSfL", "-o", str(to / "lychee.tar.gz"), url], capture_output=True, text=True)
    if p.returncode:
        raise Fault(f"lychee was not fetched: {p.stderr.strip()[:300]}")
    if hashlib.sha256((to / "lychee.tar.gz").read_bytes()).hexdigest() != sha:
        raise Fault("lychee has another checksum")
    subprocess.run(["tar", "xzf", "lychee.tar.gz", "--strip-components=1"], cwd=to, check=True)
    return to / "lychee"


def fetch_markdownlint(to: Path) -> Path:
    (to / "npm").mkdir()
    for name, ours in NPM.items():
        (to / "npm" / name).write_bytes((HERE / ours).read_bytes())
    p = subprocess.run(["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund", "--loglevel=error"], cwd=to / "npm", capture_output=True, text=True, timeout=90)
    if p.returncode:
        raise Fault(f"markdownlint-cli2 was not installed: {p.stderr.strip()[-300:]}")
    return to / "npm/node_modules/.bin/markdownlint-cli2"


def pages_of(ws: Path) -> list[str]:
    """Every page of ours: not what lies in the folders below an UPSTREAM.toml, which is somebody else's. The page beside it is ours."""
    files = [ln.split("\t", 1) for ln in git(ws, "ls-files", "-s", "-z").split("\0") if ln]
    theirs = tuple(posixpath.dirname(f) + "/" for _, f in files if posixpath.basename(f) == "UPSTREAM.toml")
    return [f for mode, f in files if f.endswith(".md") and mode.startswith("100") and not any(f.startswith(t) and "/" in f[len(t):] for t in theirs)]


# A site that turns programs away (403, 429) has the page all the same.
OFFLINE = ["--offline", "--include-fragments=anchor-only"]
OUTSIDE = ["--scheme", "https", "--scheme", "http", "--accept", "200..=299,403,429", "--max-retries", "2", "--retry-wait-time", "5", "--timeout", "20", "--max-concurrency", "8"]


def links(ws: Path, lychee: Path, pages: list[str], how: list[str] = OFFLINE) -> list[str]:
    p = subprocess.run([str(lychee), *how, "--hidden", "--no-ignore", "--no-progress", "--format", "json", "--root-dir", str(ws), "--files-from", "-"],
                       cwd=ws, input="\n".join(pages) + "\n", capture_output=True, text=True)
    try:
        said = json.loads(p.stdout)
        red = [f"{f}:{(e.get('span') or {}).get('line', '?')}: {e['url'].replace(f'file://{ws}/', '')}: {(e.get('status') or {}).get('text', 'broken')}" for f, es in said["error_map"].items() for e in es]
    except (ValueError, KeyError, AttributeError) as e:
        raise Fault(f"lychee gave no answer ({type(e).__name__}, exit {p.returncode}): {p.stderr.strip()[-300:]}") from None
    if (p.returncode, bool(red)) not in ((0, False), (2, True)):
        raise Fault(f"lychee ended with {p.returncode} and names {len(red)} faults: {p.stderr.strip()[-300:]}")
    return sorted(red)


def fences(ws: Path, page: str) -> list[str]:
    """A fence that nothing closes takes the rest of the page; markdownlint has no rule for it."""
    begun = None
    for n, ln in enumerate((ws / page).read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        m = re.match(r"[ >]*(?:[-*+] +|\d+[.)] +)?(`{3,}|~{3,})(.*)\Z", ln)
        if m and begun is None and not ("`" in m[1] and "`" in m[2]):
            begun = (m[1], n)
        elif m and begun and m[1][0] == begun[0][0] and len(m[1]) >= len(begun[0]) and not m[2].strip():
            begun = None
    return [f"{page}:{begun[1]}: this fence is never closed"] if begun else []


def structure(ws: Path, markdownlint: Path, pages: list[str]) -> list[str]:
    p = subprocess.run([str(markdownlint), "--config", str(RULES), "--no-globs", *(f":{x}" for x in pages)], cwd=ws, capture_output=True, text=True)
    red = [ln for ln in p.stderr.split("\n") if re.search(r" MD\d+", ln)]
    if (p.returncode, bool(red)) not in ((0, False), (1, True)):
        raise Fault(f"markdownlint-cli2 ended with {p.returncode} and names {len(red)} faults: {p.stderr.strip()[-300:]}")
    return [r for r in red if not (r.startswith(tuple(f"{x}:" for x in ROWS_OVER_LINES)) and " MD056" in r)]


def check(ws: Path, tools: Path) -> tuple[list[str], int]:
    """(the faults, how many pages were read). TOOLS is an empty folder for the two programs."""
    pages = pages_of(ws)
    if not pages:
        raise Fault("no page was found: this checks nothing")
    changed = [p for p in git(ws, "diff", "--no-ext-diff", "--no-renames", "--diff-filter=d", "--name-only", "-z", "HEAD^1", "HEAD").split("\0") if p in set(pages)]
    red = [f"{ln}" for ln in git(ws, "diff", "--no-ext-diff", "--check", "HEAD^1", "HEAD", ok=(0, 2)).split("\n") if ln and not ln.startswith("+")]
    with ThreadPoolExecutor(2) as pool:
        of_links = pool.submit(lambda: links(ws, fetch_lychee(tools), pages))
        of_structure = pool.submit(lambda: structure(ws, fetch_markdownlint(tools), changed) if changed else [])
        for x in (of_links, of_structure):
            try:
                red += x.result()
            except (Fault, OSError, subprocess.SubprocessError) as e:
                red.append(str(e))
    return red + [r for p in changed for r in fences(ws, p)], len(pages)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["scope", "check", "outside"])
    ap.add_argument("--answer", type=Path)
    a = ap.parse_args(argv)
    if a.what == "scope":
        why = why_code(sys.stdin.read().splitlines())
        print("\n".join(["code", *why] if why else ["docs"]))
        return 0
    if a.what == "outside":
        with tempfile.TemporaryDirectory() as tools:
            red = links(WS, fetch_lychee(Path(tools)), pages_of(WS), OUTSIDE)
        print("\n".join([*(f"OTHER SITE: {r}" for r in red), f"{len(red)} links to other sites did not answer"]))
        return bool(red)
    if not a.answer:
        ap.error("check wants --answer")
    a.answer.parent.mkdir(parents=True, exist_ok=True)
    said = {"job": "docs", "commit": git(WS, "rev-parse", "HEAD").strip(), "counts": {}, "wrong": ["it was cut before it ended"]}
    a.answer.write_text(json.dumps(said) + "\n")
    with tempfile.TemporaryDirectory() as tools:
        try:
            red, n = check(WS, Path(tools))
        except Fault as e:
            red, n = [str(e)], 0
    a.answer.write_text(json.dumps(said | {"counts": {"suite docs": n} if n else {}, "wrong": red}) + "\n")
    print("\n".join([*(f"RED: {r}" for r in red), f"{n} pages read, {len(red)} faults"]))
    return bool(red)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
