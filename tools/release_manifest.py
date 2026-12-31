#!/usr/bin/env python3
"""What release_prepare.py writes and release_run.py holds everything against: the staged folder, its manifest, and what is read of git and of the registry. (Python 3 standard library, git.)

Nothing here writes to a remote. The staged folder holds

  manifest.json    all that the release is, below; its SHA-256 is the digest that whoever releases types
  tree/            the standalone tree: the workspace of the source commit, byte for byte but for the manifest's lists `left_out` and `filled`
  public.git/      a bare repository: the destination's history, and on the branch `release` the commit that would go on top of it (absent when the destination has this tree already)
  archives/        the .crate files, which are uploaded as they are
  files.tsv        a line `<mode> <sha256> <path>` for each file of tree/
  changes.tsv      a line `<A, M or D> <path>` for each file that the commit adds, changes or deletes against the destination's head
  search.tsv       a line `<result> <path>` for each file that the search for private things read or could not read
  checks/          the log of each check

and, from release_run.py alone, release.log and release.lock."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

FORM = 1
OF_THE_RUN = {"release.log", "release.lock"}  # what release_run.py adds to a staged folder
LISTS = ("files.tsv", "changes.tsv", "search.tsv")
BRANCH = "refs/heads/main"  # of the destination
CRATES_IO = {"index": "https://index.crates.io", "api": "https://crates.io", "files": "https://static.crates.io/crates"}
# Seconds. The two limits are crates.io's (its rate_limiter.rs and its page on rate limits): (uploads at once, then one every so long).
PACE = {"new": [5, 600], "known": [30, 60], "index_wait": 600, "index_poll": 10, "timeout": 300}


class Stop(Exception):
    """The reason why a command ends, with what to do about it."""


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(at: Path, *args: str, env: dict | None = None, data: bytes | None = None, ok: bool = True) -> str:
    """The output of a git command that only reads, or that writes to a repository of the staged folder. It starts no upkeep: that goes on behind the command and writes where the next step deletes."""
    r = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", str(at), *args], capture_output=True, input=data,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})})
    if r.returncode and ok:
        raise Stop(f"git {' '.join(args)[:200]} failed: {r.stderr.decode(errors='replace').strip()[-600:]}")
    return r.stdout.decode(errors="surrogateescape") if not r.returncode else ""


def source(ws: Path, commit: str) -> dict:
    """The workspace WS at COMMIT: {commit, tree, kind}. The checkout has to stand at that commit without a change, so the tools that run are the commit's own.
    `kind` is `standalone` where WS is the top of its repository: the public repository's own next release, which has no copy to make."""
    if len(commit) != 40 or set(commit) - set("0123456789abcdef"):
        raise Stop(f"the source is unnamed: {commit!r} is no full commit id of 40 digits")
    top, prefix = Path(git(ws, "rev-parse", "--show-toplevel").strip()), git(ws, "rev-parse", "--show-prefix").strip()
    if (head := git(ws, "rev-parse", "HEAD").strip()) != commit:
        raise Stop(f"the checkout stands at {head}, not at the release's commit {commit}: run from a checkout of that commit")
    if dirty := git(top, "status", "--porcelain").splitlines():
        raise Stop(f"the source is dirty, {len(dirty)} file(s) are changed or new: {', '.join(x[3:] for x in dirty[:5])}")
    main = git(ws, "rev-parse", "--verify", "--quiet", "refs/remotes/origin/main", ok=False).strip()
    if not main or git(ws, "merge-base", commit, main, ok=False).strip() != commit:
        raise Stop(f"{commit} is no commit of origin/main as this clone knows it: land it, or fetch")
    return {"commit": commit, "tree": git(ws, "rev-parse", f"{commit}:{prefix}").strip(), "kind": "workspace" if prefix else "standalone"}


def destination_head(url: str) -> str:
    """The commit at the head of the destination's main, asked of the destination itself."""
    said = git(Path("/"), "ls-remote", url, BRANCH).split()
    if len(said) != 2:
        raise Stop(f"{url} has no branch main")
    return said[0]


def in_history(url: str, commit: str, head: str) -> bool:
    """Whether COMMIT is HEAD of the destination's main or stands before it, by the destination's own history, fetched now without its files."""
    if commit == head:
        return True
    with tempfile.TemporaryDirectory() as d:
        git(Path(d), "init", "--quiet", "--bare")
        git(Path(d), "fetch", "--quiet", "--no-tags", "--filter=tree:0", url, BRANCH)
        if git(Path(d), "rev-parse", "FETCH_HEAD").strip() != head:
            raise Stop(f"{url} moved while it was read: start the same command again")
        return git(Path(d), "merge-base", commit, head, ok=False).strip() == commit


def tree_files(tree: Path) -> list[tuple[str, str, str]]:
    """(mode, sha256, path) of each file below TREE; a link's is of the path that it names."""
    out = []
    for d, dirs, names in os.walk(tree):
        for n in [*names, *(x for x in dirs if (Path(d) / x).is_symlink())]:
            p = Path(d) / n
            if p.is_symlink():
                out.append(("120000", hashlib.sha256(os.readlink(p).encode()).hexdigest(), p.relative_to(tree).as_posix()))
            else:
                out.append(("100755" if p.stat().st_mode & 0o100 else "100644", sha256(p), p.relative_to(tree).as_posix()))
    return sorted(out, key=lambda x: x[2])


def table(rows) -> str:
    return "".join("\t".join(r) + "\n" for r in rows)


def load(path: Path, digest: str) -> dict:
    """The manifest at PATH, whose digest has to be DIGEST, typed in full."""
    if not path.is_file():
        raise Stop(f"{path} is no manifest. A folder without one is a preparation that did not end: prepare anew in another folder")
    if (is_ := sha256(path)) != digest:
        raise Stop(f"the manifest's digest is {is_}, not the {digest!r} that was typed")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("form") != FORM:
        raise Stop(f"the manifest has the form {m.get('form')}, and this tool reads {FORM}: use the tools of the release's commit")
    return m


def answers(url: str) -> bool:
    """Whether a stranger gets the page at URL. This machine's git and browser may have a login that does."""
    if not url.startswith("http"):
        return True  # a folder
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "release-check/1"}), timeout=60) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404, 410, 451):
            return False
        raise Stop(f"{url} answered {e.code}: start again later") from e
    except OSError as e:
        raise Stop(f"{url} cannot be read ({e}): start again later") from e


def hold_staged(out: Path, m: dict) -> None:
    """Every staged byte is what the manifest says, and nothing else lies there."""
    want = {"manifest.json", "tree", "archives", "checks", *LISTS} | ({"public.git"} if m["commit"] else set())
    if extra := sorted(({p.name for p in out.iterdir()} - OF_THE_RUN) ^ want):
        raise Stop(f"the staged folder was changed: {', '.join(extra)} is new or gone. Prepare anew in another folder")
    said = {n: m["lists"][n] for n in LISTS} | {f"archives/{a['file']}": a["sha256"] for a in m["archives"]} | {c["log"]: c["sha256"] for c in m["checks"]}
    there = {*LISTS, *(f"{d}/{p.name}" for d in ("archives", "checks") for p in (out / d).iterdir())}
    wrong = sorted((there ^ said.keys()) | {n for n in there & said.keys() if sha256(out / n) != said[n]})
    if not wrong and table(tree_files(out / "tree")) != (out / "files.tsv").read_text(encoding="utf-8", errors="surrogateescape"):
        wrong = ["tree/"]
    if wrong:
        raise Stop(f"a staged file was changed: {', '.join(wrong[:5])}. Prepare anew in another folder")
    if c := m["commit"]:
        g = out / "public.git"
        is_ = git(g, "log", "-1", "--format=%H %T %P", "refs/heads/release").split()
        if is_ != [c["id"], c["tree"], c["parent"]]:
            raise Stop(f"the prepared commit was changed: {is_}. Prepare anew in another folder")
        git(g, "fsck", "--full", "--no-dangling", "refs/heads/release")  # each object is what its id says


def hold_source(ws: Path, m: dict) -> None:
    if (is_ := source(ws, m["source"]["commit"])) != m["source"]:
        raise Stop(f"the source changed: {is_}, and the manifest says {m['source']}")


class Registry:
    """What crates.io, or what stands in for it, says of a name to anybody."""

    def __init__(self, at: dict, timeout: int = 60):
        self.at, self.timeout, self.next = at, timeout, 0.0

    def read(self, url: str) -> bytes | None:
        """The answer, or None where there is no such thing (404)."""
        if url.startswith("https://crates.io/"):  # its rule for programs: one question a second
            time.sleep(max(0.0, self.next - time.monotonic()))
            self.next = time.monotonic() + 1
        ask = urllib.request.Request(url, headers={"User-Agent": "release-check/1", "Cache-Control": "no-cache"})
        for last in (False, False, True):
            try:
                with urllib.request.urlopen(ask, timeout=self.timeout) as r:
                    data = r.read()
                    return gzip.decompress(data) if r.headers.get("Content-Encoding") == "gzip" else data
            except urllib.error.HTTPError as e:
                if e.code in (404, 410, 451):
                    return None
                if last or e.code < 500:
                    raise Stop(f"{url} answered {e.code}: whether it is there is not known. Start again later") from e
            except OSError as e:
                if last:
                    raise Stop(f"{url} cannot be read ({e}): whether it is there is not known. Start again later") from e
        raise AssertionError

    def versions(self, name: str) -> dict[str, dict]:
        """version -> {cksum, yanked, ..}, by the index that cargo reads."""
        n = name.lower()
        folder = {1: "1", 2: "2", 3: f"3/{n[:1]}"}.get(len(n), f"{n[:2]}/{n[2:4]}")
        lines = self.read(f"{self.at['index']}/{folder}/{n}")
        return {v["vers"]: v for v in map(json.loads, (lines or b"").splitlines())}

    def known_as(self, name: str) -> str | None:
        """The name under which NAME is taken, which can have `_` for `-`; None where it is free."""
        said = self.read(f"{self.at['api']}/api/v1/crates/{name}")
        return json.loads(said)["crate"]["id"] if said else None

    def accepted(self, name: str, version: str) -> str | None:
        """The checksum of a version that the registry has, also one that its index does not show yet."""
        said = self.read(f"{self.at['api']}/api/v1/crates/{name}/{version}")
        return json.loads(said)["version"]["checksum"] if said else None

    def archive(self, name: str, version: str) -> bytes:
        """The registry's own file of a version."""
        said = self.read(f"{self.at['files']}/{name}/{name}-{version}.crate")
        if said is None:
            raise Stop(f"{name} {version} is on the index, and the registry gives no file of it: start again later")
        return said

    def owners(self, name: str) -> list[str]:
        said = self.read(f"{self.at['api']}/api/v1/crates/{name}/owners")
        return sorted(u["login"] for u in json.loads(said)["users"]) if said else []


def published_list(path: Path | None) -> dict[str, str]:
    """What somebody uploaded beside this release: the file's name -> its checksum, from lines `<sha256> <name>-<version>.crate`."""
    return dict(reversed(ln.split()) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()) if path else {}


def published_as_ours(reg: Registry, name: str, version: str, cksum: str, said: dict[str, str], ours: Path) -> tuple[bytes, bool, str]:
    """A crate that the registry has with CKSUM, held against the list SAID and the archive OURS: it has to be on the list with that checksum, and to hold what ours holds, but for the Cargo.lock that
    cargo made on that day. (the registry's file, whether its Cargo.lock is another, what is wrong)."""
    def files(p: io.BytesIO) -> dict[str, tuple[int, bytes]]:
        with tarfile.open(fileobj=p, mode="r:gz") as tar:
            return {m.name: (m.mode & 0o111, tar.extractfile(m).read()) if m.isfile() else (-1, m.linkname.encode()) for m in tar.getmembers()}
    file = f"{name}-{version}.crate"
    if said.get(file) != cksum:
        return b"", False, f"{file}: the registry has it with {cksum}, and the list of published crates (--published) " + (f"says {said[file]}" if file in said else "does not name it")
    data = reg.archive(name, version)
    if (is_ := hashlib.sha256(data).hexdigest()) != cksum:
        return b"", False, f"{file}: the registry's file has the checksum {is_}, and its index says {cksum}"
    theirs, mine = files(io.BytesIO(data)), files(io.BytesIO(ours.read_bytes()))
    other = sorted(x for x in theirs.keys() | mine.keys() if theirs.get(x) != mine.get(x))
    if real := [x for x in other if x != f"{name}-{version}/Cargo.lock"]:
        return b"", False, f"{file}: was published with other files than the tree has now: {', '.join(real[:5])}. A version cannot be replaced: put the tree back to what was published, or raise the version"
    return data, bool(other), ""


def archive_manifest(path: Path) -> dict:
    """The Cargo.toml in an archive, as the registry reads it."""
    with tarfile.open(path, "r:gz") as tar:
        tops = [m for m in tar.getnames() if m.count("/") == 1 and m.endswith("/Cargo.toml")]
        if tops != [f"{path.name.removesuffix('.crate')}/Cargo.toml"]:
            raise Stop(f"{path.name} has no Cargo.toml of its own name")
        return tomllib.loads(tar.extractfile(tops[0]).read().decode())


def archive_deps(manifest: dict) -> list[dict]:
    """The dependencies in an archive's Cargo.toml, in the registry's own form."""
    out = []
    for target, t in [(None, manifest), *(manifest.get("target") or {}).items()]:
        for kind, key in (("normal", "dependencies"), ("build", "build-dependencies"), ("dev", "dev-dependencies")):
            for name, d in (t.get(key) or {}).items():
                d = {"version": d} if isinstance(d, str) else d
                if "version" not in d or "registry" in d or "registry-index" in d:
                    raise Stop(f"{manifest['package']['name']}: its dependency {name} names no version of crates.io")
                req = ", ".join(f"^{r}" if r[:1].isdigit() and "*" not in r else r for r in (x.strip() for x in d["version"].split(",")))
                out.append({"name": d.get("package", name), "version_req": req, "features": d.get("features", []), "optional": d.get("optional", False), "default_features": d.get("default-features", True),
                            "target": target, "kind": kind, "registry": None, "explicit_name_in_toml": name if "package" in d else None})
    return out
