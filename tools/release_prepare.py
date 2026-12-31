#!/usr/bin/env python3
"""Stage a release of Coral in a new folder, on this machine alone. docs/releasing.md is the page for whoever releases. (Python 3 standard library; needs git, `cargo`, and Verus for what is proved.)

  release_prepare.py --commit SHA --out DIR --owner LOGIN [--owner LOGIN ..] [--author "NAME <MAIL>"] [--co-author "NAME <MAIL>"] [--ssh-config FILE] [--published FILE]

It stages the standalone tree, the commit that would go on top of the public repository's history, the .crate files in the order of their upload, and a manifest of it all
(release_manifest.py lists the files). It reads the public repository and crates.io and writes to neither: no code for that is here or in what this file imports. release_run.py is the other command.

The tree is the workspace of the commit, byte for byte but for two lists that the manifest holds: the files that release/not-public.toml leaves out, and the pages whose generated tables publish.py's fill puts
in. The staged commit is compared with the source's file by file, and the tables are made twice. Whatever else must not be public has to leave the workspace first.

It ends with the reason, and without a manifest, at: a source that is dirty or not named by a commit of main; a private word, path, address, key or link in the tree, in an archive or in the commit's
own text; a file that a release never holds (DENIED); a missing licence, or whatever else publish.py asks of a published crate; a version that crates.io has with other bytes; a name there that none of
the --owner logins owns; a dependency that is not on the index with the bytes that were built against; a crate that does not build from its archive; an outside crate, one of the facades' own users among
them, that does not build, pass its tests or prove against the archives. What the GPUs compared is told and is no check.

A crate that crates.io has at this version already is staged as the registry's own file, if the list --published names it with that checksum and it holds what the tree's own archive holds.

In the public repository the same command stages its next release: the source is then that repository itself, its commit has to be the head of its main, and there is no copy to make."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import multiprocessing
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_release  # noqa: E402
import publish  # noqa: E402
import release_manifest as rm  # noqa: E402
import release_rehearsal as rr  # noqa: E402
import replay_sources  # noqa: E402
from release_manifest import Stop, git  # noqa: E402

# Files that a release never holds, by their path: logins, keys, what a build or a tool leaves, and an agent's own settings.
DENIED = re.compile(r"(^|/)(\.env(\..*)?|\.netrc|\.npmrc|\.pypirc|\.git|\.claude|\.ssh|id_(rsa|ed25519|ecdsa)[^/]*|credentials(\.toml|\.json)?|[^/]*\.(pem|key|p12|pfx|kdbx|crate|pyc|swp|orig|rej)"
                    r"|target|__pycache__|node_modules|core\.\d+|\.DS_Store)(/|$)|^Cargo\.lock$")
MOST_FILE = 50_000_000  # bytes; GitHub warns above it and refuses twice as much
MOST_ARCHIVE = 10 * 1024 * 1024  # bytes; crates.io's limit
CARGO_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
KEYWORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+-]{0,19}")


class Checks:
    """The checks of a preparation: each has a log, and the first that finds something ends it."""

    def __init__(self, out: Path):
        self.out, self.done = out, []
        (out / "checks").mkdir()

    def __call__(self, name: str, asked: str, found: list[str], log: str = "") -> None:
        """NAME asked ASKED, a phrase with its count, and FOUND what stops a release."""
        at = self.out / "checks" / f"{name}.log"
        at.write_text(log + "".join(f"FOUND {x}\n" for x in found) + f"{name}: {asked}: {len(found)} finding(s)\n", encoding="utf-8")
        print(f"prepare: {'STOP' if found else 'ok  '} {name}: {asked}", flush=True)
        if found:
            raise Stop(f"{name}: {len(found)} finding(s):\n  " + "\n  ".join(found[:20]) + (f"\n  and more in {at}" if len(found) > 20 else ""))
        self.done.append({"name": name, "asked": asked, "result": "passed", "log": f"checks/{name}.log", "sha256": rm.sha256(at)})


def stage_tree(ws: Path, src: dict, out: Path) -> tuple[list[dict], list[str]]:
    """OUT/tree: the source's workspace by `git archive`, without what is left out and with the generated tables. (what is left out and why, the files with tables)."""
    made = subprocess.run(["git", "-C", git(ws, "rev-parse", "--show-toplevel").strip(), "archive", "--format=tar", src["tree"]], capture_output=True)
    if made.returncode:
        raise Stop(f"git archive failed: {made.stderr.decode()[-300:]}")
    tree = out / "tree"
    tree.mkdir()
    with tarfile.open(fileobj=io.BytesIO(made.stdout)) as tar:
        tar.extractall(tree, filter="tar")
    left, filled = [], []
    if src["kind"] == "workspace":  # the public repository's own next release is as it is
        left = tomllib.loads((tree / "release/not-public.toml").read_text(encoding="utf-8")).get("left_out", [])
        for x in left:
            if set(x) != {"path", "why"} or not x["why"].strip() or not (tree / x["path"]).is_file():
                raise Stop(f"release/not-public.toml: {x}: is no `path` of a file that is there with a `why`")
        for x in left:
            (tree / x["path"]).unlink()
        filled = publish.fill(tree)
    (out / "files.tsv").write_text(rm.table(rm.tree_files(tree)), encoding="utf-8", errors="surrogateescape")
    return left, filled


def readers(tree: Path, left: list[dict]) -> tuple[list[str], str]:
    """The files of TREE that link to a left-out path or include one, which stops a release, and as a log those that only name one."""
    gone = {x["path"] for x in left}
    names = re.compile("|".join(re.escape(Path(g).name) for g in gone) or r"(?!)")
    found, log = [], ""
    for p in sorted(p for p in tree.rglob("*") if p.is_file() and not p.is_symlink()):
        text = p.read_bytes().decode("utf-8", errors="replace")
        rel = p.relative_to(tree).as_posix()
        if not names.search(text) or rel == "release/not-public.toml":
            continue
        used = [m[1] or m[2] for m in re.finditer(r"\]\(([^)#\s]+)[^)]*\)|include_(?:str|bytes)!\(\s*\"([^\"]+)\"", text)]
        hit = sorted({g for u in used if (g := os.path.normpath(Path(rel).parent / u)) in gone})
        found += [f"{rel}: links to {g} or includes it, and release/not-public.toml leaves it out" for g in hit]
        log += "" if hit else f"{rel}: names one and neither links to it nor includes it\n"
    return found, log


def other_than_the_source(ws: Path, src: dict, g: Path, commit: str, left: list[dict], filled: list[str]) -> list[str]:
    """How the prepared commit differs from the source but for the two lists, by git's own ids of the files."""
    def listed(at: Path, tree: str) -> dict[str, str]:
        return {ln.split("\t", 1)[1]: ln.split("\t", 1)[0] for ln in git(at, "ls-tree", "-r", "-z", "--full-tree", tree).split("\0") if ln}
    was, is_ = listed(ws, src["tree"]), listed(g, commit)
    gone, may = {x["path"] for x in left}, set(filled)
    return [f"{p}: is in the commit and not in the source" for p in sorted(is_.keys() - was.keys())] + [f"{p}: is in the source and not in the commit" for p in sorted(was.keys() - is_.keys() - gone)] \
        + [f"{p}: is not the source's, and no generated table stands in it" for p in sorted(was.keys() & is_.keys()) if was[p] != is_[p] and p not in may] + [f"{p}: is left out and in the commit" for p in sorted(gone & is_.keys())]


def stage_commit(url: str, author: str | None, with_: list[str], version: str, when: str, out: Path) -> tuple[str, dict | None]:
    """The commit of OUT/tree on top of the destination's main, in OUT/public.git, and OUT/changes.tsv. No object of the source's repository comes in but the files of the tree.
    (the destination's head, the commit), and no commit where the destination has this very tree."""
    g = out / "public.git"
    head = rm.destination_head(url)
    git(out, "clone", "--quiet", "--bare", "--no-local", "--no-tags", "--single-branch", "--branch", "main", url, str(g))
    if (got := git(g, "rev-parse", rm.BRANCH).strip()) != head:
        raise Stop(f"the destination moved from {head} to {got} while it was read: prepare anew")
    git(g, "remote", "remove", "origin")
    index = {"GIT_INDEX_FILE": str(out / "index"), "GIT_WORK_TREE": str(out / "tree"), "GIT_DIR": str(g)}
    git(out / "tree", "add", "--all", "--force", ".", env=index)
    tree = git(g, "write-tree", env={"GIT_INDEX_FILE": index["GIT_INDEX_FILE"]}).strip()
    (out / "index").unlink()
    if tree == git(g, "rev-parse", f"{head}^{{tree}}").strip():
        (out / "changes.tsv").write_text("")
        shutil.rmtree(g)
        return head, None
    named = re.fullmatch(r"([^<>\n]+) <([^<>\s]+)>", author or git(g, "log", "-1", "--format=%an <%ae>", head).strip())
    if not named:
        raise Stop('--author wants "NAME <MAIL>"')
    message = f"Coral {version}\n\nThe verified LLM serving engine: its source, proofs, kernels, tests and documentation, version {version}.\n" + "".join(["\n", *(f"Co-Authored-By: {w}\n" for w in with_)] if with_ else [])
    who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in (("NAME", named[1]), ("EMAIL", named[2]), ("DATE", when))}
    commit = git(g, "commit-tree", tree, "-p", head, env=who, data=message.encode()).strip()
    git(g, "update-ref", "refs/heads/release", commit)
    changes = [x.split("\t") for x in git(g, "-c", "core.quotePath=false", "diff-tree", "-r", "--no-renames", "--name-status", head, commit).splitlines()]
    (out / "changes.tsv").write_text(rm.table(changes), encoding="utf-8", errors="surrogateescape")
    return head, {"id": commit, "tree": tree, "parent": head, "author": f"{named[1]} <{named[2]}>", "date": when, "message": message}


def by_folder(changes: str) -> dict[str, dict[str, int]]:
    """How many files a change adds, changes and deletes in each top folder."""
    out: dict[str, dict[str, int]] = {}
    for ln in changes.splitlines():
        kind, path = ln.split("\t", 1)
        row = out.setdefault(path.split("/")[0] + ("/" if "/" in path else ""), {"added": 0, "changed": 0, "deleted": 0})
        row[{"A": "added", "D": "deleted"}.get(kind, "changed")] += 1
    return dict(sorted(out.items()))


def tree_errors(tree: Path) -> list[str]:
    """Files of the tree that no release holds, links that lead out of it or nowhere, and a licence that is missing."""
    out = [] if (tree / "LICENSE").is_file() else ["LICENSE: missing"]
    for mode, _, path in rm.tree_files(tree):
        if DENIED.search(path):
            out.append(f"{path}: a release never holds such a file")
        if mode == "120000" and not ((tree / path).exists() and (tree / path).resolve().is_relative_to(tree.resolve())):
            out.append(f"{path}: a link that leads nowhere in the tree")
        if mode != "120000" and (tree / path).stat().st_size > MOST_FILE:
            out.append(f"{path}: over {MOST_FILE} bytes")
    return out


def private(tree: Path, only: list[str] | None, ptext, hashes) -> dict[str, list[str] | None]:
    """export_release.search over TREE, by several processes; the paths themselves are asked too."""
    names = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file() and not p.is_symlink()) if only is None else only
    n = min(8, os.cpu_count() or 1)
    global _asked  # a module that was loaded by hand does not go through a pipe; a forked process has it
    _asked = (tree, ptext, hashes)
    if len(names) < 500:
        out = _search(names)
    else:
        with cf.ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("fork")) as pool:
            out = {k: v for part in pool.map(_search, [names[i::n] for i in range(n)]) for k, v in part.items()}
    for rel in names:
        if ptext and (bad := ptext.findings(rel, hashes)):
            out[rel] = [*(out.get(rel) or []), *(f"{rel}: its path {why}" for _, why in bad)]
    return dict(sorted(out.items()))


def _search(names: list[str]) -> dict[str, list[str] | None]:
    return export_release.search(*_asked, only=names)


def check_private(checks: Checks, out: Path, ptext, hashes, commit: dict | None, archives: Path) -> None:
    """The search over the tree, the archives' files and the commit's own text, file by file into OUT/search.tsv. A search that reads nothing is no search."""
    rows, found, read = [], [], 0
    for at, prefix in ((out / "tree", "tree/"), (archives, "archives/")):
        got = private(at, None, ptext, hashes)
        found += [prefix + f for v in got.values() for f in v or ()]
        read += sum(v is not None for v in got.values())
        rows += [("not-text" if v is None else "found" if v else "clean", prefix + rel) for rel, v in got.items()]
        if not any(v is not None for v in got.values()):
            found.append(f"{prefix}: the search read no file")
    if commit:
        text = out / "commit"
        text.mkdir()
        (text / "message").write_text(commit["message"], encoding="utf-8")
        (text / "author").write_text(commit["author"].replace("@", " at "), encoding="utf-8")  # a mail address is what an author has; a host or a key it has not
        found += [f"the commit's {f}" for f in export_release.scan(text, ptext, hashes)]
        shutil.rmtree(text)
    (out / "search.tsv").write_text(rm.table(rows), encoding="utf-8", errors="surrogateescape")
    said = "" if ptext else "NOT ASKED: private host names and paths (their list, ci/public_text_check.py, is in the llm-eq repository alone)\n"
    checks("private-things", f"{read} text files read, {len(rows) - read} without text" + ("" if ptext else ", host names and paths not asked"), found, said)


def ordered(needs: dict[str, set[str]], known: set[str]) -> list[tuple[str, str]]:
    """(name, group) in the order of the uploads: all that the first facade needs and itself, what the second needs beyond that and itself, the rest. In a group each crate comes behind what it needs, and of those
    that could be next first the one whose name exists already: a login that does not own it is refused before a new name is taken."""
    out: list[tuple[str, str]] = []
    done: set[str] = set()
    for group in (*publish.FACADES, "rest"):
        todo, more = set(), set(needs) if group == "rest" else {group}
        while more:
            n = more.pop()
            if n not in needs:
                raise Stop(f"{n} is no crate of the release")
            todo.add(n)
            more |= needs[n] - todo - done
        todo -= done
        while todo:
            ready = sorted((n not in known, n) for n in todo if needs[n] <= done)
            if not ready:
                raise Stop(f"these crates need each other, so none can be uploaded first: {', '.join(sorted(todo))}")
            n = ready[0][1]
            out.append((n, group))
            done.add(n)
            todo.discard(n)
    return out


def archive_errors(path: Path, version: str) -> list[str]:
    """What crates.io would refuse of an archive, or what must not be in it."""
    m, n = rm.archive_manifest(path)["package"], path.name
    with tarfile.open(path, "r:gz") as tar:
        names = tar.getnames()
    out = [f"{n}: holds {x}, which names the commit of the repository that it was built in" for x in names if x.endswith("/.cargo_vcs_info.json")]
    out += [f"{n}: holds {x}, and a release never holds such a file" for x in names if DENIED.search(x.split("/", 1)[-1]) and not re.fullmatch(r"Cargo\.(lock|toml\.orig)", x.split("/", 1)[-1])]
    out += [f"{n}: has no {x}" for x in ("LICENSE", "README.md") if f"{n.removesuffix('.crate')}/{x}" not in names]
    out += [f"{n}: is {path.stat().st_size} bytes, over crates.io's {MOST_ARCHIVE}"] if path.stat().st_size > MOST_ARCHIVE else []
    out += [f"{n}: says version {m['version']}, and the release is {version}"] if m["version"] != version else []
    out += [f"{n}: {len(v)} {k}, over crates.io's 5" for k in ("keywords", "categories") if len(v := m.get(k, [])) > 5]
    out += [f"{n}: {k!r} is no keyword for crates.io" for k in m.get("keywords", []) if not KEYWORD.fullmatch(k)]
    out += [] if m.get("description") and len(m["description"]) <= 1000 else [f"{n}: has no description, or one over 1,000 letters"]
    return out + ([] if CARGO_NAME.fullmatch(m["name"]) else [f"{n}: {m['name']!r} is no name for crates.io"])


def pages_links(archives, url: str, tree: Path) -> tuple[list[str], list[str]]:
    """The links into the public repository at URL that the archives' manifests and readmes have, and those that name a file which TREE does not hold."""
    links = set()
    for p in archives:
        with tarfile.open(p, "r:gz") as tar:
            for x in ("Cargo.toml", "README.md"):
                links |= set(re.findall(re.escape(url) + r"[^\s)>\"'`\]]*", tar.extractfile(f"{p.name.removesuffix('.crate')}/{x}").read().decode("utf-8", errors="replace")))
    links = sorted({x.rstrip(".,;") for x in links})
    at = re.compile(re.escape(url) + r"/(?:blob|tree)/main/([^#?]*)")
    return links, [f"{x}: the public tree has no such file" for x in links if (m := at.match(x)) and not (tree / m[1]).exists()]


def of_the_registry(reg: rm.Registry, name: str, version: str, cksum: str, owners: list[str]) -> tuple[dict, list[str]]:
    """What the registry has of a name of ours, and what stops the release of it."""
    known, has = reg.known_as(name), reg.versions(name)
    row = {"known": known is not None, "versions": sorted(has), "owners": reg.owners(name) if known else []}
    out = []
    if known not in (None, name):
        out.append(f"{name}: crates.io has the name {known}, which it takes for the same")
    if known and not row["owners"]:
        out.append(f"{name}: is taken, and crates.io names no owner")
    elif known and not set(owners) & set(row["owners"]):
        out.append(f"{name}: is owned by {', '.join(row['owners'])}, and not by {' or '.join(owners)} (--owner)")
    there = has[version]["cksum"] if version in has else reg.accepted(name, version) if known else None
    if there not in (None, cksum):
        out.append(f"{name} {version}: is on crates.io with other bytes, {there}. A version cannot be replaced: raise the version")
    elif version in has and has[version].get("yanked"):
        out.append(f"{name} {version}: is on crates.io and was yanked: raise the version")
    return row, out


def taken_over(reg: rm.Registry, names: list[str], version: str, given: Path | None, archives: Path, crates: Path) -> tuple[list[str], list[str], str]:
    """The crates of the release that the registry has already: each has to be on the list GIVEN with the registry's checksum, and what it holds has to be what the tree's own archive holds, but for the
    Cargo.lock that cargo made on that day. Its published file then takes the place of the archive, and of the unpacked crate that the checks build against. (names, what stops the release, a log)."""
    said = dict(reversed(ln.split()) for ln in given.read_text(encoding="utf-8").splitlines() if ln.strip()) if given else {}
    took, found, log = [], [], ""

    def files(p) -> dict[str, tuple[int, bytes]]:
        with tarfile.open(**({"name": p} if isinstance(p, Path) else {"fileobj": io.BytesIO(p)}), mode="r:gz") as tar:
            return {m.name: (m.mode & 0o111, tar.extractfile(m).read()) if m.isfile() else (-1, m.linkname.encode()) for m in tar.getmembers()}
    for n in names:
        file, has = f"{n}-{version}.crate", reg.versions(n).get(version)
        if not has:
            found += [f"{file}: is on the list of published crates and not on the registry's index"] if file in said else []
            continue
        if said.get(file) != has["cksum"]:
            found.append(f"{file}: the registry has it with {has['cksum']}, and the list of published crates (--published) " + (f"says {said[file]}" if file in said else "does not name it"))
            continue
        data = reg.archive(n, version)
        if (is_ := rm.hashlib.sha256(data).hexdigest()) != has["cksum"]:
            found.append(f"{file}: the registry's file has the checksum {is_}, and its index says {has['cksum']}")
            continue
        theirs, ours = files(data), files(archives / file)
        other = sorted(x for x in theirs.keys() | ours.keys() if theirs.get(x) != ours.get(x))
        if real := [x for x in other if x != f"{n}-{version}/Cargo.lock"]:
            found.append(f"{file}: was published with other files than the tree has now: {', '.join(real[:5])}. A version cannot be replaced: put the tree back to what was published, or raise the version")
            continue
        log += f"{file}: published before, {has['cksum']}, {len(theirs)} files as in the tree" + (", another Cargo.lock\n" if other else "\n")
        (archives / file).write_bytes(data)
        shutil.rmtree(crates / f"{n}-{version}")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(crates, filter="data")
        (crates / f"{n}-{version}/.cargo-checksum.json").write_text(json.dumps({"files": {}, "package": has["cksum"]}), encoding="utf-8")
        took.append(n)
    return took, found, log


def outside(crates: Path, ours: set[str]) -> list[dict]:
    """The crates from outside in a stage: {name, version, sha256}, the bytes that the release was built against."""
    out = []
    for d in sorted(p for p in crates.iterdir() if p.name not in ours):
        p = tomllib.loads((d / "Cargo.toml").read_text(encoding="utf-8"))["package"]
        out.append({"name": p["name"], "version": p["version"], "sha256": json.loads((d / ".cargo-checksum.json").read_text())["package"]})
    return out


def on_index(reg: rm.Registry, crates: list[dict]) -> list[str]:
    """What of CRATES a user cannot get with these bytes."""
    with cf.ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda c: reg.versions(c["name"]).get(c["version"]), crates))
    return [f"{c['name']} {c['version']}: " + ("is not on the index" if v is None else "was yanked" if v["yanked"] else f"is on the index with other bytes, {v['cksum']}")
            for c, v in zip(crates, got) if v is None or v["yanked"] or v["cksum"] != c["sha256"]]


def told(call, *args) -> tuple[object, str]:
    """What CALL returns, and what it prints: into a log, and to the terminal a line at a time."""
    class Both(io.StringIO):
        def write(self, s: str) -> int:
            sys.__stdout__.write(s)
            return super().write(s)
    log = Both()
    with contextlib.redirect_stdout(log):
        got = call(*args)
    return got, log.getvalue()


def tools(ws: Path) -> dict[str, str]:
    def said(*cmd: str) -> str:
        try:
            return " ".join(subprocess.run(cmd, cwd=ws, capture_output=True, text=True).stdout.split())[:200] or "said nothing"
        except OSError:
            return "not there"
    return {"cargo": said("cargo", "--version"), "rustc": said("rustc", "--version"), "git": said("git", "--version"), "verus": said("verus", "--version"), "python": sys.version.split()[0]}


def gpus(ws: Path) -> list[str]:
    try:
        return replay_sources.coverage(ws.parent)
    except replay_sources.Unreadable as e:
        return [f"what the GPUs compared cannot be read here: {str(e)[:300]}"]


def prepare(ws: Path, commit: str, out: Path, owners: list[str], author: str | None = None, with_: list[str] | None = None, ssh_config: Path | None = None, published: Path | None = None, destination: str | None = None, registry: dict | None = None,
            pace: dict | None = None) -> str:
    """Stages the release in OUT and returns the manifest's digest. DESTINATION, REGISTRY and PACE are other than the public ones in tests alone; the command has no word for them."""
    if not hasattr(tarfile, "data_filter"):
        raise Stop(f"Python {sys.version.split()[0]} cannot unpack an archive safely: use 3.11.4 or later")
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise Stop(f"{out} is there: a staged folder is never written over. Name a new one")
    src = rm.source(ws, commit)
    if not owners:
        raise Stop("--owner is wanted: the crates.io login that owns, or will own, the crates")
    out.mkdir(parents=True)
    if git(out, "rev-parse", "--show-toplevel", ok=False):
        raise Stop(f"{out} lies in a git repository, whose commit cargo would write into the archives: name a folder outside")
    checks, tree, work = Checks(out), out / "tree", out / "work"
    checks("source", f"commit {commit} of main, {src['kind']}", [])
    left, filled = stage_tree(ws, src, out)
    checks("generated-tables", f"{len(filled)} files hold one, made twice", [] if not filled or publish.fill(tree) == filled and rm.table(rm.tree_files(tree)) == (out / "files.tsv").read_text(encoding="utf-8", errors="surrogateescape") else ["the second making gave other text"],
           "".join(f"{p}\n" for p in filled))
    checks("left-out", f"{', '.join(x['path'] for x in left) or 'nothing'}", *readers(tree, left))
    manifest = tomllib.loads((tree / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]
    version, url = manifest["version"], destination or manifest["repository"]
    if src["kind"] == "workspace":
        head, made = stage_commit(url, author, with_ or [], version, git(ws, "log", "-1", "--format=%cI", commit).strip(), out)
        checks("same-as-the-source", "no commit, the public main has this tree already" if not made else f"commit {made['id']} beside {src['commit']}, but for {len(left)} left out and {len(filled)} with a table", other_than_the_source(ws, src, out / "public.git", made["id"], left, filled) if made else [])
    else:
        made, head = None, rm.destination_head(url)
        (out / "changes.tsv").write_text("")
    changes = (out / "changes.tsv").read_text(encoding="utf-8", errors="surrogateescape")
    checks("destination", f"head {head}, {len(changes.splitlines())} files change", [] if src["kind"] == "workspace" or head == commit else [f"the public main is at {head}, and the release at {commit}: the source of a release from the public repository is the head of its main"])
    files = (out / "files.tsv").read_text(encoding="utf-8", errors="surrogateescape").count("\n")
    checks("files", f"{files} files", tree_errors(tree) if files else ["the tree is empty"])
    t = rr.Tree(tree, record=ws)
    meta = publish.metadata(tree)
    errs, pub = publish.check(meta)
    names = t.release()
    errs += [f"{n}: a crate of the release needs it, or an outside crate stands on it, and its manifest does not say `publish = true`" for n in sorted(set(names) - set(pub))]
    checks("crates", f"{len(names)} crates, their metadata, licences and dependencies", errs + ([] if names else ["no crate says `publish = true`"]))
    work.mkdir()
    shutil.copytree(tree, work / "copy", symlinks=True)  # what a visitor's checkout says of itself; hygiene writes nothing, and the copy makes sure of it
    r = subprocess.run([sys.executable, "-B", str(work / "copy/tools/hygiene.py")], capture_output=True, text=True, env={**os.environ, "CORAL_HYGIENE_CACHE": "off"})
    checks("hygiene", "the public tree's own tools/hygiene.py, in a copy", [ln[:300] for ln in r.stdout.splitlines() if ln.startswith("error")] or ([f"exit status {r.returncode}"] if r.returncode else []), r.stdout + r.stderr)
    shutil.rmtree(work / "copy")
    rc, log = told(publish.stage, tree, names, work / "stage")
    checks("archives", f"{len(names)} archives by cargo {tools(ws)['cargo']}", [] if rc == 0 else ["the archives were not made, see the log"], log)
    (work / "stage/archives").rename(out / "archives")
    archives = {n: out / f"archives/{n}-{version}.crate" for n in names}
    reg = rm.Registry(registry or rm.CRATES_IO)
    took, errs, log = taken_over(reg, names, version, published, out / "archives", work / "stage/crates")
    checks("published-before", f"{len(took)} of {len(names)} crates, whose published files are staged", errs, log)
    checks("archive-form", f"{len(names)} archives as crates.io takes them", [e for n, p in archives.items() for e in (archive_errors(p, version) if p.is_file() else [f"{p.name}: is not there"])])
    ptext = export_release.public_text(ws.parent) if src["kind"] == "workspace" else None
    hashes = set(ptext.HOST_HASHES) | (export_release.ssh_alias_hashes(ptext, ssh_config) if ssh_config else set()) if ptext else None
    ours = work / "ours"
    ours.mkdir()
    for p in archives.values():
        with tarfile.open(p, "r:gz") as tar:
            tar.extractall(ours, filter="data")
    check_private(checks, out, ptext, hashes, made, ours)
    links, lost = pages_links(archives.values(), url, tree)
    checks("links-of-the-pages", f"{len(links)} links from the crates' pages into the public repository", lost)
    rows, found = {}, []
    for n, p in archives.items():
        rows[n], errs = of_the_registry(reg, n, version, rm.sha256(p), owners)
        found += errs
    checks("names", f"{len(names)} names on the registry, {sum(r['known'] for r in rows.values())} exist", found, json.dumps(rows, indent=1) + "\n")
    needs = {n: {d["name"] for d in rm.archive_deps(rm.archive_manifest(p))} for n, p in archives.items()}
    from_outside = outside(work / "stage/crates", {f"{n}-{version}" for n in names})
    lost = sorted(f"{n}: needs {d}, which is neither in the release nor among the crates from outside" for n, ds in needs.items() for d in ds - set(names) - {c["name"] for c in from_outside})
    checks("dependencies", f"{len(from_outside)} crates from outside on the index", lost + on_index(reg, from_outside))
    needs = {n: ds & set(names) for n, ds in needs.items()}
    order = ordered(needs, {n for n, r in rows.items() if r["known"]})
    for name, part in (("each-archive-builds", rr.archives), ("users-of-the-archives", lambda t, w: rr.users(t, w, (1, 1)))):
        rc, log = told(part, t, work)
        checks(name, (re.findall(r"^rehearsal: (.*)$", log, re.M) or ["no count"])[-1], [ln for ln in log.splitlines() if ln.startswith("FAIL")] + (["it did not pass"] if rc else []), log)
    if [n for n in names if rm.sha256(archives[n]) != json.loads((work / f"stage/crates/{n}-{version}/.cargo-checksum.json").read_text())["package"]]:
        raise Stop("an archive is not the one that was built against: prepare anew")
    shutil.rmtree(work)
    m = {
        "form": rm.FORM, "version": version, "source": src,
        "destination": {"url": url, "branch": rm.BRANCH, "head": head, "public_when_prepared": rm.answers(url)}, "commit": made, "left_out": left, "filled": filled, "owners": sorted(owners),
        "changes": by_folder(changes), "files": files, "lists": {n: rm.sha256(out / n) for n in rm.LISTS},
        "links": links, "archives": [{"name": n, "version": version, "file": archives[n].name, "sha256": rm.sha256(archives[n]), "size": archives[n].stat().st_size, "group": g, "published_before": n in took, "needs": sorted(needs[n]), **rows[n]} for n, g in order],
        "outside": from_outside, "registry": registry or rm.CRATES_IO, "pace": pace or rm.PACE, "tools": tools(ws), "checks": checks.done,
        "gpu_evidence": {"is_a_check": False, "where": ["docs/release-r4.md", "release/replays"], "compared": gpus(ws)},
    }
    for p in out.rglob("*"):
        if p.is_file() and not p.is_symlink():
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    rm.hold_source(ws, m)
    part = out / "manifest.part"
    part.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    part.chmod(0o444)
    part.rename(out / "manifest.json")
    rm.hold_staged(out, m)
    return rm.sha256(out / "manifest.json")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", required=True, metavar="SHA", help="the commit of main to release, 40 digits; the checkout stands at it")
    ap.add_argument("--out", required=True, type=Path, metavar="DIR", help="a new folder")
    ap.add_argument("--owner", action="append", default=[], metavar="LOGIN", help="a crates.io login that owns the crates (repeatable)")
    ap.add_argument("--author", metavar="'NAME <MAIL>'", help="of the public commit; default: the author of the public repository's head")
    ap.add_argument("--co-author", action="append", default=[], metavar="'NAME <MAIL>'", help="a line Co-Authored-By of the public commit (repeatable)")
    ap.add_argument("--ssh-config", type=Path, metavar="FILE", help="an ssh config whose one-word Host aliases count as private hosts too")
    ap.add_argument("--published", type=Path, metavar="FILE", help="a line `<sha256> <name>-<version>.crate` for each crate of this version that is on crates.io already")
    a = ap.parse_args(argv)
    try:
        digest = prepare(HERE.parent, a.commit, a.out, a.owner, a.author, a.co_author, a.ssh_config, a.published)
    except Stop as e:
        print(f"prepare: STOPPED, nothing to release: {e}")
        return 1
    m = json.loads((a.out / "manifest.json").read_text(encoding="utf-8"))
    print(f"prepare: Coral {m['version']} of {m['source']['commit']} is staged in {a.out}: {m['files']} files, {len(m['archives'])} archives, {len(m['checks'])} checks passed")
    for top, n in m["changes"].items():
        print(f"  {top}: {n['added']} added, {n['changed']} changed, {n['deleted']} DELETED")
    print(f"prepare: the manifest's digest is {digest}\nprepare: nothing left this machine. Next: python3 tools/release_run.py {a.out}/manifest.json --digest {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
