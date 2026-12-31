#!/usr/bin/env python3
"""coral/outside.lock: every crate from outside this repository that a build may use, each with its source, version and checksum.

  outside_lock.py judge FILE LOCK      exit 1 unless every outside crate of the Cargo.lock LOCK is in FILE, the same in every line. An entry of
                                       FILE that LOCK does not use is told, not refused. tools/hardware/lease-kit/node-build.sh asks this of
                                       the served build before it runs cargo with --locked
  outside_lock.py renew [--check]      write the file anew: the versions that it has stay, and cargo adds what the manifests need beside them.
                                       --check: write nothing, exit 1 unless it is right as it is, an entry too many refused too. Nothing is
                                       downloaded: where the machine lacks a crate, the manifests are read instead (`by_reading`)
  outside_lock.py inputs               the paths that decide what is in the file, for the bar's choice of tests

The file has cargo's own form: the entries of a Cargo.lock that have a `source`. The whole Cargo.lock is not in git, as it changes with every
edge between our own crates. Python's standard library alone, of any version that a node has. Tests: tools/test_outside_lock.py, and on real
builds tools/test_served_inputs.py."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
FILE = "outside.lock"
MARK = "[[package]]\n"
HEAD = re.compile(r"(?:#.*\n)*version = \d+\n*\Z")
TEXT = r'"([^"\\\n]+)"'  # nothing to unescape
# An entry as cargo writes it: these lines, in this order, and no other spelling of them, so none can hide what it says.
ENTRY = re.compile(rf'name = {TEXT}\nversion = {TEXT}\n(?:source = {TEXT}\n)?(?:checksum = "[0-9a-f]{{64}}"\n)?(?:dependencies = \[\n(?: {TEXT},\n)+\]\n)?\Z')
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
COMMIT = re.compile(r"git\+[^#]+#[0-9a-f]{40}\Z")


class Refused(Exception):
    pass


def entries(text: str) -> tuple[str, list[str]]:
    """What a lock says before its first entry, and its entries. Refused: anything that cargo does not write there, another table too."""
    head, *found = text.split(MARK)
    if not HEAD.match(head):
        raise Refused(f"a lock does not begin as cargo's do: {head[:200]!r}")
    found = [e.rstrip("\n") for e in found]
    for e in found:
        if not ENTRY.match(e + "\n"):
            raise Refused(f"a lock has an entry that is not in cargo's form: {e[:200]!r}")
    return head, found


def outside(text: str) -> dict[tuple[str, str], str]:
    """The entries with a source, by name and version. Refused: one without a checksum or a commit, or one that is there twice."""
    out: dict[tuple[str, str], str] = {}
    for e in entries(text)[1]:
        name, version, source, *_ = ENTRY.match(e + "\n").groups()
        if source is None:
            continue
        key = (name, version)
        if not (COMMIT.match(source) if source.startswith("git+") else "\nchecksum = " in e):
            raise Refused(f"{' '.join(key)} has neither a checksum nor a commit")
        if key in out:
            raise Refused(f"{' '.join(key)} is there twice")
        out[key] = e
    return out


def judge(file: str, lock: str) -> tuple[list[str], list[str]]:
    """(why the lock `lock` is refused, the entries of `file` that it does not use)."""
    listed, used = outside(file), outside(lock)
    if len(listed) != len(entries(file)[1]):
        raise Refused(f"{FILE} has an entry with no source: it is for crates from outside alone")
    wrong = []
    for key, e in sorted(used.items()):
        if key not in listed:
            others = sorted(v for n, v in listed if n == key[0])
            wrong.append(f"{' '.join(key)} is not in {FILE}" + (f", which has {', '.join(others)}" if others else ""))
        elif listed[key] != e:
            theirs = [ln for ln in e.split("\n") if ln not in listed[key].split("\n")]
            wrong.append(f"{' '.join(key)} is another one than in {FILE}: {'; '.join(theirs) or 'a line is gone'}")
    return wrong, [" ".join(k) for k in sorted(listed.keys() - used.keys())]


def lacking(said: str, listed: dict[tuple[str, str], str]) -> bool:
    """Whether what cargo `said` offline is that this machine lacks something that the file has: a version or a commit that it is locked to, or a
    crate of that name. Of anything else, a crate that the file has not or a requirement that it does not meet, no download makes the file right."""
    if m := re.search(r"for the requirement `(\S+) = [^`]*` \(locked to (\S+)\)", said):
        return m.groups() in listed
    if m := re.search(r"no matching package named `(\S+)` found", said):
        return any(name == m[1] for name, _ in listed)
    m = re.search(r"unable to update (\S+)#[0-9a-f]+\n", said)
    return m is not None and "you are in the offline mode" in said and any(f'\nsource = "git+{m[1]}#' in e for e in listed.values())


def satisfies(version: str, asked: str) -> bool:
    """Whether cargo takes `version` for the requirement `asked`, of the two forms that the manifests have: `=1.2.3`, and `1.2.3`."""
    if asked.startswith("="):
        return version == asked[1:].strip()
    if not re.fullmatch(r"\d+(\.\d+){0,2}", asked):
        raise Refused(f"the requirement {asked!r} cannot be judged without cargo, and this machine lacks a crate")
    if not re.fullmatch(r"\d+\.\d+\.\d+(\+.*)?", version):
        return False  # a pre-release is taken by `=` alone
    low, v = [int(x) for x in asked.split(".")], [int(x) for x in version.split("+")[0].split(".")]
    n = next((i for i, x in enumerate(low) if x), len(low) - 1) + 1  # the first number that is not 0 stays, and those before it
    return v[:n] == low[:n] and v >= low


def asked_for(ws: Path) -> list[tuple[str, str, str]]:
    """What the manifests of the workspace's crates ask of crates from outside: name, requirement, source."""
    import tomllib  # not on every node, and none asks this
    whole = tomllib.loads((ws / "Cargo.toml").read_text())
    top, out = whole["workspace"], set()
    gone = {ws / x for x in top.get("exclude", [])}
    for crate in {p for m in top.get("members", []) for p in ws.glob(m)} - gone | {ws}:
        if not (crate / "Cargo.toml").is_file():
            continue
        manifest = tomllib.loads((crate / "Cargo.toml").read_text())
        for part in (manifest, *manifest.get("target", {}).values()):
            for table in ("dependencies", "dev-dependencies", "build-dependencies"):
                for name, dep in part.get(table, {}).items():
                    if isinstance(dep, dict) and dep.get("workspace"):
                        dep = top["dependencies"][name]
                    dep = {"version": dep} if isinstance(dep, str) else dep
                    if "path" in dep:
                        continue
                    if "registry" in dep or ("git" in dep and not re.fullmatch("[0-9a-f]{40}", dep.get("rev", ""))):
                        raise Refused(f"where {name} comes from cannot be judged without cargo, and this machine lacks a crate")
                    source = f"git+{dep['git']}?rev={dep['rev']}#{dep['rev']}" if "git" in dep else REGISTRY
                    out.add((dep.get("package", name), dep.get("version", "0"), source))
    return sorted(out)


def by_reading(ws: Path) -> list[str]:
    """Why the file is wrong for the manifests, found without cargo: each requirement has a version in it from where the manifest says, each crate
    that an entry names is there, no other entry is, and none comes from elsewhere. What it does not see: a feature that a manifest turns on and
    that needs one more crate or version, and a checksum that is not the registry's. A machine that has the file's crates asks cargo, which refuses
    both, and so does the served build."""
    text = (ws / FILE).read_text()
    listed, found = outside(text), entries(text)[1]
    if len(listed) != len(found):
        raise Refused(f"{FILE} has an entry with no source: it is for crates from outside alone")
    asks = asked_for(ws)
    known = {REGISTRY, *(source for *_, source in asks)}
    source_of = {k: re.search(r'^source = "(.*)"$', e, re.M)[1] for k, e in listed.items()}
    wrong, todo = [f"{' '.join(k)} comes from {s}, which no manifest names" for k, s in sorted(source_of.items()) if s not in known], []
    for k in sorted(listed):  # cargo takes one version of a crate for all requirements that one can meet
        n = next((i for i, x in enumerate(k[1].split(".")) if x != "0"), 2) + 1
        wrong += [f"{' '.join(k)} and {v} are both in {FILE}, and cargo takes one" for name, v in sorted(listed)
                  if name == k[0] and v > k[1] and v.split(".")[:n] == k[1].split(".")[:n]]
    for name, asked, source in asks:
        fit = [k for k, s in source_of.items() if k[0] == name and satisfies(k[1], asked) and s == source]
        if not fit:
            others = sorted(v for n, v in listed if n == name)
            wrong.append(f"{name} {asked} is not in {FILE}" + (f", which has {', '.join(others)}" if others else ""))
        todo += fit
    used = set()
    while todo:
        key = todo.pop()
        if key in used:
            continue
        used.add(key)
        for dep in re.findall(r'^ "([^"]+)",$', listed[key], re.M):
            name, *version = dep.split(" ")
            fit = [k for k in listed if k[0] == name and version[:1] in ([], [k[1]])]
            if not fit:
                wrong.append(f"{dep} is not in {FILE}, and {' '.join(key)} needs it")
            todo += fit
    return wrong + [f"{' '.join(k)} is in {FILE}, and no crate uses it" for k in sorted(listed.keys() - used)]


def completed(ws: Path, offline: bool) -> str | None:
    """The whole lock of the workspace `ws` when its outside crates start from its file. Cargo runs in a folder of links to the workspace, so no
    file of it changes. None: asked offline, cargo could not say, as this machine lacks a crate of the file; that is no word on the file."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / ws.name
        root.mkdir()
        for p in ws.iterdir():
            if p.name not in ("Cargo.lock", "target", FILE):
                (root / p.name).symlink_to(p)
        if (ws.parent / "rust-toolchain.toml").exists():
            (Path(d) / "rust-toolchain.toml").symlink_to(ws.parent / "rust-toolchain.toml")
        (root / "Cargo.lock").write_text((ws / FILE).read_text())
        r = subprocess.run(["cargo", "metadata", *(["--offline"] if offline else []), "--format-version", "1"],
                           cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0 and offline and lacking(r.stderr, outside((ws / FILE).read_text())):
            return None
        if r.returncode != 0:
            raise Refused(f"cargo cannot complete the lock: {r.stderr.strip()[-1500:]}")
        return (root / "Cargo.lock").read_text()


def renew(ws: Path, check: bool) -> int:
    whole = completed(ws, offline=check)
    old = (ws / FILE).read_text()
    head, found = entries(old if whole is None else whole)
    if whole is None:
        found.sort(key=lambda e: [(x.isdigit(), int(x) if x.isdigit() else x) for x in (e.split('"')[1], *re.split(r"[.+-]", e.split('"')[3]))])
    new = head + "\n".join(MARK + e + "\n" for e in found if "\nsource = " in e)
    if not check:
        (ws / FILE).write_text(new)
        print(f"{FILE}: {len(outside(new))} crates from outside, {'as before' if new == old else 'changed'}")
        return 0
    if whole is None:
        print(f"{FILE}: this machine lacks a crate, so it is judged by reading the manifests")
        wrong = by_reading(ws)
    else:
        wrong, unused = judge(old, whole)
        wrong += [f"{u} is in {FILE}, and no crate uses it" for u in unused]
    if not wrong and new != old:
        wrong = [f"{FILE} is not in cargo's form"]
    for w in wrong:
        print(f"outside_lock: {w}", file=sys.stderr)
    if wrong:
        print("outside_lock: write it anew: python3 coral/tools/outside_lock.py renew", file=sys.stderr)
    return bool(wrong)


def main(argv: list[str]) -> int:
    try:
        if len(argv) == 3 and argv[0] == "judge":
            wrong, unused = judge(Path(argv[1]).read_text(), Path(argv[2]).read_text())
            for w in wrong:
                print(f"outside_lock: refused: {w}", file=sys.stderr)
            if not wrong:
                n = len(outside(Path(argv[2]).read_text()))
                print(f"{n} crates from outside, each as in {FILE}" + (f"; not used: {', '.join(unused)}" if unused else ""))
            return bool(wrong)
        if argv in (["renew"], ["renew", "--check"]):
            return renew(WS, "--check" in argv)
        if argv == ["inputs"]:
            r = subprocess.run(["git", "-C", str(WS), "ls-files", "--full-name", "--", "Cargo.toml", "*/Cargo.toml", FILE],
                               stdout=subprocess.PIPE, text=True, check=True)
            print(r.stdout, end="")
            return 0
    except (Refused, OSError) as e:
        print(f"outside_lock: refused: {e}", file=sys.stderr)
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
