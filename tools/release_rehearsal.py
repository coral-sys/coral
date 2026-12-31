#!/usr/bin/env python3
"""What a user would get from a registry, tried before anything is published. (Python 3 standard library; needs `cargo`, and Verus for what is proved.)

  release_rehearsal.py list                       the packages to release: those opted in (`publish = true`), those that an outside crate stands on, and all that these need
  release_rehearsal.py archives WORK              each of them out of its own archive: `cargo check`; its documented examples; the tests of the STANDALONE ones
  release_rehearsal.py users WORK [--part K/N]    the crates of tests/external that stand on these packages alone, against the archives: built or proved, their tests, their planted faults
  release_rehearsal.py earlier WORK --from REV [--part K/N]   the outside crates of an earlier commit, unchanged: what a user wrote before still holds

Each part runs alone and stages the archives anew (publish.py's stage()), in WORK, an empty folder. The checkout is read and not changed; nothing is uploaded and no publish setting changes.
Before a release all are asked by hand. Nothing here runs on a GPU, and a release needs no evidence from one. Each part ends with what the comparisons of captured graphs on each GPU cover of this
version (replay_sources.py): it is told, is no check and does not change the exit status. Only a record of them that cannot be read ends a part, before it stages anything.
Exit status: 0 all asked passed, 1 a check failed, 2 it could not ask.

A user's crate is what somebody could write who has the packages alone. An outside crate that stands on Coral's test code, or on a package that is not to be released, is none: it is named and
not asked. Of a user's crate its library and programs are asked, and its tests where these too stand on packages to release alone."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import publish  # noqa: E402
import replay_sources  # noqa: E402

ROOT = "CORAL_ROOT/"  # how an outside crate names a folder of the workspace
USES = ("dependencies", "build-dependencies")
RESULT = re.compile(r"^verification results:: (\d+) verified, (\d+) errors", re.M)


def deps(manifest: dict, kinds: tuple[str, ...] = USES) -> dict[str, dict]:
    tables = [manifest, *(manifest.get("target") or {}).values()]
    return {d.get("package", n): d for t in tables for k in kinds for n, d in (t.get(k) or {}).items() if isinstance(d, dict)}


class Tree:
    """The workspace's packages, and the outside crates that stand beside them."""

    def __init__(self, ws: Path, metadata: dict | None = None, record: Path | None = None):
        """RECORD: the checkout whose record of the GPUs' comparisons is told, where it is not WS itself."""
        self.ws = ws.resolve()
        self.record = record or self.ws
        self.pkgs = {p["name"]: p for p in (metadata or publish.metadata(self.ws))["packages"]}
        self.at = {n: Path(p["manifest_path"]).parent.relative_to(self.ws).as_posix() for n, p in self.pkgs.items()}
        self.outside = outside(self.ws / "tests/external")

    def needs(self, names) -> list[str]:
        """NAMES and what they need of the workspace, by dev-dependencies with a version too: these stay in a published manifest."""
        seen, todo = set(), list(names)
        while todo:
            if (n := todo.pop()) not in seen:
                seen.add(n)
                todo += [d["name"] for d in self.pkgs[n]["dependencies"] if d.get("path") and d["name"] in self.pkgs and (d.get("kind") != "dev" or d["req"] != "*")]
        return sorted(seen)

    def release(self) -> list[str]:
        """The packages to release. An outside crate that stands on test code or on a tool of ours makes nothing public."""
        names = {n for n, p in self.pkgs.items() if publish.publishable(p)} | set(publish.STANDALONE)
        home = {at: n for n, at in self.at.items()}
        for f in self.outside:
            named = [home.get(at) for at in stands_on(self.outside, f)]
            if None in named:
                raise SystemExit(f"rehearsal: tests/external/{f} names a folder that is no package")
            if not any(self.at[n].startswith(("tests/", "tools/")) for n in named):
                names |= set(named)
        return self.needs(names)


def outside(at: Path) -> dict[str, tuple[Path, dict]]:
    """Every crate below AT: its folder's name there -> (folder, manifest)."""
    found = {m.parent.relative_to(at).as_posix(): (m.parent, tomllib.loads(m.read_text(encoding="utf-8"))) for m in sorted(at.rglob("Cargo.toml"))}
    return {f: x for f, x in found.items() if "package" in x[1]}


def stands_on(crates: dict, folder: str, kinds: tuple[str, ...] = USES) -> set[str]:
    """The folders of the workspace that the outside crate FOLDER names, and those that the outside crates it builds on name."""
    got, todo, seen = set(), [(folder, kinds)], set()
    while todo:
        f, ks = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for d in deps(crates[f][1], ks).values():
            if d.get("path", "").startswith(ROOT):
                got.add(d["path"].removeprefix(ROOT))
            elif "path" in d:
                todo.append((os.path.normpath(Path(f) / d["path"]), USES))
    return got


def as_user(manifest: str, version: dict[str, str], name: dict[str, str], tests: bool) -> str:
    """The manifest of an outside crate with versions in place of the paths; without TESTS, without what its tests alone build on."""
    if not tests:
        manifest = re.sub(r"(?ms)^\[(target\.[^\n]*\.)?dev-dependencies[^\n]*\]\n.*?(?=^\[|\Z)", "", manifest)
    return re.sub(r'\bpath = "' + ROOT + r'([^"]+)"', lambda x: f'version = "={version[name[x[1]]]}"', manifest)


def take(home: Path, to: Path) -> None:
    """An outside crate without the crates in folders below it: each of those is taken for itself, or not at all."""
    shutil.copytree(home, to, symlinks=True, dirs_exist_ok=True, ignore=lambda d, names: [n for n in names if n == "target" or (Path(d) / n / "Cargo.toml").is_file()])


def solver() -> dict[str, str]:
    """The solver's path in the environment, as the readmes of our packages ask it of who proves (publish.py, pins_block)."""
    verus = shutil.which("cargo-verus")
    z3 = Path(verus).resolve().parent / "z3" if verus else None
    return {"VERUS_Z3_PATH": str(z3)} if z3 and z3.is_file() else {}


def run(cmd: list[str], cwd: Path, **env) -> tuple[int, str]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **solver(), **{k: str(v) for k, v in env.items()}}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"  ({time.monotonic() - t0:.0f} s, exit {r.returncode}) {' '.join(cmd)[:120]}", flush=True)
    if r.returncode:
        errors = [ln for ln in r.stdout.splitlines() if ln.startswith(("error", "Caused by"))]
        print("\n".join(f"    | {ln[:300]}" for ln in [*errors[:12], *r.stdout.splitlines()[-12:]]), flush=True)
    return r.returncode, r.stdout


def proved(out: str) -> int:
    """What Verus proved over all targets of a package; 0 when a line has an error, and when there is none."""
    lines = RESULT.findall(out)
    return sum(int(v) for v, _ in lines) if all(e == "0" for _, e in lines) else 0


def tests_ran(out: str) -> int:
    return sum(int(x) for x in re.findall(r"^test result: ok\. (\d+) passed; 0 failed", out, re.M))


class Said:
    """The verdicts of a part, each printed as it comes, and behind them what the GPUs compared, which is no verdict."""

    def __init__(self, t: Tree):
        self.gpus = replay_sources.coverage(t.record.parent)
        self.bad: list[str] = []
        self.count = 0

    def __call__(self, ok: bool, what: str) -> None:
        self.count += 1
        print(f"{'PASS' if ok else 'FAIL'} {what}", flush=True)
        if not ok:
            self.bad.append(what)

    def end(self) -> int:
        if not self.count:
            self(False, "nothing was asked")
        print(f"rehearsal: {self.count - len(self.bad)} of {self.count} passed" + "".join(f"\n  not: {b}" for b in self.bad))
        print("".join(f"GPU comparison, no check: {x}\n" for x in self.gpus), end="")
        return 1 if self.bad else 0


def staged(t: Tree, work: Path) -> dict[str, str]:
    """The archives of the packages to release in WORK/stage, in place of crates.io, and the version of each. release_prepare.py has them there already: those that will be uploaded."""
    if not (work / "stage/packages").is_file() and publish.stage(t.ws, t.release(), work / "stage"):
        raise SystemExit(1)
    return dict(ln.split() for ln in (work / "stage/packages").read_text().splitlines())


def archives(t: Tree, work: Path) -> int:
    say = Said(t)
    version, target, examples = staged(t, work), work / "target", 0
    for n in t.release():
        if n not in version:
            say(False, f"{n}: has no archive")
            continue
        at = work / "alone" / n
        shutil.copytree(work / f"stage/crates/{n}-{version[n]}", at / "crate")
        (at / ".cargo").mkdir()
        shutil.copy(work / "stage/config.toml", at / ".cargo/config.toml")
        # An archive's lock is cargo's for crates.io, with the checksum of crates.io's vstd. Who builds on a library never reads it.
        (at / "crate/Cargo.lock").unlink(missing_ok=True)
        with (at / "crate/Cargo.toml").open("a", encoding="utf-8") as m:
            m.write("\n[workspace]\n")
        say(run(["cargo", "check"], at / "crate", CARGO_TARGET_DIR=target)[0] == 0, f"{n}: builds from its archive")
        library = any(k in ("lib", "rlib") for x in t.pkgs[n]["targets"] for k in x["kind"])
        if n in publish.STANDALONE and library:
            rc, out = run(["cargo", "test"], at / "crate", CARGO_TARGET_DIR=target)
            say(rc == 0, f"{n}: its own tests, {tests_ran(out)} ran")
        elif library:
            rc, out = run(["cargo", "test", "--doc"], at / "crate", CARGO_TARGET_DIR=target)
            ran = tests_ran(out)
            examples += ran
            say(rc == 0, f"{n}: {ran or 'no'} documented examples")
    say(examples > 0, f"documented examples: {examples} ran")
    return say.end()


def askable(t: Tree, crates: dict, names: dict[str, str], version: dict[str, str], say: Said) -> dict[str, bool]:
    """The outside crates that a user could have written: folder -> whether its tests are asked too."""
    out = {}
    for f in crates:
        away = sorted(names.get(at, at) for at in stands_on(crates, f) if names.get(at) not in version)
        gone = [n for n in away if n not in t.pkgs]
        if gone:
            say(False, f"{f}: names {gone}, which the workspace has no more")
        elif away:
            print(f"  not asked: {f} stands on {', '.join(away[:3])}, not to be released")
        else:
            out[f] = all(names.get(at) in version for at in stands_on(crates, f, (*USES, "dev-dependencies")))
    return out


def users(t: Tree, work: Path, part: tuple[int, int], old: tuple[dict, dict[str, str]] | None = None) -> int:
    """The outside crates of T, or of an earlier commit (OLD: its crates and the names of its folders), against the archives of T."""
    say = Said(t)
    version, user, target = staged(t, work), work / "user", work / "target"
    crates, names = old or (t.outside, {at: n for n, at in t.at.items()})
    asked = askable(t, crates, names, version, say)
    user.mkdir()
    for f, tests in asked.items():
        take(crates[f][0], user / f)
        m = user / f / "Cargo.toml"
        m.write_text(as_user(m.read_text(encoding="utf-8"), version, names, tests), encoding="utf-8")
    (vstd,) = (p.name.removeprefix("vstd-") for p in (work / "stage/crates").glob("vstd-*"))
    (user / "Cargo.toml").write_text(f'[workspace]\nresolver = "2"\nmembers = [{", ".join(json.dumps(f) for f in asked)}]\n\n[workspace.dependencies]\nvstd = "={vstd}"\n')
    (user / ".cargo").mkdir()
    shutil.copy(work / "stage/config.toml", user / ".cargo/config.toml")
    mine = list(asked)[part[0] - 1::part[1]]
    for f in mine:
        p = crates[f][1]["package"]
        for x in (user / f).rglob("*"):
            x.touch() if x.is_file() else None  # proved before as what another builds on, it would not be proved again and print no result
        if p.get("metadata", {}).get("verus", {}).get("verify"):
            rc, out = run(["cargo", "verus", "focus", "-p", p["name"]], user, CARGO_TARGET_DIR=target)
            say(rc == 0 and proved(out) > 0, f"{f}: proved, {proved(out)} verified")
        else:
            say(run(["cargo", "check", "-p", p["name"]], user, CARGO_TARGET_DIR=target)[0] == 0, f"{f}: builds")
        if not old and asked[f]:
            rc, out = run(["cargo", "test", "-p", p["name"]], user, CARGO_TARGET_DIR=target)
            has = (crates[f][0] / "tests").is_dir()
            say(rc == 0 and (tests_ran(out) > 0 or not has), f"{f}: {tests_ran(out)} tests" + ("" if has else ", and it has no folder of tests"))
    if mine:
        rc, out = run(["cargo", "tree", "--workspace", "-e", "normal,build", "--prefix", "none", "--format", "{p}"], user, CARGO_TARGET_DIR=target)
        away = sorted(ln for ln in set(out.splitlines()) if re.search(r"\((/|https?:)", ln) and f"({user}/" not in ln)
        say(rc == 0 and not away, "each crate that they stand on is out of an archive" + (f"; not: {away[:3]}" if away else ""))
    if mine and not old:
        faults(t, work, user, {crates[f][1]["package"]["name"] for f in mine}, version, say)
    return say.end()


def faults(t: Tree, work: Path, user: Path, names: set[str], version: dict[str, str], say: Said) -> None:
    """Each fault planted in the crates NAMES, or in a package that they stand on, is refused: by Verus, or by the compiler where its file says so."""
    to, at = user / "planted-faults", {d: n for n, d in t.at.items()}
    to.mkdir()

    def site(m: re.Match) -> str:
        n = next((n for d, n in sorted(at.items(), key=lambda x: -len(x[0])) if m[1].startswith(d + "/") and n in version), None)
        return f"{work}/stage/crates/{n}-{version[n]}/{m[1][len(t.at[n]) + 1:]}" if n else m[0]

    for x in sorted((t.ws / "tests/external/planted-faults").glob("PF-*.toml")):
        if x.name.split(".")[0].removeprefix("PF-") in names:
            (to / x.name).write_text(re.sub(ROOT + r'([^":]+)', site, x.read_text(encoding="utf-8")), encoding="utf-8")
    want = len(list(to.iterdir()))
    if not want:
        return
    (user / ".verus-mutants.toml").write_text((t.ws / "tests/external/mutants.toml").read_text(encoding="utf-8").split("[[manual_mutant]]")[0], encoding="utf-8")
    tool = re.search(r"^VERUS_MUTANTS=(.+)$", run(["env", "-u", "CARGO_NET_OFFLINE", "bash", str(HERE / "lint.sh"), "tools", "cargo-verus-mutants"], t.ws)[1], re.M)
    if not tool:
        raise SystemExit("rehearsal: lint.sh gave no verus-mutants")
    rc, out = run([tool[1], "verus-mutants", "run", "--planted-only", "--manifest-path", str(user)], user, CARGO_TARGET_DIR=work / "target")
    # The tool sees to it that a fault is refused by the one that its file names.
    killed, left = sum(int(n) for n in re.findall(r"^ *(\d+) killed by (?:Verus|the compiler \(planted controls\))$", out, re.M)), re.search(r"^ *(\d+) survived", out, re.M)
    say(rc == 0 and killed == want and bool(left) and left[1] == "0", f"false proofs: {killed} of {want} refused")


def earlier(ws: Path, rev: str, work: Path) -> tuple[dict, dict[str, str]]:
    """The outside crates of the commit REV, and the package that stood in each folder of its workspace."""
    at = work / "earlier"
    at.mkdir()
    made = subprocess.run(["git", "-C", str(ws), "archive", "--format=tar", rev, "."], capture_output=True)
    if made.returncode:
        raise SystemExit(f"rehearsal: no commit {rev}: {made.stderr.decode()[-200:]}")
    (work / "earlier.tar").write_bytes(made.stdout)
    with tarfile.open(work / "earlier.tar") as tar:
        tar.extractall(at, members=[m for m in tar.getmembers() if "tests/external/" in m.name or m.name.endswith("Cargo.toml")], filter="data")
    names = {m.parent.relative_to(at).as_posix(): p["name"] for m in at.rglob("Cargo.toml") if (p := tomllib.loads(m.read_text(encoding="utf-8")).get("package"))}
    return outside(at / "tests/external"), names


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("list", "archives", "users", "earlier"))
    ap.add_argument("work", type=Path, nargs="?")
    ap.add_argument("--part", default="1/1", metavar="K/N", help="of the outside crates, every N-th from the K-th")
    ap.add_argument("--from", dest="rev", metavar="REV", help="with earlier: the commit whose outside crates are asked")
    a = ap.parse_args(argv)
    t = Tree(HERE.parent)
    if a.what == "list":
        names = t.release()
        print("\n".join(f"{n} {t.at[n]}" for n in names) + f"\nrehearsal: {len(names)} packages to release")
        return 0
    part = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", a.part)
    if a.work is None or (a.what == "earlier") != bool(a.rev) or not part or int(part[1]) > int(part[2]):
        ap.error("WORK is wanted, --from with `earlier` alone, and --part as K/N")
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        ap.error(f"{work} is not empty")
    try:
        if a.what == "archives":
            return archives(t, work)
        return users(t, work, (int(part[1]), int(part[2])), earlier(t.ws, a.rev, work) if a.rev else None)
    except replay_sources.Unreadable as e:
        print(f"rehearsal: what the GPUs compared cannot be read, so nothing was asked:\n{e}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
