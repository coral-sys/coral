#!/usr/bin/env python3
"""Selects which Verus crates to prove for pull requests (via ci_stages.py) and shards the full proof suite for nightly; Verify uses verify_main.py. (Python 3.11 standard library; needs `git` and `cargo`.)

  verify_plan.py --event pull_request --head SHA --out plan.json [--github-output FILE]    HEAD is GitHub's merge of the request into its base
  verify_plan.py --event push --out plan.json [--github-output FILE]                        every crate
  verify_plan.py --changed --out plan.json < PATHS                                          for these paths, one a line (to try it by hand)

A change asks for the crates that hold a changed file, for those that compile one in from outside their folder, and for every crate that stands on one of these.
Whatever this file does not know for sure asks for every crate (`every`): a file of no crate, a manifest, a tool, a workflow, a lock, a diff that git does not give.
A page (a text or a picture that no crate compiles in) asks for nothing. What a plan leaves out is written with its reason.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
COSTS = HERE / "verify_costs.tsv"
OUTSIDE = "tests/external"
FACADES = ("coral-sdk", "coral-std")
PAGE = re.compile(r"\.(?:md|svg|png|jpg)\Z|\A(?:LICENSE|LICENSES/[^/]+|\.github/ISSUE_TEMPLATE/[^/]+)\Z")
# Folders whose files no proof reads: neither a build of a checked crate, by rustc's own lists of what it opened, nor a program around a proof. With them deleted
# (2026-12-31) all 78 crates were proved, 45,314 functions as with them; with config/planted-faults gone too, four crates, the theorems and a server's root among them.
# A file here that is in a crate, or that a crate says it reads, is that crate's all the same. NOT here, for the check of the outside crates reads them: config/lint-rules, config/layers, strata.toml, verus-lint.toml.
NO_PROOF_READS = ("config/planted-faults/", "tests/hardware/", "tools/lint_tests/", "tools/bar_tests/", "tools/hardware/", "tools/kbuild/", "tools/kernel-onboarding/", "tools/trace/", "tools/offline/", "tools/drafters/",
                  "release/", "docs/", ".agents/")
READS = re.compile(r'\binclude(?:_str|_bytes)?!\s*[(\[{]\s*(?:"([^"\\]*)")?|#!?\[\s*path\s*=\s*"([^"\\]*)"')
OPENS = re.compile(r"\b(?:fs|File|env|option_env|process|include(?:_str|_bytes)?)\b(?=::|!)|\btracked_(?:path|env)\b")
# A shard is filled up to this many seconds of verify_costs.tsv. Those are of a faster machine than GitHub's; twice as slow, a shard still ends within half an hour.
BUDGET = 780
SETUP = 90  # vstd and the crates of others
FETCH = 20  # with the folder that main keeps (verify_built.py): to fetch it, unpack it and look at each file
UNKNOWN = (10.0, 120.0)  # a crate with no line in verify_costs.tsv: its build, its proof
PART = 40.0  # a part of tests/external with no line


class Tree:
    """The workspace: its crates by name, where they stand, what each stands on, which ask for Verus, and which files each reads outside its folder."""

    def __init__(self, ws: Path, metadata: dict):
        self.ws = ws.resolve()
        pkgs = {p["name"]: p for p in metadata["packages"]}
        self.at = {n: Path(p["manifest_path"]).resolve().parent.relative_to(self.ws).as_posix() for n, p in pkgs.items()}
        self.on = {n: {d["name"] for d in p["dependencies"] if d.get("path") and d["kind"] != "dev"} for n, p in pkgs.items()}  # Verus asks for no test, so what only tests stand on is not built
        said = {n: p.get("metadata") or {} for n, p in pkgs.items()}
        self.proved = {n for n in pkgs if (said[n].get("verus") or {}).get("verify") is True}
        self.strict = {n for n in self.proved if (said[n].get("coral") or {}).get("check-api-safety") is True}
        self.reads: dict[str, set[str]] = {n: set() for n in pkgs}  # files and folders, from the top of the workspace
        self.guess: set[str] = set()  # a crate whose reads cannot be listed: a build script, a macro that opens files or asks the environment, an include that is no plain text
        for n, p in pkgs.items():
            home = self.ws / self.at[n]
            self.reads[n] |= {self.place(home / r) for r in (said[n].get("coral") or {}).get("reads", ())}
            for t in p["targets"]:
                if "custom-build" in t["kind"] or "proc-macro" in t["kind"] and any(OPENS.search(f.read_text(encoding="utf-8", errors="replace")) for f in (home / "src").rglob("*.rs")):
                    self.guess.add(n)
                if not (src := Path(t["src_path"])).resolve().is_relative_to(home):
                    self.reads[n].add(self.place(src.parent))
            self.look(n, home)
        self.outside, self.outside_on = outside(self.ws, {self.at[n]: n for n in pkgs})

    def place(self, p: Path) -> str:
        return os.path.relpath(os.path.realpath(p), self.ws)

    def look(self, n: str, home: Path) -> None:
        for at, folders, files in os.walk(home):
            if at != str(home) and "Cargo.toml" in files or os.path.basename(at) == "target":
                folders[:] = []
                continue
            for f in (*folders, *files):
                p = Path(at, f)
                if p.is_symlink():
                    self.reads[n].add(self.place(p))
                elif f.endswith(".rs") and p.is_file():
                    for m in READS.finditer(p.read_text(encoding="utf-8", errors="replace")):
                        said = m[1] if m[1] is not None else m[2]
                        if said is None or not (p.parent / said).exists():
                            self.guess.add(n)
                        elif not (to := self.place(p.parent / said)).startswith(self.at[n] + "/"):
                            self.reads[n].add(to)

    def owner(self, path: str) -> str | None:
        """The crate whose folder holds PATH: the innermost one."""
        return max((n for n, at in self.at.items() if path.startswith(at + "/")), key=lambda n: len(self.at[n]), default=None)

    def readers(self, path: str) -> set[str]:
        return {n for n, rs in self.reads.items() if any(path == r or path.startswith(r + "/") for r in rs)}


def closure(names, on: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    todo = list(names)
    while todo:
        if (n := todo.pop()) not in seen:
            seen.add(n)
            todo += on.get(n, ())
    return seen


def upwards(on: dict[str, set[str]]) -> dict[str, set[str]]:
    up: dict[str, set[str]] = {n: set() for n in on}
    for n, ds in on.items():
        for d in ds:
            up.setdefault(d, set()).add(n)
    return up


def outside(ws: Path, crate_at: dict[str, str]) -> tuple[dict[str, float], dict[str, set[str]]]:
    """The parts of tests/external that hold a crate to prove, and Coral's crates that each part names, itself or through another part."""
    top = ws / OUTSIDE
    crates = {}
    for at, folders, files in os.walk(top):
        folders[:] = [f for f in folders if f != "target"]
        if at != str(top) and "Cargo.toml" in files:
            crates[os.path.relpath(at, top)] = tomllib.loads(Path(at, "Cargo.toml").read_text())
    of_coral: dict[str, set[str]] = {}
    of_parts: dict[str, set[str]] = {}
    shared = tomllib.loads((top / "Cargo.toml").read_text()).get("workspace", {}).get("dependencies", {}) if (top / "Cargo.toml").is_file() else {}
    for at, m in crates.items():
        part = at.split("/")[0]
        for _, d in [x for k in ("dependencies", "build-dependencies", "dev-dependencies") for t in (m, *(m.get("target") or {}).values()) for x in (t.get(k) or {}).items()]:
            base = top / at
            if isinstance(d, dict) and d.get("workspace"):
                d, base = shared.get(_, {}), top
            if not isinstance(d, dict) or "path" not in d:
                continue
            if d["path"].startswith("CORAL_ROOT/"):
                there = os.path.normpath(d["path"].removeprefix("CORAL_ROOT/"))
                of_coral.setdefault(part, set()).add(crate_at.get(there, "?"))  # "?": a folder of no crate, so nothing is known of the part
            else:
                of_parts.setdefault(part, set()).add(os.path.relpath(os.path.normpath(base / d["path"]), top).split("/")[0])
    parts = sorted({at.split("/")[0] for at, m in crates.items() if ((m["package"].get("metadata") or {}).get("verus") or {}).get("verify") is True})
    return parts, {p: {c for q in closure([p], of_parts) for c in of_coral.get(q, ())} for p in parts}


def reached(tree: Tree, paths: list[str], unread: tuple[str, ...] = NO_PROOF_READS) -> dict:
    """What the change of PATHS asks: `crates`, `outside`, or `every` with the reason; and `why`, a line for each decision. UNREAD: the folders that nobody who is asked reads; who asks for more than proofs gives his own."""
    touched: dict[str, str] = {}
    parts, pages, code, aside = set(), 0, 0, 0
    for p in paths:
        readers = tree.readers(p)
        for n in readers:
            touched.setdefault(n, f"{n} compiles in or reads {p}")
        if PAGE.search(p) and not readers:
            pages += 1
            continue
        code += 1
        if PAGE.search(p) and tree.owner(p) is None:
            continue  # a text that crates compile in, and those are asked
        if p.startswith(OUTSIDE + "/"):
            parts |= set(tree.outside)
            continue
        n = tree.owner(p)
        if n is None and p.startswith(unread):
            aside += 1
            continue
        if n is None:
            return {"every": f"{p} is in no crate"}
        if p == f"{tree.at[n]}/Cargo.toml":
            return {"every": f"{p} is a manifest: it can change how other crates are built"}
        touched.setdefault(n, f"{n} holds {p}")
    if not code:
        return {"crates": set(), "outside": set(), "why": [f"{pages} of {len(paths)} changed files are pages that no crate compiles in: no Rust, no proof and no tool is changed, so there is nothing to prove"]}
    for n in tree.guess & closure(tree.proved, tree.on):
        touched.setdefault(n, f"{n} has a build script, a macro or an include whose files cannot be listed")
    up = closure(touched, upwards(tree.on))
    parts |= {p for p in tree.outside if tree.outside_on[p] & (up | {"?"})}
    why = [f"{code} changed files that are no pages, {pages} pages", *([f"{aside} of them in folders that no proof reads"] if aside else []), *sorted(touched.values())]
    if not up & tree.proved:
        why.append("no crate that Verus proves is changed or stands on a changed one")
    return {"crates": up & tree.proved, "outside": parts, "why": why}


def costs(file: Path) -> dict[str, tuple[float, float]]:
    rows = [ln.split("\t") for ln in file.read_text().splitlines() if ln and not ln.startswith("#")]
    return {r[0]: (float(r[1]), float(r[2])) for r in rows}


def holds(file: Path) -> dict[str, float]:
    """The GB of memory that the proof of a large crate takes, the fourth number of its line."""
    return {r[0]: float(r[3]) for ln in file.read_text().splitlines() if ln and not ln.startswith("#") and len(r := ln.split("\t")) > 3}


def stale(tree: Tree, paths: list[str]) -> set[str]:
    """What the folder that main keeps has not as it is now: the crates that hold or read one of PATHS, and all that stand on them."""
    return closure({n for p in paths for n in {*tree.readers(p), tree.owner(p)} if n} | tree.guess, upwards(tree.on))


def seconds(tree: Tree, names, parts, cost: dict[str, tuple[float, float]], built_but: set[str] | None = None) -> float:
    """What one shard takes. From nothing (BUILT_BUT is None): what stands below is built, the crates themselves are proved, the longest chain or all of it over the processors, whichever is more; the outside parts one
    behind the other, and these never have a kept folder. With the folder that main keeps, `verify_prove.py --apart`: of what stands below NAMES only BUILT_BUT is built (`stale`), and then each crate is proved by itself,
    so no proof waits for another: the longest one, or all of them over the processors."""
    names, together = set(names), cost.get("(together)", (2.0, 0))[0]
    below = closure(names | {c for p in parts for c in tree.outside_on[p] if c in tree.on}, tree.on)

    def work(takes: dict[str, float]) -> float:
        end: dict[str, float] = {}

        def ends(n: str) -> float:
            if n not in end:
                end[n] = takes.get(n, 0.0) + max((ends(d) for d in tree.on[n] if d in below and d != n), default=0.0)
            return end[n]
        return max(max((ends(n) for n in below), default=0.0), sum(takes.values()) / together)
    price = lambda n: cost.get(n, UNKNOWN)
    if built_but is None or parts:
        return SETUP + work({n: price(n)[n in names] for n in below}) + sum(cost.get(f"{OUTSIDE}/{p}", (0.0, PART))[1] for p in parts)
    used = {d for n in below for d in tree.on[n] if d in below and d != n}  # an asked crate that another one here stands on is built for that one, and proved by itself all the same
    proofs = [price(n)[1] for n in names]
    return FETCH + work({n: price(n)[0] for n in (below & built_but) - (names - used)}) + max([0.0, *proofs, sum(proofs) / together])


def split(tree: Tree, items: list[str], cost, of_parts: bool) -> list[list[str]]:
    """The fewest shards that each stay under BUDGET; a crate that is over it alone has a shard for itself."""
    price = (lambda s: seconds(tree, (), s, cost)) if of_parts else (lambda s: seconds(tree, s, (), cost))
    alone = {i: price([i]) for i in items}
    for n in range(1, len(items) + 1):
        shards: list[list[str]] = [[] for _ in range(n)]
        for i in sorted(items, key=lambda i: (-alone[i], i)):
            min(shards, key=lambda s: (price([*s, i]), len(s))).append(i)
        if all(len(s) < 2 or price(s) <= BUDGET for s in shards):
            return [sorted(s) for s in shards if s]
    return []


def plan(tree: Tree, asks: dict, commit: str, cost) -> dict:
    whole = "every" in asks
    crates = sorted(tree.proved if whole else asks["crates"])
    parts = sorted(tree.outside if whole else asks["outside"])
    made = [{"name": f"prove-{k}", "crates": s, "strict": [c for c in s if c in tree.strict], "outside": [], "reckoned": round(seconds(tree, s, (), cost))}
            for k, s in enumerate(split(tree, crates, cost, False), 1)]
    # A list of shards is never empty: GitHub would skip the job, and a skipped job is red. The shard `nothing` proves nothing and says so.
    made += [{"name": f"outside-{k}", "crates": [], "strict": [], "outside": s, "reckoned": round(seconds(tree, (), s, cost))}
             for k, s in enumerate(split(tree, parts, cost, True), 1)]
    made.sort(key=lambda s: -s["reckoned"])  # GitHub starts them in this order, a few at a time
    made = made or [{"name": "nothing", "crates": [], "strict": [], "outside": [], "reckoned": 0}]
    if sorted(c for s in made for c in s["crates"]) != crates or sorted(p for s in made for p in s["outside"]) != parts:
        raise SystemExit("verify_plan: a crate is in no shard, or in two")
    if whole and not (crates and parts and set(FACADES) <= set(tree.at)):
        raise SystemExit("verify_plan: a plan of every crate without a crate to prove, without an outside crate, or without the crates that these stand on")
    return {"commit": commit, "why": [f"every crate: {asks['every']}"] if whole else asks["why"], "crates": crates, "outside": parts,
            "left_out": sorted((tree.proved - set(crates)) | {f"{OUTSIDE}/{p}" for p in set(tree.outside) - set(parts)}), "shards": made}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(WS), *args], capture_output=True, text=True, check=True).stdout


def of_request(head: str | None) -> list[str] | str:
    """The files that differ between the base and GitHub's merge of the request, or why they are not known."""
    try:
        parents = git("rev-list", "--parents", "-n", "1", "HEAD").split()[1:]
        if len(parents) != 2:
            return f"HEAD has {len(parents)} parents, and a merge of the request has two"
        if not head or parents[1] != head:
            return f"HEAD merges {parents[1]}, and the request's head is {head or 'not told'}"
        paths = [p for p in git("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", parents[0], "HEAD").split("\0") if p]
    except (subprocess.CalledProcessError, UnicodeDecodeError, OSError) as e:
        return f"git does not say what changed ({type(e).__name__})"
    return paths or "git names no changed file"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", choices=["pull_request", "push"])
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--head")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--github-output", type=Path)
    a = ap.parse_args(argv)
    if a.changed == bool(a.event):
        ap.error("one of --event and --changed")
    if a.changed:
        paths: list[str] | str = sys.stdin.read().splitlines()
    else:
        paths = of_request(a.head) if a.event == "pull_request" else f"the event is {a.event}"
    meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(WS / "Cargo.toml")], capture_output=True, text=True, check=True)
    tree = Tree(WS, json.loads(meta.stdout))
    made = plan(tree, {"every": paths} if isinstance(paths, str) else reached(tree, paths), git("rev-parse", "HEAD").strip(), costs(COSTS))
    a.out.write_text(json.dumps(made, indent=1) + "\n")
    print("\n".join(made["why"][:40]))
    for s in made["shards"]:
        print(f"{s['name']}: about {s['reckoned'] / 60:.0f} min on the machine of verify_costs.tsv: {' '.join(s['crates'] or s['outside'])}")
    print(f"asked: {len(made['crates'])} of {len(tree.proved)} crates of the workspace, {len(made['outside'])} of {len(tree.outside)} parts of {OUTSIDE}")
    if a.github_output:
        with a.github_output.open("a") as f:
            f.write(f"shards={json.dumps([s['name'] for s in made['shards']])}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
