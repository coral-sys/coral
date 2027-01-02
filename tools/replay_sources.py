#!/usr/bin/env python3
"""The lists of compared replays (release/replays/*) are good for the code that compared them. The rule that tools/hygiene.py runs, so lint.sh.

A list names step plans that a card compared, each by the program of the commit in its line: the evidence for that card's captured graphs. No server reads it. Beside the lists stand
  programs.txt             `program <commit> sources <digest> runtime <digest>`, a line for each of those commits. `sources`: the code that captures,
                           makes and launches a graph (REPLAY_PATHS of needs_sign.py, the one list of it, by its `code_of`: without comments and layout).
                           `runtime`: the SHA-256 of the list of the vendor's runtime files (vendor.toml), whose bytes device initialization pins
  vendor.toml              which vendor's GPU the card is, by the word of its device initialization's `backend` (`vendor = "hip"`), and the list of the runtime files that it opens
                           (`runtime_files`). What only another card's vendor.toml claims, its drivers (HOMES) and its list, is no part of this card's digests: a
                           change of one card's driver leaves the comparisons of the other good. What nobody claims counts for every card,
                           but for a driver that no card's crate reaches through the Cargo.toml files (unreached()): no compared graph can have come from it
  compared/<digest>.txt    what the `sources` digest is of: a line `<path> <digest>` for each file. The file's own SHA-256 is its name, so it can say nothing else
  judged/<path with / as __>.txt   a file for each source that is not the compared one, by the path that it had when it was compared (its own, if it is
      new): so two changes of one source, and a change and a move of it, meet as a conflict in git
      judged <path> <digest> as <digest> by <who>: <why>   this tree's file, which no job compared: <who> read all that changed in it since the compared
                           one, and says why the comparisons hold, with the pull request's number. `none` stands for a file that is not there
      owed <path> as <digest> since <commit>: <why>       this tree has another file than the compared one, or none, and nobody says that the comparisons hold for it: a card owes a
                           comparison. It names the compared file alone, so it stands for each later change of the file too. <commit>: main's last one under the first such
                           change; <why> has the pull request's number. Each run of the check says what is owed. It holds no release up: publish.py and release_rehearsal.py print it (coverage())
      moved <old path> <new path> <digest>                 the compared file <old path> stands at <new path> now. With the same digest nothing else is asked;
                           with another one a `judged` line says why, from that digest on
Refused: a file of the drivers' common part (std/drivers/ffi/src) that is neither compared nor named in NOT_COMPARED with the reason; such files anywhere else, an application's folder (engines/) too, and a tree without one vendor.toml, where nothing would be held; a file of the tree that is not the compared one and has no such line, a line that this tree does not need, or another list of runtime files; and lists
without a vendor.toml, or with one that names a vendor or a list that nobody compares. That it says the vendor and the list of the target's own device initialization is a
test of std/devices/<target> (tests/pins.rs). New comparisons on a card, or the line, make it good. Each `judged` line rests on what was compared, never on another line: the next change of the file writes it
anew. Nobody signs that several judged changes are harmless together, which the first line of each file says (NOTE); so at most MOST_CHANGED files behind
one comparison are judged, and the others are owed. A move alone does not count.
A list says for how many GPUs it is (`gpus 1`), then a line for each compared plan. A folder whose lists are all of one GPU does not rest on the files of the collectives (COLLECTIVES): its graphs have none. The first list of more GPUs in it does.

Usage: replay_sources.py [--at REV] [--target NAME]   the two digests of this tree, or of a commit, and a line for each file: what a `program` line of the
       target says of it (mi210 without --target)
       It ends with how many files changed since the comparison
       replay_sources.py --moves [--target NAME]                 writes the `moved` line of each file that stands elsewhere with the same digest,
       or with the one that its `judged` line names: what the reader said of it goes along, word for word
       replay_sources.py --debts                                 what the comparisons cover, a line a card (coverage()): how many files changed since, were read, or neither, and the oldest commit since
       which one is. No target, no file is written. A record that cannot be read is an error, never a count
       replay_sources.py --owe --why '#N ..' [--target NAME]     an `owed` line for each file that needs a line and has none, and for each judged one where more than MOST_CHANGED are
       replay_sources.py --judge --by WHO --why WHY [--target NAME]   the same as --moves, and a `judged` line for each file that needs one and has none. It takes the
       place of the line that the file had: WHY then has to cover what that one said. A file that is owed keeps its line: take it out by hand to have it judged. A file of judged/ that nothing needs goes
"""
from __future__ import annotations

import argparse
import hashlib
import posixpath
import re
import sys
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import needs_sign  # noqa: E402
from renamed_crates import RENAMES, compared_names, said  # noqa: E402

# Where the crates of vendor `{}` stand that call its libraries. SHARED stands at the same places and is no vendor's.
HOMES = ("coral/std/drivers/{}/", "coral/std/backends/{}/")
SHARED = {"common", "ffi", "gpu", "gpu-init"}
VENDOR = re.compile(r"release/replays/([^/]+)/vendor\.toml\Z")
# The same files anywhere else: an application's (engines/), say, whose evidence is its card's. No rule would read them there.
STRAY = re.compile(r"(?!release/replays/[^/]+/)(.+/)?replays/(.+/)?([^/]+\.txt|vendor\.toml)\Z")
LISTS = re.compile(r"(release/replays/[^/]+)/(?:(compared|judged)/)?[^/]+\.txt\Z")
PROGRAM = re.compile(r"program ([0-9a-f]{40}) sources ([0-9a-f]{64}) runtime ([0-9a-f]{64})")
JUDGED = re.compile(r"judged (\S+) ([0-9a-f]{64}|none) as ([0-9a-f]{64}|none) by (\S+): (\S.*#[0-9]+.*|#[0-9]+.*)")
OWED = re.compile(r"owed (\S+) as ([0-9a-f]{64}|none) since ([0-9a-f]{40}): (\S.*#[0-9]+.*|#[0-9]+.*)")
MOVED = re.compile(r"moved (\S+) (\S+) ([0-9a-f]{64})")
NOTE = ("# Each line judges one file's change by itself. That several judged changes are harmless together nobody signs; the next comparison on a card shows it.")
# The files that make a group's collectives. A graph of one GPU has none and no group is prepared for it, so a folder whose lists all say `gpus 1` does not rest on them.
COLLECTIVES = re.compile(r"/[nr]ccl(/.+)?\.rs\Z")
# The drivers' common part. REPLAY_PATHS names its files one by one, so code that moves into a new one would leave the list with nobody told. Each file there is on that list or here, with the reason why
# no card compares it; a test file is neither.
COMMON = re.compile(r"std/drivers/ffi/src/(?!(.+/)?tests/)(?!(.*[/_])?tests\.rs\Z)(?P<module>.+)\.rs")
PROVED = "it makes no call of a driver or a library, and Verus proves what it answers"
PINNED = "it opens files that are held to their pins; a comparison names the list of the runtime's files by its digest"
MEMORY = "it hands out memory and takes it back; which addresses a graph has is the plan's"
NOT_COMPARED = {
    "checks": PROVED, **{f"checks/{x}": PROVED for x in ("args", "book", "code_object", "elf", "loaded", "meta", "read", "rows", "span", "text")},
    "comm_cell": "it holds a communicator's handle and ends it; it issues no collective",
    "gpu_claim": "it says which process has a GPU",
    "lib": "it names the crate's parts, the errors, and the loading of a library",
    "mem": MEMORY, "mem/blocks": MEMORY, "mem/live": MEMORY, "mem/mapped": MEMORY,
    "node": "it gives the kinds of a graph's nodes names, for the read-back, which judges a graph and makes none",
    "one_copy": "it holds the weights on their way to a GPU, before a graph is made",
    "pin": PINNED, "pinned_closure": PINNED, "pinned_lib": PINNED, "pinned_tree": PINNED, "tuner": PINNED,
    "process_end": "it ends the process at once, and nothing runs after it",
    "process_memory": "it asks Linux about the host's memory",
}
# A list's first line that is no comment, and each line behind it: <requests> <steps> <launches> <SHA-256 of the plan> compared <job> <commit>.
GPUS = re.compile(r"gpus ([1-9][0-9]*)")
PLAN = re.compile(r"([1-9][0-9]* [1-9][0-9]* [1-9][0-9]* [0-9a-f]{64}) compared (?!\S*made-up)\S+ ([0-9a-f]{40})")
MOST_CHANGED, NAMED_FROM = 6, 4  # the second: from there on each run of the check names the count
SOURCE = re.compile(r"(\S+) ([0-9a-f]{64})")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


MANIFEST = re.compile(r"(?:(?P<crate>.+)/)?Cargo\.toml")  # the workspace's own is the one without a folder
CONFIG = re.compile(r"(?:.+/)?\.cargo/config(?:\.toml)?")  # Cargo's settings, which can put another crate in a dependency's place too
DRIVER = re.compile(r"std/(drivers|backends)/(?P<name>[^/]+)")


class Vendor(NamedTuple):
    """What a target's vendor.toml says: the vendor's word, where its crates stand, and the list of the runtime files (paths from the repository root)."""

    name: str
    homes: tuple[str, ...]
    runtime: str


def vendors_of(given: Mapping[str, Path]) -> tuple[dict[str, Vendor], list[str]]:
    """What the vendor.toml of each target in `given` says, (path from coral/, file), and a line for each that is no such file. It says nothing of its target's device initialization."""
    vendors, out = {}, []
    for rel in sorted(given):
        if not (m := VENDOR.match(rel)):
            continue
        card, says = m[1], "it has two lines, `vendor`, a word, and `runtime_files`, a path"
        try:
            said_of = tomllib.loads(given[rel].read_text())
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            out.append(f"{rel}: replay-sources: no TOML ({e}): {says}")
            continue
        if said_of.keys() != {"vendor", "runtime_files"} or not all(isinstance(x, str) for x in said_of.values()):
            out.append(f"{rel}: replay-sources: {says}")
            continue
        name, runtime = said_of["vendor"], said_of["runtime_files"]
        if not re.fullmatch(r"[a-z][a-z0-9]*", name) or name in SHARED:
            out.append(f"{rel}: replay-sources: `{name}` is no vendor")
        elif re.fullmatch(rf"std/kernels/{re.escape(card)}/([^/]+/)*closure-files", runtime) and ".." not in runtime.split("/"):
            vendors[card] = Vendor(name, tuple(h.format(name) for h in HOMES), "coral/" + runtime)
        else:
            out.append(f"{rel}: replay-sources: `{runtime}` is no list of runtime files of this card, std/kernels/{card}/../closure-files")
    return vendors, out


def of_nobody(target: str, v: Vendor, given: Mapping[str, Path]) -> list[str]:
    """Where the vendor.toml of `target` names what nobody compares. That it says what the target opens is a test of the device initialization's crate, on its constants."""
    at, out = f"release/replays/{target}/vendor.toml", []
    if not any(("coral/" + rel).startswith(v.homes) and needs_sign.REPLAY_PATHS.search("coral/" + rel) for rel in given):
        out.append(f"{at}: replay-sources: no file that is compared (REPLAY_PATHS of needs_sign.py) is of the vendor {v.name}")
    if v.runtime.removeprefix("coral/") not in given or not needs_sign.REPLAY_PATHS.search(v.runtime):
        out.append(f"{at}: replay-sources: {v.runtime} is not there, or on no list of what is compared (REPLAY_PATHS of needs_sign.py)")
    return out


def unreached(given: Mapping[str, str], vendors: Mapping[str, Vendor]) -> tuple[tuple[str, ...], list[str]]:
    """The folders (from the repository root) of the drivers that no vendor.toml claims and that no crate of a card reaches, by the text of each Cargo.toml, and of Cargo's own settings, in `given` (path from coral/);
    and a line for each thing in those files that cannot be read or resolved. With such a line no driver is left out.
    A card's crates are those in a folder of its name (`mi210`, `mi210-declarations`) and its vendor's. Every dependency counts as reached: a test's, a build's, an optional one
    and one for another system."""
    crates, out = {}, []
    for rel in sorted(x for x in given if MANIFEST.fullmatch(x)):
        try:
            crates[MANIFEST.fullmatch(rel)["crate"] or ""] = tomllib.loads(given[rel])
        except tomllib.TOMLDecodeError as e:
            out.append(f"{rel}: replay-sources: no TOML ({e}), so nobody knows which drivers a card reaches")
    out += [f"{c or '.'}/Cargo.toml: replay-sources: its table [{x}] can put another crate in a dependency's place, which this rule does not follow" for c, d in crates.items() for x in ("patch", "replace") if x in d]
    for rel in sorted(x for x in given if CONFIG.fullmatch(x)):
        try:
            says = tomllib.loads(given[rel]).keys() & {"patch", "paths", "include"}
        except tomllib.TOMLDecodeError as e:
            says = {f"no TOML ({e})"}
        out += [f"{rel}: replay-sources: its `{x}` can put another crate in a dependency's place, which this rule does not follow" for x in sorted(says)]
    shared = crates.get("", {}).get("workspace", {}).get("dependencies", {})
    names = {d.get("package", {}).get("name"): c for c, d in crates.items()}

    def needed(crate: str) -> set[str]:
        """The crates of this tree that `crate` names."""
        found, d = set(), crates[crate]
        for table in (d, *d.get("target", {}).values()):
            for kind in ("dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies"):
                for name, spec in table.get(kind, {}).items():
                    base = crate
                    if isinstance(spec, dict) and spec.get("workspace"):
                        base, spec = "", shared.get(name)
                    at, real = (spec.get("path"), spec.get("package", name)) if isinstance(spec, dict) else (None, name)
                    to = names.get(real) if at is None else posixpath.normpath(posixpath.join(base, at))
                    if spec is None or at is not None and (to not in crates or crates[to].get("package", {}).get("name") != real):
                        out.append(f"{crate}/Cargo.toml: replay-sources: its dependency {name} names no crate of this tree that is there, so nobody knows which drivers a card reaches")
                    elif to is not None:
                        found.add(to)
        return found

    homes, seen = tuple(x for v in vendors.values() for x in v.homes), set()
    for card, v in sorted(vendors.items()):
        named = re.compile(rf"(.+/)?{re.escape(card)}(-[^/]+)?(/.+)?")
        todo = [c for c in crates if named.fullmatch(c) or f"coral/{c}/".startswith(v.homes)]
        if not todo:
            out.append(f"release/replays/{card}/vendor.toml: replay-sources: no crate of this tree is the card's, so nobody knows which drivers it reaches")
        while todo:
            if (c := todo.pop()) not in seen:
                seen.add(c)
                todo += needed(c)
    left = (f"coral/{c}/" for c in crates if (m := DRIVER.fullmatch(c)) and m["name"] not in SHARED and c not in seen)
    return () if out else tuple(sorted(x for x in left if not x.startswith(homes))), out


def digests(target: str, files: Iterable[tuple[str, str]], vendors: Mapping[str, Vendor], apart: tuple[str, ...] = ()) -> tuple[str, str, list[str]]:
    """(digest of the sources, digest of the list of runtime files, a line `<path> <digest>` for each source) of `target` in `files`, (path from the
    repository root, text), without the files in the folders `apart` (unreached()). The digest of a list that is not there is empty."""
    own = vendors[target]
    lines, runtime = [], ""
    others = tuple({x for v in vendors.values() for x in (*v.homes, v.runtime)} - {*own.homes, own.runtime})
    for path, text in sorted(files):
        if path == own.runtime:
            runtime = sha(text)
        elif not path.startswith((*others, *apart)):
            lines.append(f"{path} {sha(needs_sign.code_of(path, text))}")
    return sha("".join(x + "\n" for x in lines)), runtime, lines


def plans_of(text: str, rel: str, out: list[str]) -> tuple[int, list[str]]:
    """For how many GPUs the list `text` is (0: it does not say), and the commits of the programs that compared; what is wrong with its lines goes to `out`."""
    first, *rows = said(text) or [""]
    gpus = GPUS.fullmatch(first)
    if not gpus or not rows:
        out.append(f"{rel}: replay-sources: a list says `gpus <n>` first, and then a line for each compared plan, one at least")
    plans, commits = set(), set()
    for line in rows if gpus else [first, *rows]:
        if not (m := PLAN.fullmatch(line)):
            out.append(f"{rel}: replay-sources: a line that names no plan compared by a job of a card: `{line}`")
        elif m[1] in plans:
            out.append(f"{rel}: replay-sources: the plan `{m[1]}` is there twice")
        else:
            plans.add(m[1])
            commits.add(m[2])
    return int(gpus[1]) if gpus else 0, sorted(commits)


def file_of(path: str) -> str:
    """The name in judged/ of the file that speaks of the source that was compared at `path`, or that is new there."""
    return path.removeprefix("coral/").replace("/", "__") + ".txt"


class Judged:
    """The folder of `target`'s compared replays in `given` (path from coral/, file), held against the tree: `faults`, a line each; `needs`, what each changed
    file needs (path, digest now, digest compared); `unreadable`, those of the faults for which nobody can say what was compared; `by`, the commits whose programs compared;
    `stale`, whether the vendor's runtime files are others than then; `held`, the needs that a reader judged; `owed`, those that a card owes, and since which commit; `moves`, the moves that hold;
    `could`, those that have no line."""

    def __init__(self, target: str, given: dict[str, Path], vendors: Mapping[str, Vendor]):
        d, out = f"release/replays/{target}", []
        read = lambda rel: given[rel].read_bytes().decode()  # noqa: E731  (read_text would lose a CR, which code_of asks for)
        restore = compared_names(read(RENAMES), out) if RENAMES in given else {}
        apart, unknown = unreached({rel: read(rel) for rel in given if MANIFEST.fullmatch(rel) or CONFIG.fullmatch(rel)}, vendors)
        out += unknown
        sources, runtime, lines = digests(target, [("coral/" + rel, needs_sign.compared_source(rel, read(rel), restore, out)) for rel in given if needs_sign.REPLAY_PATHS.search("coral/" + rel)], vendors, apart)
        tree, at, programs, compared = dict(x.split(" ") for x in lines), f"{d}/programs.txt", {}, {}
        for line in said(read(at)) if at in given else []:
            if not (m := PROGRAM.fullmatch(line)):
                out.append(f"{at}: replay-sources: a line of another form: `{line}`")
                continue
            if m[1] in programs:
                out.append(f"{at}: replay-sources: the program {m[1]} is there twice")
            programs[m[1]] = (m[2], m[3])
        for rel in sorted(r for r in given if r.startswith(f"{d}/compared/")):
            text, name = read(rel), rel.removeprefix(f"{d}/compared/").removesuffix(".txt")
            if sha(text) != name:
                out.append(f"{rel}: replay-sources: its SHA-256 is {sha(text)}, not its name")
            elif name not in {s for s, _ in programs.values()}:
                out.append(f"{rel}: replay-sources: no program of {at} compared with it: take it out")
            elif not all(SOURCE.fullmatch(x) for x in text.splitlines()):
                out.append(f"{rel}: replay-sources: a line of another form than `<path> <digest>`")
            else:
                compared[name] = dict(x.split(" ") for x in text.splitlines())
        of_lists = {rel: plans_of(read(rel), rel, out) for rel in sorted(given) if rel.startswith(d + "/") and rel != at and (m := LISTS.match(rel)) and not m[2]}
        lists = {rel: commits for rel, (_, commits) in of_lists.items()}
        used = {programs[c][0]: c for cs in lists.values() for c in cs if c in programs}
        was = {s: dict(compared[s]) for s in used if s in compared}  # the compared trees, each file where it stands now
        alone = bool(lists) and all(gpus == 1 for gpus, _ in of_lists.values())
        differ = lambda files: {p for p in {*files, *tree} if tree.get(p) != files.get(p) and not (alone and COLLECTIVES.search(p))}  # noqa: E731
        said_moves, said_judged, said_owed, since = {}, {}, {}, {}
        judged_d = sorted(r for r in given if r.startswith(f"{d}/judged/"))
        came_from = {m[2]: m[1] for rel in judged_d for line in said(read(rel)) if (m := MOVED.fullmatch(line))}
        for rel in judged_d:
            if read(rel).split("\n", 1)[0] != NOTE:
                out.append(f"{rel}: replay-sources: its first line is not `{NOTE}`")
            if not said(read(rel)):
                out.append(f"{rel}: replay-sources: it judges nothing: take the file out")
            for line in said(read(rel)):
                if m := MOVED.fullmatch(line):
                    path, key, kept = m[2], (m[1], m[2], m[3]), said_moves
                elif m := JUDGED.fullmatch(line):
                    path, key, kept = m[1], (m[1], m[2], m[3]), said_judged
                elif m := OWED.fullmatch(line):
                    path, key, kept = m[1], (m[1], m[2]), said_owed
                    since[key] = m[3]
                else:
                    out.append(f"{rel}: replay-sources: a line of another form: `{line}`")
                    continue
                if (name := file_of(came_from.get(path, path))) != rel.rsplit("/", 1)[1]:
                    out.append(f"{rel}: replay-sources: a line for {path}, whose file is {name}")
                elif key in kept:
                    out.append(f"{rel}: replay-sources: {path} has the same line twice")
                kept.setdefault(key, rel)
        self.unreadable = list(out)  # until here each fault is a line or a file that does not say what it should
        self.by = sorted({c for cs in lists.values() for c in cs})
        self.stale = any(programs[c][1] != runtime for c in self.by if c in programs)
        self.moves = set()
        for (old, new, digest), rel in sorted(said_moves.items()):
            for files in was.values():
                if old not in tree and new in tree and files.get(old) == digest and new not in files:
                    files[new] = files.pop(old)
                    self.moves.add((old, new, digest))
            if (old, new, digest) not in self.moves:
                out.append(f"{rel}: replay-sources: no compared file {old} of {digest} went to {new} in this tree: take the line out")
        self.needs = {(p, tree.get(p, "none"), f.get(p, "none")) for f in was.values() for p in differ(f)}
        self.held = self.needs & said_judged.keys()
        self.owed = {x: since[x[0], x[2]] for x in self.needs if (x[0], x[2]) in said_owed}
        # a file that stands elsewhere with the same digest, one place for one file
        gone, new = ({x: p for p, *both in self.needs if both[i] == "none" for x in [both[1 - i]]} for i in (0, 1))
        self.could = {(gone[x], new[x], x) for x in gone.keys() & new.keys()}
        for key, rel in sorted(said_judged.items()):
            if key not in self.needs:
                path, now, then = key
                out.append(f"{rel}: replay-sources: {path} is the compared file again: take the line out" if not any(p == path for p, *_ in self.needs) else
                           f"{rel}: replay-sources: the line is of {path} {now} as {then}, and this tree has {tree.get(path, 'none')}: say it of this tree, from the compared file on")
        for (path, then), rel in sorted(said_owed.items()):
            if not any((p, w) == (path, then) for p, _, w in self.needs):
                out.append(f"{rel}: replay-sources: nothing is owed for {path}: it is the compared file again, or {then} is not what was compared: take the line out")
            elif any((p, w) == (path, then) for p, _, w in self.held):
                out.append(f"{rel}: replay-sources: {path} is judged and owed: one of the two lines")
        for s, c in sorted(used.items()):
            n = sum(1 for p, _, then in self.needs - self.owed.keys() if s in was and p in differ(was[s]) and was[s].get(p, "none") == then)
            if n > MOST_CHANGED:
                out.append(f"{d}/judged: replay-sources: {n} files changed since {c} compared, and at most {MOST_CHANGED} may be judged by reading: compare the plans "
                           "again on a card, which replaces all these lines, or say with `replay_sources.py --owe --why '#N ..'` that a card owes it")
        for rel, commits in lists.items():
            for c in commits:
                if c not in programs:
                    out.append(f"{rel}: replay-sources: it names the program {c}, and {at} has no line for it")
                    self.unreadable.append(out[-1])
                    continue
                s, r = programs[c]
                if s != sources and s not in was:
                    out.append(f"{rel}: replay-sources: compared with the sources {s} (by {c}), and this tree's are {sources}, and {d}/compared/{s}.txt does not say which "
                               "files those were: `replay_sources.py --at` prints them")
                    self.unreadable.append(out[-1])
                for path, now, then in sorted(x for x in self.needs - self.held - self.owed.keys() if s in was and was[s].get(x[0], "none") == x[2]):
                    out.append(f"{rel}: replay-sources: compared (by {c}) with {path} {then}, and this tree's is {now}: compare the plans again, or, if a reader finds "
                               "that the comparisons hold, `replay_sources.py --judge --by WHO --why WHY` writes the line (`--moves` for a file that only moved); else `--owe --why '#N ..'` says that a card owes it")
                if r != runtime:
                    out.append(f"{rel}: replay-sources: compared with the runtime files {r} (by {c}), and this tree's are {runtime}: compare the plans again")
        self.faults = out


def is_read(rel: str) -> bool:
    """Whether the rule reads the file `rel` (from coral/)."""
    return bool(rel == RENAMES or MANIFEST.fullmatch(rel) or CONFIG.fullmatch(rel) or LISTS.match(rel) or VENDOR.match(rel) or STRAY.match(rel) or COMMON.fullmatch(rel) or needs_sign.REPLAY_PATHS.search("coral/" + rel))


def on_no_list(files: Iterable[str]) -> list[str]:
    """A line for each file of the drivers' common part among `files` (from coral/) that is not compared and of which nobody says why."""
    return [f"{rel}: replay-sources: a file of the drivers' common part that is on no list. When code that captures, makes or launches a graph stands in it, or a call of a vendor's library, "
            "it goes into REPLAY_PATHS of needs_sign.py; else into NOT_COMPARED of replay_sources.py, with the reason"
            for rel in sorted(files) if (m := COMMON.fullmatch(rel)) and m["module"] not in NOT_COMPARED and not needs_sign.REPLAY_PATHS.search("coral/" + rel)]


def check_replay_sources(files: Iterable[tuple[str, Path]]) -> list[str]:
    """What is wrong with the lists among `files`, (path from coral/, file): a line for each fault."""
    given = {rel: path for rel, path in files if is_read(rel)}
    vendors, out = vendors_of(given)
    out += on_no_list(given)
    given = {rel: path for rel, path in given.items() if not COMMON.fullmatch(rel) or needs_sign.REPLAY_PATHS.search("coral/" + rel)}
    out += [f"{rel}: replay-sources: compared replays stand with their card, release/replays/<card>: no rule reads them here" for rel in sorted(given) if STRAY.match(rel)]
    if not any(VENDOR.match(rel) for rel in given) and (runtime := sorted(rel for rel in given if rel.endswith("/closure-files"))):
        out.append(f"release/replays: replay-sources: no release/replays/<card>/vendor.toml, though {runtime[0]} is there: nothing was held against the compared replays")
    for d in sorted({m[1] for rel in given if (m := LISTS.match(rel))}):
        if (target := d.split("/")[2]) in vendors:
            out += of_nobody(target, vendors[target], given)
            j = Judged(target, given, vendors)
            out += [x for x in j.faults if x not in out]  # what the manifests do not say is said once, not for each card
            if (n := len(j.needs - j.owed.keys())) >= NAMED_FROM:
                print(f"note: replay-sources: {n} files changed since {d} was compared on a card and are judged, and at most {MOST_CHANGED} may be: a new comparison is due")
            if j.owed:
                print(f"note: replay-sources: {said_owed(target, j)}")
        elif f"{d}/vendor.toml" not in given:
            out.append(f"{d}: replay-sources: no vendor.toml beside the lists says which vendor's GPU the target {target} is")
    return out


def said_owed(target: str, j: Judged) -> str:
    """What a card owes, in a line."""
    return (f"a comparison on {target} is OWED for {len(j.owed)} files, since {', '.join(sorted({c[:12] for c in j.owed.values()}))}: {', '.join(sorted({p for p, *_ in j.owed}))}. "
            "No card compared what they do now and no reader judged it")


class Unreadable(Exception):
    """The record of the comparisons is not there, or does not say what was compared."""


def coverage(ws: Path) -> list[str]:
    """What the comparisons on each card cover of the workspace `ws`, a line a card, for whoever packages or releases it. It judges nothing and holds nothing up.
    Raises Unreadable where the record cannot be read: no count is made up then."""
    try:
        given = on_disk(ws)
        vendors, faults = vendors_of(given)
        listed = {m[1].split("/")[2] for rel in given if (m := LISTS.match(rel))}
        faults += [f"release/replays/{c}: no vendor.toml that can be read is beside its lists" for c in sorted(listed - vendors.keys())]
        if not faults and not vendors:
            faults = ["release/replays: no card has a record"]
        held = {c: Judged(c, given, vendors) for c in sorted(listed & vendors.keys())}
    except (RuntimeError, UnicodeDecodeError, OSError) as e:
        raise Unreadable(str(e)) from e
    for c, j in held.items():
        faults += of_nobody(c, vendors[c], given) + j.unreadable + ([] if j.by else [f"release/replays/{c}: no list says which plans were compared"])
    if faults:
        raise Unreadable("\n".join(faults))
    return [covered(ws, c, held[c]) if c in held else f"{c}: no comparison is on record. This version was not compared on this GPU" for c in sorted(vendors)]


def covered(ws: Path, card: str, j: Judged) -> str:
    """The line of `card`. A file counts once, also where two programs compared two versions of it."""
    changed = {p for p, *_ in j.needs}
    unread = {p for p, *_ in j.needs - j.held}
    since = {c for (p, *_), c in j.owed.items() if p in unread}
    said = (f"{card}: {len(changed)} of the files that decide what a captured graph does changed since the comparison (by the program of {', '.join(c[:12] for c in j.by)}): "
            f"{len(changed - unread)} judged by reading, {len(unread)} that nobody compared or read")
    if since:
        said += f", the oldest since {oldest(ws, since)}"
    if n := len(unread - {p for p, *_ in j.owed}):
        said += f"; of {n} no line says since when"
    if j.stale:
        said += ". The vendor's runtime files are others than then"
    return said + (". This version as a whole was not compared on this GPU" if changed or j.stale else
                   ". The code that captures and launches is the compared one: the plans on the lists were compared, and no other part of this version was tried on this GPU by it")


def oldest(ws: Path, commits: set[str]) -> str:
    """The oldest of `commits` with its day; all of them, where git has not each of them (a shallow clone)."""
    try:
        return needs_sign.trust_sign.git_bytes(ws, "log", "--no-walk", "--date-order", "--format=%h %cI", *sorted(commits)).decode().split("\n")[-2]
    except RuntimeError:
        return "one of " + ", ".join(sorted(c[:12] for c in commits)) + " (this clone lacks one of them, so their order is not known)"


def on_disk(ws: Path) -> dict[str, Path]:
    """The files that the rule reads, by their path in the workspace `ws`, as they lie there, new ones too. git is asked in that folder and answers by it, so the workspace may be a folder of a
    repository or the top of one, as in the public repository."""
    names = needs_sign.trust_sign.git_bytes(ws, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", ".").decode().split("\0")
    return {r: ws / r for r in names if r and (ws / r).is_file() and is_read(r)}


def judged_now(ws: Path, target: str) -> Judged:
    given = on_disk(ws)
    return Judged(target, given, vendors_of(given)[0])


def since_compared(ws: Path, target: str) -> str:
    """How far the workspace `ws` is from its comparisons on a card, in a line."""
    j = judged_now(ws, target)
    return f"since the comparison: {len(j.needs)} files changed, {len(j.held)} of them judged by reading, {len(j.owed)} owed, {len(j.moves)} moved; at most {MOST_CHANGED} may be judged before a card compares again"


def write_judged(ws: Path, target: str, by: str = "", why: str = "") -> list[str]:
    """Writes the `moved` lines of the workspace `ws`, and with `why` a `judged` line for each file that needs one: the paths that got a line."""
    if why and not JUDGED.fullmatch(f"judged p none as none by {by}: {why}"):
        raise SystemExit("replay_sources: --by takes a name without spaces, --why one line of words with the pull request's number, as #123")
    folder = ws / f"release/replays/{target}/judged"
    before = judged_now(ws, target)
    moves = before.moves | before.could
    old_lines = {f.name: f.read_text().splitlines() for f in folder.glob("*.txt")} if folder.is_dir() else {}
    left = {(p, now, then) for p, now, then in before.needs if not any((p == new and now == x) or (p == old and then == x) for old, new, x in before.could)}
    # A judged file that only moved since: its line says of the same text at the new place what the reader said.
    held, carried = set(before.held), set()
    came: dict[str, set[tuple[str, str, str]]] = {}  # what stands at the new place of a path: two lists may have compared two versions of it, each with its line
    for name, lines in sorted(old_lines.items()):
        stood = {m[2]: m[1] for x in lines if (m := MOVED.fullmatch(x))}
        for i, m in [(i, m) for i, x in enumerate(lines) if (m := JUDGED.fullmatch(x)) and m[2] != "none"]:
            old, now, then = stood.get(m[1], m[1]), m[2], m[3]
            to = [p for p, *both in left | came.get(old, set()) if both == [now, "none"]]
            if (old, "none", then) in left and len(to) == 1:
                left = left - {(old, "none", then), (to[0], now, "none")} | {(to[0], now, then)}
                came.setdefault(old, set()).add((to[0], now, "none"))
                lines[i] = lines[i].replace(f"judged {m[1]} ", f"judged {to[0]} ", 1)
                moves.add((old, to[0], then))
                held.add((to[0], now, then))
                carried.add(to[0])
            elif then == "none" and len(to) == 1 and not any(p == m[1] for p, *_ in before.needs):
                # new since the comparison: there is no compared path to come from, so the line goes to the new path's own file
                old_lines.setdefault(file_of(to[0]), []).append(lines[i].replace(f"judged {m[1]} ", f"judged {to[0]} ", 1))
                held.add((to[0], now, then))
                carried.add(to[0])
    # with the moves on their way, what is left to say
    texts: dict[str, str] = {}
    for old, new, x in sorted(moves):
        texts[file_of(old)] = texts.get(file_of(old), "") + f"moved {old} {new} {x}\n"
    came_from = {new: old for old, new, _ in moves}
    todo = left - held - before.owed.keys() if why else set()
    for p, now, then in sorted(left):
        name = file_of(came_from.get(p, p))
        kept = [x for x in old_lines.get(name, []) if (m := JUDGED.fullmatch(x)) and (m[1], m[2], m[3]) == (p, now, then)]
        kept = kept or [x for x in old_lines.get(name, []) if (m := OWED.fullmatch(x)) and (m[1], m[2]) == (p, then)]
        line = f"judged {p} {now} as {then} by {by}: {why}" if (p, now, then) in todo else kept[0] if kept else None
        if line:
            texts[name] = texts.get(name, "") + line + "\n"
    folder.mkdir(exist_ok=True)
    for name in old_lines.keys() - texts.keys():
        (folder / name).unlink()
    for name, text in texts.items():
        (folder / name).write_text(NOTE + "\n" + text)
    return sorted({p for p, *_ in todo} | {new for _, new, _ in before.could} | carried)


def write_owed(ws: Path, target: str, why: str, since: str) -> list[str]:
    """Writes an `owed` line for each file of the workspace `ws` that needs a line and has none, and in the place of each judged one where more are judged than may be: their paths.
    SINCE: main's last commit under the change. What a line said of a file as it was goes."""
    if not OWED.fullmatch(f"owed p as none since {since}: {why}"):
        raise SystemExit("replay_sources: --why takes one line of words with the pull request's number, as #123")
    j, folder = judged_now(ws, target), ws / f"release/replays/{target}/judged"
    came_from = {new: old for old, new, _ in j.moves}
    left = j.needs - j.held - j.owed.keys()
    todo = left | (j.held if len(left) == 0 and len(j.held) > MOST_CHANGED else set())
    folder.mkdir(exist_ok=True)
    for p, then in sorted({(p, then) for p, _, then in todo}):
        at = folder / file_of(came_from.get(p, p))
        good = {(q, now, w) for q, now, w in j.held - todo}
        lines = at.read_text().splitlines()[1:] if at.is_file() else []
        lines = [x for x in lines if not (m := JUDGED.fullmatch(x)) or (m[1], m[2], m[3]) in good]
        at.write_text("\n".join([NOTE, *lines, f"owed {p} as {then} since {since}: {why}"]) + "\n")
    return sorted({p for p, *_ in todo})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--at", metavar="REV")
    ap.add_argument("--target", default="mi210")
    ap.add_argument("--moves", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--owe", action="store_true")
    ap.add_argument("--debts", action="store_true")
    ap.add_argument("--by", metavar="WHO", default="")
    ap.add_argument("--why", default="")
    a = ap.parse_args(argv)
    ws = Path(__file__).resolve().parents[1]
    if a.debts:
        try:
            print("\n".join(coverage(ws)))
        except Unreadable as e:
            print(f"replay_sources: what the cards compared cannot be read:\n{e}", file=sys.stderr)
            return 1
        return 0
    vendors, _ = vendors_of(on_disk(ws))  # of this tree, for a commit too: an older one says it nowhere
    if a.target not in vendors:
        ap.error(f"no vendor.toml says what the target {a.target} is: {', '.join(vendors)}")
    if a.judge or a.moves:
        if a.judge and not (a.by and a.why):
            ap.error("--judge needs --by and --why")
        print("\n".join(write_judged(ws, a.target, a.by, a.why if a.judge else "")) or "no file needs a line")
        return 0
    git = lambda *args: needs_sign.trust_sign.git_bytes(ws, *args).decode()  # noqa: E731
    if a.owe:
        print("\n".join(write_owed(ws, a.target, a.why, git("merge-base", "HEAD", "origin/main").strip())) or "no file needs a line")
        return 0
    names = git("ls-tree", "-r", "-z", "--name-only", a.at) if a.at else git("ls-files", "-z")
    text = lambda p: git("show", f"{a.at}:./{p}") if a.at else (ws / p).read_bytes().decode()  # noqa: E731
    paths = [p for p in names.split("\0") if needs_sign.REPLAY_PATHS.search("coral/" + p)]
    apart, unknown = unreached({p: text(p) for p in names.split("\0") if MANIFEST.fullmatch(p) or CONFIG.fullmatch(p)}, vendors)
    if unknown:
        ap.error("\n".join(unknown))
    sources, runtime, lines = digests(a.target, (("coral/" + p, text(p)) for p in paths), vendors, apart)
    print("\n".join([*lines, f"sources {sources} runtime {runtime}", *([] if a.at else [since_compared(ws, a.target)])]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
