"""Shared harness of the lint controls (tools/test_lint.py runs them; each control class is in its own
lint_tests/test_<name>.py): the pinned tools, the pristine tree copy, `Tree` (a hard-link copy to plant violations
in), `Base` (a test case on this process's tree) and the helpers more than one control file uses. A helper only one
control file uses lives in that file. Change this file rarely: an edit here runs every control."""

from __future__ import annotations

import atexit
import collections
import contextlib
import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple


sys.dont_write_bytecode = True  # a control that runs a script of its tree would leave a __pycache__ there, which no reset finds
HERE = Path(__file__).resolve().parent.parent  # coral/tools
WS = HERE.parent
TOOLS: dict[str, str] = {}
# A file of this folder holds tests and runs none of them. Started by itself it would end green having asked nothing.
_started = Path(getattr(sys.modules["__main__"], "__file__", None) or "-").resolve()
if _started.parent == Path(__file__).resolve().parent and "__main__" not in (_text := _started.read_text(encoding="utf-8")):
    sys.exit(f"{_started.name} runs no test by itself, and none was run. Run: python3 tools/test_lint.py {' '.join(re.findall(r'(?m)^class (?!_)([A-Z][A-Za-z0-9]*)', _text))}")


def tools() -> dict[str, str]:
    if not TOOLS:
        if os.environ.get("STRATA") and os.environ.get("VERUS_LINT_AST") and os.environ.get("VERUS_MUTANTS"):
            TOOLS.update({"STRATA": os.environ["STRATA"], "VERUS_LINT_AST": os.environ["VERUS_LINT_AST"],
                          "VERUS_MUTANTS": os.environ["VERUS_MUTANTS"],
                          "VLA_CACHE": os.environ.get("CORAL_VLA_CACHE", "off")})
        else:
            out = subprocess.run(["bash", str(HERE / "lint.sh"), "tools"], capture_output=True, text=True)
            if out.returncode != 0:  # name the install failure once, not as a missing binary in every test
                sys.exit(f"test_lint: `lint.sh tools` failed (rc {out.returncode}):\n{out.stderr}")
            TOOLS.update(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)
    return TOOLS


def real_cargo() -> str:
    """The cargo a stand-in on PATH hands other calls to. The build pool's Verus guard puts a `cargo` of its own first on
    PATH ($VG_DIR/bin) that runs the next one on PATH: from a stand-in that is the stand-in again, so the two replaced each
    other for ever. So the guard's directory is skipped."""
    guard = os.path.join(os.environ["VG_DIR"], "bin") if os.environ.get("VG_DIR") else None
    path = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep) if d != guard)
    return shutil.which("cargo", path=path) or "cargo"


CASE_SHARD: int | None = None  # set by the parallel runner: run only this case of each `Base.cases` loop
CASE_COUNT = 0  # the most cases one `Base.cases` loop of the running test has
IGNORED = frozenset({"target", ".git", "__pycache__", ".verus-lint"})  # not copied, at any depth
COPY_IGNORE = shutil.ignore_patterns(*IGNORED)
_PRISTINE: list[Path] = []
_SHARED: dict[int, "Tree"] = {}  # per process: forked workers each link their own
# What a lock refresh depends on besides the manifests' bytes: cargo reads these files when it resolves.
LOCK_INPUTS = ("Cargo.toml", "rust-toolchain.toml", "rust-toolchain", "config.toml", "config")


def _readonly(p: str) -> None:
    os.chmod(p, os.stat(p).st_mode & ~0o222)


def linked_kernel_source(src: Path, link: Path) -> bool:
    """Whether the link stands in the `src` folder of a kernel."""
    parts = link.relative_to(src).parts
    return parts[:2] == ("std", "kernels") and "src" in parts[2:]


def _sync_store(src: Path, tree: Path) -> list[str]:
    """Make `tree` (inside a store) a read-only copy of workspace `src` and return its files' relative paths.

    Only files whose source changed since the last sync are copied again: the store's index records each source
    file's (device, inode, size, mtime, ctime) at copy time, and any write to a file changes its ctime, which no
    tool can set back. It also records the store copy's (inode, size, mtime), so a write through a snapshot's link
    into the store (possible as root, which ignores the read-only mode) is copied over again at the next sync. A
    changed file is copied to a temporary name and renamed over the old one, so it gets a new inode and every
    snapshot already linked to the old one (another run's pristine tree) keeps its bytes. Symlinks are followed
    (their target's bytes and stat), as a plain copy does, but for a linked folder of Rust sources: they are the
    crate's it leads to, and a copy would have each of them twice; and for what a kernel's `src` links to: it is another author's,
    listed where it stands, and verus-lint follows no link, so a copy would show it files that the real tree does not."""
    index_path = tree.parent / "index.json"
    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError):
        index = {}
    seen: dict[str, list[int]] = {}
    dirs: set[str] = set()
    for dirpath, dirnames, files in os.walk(src, followlinks=True):
        dirnames[:] = [d for d in dirnames if d not in IGNORED
                       and not ((p := Path(dirpath, d)).is_symlink() and (linked_kernel_source(src, p) or next(p.rglob("*.rs"), None)))]
        rel_dir = os.path.relpath(dirpath, src)
        dirs.add(rel_dir)
        os.makedirs(tree / rel_dir, exist_ok=True)
        for f in files:
            if f in IGNORED or (p := Path(dirpath, f)).is_symlink() and linked_kernel_source(src, p):
                continue
            rel = os.path.normpath(os.path.join(rel_dir, f))
            st = os.stat(os.path.join(dirpath, f))
            key = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
            dst = tree / rel
            old = index.get(rel)
            try:
                ds = os.lstat(dst)
                have = [ds.st_ino, ds.st_size, ds.st_mtime_ns]
            except FileNotFoundError:
                have = None
            if not (old and old[:5] == key and old[5:] == have):
                tmp = dst.with_name(f".{f}.sync-{os.getpid()}")
                shutil.copy2(os.path.join(dirpath, f), tmp)
                _readonly(str(tmp))
                os.replace(tmp, dst)
                ds = os.lstat(dst)
                have = [ds.st_ino, ds.st_size, ds.st_mtime_ns]
            seen[rel] = key + have
    for dirpath, dirnames, files in os.walk(tree, topdown=False):
        rel_dir = os.path.relpath(dirpath, tree)
        for f in files:
            if os.path.normpath(os.path.join(rel_dir, f)) not in seen:
                os.unlink(os.path.join(dirpath, f))
        if rel_dir not in dirs:
            os.rmdir(dirpath)
    tmp = index_path.with_name(f"index.json.{os.getpid()}")
    tmp.write_text(json.dumps(seen))
    os.replace(tmp, index_path)
    return sorted(seen)


def _refresh_lock(src: Path, dst: Path, files: list[str], locks: Path) -> str:
    """Bring `dst`'s Cargo.lock up to date with its manifests, never over the network, and say how: "cached",
    "resolved" or "dropped".

    coral/Cargo.lock is untracked, so the checkout's copy may predate its manifests (a lock left by an earlier
    checkout). A stale lock made read-only fails every test that runs a resolving cargo metadata with "failed to open
    Cargo.lock: Permission denied", so the snapshot's lock is refreshed while it is writable, with `cargo metadata
    --offline`: resolving online needs every dependency in the runner's registry cache and tries the network for a
    missing one. The result is cached in the store, keyed by the bytes of the checkout's lock and of every file cargo
    reads to resolve (LOCK_INPUTS), so an unchanged workspace never runs cargo. When the offline resolve fails (a new
    dependency the cache lacks) the snapshot has no lock at all, never a stale one: a test that resolves then writes
    its own lock in its tree (Tree.reset removes it), and every other test is unaffected."""
    lock = dst / "Cargo.lock"
    h = hashlib.sha256()
    for rel in files:
        if os.path.basename(rel) in LOCK_INPUTS:
            h.update(rel.encode() + b"\0" + (dst / rel).read_bytes() + b"\0")
    h.update(b"lock\0" + (lock.read_bytes() if lock.exists() else b"<none>"))
    cached = locks / f"{h.hexdigest()}.lock"
    if lock.exists():
        lock.unlink()
    if cached.exists():
        os.link(cached, lock)
        return "cached"
    if (src / "Cargo.lock").exists():
        shutil.copyfile(src / "Cargo.lock", lock)
    r = subprocess.run(["cargo", "metadata", "--offline", "--format-version", "1", "--manifest-path",
                        str(dst / "Cargo.toml")], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0 or not lock.exists():
        if lock.exists():
            lock.unlink()
        why = next((ln for ln in r.stderr.splitlines() if ln.startswith("error")), "no lock written")
        print(f"test_lint: no Cargo.lock in the tree copy (offline resolve failed: {why}); tests that resolve "
              "the workspace write their own", file=sys.stderr)
        return "dropped"
    _readonly(str(lock))
    tmp = cached.with_name(f"{cached.name}.{os.getpid()}")
    os.link(lock, tmp)
    os.replace(tmp, cached)
    return "resolved"


def frozen_copy(src: Path, dst: Path, edit=None, store: Path | None = None) -> str:
    """Make `dst` a read-only copy of workspace `src` with its Cargo.lock brought up to date (see _refresh_lock,
    whose outcome this returns), applying `edit(dst)` first if given.

    The copy is hard links into a persistent store (default: a private one beside `dst`) that _sync_store keeps
    equal to `src`, copying only the files that changed since its last sync: a run costs one stat per file and one
    link per file, not a copy of the tree. The store's files are read-only and every link to them shares that
    mode, so a write that bypasses Tree's writers fails, as it did on a plain copy. `edit` must replace a file it
    changes (unlink, then write), never write through the link. A store on another filesystem than `dst`, or
    a host without hard links, gets a plain copy. Runs that share a store take its lock while they sync and link."""
    import fcntl
    store = store or dst.parent / f".{dst.name}-store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "locks").mkdir(exist_ok=True)
    with open(store / "sync.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        files = _sync_store(src, store / "tree")
        if subprocess.run(["cp", "-al", str(store / "tree"), str(dst)], stderr=subprocess.DEVNULL).returncode != 0:
            shutil.rmtree(dst, ignore_errors=True)
            subprocess.run(["cp", "-a", str(store / "tree"), str(dst)], check=True)
        if edit:
            edit(dst)
        how = _refresh_lock(src, dst, files, store / "locks")
    return how


ONE_NAME = "config/lint-rules/one-name-one-type.toml"
RESERVED_LINE = 'reserved = ["Planted*"]\n'
PLANTED_PREFIX = "Planted"


def unreserve(root: Path) -> None:
    """Drop the `reserved` line from one-name-one-type in a copy of the tree: the controls plant `Planted*` types on
    purpose, and the reservation exists only to keep real types off those names (`test_reserved_planted_name` puts the
    line back to check it)."""
    p = root / ONE_NAME
    t = p.read_text()
    assert RESERVED_LINE in t, f"{ONE_NAME} has no {RESERVED_LINE!r}"
    p.unlink()  # a hard link into frozen_copy's store: replace it, never write through it
    p.write_text(t.replace(RESERVED_LINE, "", 1))
    _readonly(str(p))


STORE_OF = "checkout"  # the file in a store that names its checkout; written at each run, so its time is that of the last run
STORE_IDLE_S = 2 * 86400


def clear_stores(root: Path, mine: Path) -> None:
    """Remove this user's stores in `root` that no run will miss: their checkout is gone, or no run used them for STORE_IDLE_S. The next run there makes the store again. One
    without the file STORE_OF, or in use at this moment, stays."""
    import fcntl
    for d in root.glob(f"coral-test-lint-store-{os.getuid()}-*"):
        try:
            of = d / STORE_OF
            if d == mine or d.is_symlink() or d.lstat().st_uid != os.getuid() or not of.exists():
                continue
            with open(d / "sync.lock", "r+") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not Path(of.read_text()).is_dir() or time.time() - of.stat().st_mtime > STORE_IDLE_S:
                    shutil.rmtree(d, ignore_errors=True)
        except OSError:
            continue


def store() -> Path:
    """The persistent store frozen_copy links this checkout's pristine copies from: one per user and checkout, in
    the temp directory (the filesystem the run directories are on, so the links work), private to the user. A
    directory of that name owned by someone else is not used: the run then gets its own store."""
    root = Path(tempfile.gettempdir())
    d = root / f"coral-test-lint-store-{os.getuid()}-{hashlib.sha256(str(WS).encode()).hexdigest()[:12]}"
    try:
        d.mkdir(mode=0o700, exist_ok=True)
        st = d.lstat()
        if st.st_uid == os.getuid() and not os.path.islink(d) and st.st_mode & 0o077 == 0:
            clear_stores(root, d)
            (d / STORE_OF).write_text(str(WS))
            return d
    except OSError:
        pass
    d = Path(tempfile.mkdtemp(prefix="coral-test-lint-store-"))
    owner = os.getpid()
    atexit.register(lambda: os.getpid() == owner and shutil.rmtree(d, ignore_errors=True))
    return d


def pristine() -> Path:
    """One read-only copy of coral per run (made by the first caller; forked workers inherit it)."""
    if not _PRISTINE:
        d = Path(tempfile.mkdtemp(prefix="coral-pristine-"))
        owner = os.getpid()
        atexit.register(lambda: os.getpid() == owner and shutil.rmtree(d, ignore_errors=True))
        frozen_copy(WS, d / "coral", edit=unreserve, store=store())
        _PRISTINE.append(d / "coral")
    return _PRISTINE[0]


def parse_cache() -> Path:
    """The verus-lint-ast cache every run of this suite shares: tools/lint.sh's persistent one (`lint.sh tools`
    prints it as VLA_CACHE: the runner's $CI_CACHE_DIR/vla-cache/<VERUS_LINT_REV>), so a run starts warm from
    the runs before it; with none (CORAL_VLA_CACHE=off) a directory in this run's own temp dir, removed at exit.
    An entry is keyed by everything its result depends on (a file's path and bytes, its crate, the whole rule config
    and the tool binary's own hash), so a tree that plants one change reuses every other file's parse and file-scope
    findings, an entry from another tree is read only for identical inputs, and a stale entry cannot exist: there is
    nothing to invalidate (classes ParseCache and ResultCache are its controls)."""
    shared = tools().get("VLA_CACHE", "off")
    d = Path(shared) if shared not in ("", "off") else pristine().parent / "parse-cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# What would tell a proof something of a trait: a contract, or anything ghost.
SAYS = re.compile(r"\b(requires|ensures|returns|no_unwind|spec|proof|axiom|ghost|tracked|Ghost|Tracked)\b")


def said_by(source: str, trait: str) -> list[str]:
    """The words of SAYS in the code of `trait`, from its name to the brace that closes it, comments left out."""
    code = re.sub(r"//[^\n]*", "", source)
    at = re.search(rf"\bpub trait {trait}\b", code)
    assert at, f"no `pub trait {trait}` there: name the file that has it now"
    depth, i = 0, code.index("{", at.start())
    for j in range(i, len(code)):
        depth += {"{": 1, "}": -1}.get(code[j], 0)
        if depth == 0:
            return SAYS.findall(code[at.start():j])
    raise AssertionError(f"`{trait}` does not end")


def vla_cmd() -> list[str]:
    """verus-lint-ast with this run's shared cache."""
    return [tools()["VERUS_LINT_AST"], "--parse-cache", str(parse_cache())]


_CARGO_CORAL: list[str] = []


def cargo_coral(limit_s: float | None = None) -> str:
    """The `cargo-coral` binary, built from a private one-package workspace, offline, so a fixture test never resolves
    coral's workspace: resolving it needs every dependency of every crate in the runner's registry cache, and a runner
    whose cache lacks a newly added one tries the network and fails. The manifest names
    tools/cli's sources by absolute path, so include_str! and CARGO_MANIFEST_DIR-relative reads still find coral's
    files, and takes cargo-coral's dependencies from coral's [workspace.dependencies], the one copy; a workspace crate it
    depends on is named by its absolute path, so the build also needs that crate's own dependencies
    in the runner's cache (the chain reaches the pinned vstd, which every host that verifies has). It lives in a
    stable directory under the cargo target directory, so repeated runs reuse the build. limit_s ends a build that runs longer; a test has its own
    limit (the runner's)."""
    if not _CARGO_CORAL:
        import tomllib
        root, cli = tomllib.loads((WS / "Cargo.toml").read_text()), tomllib.loads((HERE / "cli/Cargo.toml").read_text())
        shared = root["workspace"]["dependencies"]
        deps = {name: shared[name] if spec == {"workspace": True} else spec for name, spec in cli["dependencies"].items()}
        for spec in deps.values():  # a workspace crate, named by a path relative to tools/cli
            if isinstance(spec, dict) and "path" in spec:
                spec["path"] = str((HERE / "cli" / spec["path"]).resolve())

        def inline(v) -> str:
            if isinstance(v, dict):
                return "{ " + ", ".join(f"{k} = {inline(x)}" for k, x in v.items()) + " }"
            return json.dumps(v)  # a TOML string, boolean or array of strings

        src = HERE / "cli/src"
        manifest = "\n".join([
            "[workspace]", "", "[package]", 'name = "cargo-coral"',
            f"version = {inline(root['workspace']['package']['version'])}",
            f"edition = {inline(root['workspace']['package']['edition'])}", "",
            "[lib]", 'name = "cargo_coral"', f"path = {inline(str(src / 'lib.rs'))}", "",
            "[[bin]]", 'name = "cargo-coral"', f"path = {inline(str(src / 'main.rs'))}", "",
            "[dependencies]", *(f"{name} = {inline(spec)}" for name, spec in deps.items()), ""])
        target = Path(os.environ.get("CARGO_TARGET_DIR") or WS / "target") / "hermetic-cargo-coral"
        pkg = target / "pkg"
        pkg.mkdir(parents=True, exist_ok=True)
        if not (pkg / "Cargo.toml").exists() or (pkg / "Cargo.toml").read_text() != manifest:
            (pkg / "Cargo.toml").write_text(manifest)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target / "target"))
        env.pop("CARGO", None)
        r = subprocess.run(["cargo", "build", "--quiet", "--offline", "--manifest-path", str(pkg / "Cargo.toml"),
                            "--bin", "cargo-coral", "--message-format", "json"],
                           cwd=pkg, env=env, capture_output=True, text=True, timeout=limit_s)
        if r.returncode != 0:
            raise RuntimeError(f"test_lint: building cargo-coral offline failed:\n{r.stderr}")
        _CARGO_CORAL.append(next(m["executable"] for m in map(json.loads, r.stdout.splitlines())
                                 if m.get("reason") == "compiler-artifact" and m.get("executable")))
    return _CARGO_CORAL[0]


CACHE_STATS = re.compile(r"parse cache (\d+) hit\(s\), (\d+) miss\(es\); findings cache (\d+) hit\(s\), (\d+) miss")
WARMED: tuple[int, int, int, int] | None = None  # the warm-up run's cache counts (see warm_cache)


FEW_KINDS = 12  # up to so many kinds of rule the unchanged tree is linted by these alone: one takes 2 s and 6 CPU-s, eight 3 s and 11, all 49 take 7 s and 36


def rules_said(classes) -> set[str]:
    """The kinds of the rules that the files of these control classes name, by the unchanged tree's configuration. A guess at what they will compare with, to have it ready: what it misses is linted when a control asks (Unchanged)."""
    import tomllib
    texts = "\n".join(Path(f).read_text(encoding="utf-8") for f in {inspect.getfile(c) for c in classes})
    out = set()
    for f in sorted((pristine() / "config" / "lint-rules").glob("*.toml")):
        for rule, table in tomllib.loads(f.read_text()).get("ast", {}).get("rules", {}).items():
            if re.search(rf"""["']{re.escape(rule)}["']""", texts) or re.search(rf"""["']{re.escape(table.get("kind", rule))}["']""", texts):
                out.add(table.get("kind", rule))
    return out


def warm_few(threads: int, few: set[str], whole: bool) -> None:
    """In the place of warm_cache when the asked controls are about few kinds of rule: the unchanged tree is linted by these alone. `whole`: a control judges the unchanged tree under every rule (class Clean); that run begins here too, beside
    the controls, and only who needs it waits for it."""
    import concurrent.futures
    global _CAPS_OWED
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        if whole:
            _begin_whole(threads)
        done = [ex.submit(kinds), ex.submit(crate_map), ex.submit(lambda: few and _UNCHANGED.lint_kinds(few, threads))]
        for d in done:
            d.result()
    _CAPS_OWED = bool(os.environ.get(CAP_BASE_ENV))


def warm_cache(threads: int) -> None:
    """Lint the pristine tree once with `threads` rayon threads, before test_lint forks its workers: it fills the
    cache with every file's parse and file-scope findings not already there from an earlier run, and records the unchanged tree's findings as
    `Base.BASELINE`, which the forked workers inherit. Without it the first test on each of the -j workers finds an
    empty cache and parses the whole tree itself: -j copies of the same cold parse at the workers' small share of
    threads (4 x 37 CPU-s on a loaded CI host, against 7.5 CPU-s for a warm run). The cache stays keyed by content
    (parse_cache()), so warming only changes when an entry is written, never what a run reads (class ParseCache)."""
    global WARMED
    r = Tree(pristine(), copy=False).vla_run(threads=threads)
    m = CACHE_STATS.search(r.stderr)
    if not m:
        raise RuntimeError(f"test_lint: the cache warm-up run printed no cache counts:\n{r.stderr}")
    WARMED = tuple(map(int, m.groups()))
    Base.BASELINE = findings(r.stdout, warnings=True)
    _PRISTINE_ALL[:] = [frozenset(Base.BASELINE)]  # the lines pristine_all() would otherwise lint again per worker
    kinds()
    crate_map()
    note = excuse_caps(pristine(), WS, os.environ.get(CAP_BASE_ENV, ""), Base.BASELINE)
    if note:
        print(note, flush=True)


_PRISTINE_ALL: list[frozenset] = []
_WHOLE_BEGUN: list[int] = []  # the run of every rule that warm_few began
_CAPS_OWED = False  # warm_few ran no size cap: the first finding of one asks excuse_caps
_KINDS: dict[str, str] = {}
# Rules that ask all code whether a name in a text is there. A part of the tree lacks code that the texts in it name.
ASKS_ALL_CODE = {"names_in_text", "package_names_in_text"}
_WORKSPACE_KINDS: set[str] = set()  # the rule kinds with an instance that reads the whole workspace (kinds())


def kinds() -> dict[str, str]:
    """Each rule instance of the unchanged tree's config (config/lint-rules/) with its rule kind, from `--list-rules`,
    read once (warm_cache, before the workers fork)."""
    if not _KINDS:
        p = pristine()
        r = subprocess.run([*vla_cmd(), "--config", str(p / "verus-lint.toml"), "--workspace", str(p), "--list-rules"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"test_lint: verus-lint-ast --list-rules failed:\n{r.stderr}")
        for ln in r.stdout.split("\ninstances:\n", 1)[1].splitlines():
            parts = ln.split()
            if len(parts) >= 2 and "scope" in ln:
                _KINDS[parts[0]] = parts[1]
                if "scope workspace" in ln:
                    _WORKSPACE_KINDS.add(parts[1])
        if not _KINDS:
            raise RuntimeError(f"test_lint: verus-lint-ast --list-rules listed no instance:\n{r.stdout}")
    return _KINDS


def siblings(rule: str) -> tuple[str, ...]:
    """The `--rule` selection a control about instance `rule` runs (Tree.vla_run's `rules`): its rule kind, so every
    instance of that kind runs. Instances of one kind differ only in their config (the files they cover, their
    allowlists, their caps), so a control still checks the plant is found by its own instance and by no sibling (the
    generic `size` cap against a crate's signed `size-<slug>`, one deleted-names family against another), which is
    what Coral's configuration decides. An instance of another kind is another check, with its own controls; it is
    not run (all of them cost more than twice the CPU time of loading the tree). An instance the
    unchanged config does not have (a control that plants a new rule file) runs every instance: ()."""
    kind = kinds().get(rule)
    return (kind,) if kind else ()


def _shared_dir() -> Path:
    d = pristine().parent / "unchanged"
    d.mkdir(exist_ok=True)
    return d


def _begin_whole(threads: int) -> None:
    """Starts the run of every rule over the unchanged tree beside the controls; _whole() has its lines."""
    d, p = _shared_dir(), pristine()
    run = subprocess.Popen(["sh", "-c", '"$@" > "$0/whole.part" 2> "$0/whole.err"; echo $? > "$0/whole.rc.part"; mv "$0/whole.rc.part" "$0/whole.rc"', str(d),
                            *vla_cmd(), "--config", str(p / "verus-lint.toml"), "--workspace", str(p)], env={**os.environ, "RAYON_NUM_THREADS": str(threads)}, start_new_session=True)
    owner = os.getpid()
    atexit.register(lambda: os.getpid() == owner and run.poll() is None and os.killpg(run.pid, signal.SIGKILL))
    _WHOLE_BEGUN.append(run.pid)


def _whole() -> frozenset:
    """The unchanged tree's finding lines under every rule: the run that was begun beside the controls, else one for all workers."""
    import fcntl
    if not _PRISTINE_ALL:
        d = _shared_dir()
        if _WHOLE_BEGUN:
            end = time.monotonic() + 300
            while not (d / "whole.rc").exists():
                assert time.monotonic() < end, "test_lint: the run of every rule over the unchanged tree has not ended after 300 s"
                time.sleep(0.05)
            rc, out = int((d / "whole.rc").read_text()), (d / "whole.part").read_text()
            assert rc in (0, 1), out + (d / "whole.err").read_text()
        else:
            with open(d / "whole.lock", "w") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                if not (d / "whole").exists():
                    (d / "whole.own").write_text(Tree(pristine(), copy=False).vla_run(threads=4).stdout)
                    (d / "whole.own").replace(d / "whole")
            out = (d / "whole").read_text()
        _PRISTINE_ALL.append(frozenset(findings(out, warnings=True)))
    return _PRISTINE_ALL[0]


class Unchanged:
    """The unchanged tree's raw finding lines at both levels, size findings included, as a set to compare a control's findings with. A line is looked up among those of its own kind of rule: a rule's findings are the same whichever other
    rules run beside it (every control rests on that, by siblings()). A kind that nobody has linted yet is linted now, once a run of the suite, and from the second on every rule at once: a control that runs many
    of them would spend its minute on one after another. So what is made ready before decides on the time alone, never on a verdict."""

    def __init__(self):
        self.lines: dict[str, frozenset] = {}
        self.unforeseen = 0

    def lint_kinds(self, few: set[str], threads: int | None = None) -> None:
        import fcntl
        d = _shared_dir()
        with open(d / f"{'-'.join(sorted(few))[:80]}.lock", "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)  # of the workers one lints it
            if todo := {k for k in few if not (d / f"{k}.json").exists()}:
                got = findings(Tree(pristine(), copy=False).vla_run(threads=threads, rules=tuple(sorted(todo))).stdout, warnings=True)
                for k in todo:
                    part = d / f"{k}.{os.getpid()}.part"
                    part.write_text(json.dumps([e for e in got if kinds().get(rule_of(e)) == k]))
                    part.replace(d / f"{k}.json")
        self.lines |= {k: frozenset(json.loads((d / f"{k}.json").read_text())) for k in few}

    def __contains__(self, line: str) -> bool:
        kind = kinds().get(rule_of(line))
        if _PRISTINE_ALL or _WHOLE_BEGUN and kind not in self.lines or kind is None:  # of no kind: a file that does not parse
            return line in _whole()
        if kind not in self.lines:
            self.unforeseen += 1
            if self.unforeseen > 1:
                return line in _whole()
            self.lint_kinds({kind}, 4)
        return line in self.lines[kind]

    def __rsub__(self, lines):
        return {e for e in lines if e not in self}

    def __rand__(self, lines):
        return {e for e in lines if e in self}


_UNCHANGED = Unchanged()


def pristine_all() -> Unchanged:
    """The unchanged tree's findings (see Unchanged)."""
    return _UNCHANGED


RULE_FILES = "".join(("config/", "lint-rules/"))  # built from parts: naming it here would have a rule's edit select every control


class Part(NamedTuple):
    """A small tree beside a Tree's whole one: the crates a plant touches and what the rules read beside them."""
    crates: frozenset[str]  # directories, workspace-relative
    files: frozenset[str]  # the pristine tree's files in it


class CrateMap:
    """The unchanged tree cut into crates, read once (warm_cache, before the workers fork): each crate directory's own
    files (a nested crate owns its own), the crates its manifest names by path, and the files every part holds."""

    def __init__(self, root: Path):
        import tomllib
        files = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs]
        self.dirs = {f[:-len("/Cargo.toml")] for f in files if f.endswith("/Cargo.toml")}
        self.own: dict[str, list[str]] = {d: [] for d in self.dirs}
        for f in files:
            if (d := owning_crate(f, self.dirs)) is not None:
                self.own[d].append(f)
        self.deps = {d: path_deps(root, d) for d in self.dirs}
        # The configuration, and what a rule's own settings name beside the code it judges: the trust assumptions, the
        # planted-control files. Read from the rule files, so a ledger that moves is followed.
        named: set[str] = set()
        for f in files:
            if f.startswith(RULE_FILES) and f.endswith(".toml"):
                for rule in tomllib.loads((root / f).read_text())["ast"]["rules"].values():
                    named |= {s.rstrip("/") for k, v in rule.items() if k not in ("include", "exclude") for s in strings_in(v)}
        code = {str(d) for f in files if f.endswith((".rs", "/Cargo.toml")) for d in Path(f).parents}
        inputs = {f for f in files if not f.endswith(".rs")} | {str(d) for f in files for d in Path(f).parents}
        inputs = (inputs - code) & named
        self.inputs = inputs
        self.shared = {f for f in files if "/" not in f or f.startswith(RULE_FILES) or f in inputs
                       or any(str(d) in inputs for d in Path(f).parents)}


def owning_crate(rel: str, dirs) -> str | None:
    """The crate directory of `dirs` that owns file `rel`: the nearest above it."""
    return next((d for d in map(str, Path(rel).parents) if d in dirs), None)


def path_deps(root: Path, crate: str) -> set[str]:
    """The crate directories `crate`'s manifest under `root` depends on by path (dev-dependencies too)."""
    import tomllib
    try:
        doc = tomllib.loads((root / crate / "Cargo.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return set()
    return {os.path.normpath(os.path.join(crate, spec["path"]))
            for table in ("dependencies", "dev-dependencies", "build-dependencies")
            for spec in doc.get(table, {}).values() if isinstance(spec, dict) and "path" in spec}


_CRATE_MAP: list[CrateMap] = []


def crate_map() -> CrateMap:
    if not _CRATE_MAP:
        _CRATE_MAP.append(CrateMap(pristine()))
    return _CRATE_MAP[0]


def link_files(src: Path, dst: Path, files) -> None:
    """Make `dst` a tree of hard links to `src`'s `files` (workspace-relative)."""
    made: set[str] = set()
    for f in files:
        d = os.path.dirname(f)
        if d not in made:
            os.makedirs(dst / d, exist_ok=True)
            made.add(d)
        os.link(src / f, dst / f)


def part_noise(part: Part, rules: tuple[str, ...]) -> frozenset[str]:
    """The finding lines `rules` give on the unchanged `part` alone and not on the unchanged whole tree: what is missing
    because the rest of the tree is (an `exclude` entry whose file is not there keeps out no finding). No plant made
    them, so Tree.vla drops them. Linted once per run and part, kept in a file the workers share."""
    key = hashlib.sha256(json.dumps([sorted(part.files), sorted(rules)]).encode()).hexdigest()
    d = pristine().parent / "parts"
    f = d / key
    if not f.exists():
        d.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="coral-part-", dir=d) as tmp:
            root = Path(tmp) / "coral"
            link_files(pristine(), root, part.files)
            lines = findings(Tree(root, copy=False).vla_run(rules=rules).stdout, warnings=True)
            (Path(tmp) / "lines").write_text(json.dumps(sorted(set(lines) - pristine_all())))
            os.replace(Path(tmp) / "lines", f)
    return frozenset(json.loads(f.read_text()))


LIVE_NAMES = re.compile(r" \(\d+ of \d+ names of this key live[^)]*\)")


def uncounted(line: str) -> str:
    """A finding without the count of live names that rule_names adds to it: a plant with a word that a rule names (`macro_rules`) changes
    the count in the lines of the names that the part lacks all the same, which would then look new."""
    return LIVE_NAMES.sub("", line)


def is_size_rule(rule: str) -> bool:
    """Whether `rule` is a size cap (rule instance `size`, a signed exception `size-<slug>`, or the hard file ceiling
    `size-hard` and its per-file ceilings `size-hard-<slug>`, config/lint-rules/)."""
    return rule == "size" or rule.startswith("size-")


def own_findings(lines: list[str], sizes: bool = False, planted: set[str] | frozenset = frozenset()) -> list[str]:
    """The findings a control judges: `lines` less the inherited count caps (EXCUSED) and, unless `sizes` (a size
    control), every size-cap finding. A control about rule X asserts X alone: a plant that adds a few lines to a crate
    sitting at its cap must not fail a control about another rule. The size
    controls (class Hygiene's size tests, class Clean) pass `sizes`, and
    `Hygiene.test_size_findings_reach_size_controls_only` checks a size finding is still seen by them and by no other
    control."""
    global _CAPS_OWED
    if _CAPS_OWED and any(is_size_rule(rule_of(e)) for e in lines):
        _CAPS_OWED = False
        if note := excuse_caps(pristine(), WS, os.environ.get(CAP_BASE_ENV, "")):
            print(note, flush=True)
    lines = [e for e in lines if e not in EXCUSED and (sizes or not is_size_rule(rule_of(e)))]
    # Main's own findings, listed in tools/lint_baseline.tsv (generated, never grows), are not the control's; except in
    # a file the control wrote from scratch (`planted`: Tree.touched less the files it only appended to or edited):
    # main's findings there are gone with the old text, and the planted finding can carry one's key. In an appended or
    # edited file main's findings remain beside the plant, so the counted drop leaves exactly the planted copy.
    table = baseline_table()
    import cap_delta  # on sys.path once baseline_table() has run
    kept = collections.Counter(cap_delta.bl_drop([e for e in lines if finding_path(e) not in planted],
                                                 cap_delta.bl_key, table)[0])
    out = []
    for e in lines:  # in the order verus-lint printed them
        if finding_path(e) in planted:
            out.append(e)
        elif kept[e] > 0:
            kept[e] -= 1
            out.append(e)
    return out


def finding_path(line: str) -> str:
    """The file a finding line names first (`error[rule]: <path>:<line>:<col>: ...`), or ""."""
    m = re.match(r"^\w+\[[^\]]+\]: ([^\s:]+)", line)
    return m[1] if m else ""


_BASELINE: list = []


def baseline_table():
    """tools/lint_baseline.tsv's keys, counted, read once (cap_delta.bl_load: a missing table excuses nothing)."""
    if not _BASELINE:
        sys.path.insert(0, str(HERE))
        import cap_delta
        _BASELINE.append(cap_delta.bl_load(HERE / "lint_baseline.tsv"))
    return _BASELINE[0]


NO_CLASS = re.compile(r"^error\[crate-classes\]: (\S+): crate `[^`]+` is in no class ")


def findings(stdout: str, warnings: bool = False) -> list[str]:
    """Deny-level finding lines of a verus-lint-ast run; with `warnings`, warn-level ones too."""
    pat = r"^(error|warning)\[" if warnings else r"^error\["
    return [line for line in stdout.splitlines() if re.match(pat, line)]


# The pre-merge bar judges the change, not the tree: tools/bar.sh's lint-tests sets CAP_BASE_ENV to the merge base
# (through lint_controls.sh, to test_lint.py only), and a count-cap finding the head inherits from it, over the cap
# there and not made worse here, is excused in every control (EXCUSED, which Tree.vla leaves out). The rule is
# lint.sh's own diff-scoped one (cap_delta.excused), so a cap main already broke fails no unrelated pull request.
# Unset (coral-next's gates-lint-controls, bar.sh --full, coral-main-tests): every cap is absolute here, and the
# absolute count gates (coral-next's gates-lint on the merge commit, coral-main-quick, the main watcher) name the
# commit that crossed it.
CAP_BASE_ENV = "CORAL_CONTROLS_BASE"
EXCUSED: frozenset[str] = frozenset()


def excuse_caps(tree: Path, repo: Path, base: str, baseline: list[str] | None = None) -> str:
    """Set EXCUSED for workspace copy `tree` against revision `base` of git workspace `repo` (the checkout `tree` was
    copied from), and return a NOTE naming what was excused (empty when nothing was).

    EXCUSED is the deny-level count-cap findings of `tree` (cap_delta.diff_scoped) that cap_delta.excused lets a pull
    request inherit: the same key is over its cap on `base` (linted with `tree`'s config, as cap_delta.py does) and its
    count on `tree` is not higher; each as the verus-lint text line Tree.vla compares. A finding new on `tree`, or one
    whose count grew, is never excused. `baseline` (the tree's text findings, warm_cache's): when it holds no count-cap
    finding nothing is run. Fails closed: no base, or a base that cannot be read or linted, leaves EXCUSED empty
    (every cap absolute)."""
    global EXCUSED
    EXCUSED = frozenset()
    if not base:
        return ""
    import cap_delta
    config = tree / "verus-lint.toml"
    have = cap_delta.config_rules(config)
    scoped = sorted(r for r in have if cap_delta.SIZE_RULE.match(r))
    if baseline is not None and not any(rule_of(e) in scoped for e in baseline if e.startswith("error[")):
        return ""
    rules = [a for r in scoped for a in ("--rule", r)]

    def cap_findings(ws: Path) -> tuple[list[dict] | None, str]:
        r = subprocess.run([*vla_cmd(), "--config", str(config), "--workspace", str(ws), "--format", "json", *rules],
                           capture_output=True, text=True)
        return (json.loads(r.stdout or "[]"), "") if r.returncode in (0, 1) else (None, r.stderr.strip())

    head, why = cap_findings(tree)
    if head is None:
        return f"test_lint: NOTE: cannot lint {tree}'s count caps ({why}); every count cap is absolute"
    head = [d for d in head if d.get("level") == "deny" and cap_delta.cap_key(d) is not None]
    if not head:
        return ""
    with tempfile.TemporaryDirectory(prefix="controls-cap-base-") as tmp:
        try:
            bws, why = cap_delta.archived(repo, base, tmp)
        except subprocess.CalledProcessError as e:
            bws, why = None, str(e)
        found, why = cap_findings(bws) if bws is not None else (None, why)
    if found is None:
        return f"test_lint: NOTE: cannot lint base {base} ({why}); every count cap is absolute"
    pairs = cap_delta.excused(head, found)
    EXCUSED = frozenset(cap_delta.render(d).splitlines()[0] for d, _ in pairs)
    return "\n".join(f"test_lint: {note} (excused in the controls against {CAP_BASE_ENV}={base})" for _, note in pairs)

class Tree:
    """A copy of coral to plant violations in: hardlinks to the pristine copy. Change files only through the methods
    below, which replace a file (a new inode) instead of writing through the shared link; the pristine files are
    read-only, so a direct write fails instead of leaking into other tests.

    Each process links the tree once ([`Tree.shared`]); [`Tree.reset`] then undoes only the files and directories the
    test wrote, so a test costs I/O in the files it plants, not in the size of the tree (a link copy per test put
    the CI host's disk metadata at load 800 with 28 parallel runs)."""

    def __init__(self, root: Path, copy: bool = True):
        self.root = root
        self.touched: set[str] = set()
        self.kept: set[str] = set()  # touched files whose pristine text stays (append, edit): main's findings remain
        self.edited: set[str] = set()  # touched files with text of theirs replaced or gone (edit, remove, a rewrite)
        self.made: set[Path] = set()
        self.whole = False  # a control sets it to have the whole tree linted (see part())
        self.plants_only = False  # one that changes a trust assumption's line, or adds a file beside those, and judges its plants alone sets it (see part())
        self.judges: tuple[str, ...] = ()  # one that changes a rule's list and judges the real code of these files sets it (see part())
        if copy:
            subprocess.run(["cp", "-al", str(pristine()), str(root)], check=True)

    @staticmethod
    def shared() -> "Tree":
        """This process's tree (made on first use, removed at exit), reset to pristine."""
        pid = os.getpid()
        if pid not in _SHARED:
            d = Path(tempfile.mkdtemp(prefix="coral-tree-"))
            atexit.register(lambda: os.getpid() == pid and shutil.rmtree(d, ignore_errors=True))
            _SHARED[pid] = Tree(d / "coral")
        return _SHARED[pid]

    @staticmethod
    def few_crates(root: Path) -> "Tree":
        """A tree of the lint configuration and the crates of STATE, PLUGIN and SPEC only, for a test of the cache's
        key: which entry a run reads depends on the file, its crate, the config and the binary, never on how many
        files there are, and a cold parse of these takes under a second (the whole tree's takes 37 CPU-s, which on a
        loaded slot passed the 60 s limit of a test)."""
        m = crate_map()
        link_files(pristine(), root, m.shared.union(*(m.own[owning_crate(f, m.dirs)] for f in (STATE, PLUGIN, SPEC))))
        return Tree(root, copy=False)

    @staticmethod
    def one_crate(root: Path, file: str) -> "Tree":
        """A workspace of the crate that owns `file` alone, with its planted controls, for a refusal by `cargo verus-mutants list`: that reads
        every source of the workspace on one core (15 s over the whole tree), and a test that asked it twice passed its limit of 60 s on
        a loaded host. The crate must depend on no other crate here: cargo refuses the tree if it does."""
        m = crate_map()
        crate = owning_crate(file, m.dirs)
        controls = f"config/planted-faults/PF-{Tree(pristine(), copy=False).package(crate)}."
        link_files(pristine(), root, m.own[crate] + [f for f in m.shared if not f.startswith("config/planted-faults/") or f.startswith(controls)])
        t = Tree(root, copy=False)
        texts = {f: (root / f).read_text() for f in ("Cargo.toml", "Cargo.lock", ".verus-mutants.toml")}
        # The lists that name other crates: the workspace's, and the proofs whose vacuity probe goes another way.
        for f, key, entry in (("Cargo.toml", "members", f'    "{crate}",\n'), ("Cargo.toml", "exclude", ""),
                              (".verus-mutants.toml", "vacuity_before_reveals", "")):
            texts[f], n = re.subn(rf"^{key} = \[\n.*?^\]", lambda _: f"{key} = [\n{entry}]", texts[f], flags=re.S | re.M)
            assert n == 1, f"{key}: {n} lists in {f}"
        # Files of this tree's own, not links to the read-only pristine ones: cargo takes the crates that are not here out of the lock file.
        for f, text in texts.items():
            (root / f).unlink()
            (root / f).write_text(text)
        return t

    def reset(self) -> None:
        """Put back every file the test wrote (relink it from pristine, or delete it if new), delete the directories
        it made, and relink Cargo.lock (cargo may rewrite it beside a planted manifest)."""
        base = pristine()
        for rel in self.touched | {"Cargo.lock"}:
            p, orig = self.root / rel, base / rel
            if p.exists() or p.is_symlink():
                if orig.exists() and os.path.samefile(p, orig):
                    continue
                p.unlink()
            if orig.exists():
                os.link(orig, p)
        for d in sorted(self.made, key=lambda d: len(d.parts), reverse=True):
            shutil.rmtree(d, ignore_errors=True)
        for extra in {e.name for e in self.root.iterdir()} - {e.name for e in base.iterdir()}:
            shutil.rmtree(self.root / extra, ignore_errors=True)  # a tool's cache or output directory
        self.touched.clear()
        self.whole, self.plants_only, self.judges = False, False, ()
        self.kept.clear()
        self.edited.clear()
        self.made.clear()

    def write(self, rel: str, text: str) -> None:
        """Write `rel`. A file of the unchanged tree written as it stands is refused: a control that puts one text in the place of another plants
        nothing where that text is gone. To add nothing on purpose, as the case without a plant does, is `append` with no text."""
        at = self.root / rel
        assert not ((pristine() / rel).is_file() and at.is_file()) or at.read_text() != text, \
            f"{rel} is written as it was, so nothing is planted: the control's text is not in it any more"
        self._put(rel, text)

    def _put(self, rel: str, text: str) -> None:
        check_found(rel)
        self.kept.discard(rel)
        p = self.root / rel
        missing = [d for d in [p.parent, *p.parent.parents] if not d.exists()]
        p.parent.mkdir(parents=True, exist_ok=True)
        if missing:
            self.made.add(missing[-1])
        self.touched.add(rel)
        if p.exists():
            self.edited.add(rel)
            p.unlink()
        p.write_text(text)

    def append(self, rel: str, text: str) -> None:
        edited = rel in self.edited
        self.there(rel)
        self._put(rel, (self.root / rel).read_text() + text)
        self.kept.add(rel)
        if not edited:
            self.edited.discard(rel)

    def new_module(self, rel: str, text: str) -> None:
        """Write a new source file beside its crate's `lib.rs` and declare it there: a file no `mod` line names is a finding of
        its own (unread-mod). `tests.rs` is declared for tests only."""
        root, name = rel.rsplit("/", 1)
        assert root.endswith("/src") and not (self.root / rel).exists(), f"{rel} is no new file beside a lib.rs"
        self.write(rel, text)
        self.append(f"{root}/lib.rs", ("#[cfg(test)]\n" if name == "tests.rs" else "") + f"mod {name.removesuffix('.rs')};\n")

    def there(self, rel: str) -> None:
        """Fail with the reason when the file a control adds to or edits is not in the tree."""
        check_found(rel)
        assert (self.root / rel).is_file(), f"this control plants in {rel}, which is not in the tree: name what took its place"

    def remove(self, rel: str) -> None:
        """Delete a file (reset links it back from pristine)."""
        self.there(rel)
        self.touched.add(rel)
        self.edited.add(rel)
        (self.root / rel).unlink()

    def edit(self, rel: str, old: str, new: str) -> None:
        self.there(rel)
        t = (self.root / rel).read_text()
        assert old in t, f"{old!r} not in {rel}"
        self.write(rel, t.replace(old, new, 1))
        self.kept.add(rel)

    def package(self, rel: str) -> str:
        self.there(f"{rel}/Cargo.toml")
        m = re.search(r'^name\s*=\s*"([^"]+)"', (self.root / rel / "Cargo.toml").read_text(), re.M)
        assert m, rel
        return m.group(1)

    def dep_line(self, src: str, line: str, section: str = "dependencies") -> None:
        """Add `line` to the `[section]` table of crate dir `src`'s manifest (appending the table if missing)."""
        rel = f"{src}/Cargo.toml"
        self.there(rel)
        t = (self.root / rel).read_text()
        header = f"[{section}]\n"
        t = t.replace(header, header + line + "\n", 1) if header in t else t + "\n" + header + line + "\n"
        self.write(rel, t)

    def add_dep(self, src: str, dst: str, section: str = "dependencies") -> None:
        """Add a path dependency of crate dir `src` on crate dir `dst` (both workspace-relative)."""
        up = "/".join([".."] * len(Path(src).parts))
        self.dep_line(src, f'{self.package(dst)} = {{ path = "{up}/{dst}" }}', section)

    def new_crate(self, rel: str, name: str, deps: list[str] = (), files: dict[str, str] | None = None) -> None:
        self.write(f"{rel}/Cargo.toml", f'[package]\nname = "{name}"\nversion = "0.0.0"\nedition = "2021"\n\n[dependencies]\n')
        self.member(rel)
        for d in deps:
            self.add_dep(rel, d)
        for f, text in (files or {"src/lib.rs": ""}).items():
            self.write(f"{rel}/{f}", text)

    def member(self, rel: str) -> None:
        """Make crate dir `rel` a workspace member, by its own entry (beside the globs: `rel` may be where none reaches)."""
        text = (self.root / "Cargo.toml").read_text()
        if f'    "{rel}",\n' not in text:
            self.edit("Cargo.toml", "members = [\n", f'members = [\n    "{rel}",\n')

    def vla(self, warnings: bool = False, sizes: bool = False, rules: tuple[str, ...] = ()) -> list[str]:
        """Deny-level findings; with `warnings`, warn-level ones too (rules that are still at warn while their
        tracked findings are fixed). A count-cap finding in EXCUSED (inherited from the bar's merge base, see
        excuse_caps) is left out, and so is every size-cap finding unless `sizes` (own_findings: only a size control
        judges the caps). So is the finding that a crate the plant brings has no class (crate-classes): a control about
        another rule need not list its crate, and class CrateClasses reads vla_run, which leaves nothing out.
        `rules`: run only these rule instances or kinds (see vla_run).

        verus-lint runs over the part of the tree the plant can reach (see part()), not the whole tree: loading every
        file again for each of the suite's lint runs was most of its CPU. What the unchanged part alone reports and
        the whole tree does not is dropped (part_noise), and what a rule of ASKS_ALL_CODE says there: a control about one names it."""
        part = self.part(rules)
        if part is None:
            lines = findings(self.vla_run(rules=rules).stdout, warnings)
        else:
            with tempfile.TemporaryDirectory(prefix="part-", dir=self.root.parent) as tmp:
                small = Tree(Path(tmp) / "coral", copy=False)
                planted = {f for f in self.touched if (self.root / f).exists()}
                link_files(self.root, small.root, (part.files - self.touched) | planted)
                noise = {uncounted(e) for e in part_noise(part, rules)}
                lines = [e for e in findings(small.vla_run(rules=rules).stdout, warnings) if uncounted(e) not in noise and kinds().get(rule_of(e)) not in ASKS_ALL_CODE]
        new = {f.removesuffix("/Cargo.toml") for f in self.touched
               if f.endswith("/Cargo.toml") and not (pristine() / f).exists()}
        lines = [e for e in lines if not ((m := NO_CLASS.match(e)) and m[1] in new)]
        return own_findings(lines, sizes, frozenset(self.touched - self.kept))

    def part(self, rules: tuple[str, ...]) -> Part | None:
        """The part of the tree a run of `rules` needs to judge the plant, or None for the whole tree. verus-lint says
        what each rule reads (`--list-rules`): a file or a crate, then the crates that own the touched files are enough;
        the workspace (or every rule runs), then also every crate those depend on, whose definitions the plant can name.
        The whole tree when the plant changes the lint configuration or a line of a trust assumption, whose entries name any
        file (a line it adds names the plant), or touches no crate, and when the control asks for it (`whole`): one whose
        rule relates the plant to a crate it does not depend on and does not touch. A control that changes an assumption's line to name its
        own plant, or adds such a file, and judges findings about its plants alone, says so (`plants_only`): the crates of the plants are enough. One that takes
        an entry out of a rule's list, to see that the rule finds the real code it stood for, names that code's files (`judges`): their
        crates are enough, whatever lines of the configuration it changes."""
        m = crate_map()
        dirs = m.dirs | {f[:-len("/Cargo.toml")] for f in self.touched if f.endswith("/Cargo.toml")}
        dirs = {d for d in dirs if (self.root / d / "Cargo.toml").exists()}
        crates: set[str] = {d for f in self.judges if (d := owning_crate(f, dirs))}
        assert len(self.judges) == 0 or crates, f"no crate owns {self.judges}"
        for f in self.touched - {"Cargo.toml", "Cargo.lock"}:
            if self.judges and f in m.shared:
                continue
            if f in m.shared and "/" in f and (f not in self.edited or self.plants_only) and not f.startswith(RULE_FILES):
                continue  # a trust assumption or planted-control file with a line added (or changed, `plants_only`): in every part
            if self.plants_only and f not in m.shared and any(str(d) in m.inputs for d in Path(f).parents):
                continue  # a new file beside those: the part has it, and it names the plants alone
            if f in m.shared:
                return None
            d = owning_crate(f, dirs)
            if d is None:
                return None
            crates.add(d)
        if self.whole or not crates or ASKS_ALL_CODE & {kinds().get(r, r) for r in rules}:
            return None
        if not rules or _WORKSPACE_KINDS & {kinds().get(r, r) for r in rules}:
            todo = list(crates)
            while todo:
                d = todo.pop()
                deps = path_deps(self.root, d) if f"{d}/Cargo.toml" in self.touched else m.deps.get(d, set())
                todo += deps - crates
                crates |= deps
        return Part(frozenset(crates), frozenset(m.shared.union(*(m.own.get(d, ()) for d in crates))))

    def vla_run(self, threads: int | None = None, cache: Path | None = None,
                vla: str | None = None, rules: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
        """One verus-lint-ast run over this tree with the shared cache (rc 0 or 1); `threads` overrides the rayon
        thread count the process inherits, `cache` the cache directory (the cache controls use a private one, whose
        hit and miss counts no other run moves), `vla` the binary. `rules` (instance or kind ids): only those run
        (`--rule`), and a file that does not parse is still reported (rule `parse`). A run's fixed cost is loading
        the tree from the cache (about 1.5 CPU-s); every rule instance adds its own, and all together about 3.5
        CPU-s more, so a control that judges one rule's findings runs only that rule's kind (siblings())."""
        env = None if threads is None else {**os.environ, "RAYON_NUM_THREADS": str(threads)}
        cmd = vla_cmd() if cache is None else [tools()["VERUS_LINT_AST"], "--parse-cache", str(cache)]
        if vla is not None:
            cmd[0] = vla
        r = subprocess.run([*cmd, "--config", str(self.root / "verus-lint.toml"), "--workspace", str(self.root),
                            *(a for rule in rules for a in ("--rule", rule))],
                           capture_output=True, text=True, env=env)
        assert r.returncode in (0, 1), r.stdout + r.stderr
        return r

    @contextlib.contextmanager
    def alone(self, *crates: str):
        """A tree of `crates`, with what the test wrote in them, the lint configuration and the trust assumptions, and no other crate: for a
        control that judges crates of its own or compares one crate with itself, and reads no finding about the rest."""
        m = crate_map()
        files = m.shared.union(*(m.own.get(c, ()) for c in crates)) - self.touched
        files |= {f for f in self.touched if (self.root / f).exists() and (f in m.shared or f.startswith(tuple(f"{c}/" for c in crates)))}
        with tempfile.TemporaryDirectory(prefix="alone-", dir=self.root.parent) as tmp:
            link_files(self.root, Path(tmp) / "coral", files)
            yield Tree(Path(tmp) / "coral", copy=False)

    def planted_sites(self) -> subprocess.CompletedProcess:
        """lint.sh's planted-control step: `cargo verus-mutants list --planted-only` (no build)."""
        return subprocess.run([tools()["VERUS_MUTANTS"], "verus-mutants", "list", "--planted-only", "--manifest-path",
                               str(self.root)], capture_output=True, text=True)

    def manual_anchors(self) -> subprocess.CompletedProcess:
        """lint.sh's manual-mutant anchor check (sites step): `cargo verus-mutants list --manual-only` (no build)."""
        return subprocess.run([tools()["VERUS_MUTANTS"], "verus-mutants", "list", "--manual-only", "--manifest-path",
                               str(self.root)], capture_output=True, text=True)

    def strata(self, whole: bool = False) -> list[str]:
        """cargo-strata's findings that the plant adds to those of the unchanged tree, or `whole`, all: an edge that the tree lacks a line
        for is the tree's, and class Clean alone asks that it has none."""
        r = subprocess.run([tools()["STRATA"], "strata", "check", "--manifest-path", str(self.root / "Cargo.toml"),
                            "--config", str(self.root / "strata.toml")], capture_output=True, text=True)
        assert r.returncode in (0, 1), r.stdout + r.stderr
        found = [line for line in r.stdout.splitlines() if line.startswith("error[")]
        return found if whole else beyond(found, strata_of_the_tree)


def beyond(found: list[str], of_the_tree: Callable[[], Counter[str]]) -> list[str]:
    """What stands in `found` more often than in the unchanged tree's findings, which are asked only if there is any. A plant whose line has
    the very words of one of the tree's still counts. Lines of a file are left out of the words: a plant above one of the tree's moves it."""
    if not found:
        return []
    words = functools.partial(re.compile(r":\d+(?::\d+)?(?=:)").sub, "")
    left, out = Counter(map(words, of_the_tree().elements())), []
    for line in found:
        if left[words(line)]:
            left[words(line)] -= 1
        else:
            out.append(line)
    return out


@functools.cache
def strata_of_the_tree() -> Counter[str]:
    """cargo-strata's findings with nothing planted, once a process."""
    return Counter(Tree(pristine(), copy=False).strata(whole=True))


def rule_of(line: str) -> str:
    return line.split("[", 1)[1].split("]", 1)[0]


class Cases(unittest.TestCase):
    """A test case whose loops the parallel runner can deal out, one item a process."""

    def cases(self, items):
        """Yield each item on a fresh tree (wrap the body in `self.subTest`). The parallel runner runs case k of a
        test in its own process (CASE_SHARD = k), so a test with many cases costs about one case of wall time."""
        global CASE_COUNT
        items = list(items)
        CASE_COUNT = max(CASE_COUNT, len(items))
        for k, item in enumerate(items):
            if CASE_SHARD is None or k == CASE_SHARD:
                self.tearDown()
                self.setUp()
                yield item


class Base(Cases):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Tree.shared()

    def tearDown(self):
        self.t.reset()
        self._tmp.cleanup()

    def only_vla(self, rule: str, needle: str) -> None:
        """The plant adds findings of `rule` only. A rule at deny prints them as errors; a rule at warn (the style
        ratchets: size, workspace-docs) prints them as warnings. Both are judged against the unchanged tree's findings
        (class Clean alone checks that it has none). The control checks the rule still finds the plant at either level.
        One run of `rule`'s siblings (see siblings()): the plant must be found by `rule` and by no other instance of
        its kind, and the line must name what was planted; a plant that breaks the file's syntax still fails (rule
        `parse`)."""
        sizes = is_size_rule(rule)
        base = pristine_all()
        both = [e for e in self.t.vla(warnings=True, sizes=sizes, rules=siblings(rule)) if e not in base]
        errs = [e for e in both if e.startswith("error[")] or both
        self.assertTrue(errs, f"expected a {rule} finding, got none")
        self.assertEqual({rule_of(e) for e in errs}, {rule}, "\n".join(errs))
        self.assertTrue(any(needle in e for e in errs), f"no {rule} line mentions {needle!r}:\n" + "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def list_trusted_item(self, row: str, path: str, item: str = "".join(("plant", "ed"))) -> None:
        """List `item` (at `path`) in trust assumption `row`'s file, as its own Items table: a control that plants an
        `external_body` tagged with a real assumption then trips only the rule it plants for, not the item check
        (verus-lint require_tag items: the tag's assumption must list the tagged function). The default item, the controls'
        planted fn, is built from parts: a bare string literal naming a file stem is a control-selection anchor."""
        table = f"\n| Name | File | Items |\n| --- | --- | --- |\n| `{row}` | `{path}` | `{item}` |\n"
        self.t.append(trust_assumption(row), table)

    def clean_vla(self, sizes: bool = False, rule: str = "") -> None:
        """The plant adds no deny-level finding to the unchanged tree's (class Clean checks that tree). `rule`: the one the
        control is about, so its kind alone runs (siblings()). Name it for a plant in a crate that depends on most others:
        with every rule its part is nearly the whole tree, 15 to 60 s on a busy host (three tests cut at their limit)."""
        base = pristine_all()
        self.assertTrue(self.t.touched, "nothing is planted: this compares the unchanged tree with itself")
        self.assertEqual([e for e in self.t.vla(sizes=sizes, rules=siblings(rule) if rule else ()) if e not in base], [])

    BASELINE: list[str] | None = None

    def new_findings(self, rules: tuple[str, ...] = ()) -> list[str]:
        """Findings at either level that the unchanged tree does not have (of `rules` only, when given)."""
        return [e for e in self.t.vla(warnings=True, rules=rules) if e not in pristine_all()]

    def only_new(self, rule: str, needle: str) -> None:
        """The plant adds findings of `rule` only, at deny or warn (a rule is at warn until its tracked findings are
        fixed; this control holds either way). One run of `rule`'s siblings, as only_vla."""
        errs = self.new_findings(rules=siblings(rule))
        self.assertTrue(errs, f"expected a {rule} finding, got none")
        self.assertEqual({rule_of(e) for e in errs}, {rule}, "\n".join(errs))
        self.assertTrue(any(needle in e for e in errs), f"no {rule} line mentions {needle!r}:\n" + "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def no_new(self) -> None:
        self.assertEqual(self.new_findings(), [])

    def application(self, uses: tuple[str, ...] = (), at: str = "engines/planted/mi210") -> str:
        """A planted application at `at`, with a layer of its own that may use the layers `uses`: every real one uses the shared boot and its card, so a dependency of
        theirs on it would be a circle, which cargo refuses before any rule is asked."""
        self.t.new_crate(at, "coral-planted-" + "-".join(at.split("/")[1:]))
        self.t.write("config/layers/999-planted-application.toml", f'[[layer]]\nname = "{at}"\ndir = "{at}"\nmay_depend_on = {json.dumps(list(uses))}\n')
        return at

    def only_strata(self, needle: str, also: str = "") -> None:
        errs = self.t.strata()
        self.assertTrue(errs, "expected a cargo-strata violation, got none")
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(needle, errs[0])
        self.assertIn(also, errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")


# --- the real files a control plants in, found by what they are and never named by a repository path ----------------
#
# A control must judge the real server, engine or backend, but where such a file lies is not its business: a move of the
# server's root file must not break it. So it names the crate, and a file beside the crate root by the text
# or the rule that makes it the one. A finder that finds nothing gives a path starting with GONE, which Tree refuses with
# the reason (check_found): that control fails and says so, the others run. test_lint.py's anchor_sites() evaluates each
# call with constant arguments, so an edit of the file found selects the controls that plant in it.

GONE = "gone: "


@functools.cache
def crates_by_name() -> dict[str, str]:
    """Each package under the workspace with its directory (workspace-relative), read from the manifests."""
    import tomllib
    out: dict[str, str] = {}
    for d, dirs, files in os.walk(WS):
        dirs[:] = sorted(x for x in dirs if x not in IGNORED and x != "src")
        if "Cargo.toml" in files and d != str(WS):
            with open(os.path.join(d, "Cargo.toml"), "rb") as f:
                name = tomllib.load(f).get("package", {}).get("name")
            if name:
                out[name] = os.path.relpath(d, WS)
    return out


def crate_path(name: str, file: str = "") -> str:
    """The directory of the crate named `name`, or `file` in it (which a control may be about to write)."""
    d = crates_by_name().get(name)
    if d is None:
        return f"{GONE}no crate of the workspace is named {name}; name the crate that took its place"
    return f"{d}/{file}" if file else d


@functools.cache
def module_of(name: str, text: str = "") -> str:
    """The first source file by path, beside the crate root and outside test code, of the crate named `name` that holds
    `text`: another file of the crate, or the one home of a type or a call."""
    d = crates_by_name().get(name)
    if d is None:
        return crate_path(name)
    for f in sorted((WS / d / "src").rglob("*.rs")):
        rel = f.relative_to(WS / d / "src").as_posix()
        if rel not in ("lib.rs", "main.rs") and not re.search(r"(^|[/_])(tests?|bin)(\.rs$|/)", rel) and text in f.read_text():
            return f"{d}/src/{rel}"
    return f"{GONE}no source file of crate {name} beside its root holds {text!r}; name what this control plants beside"


@functools.cache
def listed_file(rule: str, name: str, key: str = "exclude") -> str:
    """The first file of the crate named `name` that a string under `key` in rule instance `rule`'s own configuration
    names (a path or a glob)."""
    d = crates_by_name().get(name)
    if d is None:
        return crate_path(name)
    for entry in strings_in(rule_config(rule).get(key, [])):
        if entry.startswith(f"{d}/"):
            for f in sorted(WS.glob(entry)):
                if f.is_file():
                    return f.relative_to(WS).as_posix()
    return f"{GONE}rule {rule}'s {key} list names no file of crate {name}; its rule file or this control is stale"


def strings_in(v) -> list[str]:
    """Every string in a parsed TOML value, in order."""
    if isinstance(v, str):
        return [v]
    return [s for x in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else ()) for s in strings_in(x)]


def rule_config(rule: str) -> dict:
    """Rule instance `rule` of its own file config/lint-rules/<rule>.toml, or {} when there is none."""
    import tomllib
    f = WS / RULE_FILES / f"{rule}.toml"
    return tomllib.loads(f.read_text())["ast"]["rules"][rule] if f.is_file() else {}


def ledger_dir() -> str:
    """The directory of the trust assumptions, one file each, as the rule that reads their tags names it."""
    return rule_config("trust-catalog")["require_tag"]["ledger"]


def ledger_text() -> str:
    """The file beside ledger_dir() that explains the assumptions."""
    return f"{ledger_dir().rpartition('/')[0]}/README.md"


def crate_row(name: str) -> str:
    """The file of the trust assumption of the crate named `name`: a crate's assumption is filed under the crate's directory."""
    d = crate_path(name)
    return d if d.startswith(GONE) else trust_assumption(d)


def trust_assumption(row: str) -> str:
    """The file of trust assumption `row`."""
    rel = f"{ledger_dir()}/{row}.md"
    return rel if (WS / rel).is_file() else f"{GONE}there is no trust assumption file {rel}; name the row that took its place"


def check_found(rel: str) -> None:
    """Fail the control that plants in a file no finder found, or in one that is not there."""
    assert not rel.startswith(GONE), f"this control has no file to plant in: {rel[len(GONE):]}"


def lint_rules() -> dict:
    """Every rule instance, by id: each file in config/lint-rules/ holds one."""
    import tomllib
    rules: dict = {}
    for f in sorted((WS / "config/lint-rules").glob("*.toml")):
        rules.update(tomllib.loads(f.read_text())["ast"]["rules"])
    return rules


SPEC = module_of("coral-collections", "spec fn")
MEMORY = crate_path("coral-collections", "src/lib.rs")
# The mint crate: the one place outside the FFI crates where a tagged external_body passes tcb-external-body.
MINT = crate_path("coral-driver-ffi", "src/lib.rs")
DRIVER = crate_path("coral-driver-hip", "src/lib.rs")  # a file that may hold what Verus is told to believe
STATE = crate_path("coral-kernel-manifest", "src/lib.rs")
PLUGIN = crate_path("coral-frontend-openai", "src/lib.rs")
ENGINE = module_of("coral-frontend-openai")
# A verified core file outside support/sha256 and support/math (judged by the core rules: mints, anti-forgery, nlarith).
CORE_LIB = crate_path("coral-spec", "src/lib.rs")


class LayersCase(Base):
    """cargo-strata: the crate DAG of strata.toml and config/layers/.

    The base of the Layers* control classes (lint_tests/test_layers_*.py): the helpers more than one of them uses."""

    def edge(self, src: str, dst: str, section: str = "dependencies") -> None:
        """The planted edge is refused by the layer axis, exactly once. Any other finding must come from the same edge:
        either the tier axis's (strata.toml `[[group]]`: core <- runtime <- std/<kind> <- engines <- cli), or another crate
        that already depends on `src` and so gains a path to `dst` (a std plugin reaching coral-runtime-execution through it)."""
        self.t.add_dep(src, dst, section)
        errs = self.t.strata()
        layer = [e for e in errs if "may depend on" in e]
        self.assertEqual(len(layer), 1, "\n".join(errs))
        # Reaching the execution crate also reaches its runtime dependencies.
        reached = {self.t.package(dst)}
        if dst == "runtime/execution":
            reached.update(self.t.package(d) for d in path_deps(self.t.root, dst) if d.startswith("runtime/"))
        for e in errs:  # the same edge may also break the tier axis, or give another crate a path to `dst`
            self.assertTrue(e in layer or rule_of(e) == "group" or any(f"`{name}`" in e for name in reached), e)
        self.assertIn(f"`{self.t.package(src)}` -> `{self.t.package(dst)}`", layer[0])
        self.assertIn("may depend on", layer[0])
        print(f"  [{self._testMethodName}] rejected as expected: {layer[0]}")

    # std's IO modules in every spelling: `std::net`, `::std::net`, and a grouped `use std::{io, net}`.
    IO_MODS = r"(?:net|fs|process|io|os)"

    IO_USE = re.compile(rf"(?<![\w:])(?:::)?std::{IO_MODS}\b|(?<![\w:])(?:::)?std::\{{[^}}]*\b{IO_MODS}\b")


# --- planted trait impls: the ghost items of a trait, read from its own definition ---------------------------------

GHOST_KINDS = {"spec": "open spec fn {sig} {{ arbitrary() }}", "proof": "proof fn {sig} {{}}"}
CLAUSES = re.compile(r"\b(?:requires|ensures|recommends|decreases|opens_invariants|no_unwind|returns)\b")


def trait_ghost_items(path: Path, trait: str) -> list[tuple[str, str]]:
    """(kind, signature) of each ghost item of `pub trait <trait>` in `path` that has no default body: kind "spec" or
    "proof", the signature from the fn name to the end of its return type, exactly as the trait writes it (comments
    and the requires/ensures clauses dropped). Exec fns are skipped: ghost-trait-impls judges only ghost items.
    Fails closed (ValueError) when the trait, its closing brace, an item's end or any ghost item cannot be read."""
    text = "\n".join(re.sub(r"//.*$", "", ln) for ln in path.read_text(encoding="utf-8").splitlines())
    m = re.search(rf"\bpub\s+trait\s+{re.escape(trait)}\b[^{{;]*\{{", text)
    if m is None:
        raise ValueError(f"{path}: no `pub trait {trait}`")
    depth, i = 1, m.end()
    while depth and i < len(text):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    if depth:
        raise ValueError(f"{path}: `pub trait {trait}` has no closing brace")
    body, items, pos = text[m.end():i - 1], [], 0
    head = re.compile(r"(?:^|[;}\n])\s*((?:#\[[^\]]*\]\s*)*)((?:\w+\s+)*?)fn\s+(\w+)")
    next_item = re.compile(r"\s*(?:#\[|(?:\w+\s+)*fn\s|$)")
    while (h := head.search(body, pos)) is not None:
        mods, name = h.group(2).split(), h.group(3)
        if set(mods) - {"spec", "proof", "exec", "open", "closed", "pub", "uninterp"}:
            raise ValueError(f"{path}: `{trait}::{name}`: unknown modifiers {mods}")
        # The item ends at a `;` outside every bracket (no default body) or at the `}` that closes a body and is
        # followed by the next item or the trait's end (a brace in a requires/ensures expression is followed by more
        # of the clause).
        start, j, d, end, has_body = h.start(3), h.end(3), 0, None, False
        while j < len(body):
            ch = body[j]
            if ch in "([{":
                d += 1
            elif ch in ")]}":
                d -= 1
                if d == 0 and ch == "}" and next_item.match(body, j + 1):
                    end, has_body = j, True
                    break
            elif ch == ";" and d == 0:
                end = j
                break
            j += 1
        if end is None or d < 0:
            raise ValueError(f"{path}: `{trait}::{name}` has no end (`;` or a body)")
        pos = end + 1
        kind = next((k for k in ("spec", "proof") if k in mods), None)
        if kind is None or has_body:
            continue
        sig = body[start:end]
        c = CLAUSES.search(sig)
        if c is None and "{" in sig:
            raise ValueError(f"{path}: `{trait}::{name}`: a brace outside its clauses")
        items.append((kind, " ".join((sig[:c.start()] if c else sig).split())))
    if not items:
        raise ValueError(f"{path}: `pub trait {trait}` has no ghost item without a default body")
    return items


def ghost_impl(path: Path, trait: str, ty: str, bodies: dict[str, str] | None = None, extra: str = "") -> str:
    """`impl <trait> for <ty> { ... }` defining every ghost item of the trait as its definition in `path` writes it
    (trait_ghost_items), with an `arbitrary()` body for a spec fn and an empty one for a proof fn, so a planted impl
    never misses an item the trait gained (which ghost-trait-impls would also refuse). `bodies` replaces a spec fn's
    body by name (the planted defect); `extra` is appended inside the impl."""
    bodies = dict(bodies or {})
    out = []
    for kind, sig in trait_ghost_items(path, trait):
        name = sig.split("(", 1)[0].split("<", 1)[0].strip()
        if kind == "spec" and name in bodies:
            out.append(f"open spec fn {sig} {{ {bodies.pop(name)} }}")
        else:
            out.append(GHOST_KINDS[kind].format(sig=sig))
    if bodies:
        raise ValueError(f"ghost_impl: {trait} has no spec fn {sorted(bodies)}")
    return f"impl {trait} for {ty} {{\n" + "".join(x + "\n" for x in out) + extra + "}"


# --- the suite's layout (tools/test_lint.py checks it before it loads a control) -------------------------------------

LINT_TESTS = Path(__file__).resolve().parent
HARNESS = Path(__file__).resolve().name


def with_family(ids: set[str]) -> set[str]:
    """The rule ids `ids`, and for a file's own line ceiling (size-hard-<file>, one for each file until it is split) the rule that it is an instance of: size-hard's
    controls hold each of them, read from the rule files. Of no other rule: an instance with settings of its own needs a control that names it."""
    return ids | {"size-hard" for i in ids if i.startswith("size-hard-")}


def control_files(d: Path = LINT_TESTS) -> list[Path]:
    """The control files, found by glob: every lint_tests/test_*.py. There is no list of them to edit."""
    return sorted(p.resolve() for p in d.glob("test_*.py"))


def suite_files(d: Path = LINT_TESTS) -> list[Path]:
    """This harness and every control file (the runner adds itself): the sources whose literals give the control
    anchors and whose code plan() attributes."""
    return [(d / HARNESS).resolve(), *control_files(d)]


def layout_problems(runner: Path, d: Path = LINT_TESTS) -> list[str]:
    """Why the suite's layout breaks its rules, or []: the runner and this harness define no test (a test goes in a
    control file, never back into one shared file); every .py file here is this harness or a control file; a control
    file imports no other control file (its tests are exactly its classes', so an edit to it selects only them); and
    no two control files define a class of the same name (a test's id is `Class.test_name`)."""
    import ast
    errs: list[str] = []
    for p in (runner, d / HARNESS):
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        for c in ast.walk(tree):  # a test: a `test*` method of a class with a base (unittest's own rule, read
            if not isinstance(c, ast.ClassDef) or not c.bases:  # without resolving the base)
                continue
            for n in c.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                    errs.append(f"{p.name}:{n.lineno}: defines test `{c.name}.{n.name}`; put it in a control file "
                                f"{d.name}/test_<name>.py (one per lint)")
    for p in sorted(d.glob("*.py")):
        if p.name != HARNESS and not p.name.startswith("test_"):
            errs.append(f"{d.name}/{p.name}: not a control file (test_*.py) or {HARNESS}; shared helpers go in "
                        f"{HARNESS}, a control's own helpers in its file")
    owner: dict[str, str] = {}
    local = {p.stem for p in d.glob("*.py")} - {Path(HARNESS).stem}
    for p in control_files(d):
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            for m in mods:
                if m.split(".")[0] in local:
                    errs.append(f"{d.name}/{p.name}:{n.lineno}: imports control file {m}; move what both use into "
                                f"{HARNESS}")
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                if n.name in owner:
                    errs.append(f"{d.name}/{p.name}:{n.lineno}: class {n.name} is also defined in {owner[n.name]}; "
                                "a test id is Class.test_name, so class names are unique across control files")
                owner.setdefault(n.name, f"{d.name}/{p.name}")
    return errs


def fixed_paths(files: list[Path], ws: Path = WS) -> list[str]:
    """Each string in the control files `files` that plant in the real tree (they use `self.t`) naming a source file or a
    crate of it by its path: a move of that file breaks the control on main, where no pull request saw both changes. A
    control finds it instead (crate_path and the finders beside it). A directory that holds other crates is a layer."""
    import ast
    out = []
    crates = {os.path.relpath(m.parent, ws) for top in ("core", "std", "engines", "cli", "tests", "tools", "support", "graph", "plan", "runtime", "server")
              for m in (ws / top).rglob("Cargo.toml")}
    crates -= {d for c in crates for d in map(str, Path(c).parents)}
    for f in files:
        text = f.read_text(encoding="utf-8")
        if "self.t." not in text:
            continue
        tree = ast.parse(text)
        docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                for m in re.finditer(r"(?<![\w./-])(?:(?:core|std|engines|cli|tests|tools|support|graph|plan|runtime|server)/[\w./-]*\w|cli\Z)", n.value):
                    if m[0] in crates or m[0].endswith(".rs") and (ws / m[0]).is_file():
                        out.append(f"{f.name}:{n.lineno}: names {m[0]} of the real tree by its path: find it with crate_path, "
                                   "module_of or listed_file")
    return sorted(out)


_MAIN_LISTED: list = []


def not_main_listed(lines: list[str]) -> list[str]:
    """`lines` without main's own findings, the ones tools/lint_baseline.tsv lists (generated, never grows; the same
    counted drop as lint.sh's ast gate, cap_delta.bl_drop: a second copy of a listed finding is still kept). For the
    whole-tree controls (Clean, Inventory) only: every other control expects just its planted finding."""
    if not _MAIN_LISTED:
        sys.path.insert(0, str(HERE))
        import cap_delta
        _MAIN_LISTED.append(cap_delta.bl_load(HERE / "lint_baseline.tsv"))
    import cap_delta
    return cap_delta.bl_drop(lines, cap_delta.bl_key, _MAIN_LISTED[0])[0]
