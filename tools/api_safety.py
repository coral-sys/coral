#!/usr/bin/env python3
"""The compiler's checks of the serving boundary: the roots (engines/shared, one checked crate a server) are
the only checked crates plain Rust depends on, by their layers. What a root may ask of its caller and what it may show.

A crate asks for them in its own Cargo.toml, next to `[package.metadata.verus] verify = true`:

  [package.metadata.coral]
  check-api-safety = true

  api_safety.py asks --workspace WS [--metadata FILE] NAME...
        the crates of NAME that ask, on one line. Exit 1 when any crate of the workspace asks in a form nothing would check:
        a key of [package.metadata.coral] this repository does not know, a value that is not `true`, a crate Verus does
        not verify whole, one without a library, one with a Cargo feature or a build script (the checks see one build, the
        server's), or one whose library is not at cargo's default place (the source rule reads src/). Exit 1 too when two libraries of
        the workspace have one name, or a Layer 1 library is not named as its package: rustc names a crate by its library.
  api_safety.py check --workspace WS [--metadata FILE] --shim DIR NAME...
        the checks for the crates of NAME (each must ask). Exit 1 names every crate and reason.
  api_safety.py warm --workspace WS [--metadata FILE] NAME...
        builds, by plain rustc, what the lint of point 2 needs below the crates of NAME that ask, and judges nothing: `check` finds it built. For a caller to start beside Verus, whose processors stand idle meanwhile: behind it
        that build took 30 to 106 s in 14 jobs of main, and 190 s when a folder had moved.

1. `cargo verus focus -- --no-external-by-default -V check-api-safety --no-cheating`: Verus refuses a pub function with a
   requires, and a call of another crate's pub function that has one, also in the crate's plain functions outside
   verus!. It refuses assume, admit, assume_termination, axiom, and a function of this crate that is external_body. What the crate
   reaches directly of another one and nobody proved is refused here (`believed_errors`): an external_body function, an axiom, one with an
   assume_specification alone, one whose end is assumed, a spec function without a meaning (uninterp). Verus did it until 0.2026.07.18, and 0.2026.12.27 looks
   at the crate's own functions alone. The same run writes, by `--log vir`, each function that the crate reaches, behind Rust's own resolution: an import under another
   name, a re-export, a method, a trait's impl and what a macro wrote are seen as what they are. A proved function over a believed one may be
   called: the crate below answers for it. Not refused, and held by lints: an external_body type
   (tcb-external-body), an external function (no-verifier-external), an external type specification (tcb-markers).
   The caller's own focus run does this (tools/bar.sh and coral-main-verus): it lists the crates in BAR_API_SAFETY, and
   tools/bar.sh's driver wrapper gives their library the flags and writes DIR/api-safety/<crate>: the exit code, the file
   with that run's output and the driver's arguments. cargo does not know the flags, so a crate already built is left
   alone and exits 0: `check` accepts only a record of this run whose arguments end in them and whose output has a
   results line with no errors.
2. rustc's lint exported_private_dependencies, under cargo's unstable -Zpublic-dependency: every type, trait and function of
   another crate that a public item names (Ghost and Tracked are vstd's). One of a Layer 1 crate passes: a crate of
   plain data, which stands in this workspace under one of the places of LAYER_1. So does one of runtime/executor, whose traits a root implements
   for a server, and one of runtime/root-session, whose types every root fills in and which asks for these checks itself. One trait
   passes by its name, RootPicks, and in a root what its one impl of it holds (`picked`). Anything else is refused; there is no list of names.
   --force-warn, so no attribute in the crate can silence it. It fails unless rustc's command line shows the lint on and
   every dependency marked private: a toolchain that stops doing either fails here, and so does `public = true` in the
   crate's manifest.

The lint does not see a ghost or tracked field of a type rustc knows, nor what stands behind `impl Trait` or `dyn Trait`, and
Verus lets a caller's code in behind a `dyn`: the lint rule serving-surface refuses those.
When it runs: before the merge for a change that edits the crate itself, and for the roots that name a contract which it changes
(checked_roots.py says which). coral-main-verus runs every root that a landing can change after the merge.
The lint builds nothing that is shipped, in a target directory of its own (<target>/api-safety).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import claim_reach  # noqa: E402
import verus_results  # noqa: E402

KEY = "check-api-safety"
KNOWN = {KEY, "reads", "verify_scope"}
# Where the plain data that the shell and checked code exchange stands, the one list for these checks and for tools/bar.sh: the layer runtime/requests and the folders that its
# crates move to. A place that is not there yet holds nothing.
LAYER_1 = ("plan/schema", "runtime/requests", "server/frontends/traits")
SEAM = "runtime/executor"  # the traits between a server and an engine: a root implements them, and it asks for these checks itself
SESSION = "runtime/root-session"  # the types of every root's session: a root fills in its picks and shows them, and the crate asks for these checks itself
# What passes by name beside Layer 1: "A public item of coral-runtime-root-session or of a root may name the trait coral_runtime_serving::RootPicks, and inside a
# root's one `impl RootPicks` block any name may stand: what the block holds is reached by the trait alone, and plain Rust cannot name the trait."
PICKS = "trait `RootPicks` from private dependency 'coral_runtime_serving' in public interface"
ROOT = re.compile(r"engines/(?:shared|[^/]+/[^/]+-session)(?=/|\Z)")  # a checked root by its place, as CHECKED_ROOT of hygiene.py
IMPL = re.compile(r"impl RootPicks for \w+ \{")
SEP = "__VERUS_DRIVER_ARGS_SEP__"
FLAGS = ["--no-external-by-default", "-V", KEY, "--no-cheating"]  # as tools/bar.sh's driver wrapper appends them
LINT = "exported_private_dependencies"
EXTERN = re.compile(r"--extern '?([\w,:-]+)=")
LEAK = re.compile(r"from private dependency '([^']+)'")


def metadata(ws: Path, file: Path | None) -> dict:
    if file is not None:
        return json.loads(file.read_text())
    r = subprocess.run(["cargo", "metadata", "--manifest-path", str(ws / "Cargo.toml"), "--no-deps", "--offline",
                        "--format-version", "1"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"api_safety: cargo metadata failed:\n{r.stderr}")
    return json.loads(r.stdout)


def askers(meta: dict) -> tuple[dict[str, dict], list[str]]:
    """The packages that ask, by name, and what is wrong with the way any package asks."""
    out, errs = {}, []
    for p in meta["packages"]:
        m = p.get("metadata") or {}
        c = m.get("coral") or {}
        n = p["name"]
        for k in sorted(set(c) - KNOWN):
            errs.append(f"{n}: [package.metadata.coral] has the unknown key {k!r}, which nothing reads")
        if KEY not in c:
            continue
        if c[KEY] is not True:
            errs.append(f"{n}: {KEY} = {json.dumps(c[KEY])}, not true: remove the line or ask")
        if (m.get("verus") or {}).get("verify") is not True:
            errs.append(f"{n}: asks for {KEY} but [package.metadata.verus] verify is not true, so Verus never runs on it")
        if c.get("verify_scope", "crate") != "crate":
            errs.append(f"{n}: asks for {KEY} with verify_scope = {c['verify_scope']!r}: a run of some modules does not "
                        "check the others' traits")
        if p.get("features"):
            errs.append(f"{n}: asks for {KEY} and has the features {sorted(p['features'])}: a build with one is not checked")
        if lib(p) is None:
            errs.append(f"{n}: asks for {KEY} but has no library")
        elif lib(p)["kind"] != ["lib"] or not at_default(p):
            errs.append(f"{n}: asks for {KEY} but its library is {lib(p)['src_path']} ({lib(p)['kind'][0]}), not cargo's default or a link: the lint "
                        "serving-surface reads src/ alone")
        if any("custom-build" in t["kind"] for t in p["targets"]):
            errs.append(f"{n}: asks for {KEY} and has a build script, which can choose the code that is built")
        out[n] = p
    return out, errs


def name_errors(meta: dict, ws: Path) -> list[str]:
    """Libraries that rustc's lint, which names a crate by its library, could take for another, and one that `reached` would take for Verus's own."""
    errs, seen = [], {}
    for p in members(meta):
        if lib(p) is None:
            continue
        if crate(p) == VSTD:
            errs.append(f"{p['name']}: its library is named {VSTD}, as Verus's own, whose functions need no proof here")
        first = seen.setdefault(crate(p), p["name"])
        if first != p["name"]:
            errs.append(f"{first} and {p['name']}: both libraries are named {crate(p)}, so {LINT} cannot tell them apart")
    for p in in_layer_1(meta, ws):
        if crate(p) != p["name"].replace("-", "_") or not crate(p).startswith("coral_"):
            errs.append(f"{p['name']}: a crate of Layer 1 ({', '.join(LAYER_1)}) is named coral-*, and its library as the package, not {crate(p)}: "
                        f"{LINT} passes what that name shows")
    return errs


def lib(p: dict) -> dict | None:
    """The library, whatever its crate type (`lib`, `rlib`, `proc-macro`, ..): the target that is none of the other kinds."""
    return next((t for t in p["targets"] if not {"bin", "test", "example", "bench", "custom-build"} & set(t["kind"])), None)


def at_default(p: dict) -> bool:
    """The library is where cargo looks for one by itself, its ending included, and neither it nor its directories up to the
    crate's are links: verus-lint follows none. Only the path is read, never the file."""
    at = Path(lib(p)["src_path"])
    return (at.parent == Path(p["manifest_path"]).parent / "src" and at.name.split(".") == ["lib", "rs"]
            and not any(d.is_symlink() for d in (at, at.parent, at.parent.parent)))


def crate(p: dict) -> str:
    return lib(p)["name"].replace("-", "_")


def members(meta: dict) -> list[dict]:
    ids = set(meta["workspace_members"])
    return [p for p in meta["packages"] if p["id"] in ids]


def is_plain_data(p: dict, ws: Path) -> bool:
    """`p` stands under a place of LAYER_1 in the workspace `ws`, a resolved path."""
    return any(Path(p["manifest_path"]).resolve().is_relative_to(ws / at) for at in LAYER_1)


def in_layer_1(meta: dict, ws: Path) -> list[dict]:
    """The workspace's crates of plain data, and those of SEAM and SESSION."""
    return [p for p in members(meta) if (is_plain_data(p, ws) or Path(p["manifest_path"]).resolve().parent in (ws / SEAM, ws / SESSION)) and lib(p) is not None]


def verus_errors(p: dict, shim: Path) -> list[str]:
    """Why this run does not show that Verus checked `p`'s library with FLAGS; empty when it does."""
    name, said = p["name"], " ".join(FLAGS)
    rec = shim / "api-safety" / name
    if not rec.is_file():
        return [f"{name}: Verus did not run on its library with {said} in this run (cargo found it built, or the "
                "driver wrapper was not used), so nothing was checked"]
    rc, out, args = (rec.read_text().split("\n", 2) + ["", ""])[:3]
    if args.strip().split(SEP)[-len(FLAGS):] != FLAGS:
        return [f"{name}: the Verus run did not get {said} as its last arguments"]
    if rc != "0":
        return [f"{name}: Verus with {said} exited {rc}"]
    text = Path(out).read_text() if Path(out).is_file() else ""
    if (told := verus_results.said(text)) is None:
        return [f"{name}: Verus with {said} printed no verification results, or one that is no success"]
    if told[1] or not told[0]:
        return [f"{name}: Verus with {said}: {told[0]} verified, {told[1]} errors"]
    print(f"  ok   {name}: {told[0]} verified with {said}")
    return []


VSTD = "vstd"  # Verus's own library, by its crate; no crate of the workspace has its name (`name_errors`)
HEAD = re.compile(r"\(Function :name \(Fun :path (.+?)\) :proxy (None|\()")
HOME = re.compile(r" :owning_module (\S+) :mode (Spec|Proof|Exec) ")
BELIEVED = {"is_external_body": "its body is believed", "exec_assume_termination": "that it ends is assumed", "no_cheating_trusted": "it stands under #[verus::trusted]"}


def reached(text: str) -> tuple[int, list[str]]:
    """Of what `--log vir` wrote for one crate: how many functions it reaches, and a line for each that nobody proved, by the questions that Verus 0.2026.07.18 asked under --no-cheating. One of vstd is none.
    ValueError when a function cannot be read, or none is there."""
    text = " ".join(text.split())
    heads, out = list(HEAD.finditer(text)), []
    if not heads or len(heads) != (n := text.count("(Function :name")):
        raise ValueError(f"{len(heads)} of {n if heads else text.count('(Function :name')} functions read")
    for m, after in zip(heads, [*(h.start() for h in heads[1:]), len(text)]):
        one = text[m.start():after]
        home, attrs = HOME.search(one), re.search(r":attrs \(FunctionAttrs (.*)", one)
        said = {a: re.search(rf" :{a} (true|false)\b", " " + attrs[1]) for a in BELIEVED} if attrs else {}
        if not home or not said or None in said.values():
            raise ValueError(f"{m[1]}: its module or its attributes")
        why = [BELIEVED[a] for a, v in said.items() if v[1] == "true"]
        if why == [BELIEVED["is_external_body"]] and home[2] == "Spec" and m[2] == "None":
            why = ["it has no meaning (uninterp): give it one, or name a defined spec function of that crate that rests on it"]
        why += ["only an assume_specification speaks of it"] if m[2] != "None" else []
        if why and home[1].split("::")[0] != VSTD:  # the crate, which Verus writes first: a module of that name in a crate of ours stands behind that crate's
            out.append(f"`{m[1]}` (of {home[1]}): {', '.join(why)}")
    return len(heads), out


def believed_errors(p: dict, shim: Path) -> list[str]:
    """What `p`'s library reaches directly and nobody proved; or why this run does not show it."""
    name, log = p["name"], shim / "api-safety" / f"{p['name']}.log" / "crate.vir"
    try:
        count, lines = reached(log.read_text())
    except (OSError, ValueError) as e:
        return [f"{name}: what it reaches of other crates is not known ({type(e).__name__}: {e}), so none of it was looked at"]
    if not lines:
        print(f"  ok   {name}: {count} functions reached, each proved or of vstd")
    return [f"{name}: reaches {ln}" for ln in lines]


def primary(d: dict) -> tuple[str, int, int]:
    """Where rustc's message `d` points: the file, the line and the column."""
    return next(((s["file_name"], s["line_start"], s["column_start"]) for s in d.get("spans") or [] if s.get("is_primary")), ("", 0, 0))


def picked(said: list[dict], at: str, read=lambda f: Path(f).read_text()) -> list[dict]:
    """Those of rustc's messages `said` on the crate at `at` (its folder in the workspace) that are of RootPicks: in the session of every root the trait's name; in
    a root what stands in its one impl. The impl is where rustc says it is, and ends at the bracket that closes it, strings and comments apart. Two impls: none passes."""
    named = [d for d in said if d["message"] == PICKS]
    if at == SESSION or not (at.startswith("engines/") and ROOT.match(at)) or not named:
        return named if at == SESSION else []
    texts = {f: claim_reach.blank(read(f)) for f in {primary(d)[0] for d in said}}

    def place(d: dict) -> tuple[str, int]:
        file, line, column = primary(d)
        return file, sum(len(x) + 1 for x in texts[file].split("\n")[:line - 1]) + column - 1
    impls = [(place(d), m) for d in named if (m := IMPL.match(texts[place(d)[0]], place(d)[1]))]
    if len(impls) != 1:
        return []
    (file, first), head = impls[0]
    last = claim_reach.braces(texts[file]).get(head.end() - 1, first)
    return [d for d in said if place(d)[0] == file and first <= place(d)[1] < last]


def rustc_errors(p: dict, public: set[str], ws: Path, target: str) -> list[str]:
    """What rustc's LINT says of `p`'s library, less what is of a crate of `public`; or why the run shows nothing."""
    name, src = p["name"], lib(p)["src_path"]
    os.utime(src)  # rustc runs on it now, so its command line below is this run's
    r = subprocess.run(["cargo", "rustc", "-Zpublic-dependency", "--manifest-path", str(ws / "Cargo.toml"), "-p", name, "--lib",
                        "--profile", "check", "-v", "--message-format=json", "--", "--force-warn", LINT],
                       capture_output=True, text=True, env={**os.environ, "RUSTC_BOOTSTRAP": "1", "CARGO_TARGET_DIR": target})
    errs, broken, said = [], [], []
    for ln in r.stdout.splitlines():
        m = json.loads(ln) if ln.startswith("{") else {}
        if m.get("reason") != "compiler-message":
            continue
        d = m["message"]
        if d.get("level") == "error":
            broken.append(d["rendered"])
        elif (d.get("code") or {}).get("code") == LINT and m["target"]["src_path"] == src:
            said.append(d)
    # Paths in rustc's messages are from the workspace's folder, where cargo runs it.
    passes = picked(said, Path(p["manifest_path"]).resolve().parent.relative_to(ws).as_posix(), lambda f: (ws / f).read_text()) if said else []
    for d in said:
        of = LEAK.search(d["message"])
        if d not in passes and (of is None or of.group(1).replace("-", "_") not in public):  # a message of another form is refused too
            file, line, _ = primary(d)
            errs.append(f"{name}: a public item shows what is not of Layer 1 ({', '.join(LAYER_1)}): {d['message']}{f' ({file}:{line})' if file else ''}")
    if r.returncode != 0:
        return [f"{name}: cargo rustc -Zpublic-dependency exited {r.returncode}, so its public items were not checked:\n"
                + ("".join(broken) or "\n".join(r.stderr.splitlines()[-15:]))]
    runs = [ln for ln in r.stderr.splitlines() if "Running `" in ln and f"--crate-name {crate(p)} " in ln]
    externs = [EXTERN.findall(ln) for ln in runs if f"--force-warn {LINT}" in ln]
    if not any(externs):
        return [f"{name}: rustc's command line does not show {LINT} on and dependencies (--extern), so this toolchain did not "
                "check its public items"]
    errs += [f"{name}: rustc was told that `{e.rsplit(':', 1)[-1]}` is a public dependency, so it says nothing of what that shows: "
             "leave `public` out of Cargo.toml" for es in externs for e in es if not e.startswith("priv:")]
    return errs


def warm(names: list[str], ws: Path, target: str) -> int:
    """The libraries of `names` checked by plain rustc in the lint's own directory, all in one run of cargo, with the lint's settings: `rustc_errors` then builds each of them alone. Its exit code says nothing of the lint:
    a root that denies the lint itself fails here for what `picked` lets pass, and --keep-going builds the others all the same."""
    return subprocess.run(["cargo", "check", "--keep-going", "-Zpublic-dependency", "--manifest-path", str(ws / "Cargo.toml"), "--lib", *(x for n in names for x in ("-p", n))],
                          env={**os.environ, "RUSTC_BOOTSTRAP": "1", "CARGO_TARGET_DIR": target}).returncode if names else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["asks", "warm", "check"])
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--shim", type=Path)
    ap.add_argument("names", nargs="*")
    a = ap.parse_intermixed_args(argv)
    if a.cmd == "check" and a.shim is None:
        ap.error("check needs --shim")
    ws = a.workspace.resolve()
    meta = metadata(ws, a.metadata)
    ask, errs = askers(meta)
    errs += name_errors(meta, ws)
    target = (os.environ.get("CARGO_TARGET_DIR") or str(ws / "target")) + "/api-safety"
    if a.cmd == "asks":
        print(" ".join(n for n in a.names if n in ask))
    elif a.cmd == "warm":
        return warm([n for n in a.names if n in ask and lib(ask[n]) is not None], ws, target)
    else:
        errs += [f"{n}: does not ask for {KEY}" for n in a.names if n not in ask]
        for p in [ask[n] for n in a.names if n in ask and lib(ask[n]) is not None]:
            errs += verus_errors(p, a.shim) or [*believed_errors(p, a.shim), *rustc_errors(p, {crate(q) for q in in_layer_1(meta, ws)}, ws, target)]
    for e in errs:
        print(f"  FAIL api-safety: {e}", file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
