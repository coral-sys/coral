#!/usr/bin/env python3
"""The build folder that main keeps for the proofs: compiled dependencies, every checked crate built WITHOUT a proof. (Python 3 standard library; needs Verus.)

  verify_built.py make [--github-output FILE]     builds it from nothing, in CARGO_TARGET_DIR, and writes down what it holds: made=true. With BUILT=true the kept one lies there (`look` said so); where no crate that
                                                  it holds has changed since, it is as good, and none is made: made=false
  verify_built.py look [--github-output FILE]     whether the folder that came is the one that was written down, and of what this job has: built=true, or built=false with the reason, and then it is emptied
  verify_built.py clear                           on a CI machine: takes away what the setup left in CARGO_TARGET_DIR, by name; `make` begins with it, and it comes before a kept folder is laid there
  verify_built.py key [--github-output FILE]      the name it is kept by: another value of anything in `made_of` is another name

It stands for no proof: verify_prove.py wipes each crate that it asks and counts it by Verus's own result of that run. But Verus believes what a dependency's .vir says, and takes it as it lies there. So the folder holds
the checksum of each of its files, and one that differs empties it. Whoever can write the folder can write the checksums too: what a job proves with it says no more than its dependencies' build does, and the nightly,
which never reads it, proves every crate from nothing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ci_times  # noqa: E402
import verify_plan  # noqa: E402

MARK = "verify-built.json"
MOVES = {MARK, "ci-times.json"}  # ci_times.py writes its list anew at each setup
FLAGS = re.compile(r"\A(?:RUSTFLAGS|RUSTDOCFLAGS|CARGO_(?:ENCODED_RUSTFLAGS|BUILD_\w+|PROFILE_\w+|TARGET_\w+|INCREMENTAL|HOME)|VERUS_\w+|RUSTC\w*|__CARGO_\w+)\Z")


def target() -> Path:
    return Path(os.environ.get("CARGO_TARGET_DIR") or WS / "target")


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def made_of() -> dict[str, str]:
    """All that the folder was built with, beside the sources, which cargo compares by their times (ci_times.py gives an unchanged file its old one)."""
    said = lambda *cmd: subprocess.run(cmd, cwd=WS, capture_output=True, text=True, check=True).stdout
    verus = Path(shutil.which("cargo-verus") or "").resolve().parent
    config = [p for p in (WS / ".cargo/config.toml", WS / ".cargo/config", Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo", "config.toml")) if p.is_file()]
    return {"rustc": said("rustc", "-vV"), "verus": said("verus", "--version"), "verus's own files, vstd and z3 among them": hashlib.sha256("".join(f"{p.name} {sha(p)}\n" for p in sorted(verus.iterdir()) if p.is_file()).encode()).hexdigest(),
            "lock": sha(WS / "outside.lock"), "root manifest, with its profiles": sha(WS / "Cargo.toml"), "cargo configuration": " ".join(sha(p) for p in config),
            "flags": json.dumps({k: v for k, v in sorted(os.environ.items()) if FLAGS.match(k) and k != "CARGO_TARGET_DIR"}), "place": f"{WS} {target()}",
            "machine": f"{platform.machine()} {Path('/etc/os-release').read_text() if Path('/etc/os-release').is_file() else ''} {os.environ.get('ImageOS', '')} {os.environ.get('ImageVersion', '')}", "recipe": sha(Path(__file__).resolve())}


def files(at: Path) -> dict[str, str]:
    """Each file below AT with its checksum, and each link with where it leads."""
    out = {}
    for p in sorted(at.rglob("*")):
        rel = p.relative_to(at).as_posix()
        if rel not in MOVES and p.name != ".cargo-lock" and (p.is_symlink() or p.is_file()):
            out[rel] = f"-> {os.readlink(p)}" if p.is_symlink() else sha(p)
    return out


def tops(metadata: dict, crates: set[str]) -> list[str]:
    """Those of CRATES on which no other of them stands. Verus writes into each build whether the crate was asked by its name or built for another, and cargo takes the one for no other. So these alone are
    asked by name, and what lies in the folder was built as it will be used: for another. They themselves are wiped, for nobody uses them so."""
    on = {p["name"]: {d["name"] for d in p["dependencies"] if d.get("path") and d.get("kind") != "dev"} for p in metadata["packages"]}
    below, todo = set(), [d for c in crates for d in on.get(c, ())]
    while todo:
        if (n := todo.pop()) not in below:
            below.add(n)
            todo += on.get(n, ())
    return sorted(crates - below)


def changed_since(tree: verify_plan.Tree, held: set[str], paths: list[str]) -> list[str]:
    """The crates of the kept folder, HELD and what they stand on, that hold or read one of PATHS. A run of proofs builds these anew each time."""
    return sorted({n for p in paths for n in {*tree.readers(p), tree.owner(p)} if n} & verify_plan.closure(held, tree.on))


def clear() -> int:
    at = target()
    left = sorted(p for p in at.iterdir() if p.name != "ci-times.json") if at.is_dir() else []
    if left and os.environ.get("CI") != "true":
        print(f"verify_built: {at} is not empty, and only a CI machine may empty it")
        return 1
    for p in left:
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    print(f"verify_built: the build folder is empty; taken away: {' '.join(p.name for p in left) or 'nothing'}")
    return 0


def make() -> int:
    at = target()
    if [p.name for p in at.iterdir() if p.name != "ci-times.json"] if at.is_dir() else []:
        print("verify_built: the folder is not empty: what main keeps is built from nothing")
        return 1
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
    ask = lambda table, key: [p["name"] for p in meta["packages"] if ((p.get("metadata") or {}).get(table) or {}).get(key) is True]
    crates, strict = ask("verus", "verify"), ask("coral", "check-api-safety")
    top, t0 = tops(meta, set(crates)), time.time()
    named = [x for c in top for x in ("-p", c)]
    if rc := subprocess.run(["cargo-verus", "verus", "focus", *named, "--", "--no-verify"], cwd=WS).returncode:
        print(f"verify_built: the build ended with {rc}: no folder is kept")
        return 1
    subprocess.run(["cargo", "clean", *named], cwd=WS, env=os.environ | {"CARGO_TARGET_DIR": str(at / "verus-partial")}, check=True)
    # What api_safety.py builds below the crates that plain Rust calls. It judges nothing here, and by its own word its exit code and its errors say nothing: what it did not build, a proof's job builds.
    subprocess.run([sys.executable, "tools/api_safety.py", "warm", "--workspace", str(WS), *strict], cwd=WS, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    held = files(at)
    (at / MARK).write_text(json.dumps({"made_of": made_of(), "crates": sorted(set(crates) - set(top)), "files": held}))
    print(f"verify_built: {len(crates) - len(top)} crates built as dependencies, without a proof, in {time.time() - t0:.0f} s, {len(held)} files")
    return 0


def fault(at: Path) -> str:
    """Why the folder at AT is not to be used; empty when it is."""
    try:
        if not (at / MARK).is_file():
            return "main has kept none that fits"
        mark = json.loads((at / MARK).read_text())
        was, now = mark["made_of"], made_of()
        if other := [k for k in sorted({*was, *now}) if was.get(k) != now.get(k)]:
            return f"it was made with another {' and '.join(other)}"
        held, there = mark["files"], files(at)
        if held != there:
            wrong = sorted(k for k in {*held, *there} if held.get(k) != there.get(k))
            return f"it is not as it was kept: {len(wrong)} of {len(held)} files are missing, new or changed, {wrong[0]} the first"
        return "" if held else "it is empty"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as e:
        return f"what it says of itself cannot be read ({type(e).__name__})"


def look(out: Path | None) -> int:
    at = target()
    why = fault(at)
    if why and at.is_dir():
        for p in at.iterdir():
            if p.name != "ci-times.json":
                shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    print(f"verify_built: built={'false: ' + why + ', so all below the asked crates is built from nothing' if why else 'true'}")
    if out:
        with out.open("a") as f:
            f.write(f"built={'false' if why else 'true'}\n")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["make", "look", "key", "clear"])
    ap.add_argument("--github-output", type=Path)
    a = ap.parse_args()
    if a.what == "clear":
        sys.exit(clear())
    if a.what == "key":
        name = "verus-built-" + hashlib.sha256(json.dumps(made_of(), sort_keys=True).encode()).hexdigest()[:24]
        print(name)
        if a.github_output:
            with a.github_output.open("a") as f:
                f.write(f"key={name}\n")
        sys.exit(0)
    if a.what == "look":
        sys.exit(look(a.github_output))
    asked, since = True, target().parent / ci_times.CHANGED
    if os.environ.get("BUILT") == "true" and since.is_file():
        meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
        new = changed_since(verify_plan.Tree(WS, meta), set(json.loads((target() / MARK).read_text())["crates"]), json.loads(since.read_text()))
        asked = bool(new)
        print(f"verify_built: {len(new)} crates of the kept folder have changed since: {' '.join(new) or 'it is as good, and none is made'}")
    if asked and (code := clear() or make()):
        sys.exit(code)
    if a.github_output:
        with a.github_output.open("a") as f:
            f.write(f"made={'true' if asked else 'false'}\n")
