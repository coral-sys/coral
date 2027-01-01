#!/usr/bin/env python3
"""Proves the crates of one shard, each whole and in this run, and writes what Verus said of each. (Python 3 standard library; needs Verus.)

  verify_prove.py --plan plan.json --shard NAME --answer FILE [--seed N]
  verify_prove.py --crates CRATE.. --answer FILE [--seed N] [--apart]            by hand

--apart, for a job that has the folder that main keeps (verify_built.py): each crate by itself. Asked together, a crate that is wiped and proved makes cargo build all that stands on it again. Apart, what stands below and
has changed is built once from this commit's sources, without a proof, and then nothing is built twice. A proof stands on the same as before: on the crate's own sources, and on what its dependencies promise, which this
job has built and not proved. An asked crate that others stand on is proved by itself all the same.

What stands below the crates is built without a proof; the crates themselves are wiped first, so nothing that was built before can stand for a proof.
A crate counts as proved by its own result alone: every compiler run of it is a success of the whole crate, with 0 errors and at least one function. cargo's exit code says less: it is 0 for a crate that Verus never saw.
The crates that plain Rust calls (`check-api-safety` in their manifest) get `--no-external-by-default -V check-api-safety --no-cheating`, and tools/api_safety.py judges what they show and what they rest on.
Then verus-lint-impls looks for an impl that Verus skipped. Outside parts go to tools/external_build.sh --verus.
Exit status: 0 only when every crate asked is proved. The answer is written in each case, with the crates that are not.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import verus_results  # noqa: E402
import verify_built  # noqa: E402
import verify_plan  # noqa: E402

AT_ONCE = 4  # crates that are proved side by side, one for each processor of GitHub's machine
ROOM_GB, SMALL_GB = 10.0, 1.5  # GitHub's machine has 16 GB: no more crates at once than hold this together, by verify_costs.tsv; and what one without a number there counts
OUTSIDE_PROVED = re.compile(r"^external: (\S+) is proved, in \d+ s$", re.M)


def judged(at: Path, crates: list[str]) -> dict[str, int]:
    """The functions that Verus proved of each crate in the run whose folder is AT; 0: it is not proved."""
    runs: dict[str, list[str]] = {c: [] for c in crates}
    for f in sorted((at / "results").glob("*")):
        package, unit, _ = f.name.split(".")
        if package in runs and not unit.startswith("build_script_"):
            runs[package].append(f.read_text())
    return {c: verus_results.functions(r) if r else 0 for c, r in runs.items()}


def target(env: dict[str, str]) -> Path:
    return Path(env.get("CARGO_TARGET_DIR") or WS / "target")


def metadata() -> str:
    return subprocess.run(["cargo", "metadata", "--manifest-path", str(WS / "Cargo.toml"), "--filter-platform", "x86_64-unknown-linux-gnu", "--format-version", "1"],
                          capture_output=True, text=True, check=True).stdout


def ready(at: Path, env: dict[str, str], strict: list[str]) -> dict[str, str]:
    """The folders of a run at AT, and its environment: verify_rustc.sh stands between cargo and Verus."""
    for d in ("bin", "results", "api-safety", "impls"):
        (at / d).mkdir(parents=True)
    for name in ("cargo", "rustc"):
        (at / "bin" / name).symlink_to(HERE / "verify_rustc.sh")
    return env | {"VERIFY_AT": str(at), "VERIFY_CARGO": shutil.which("cargo") or "cargo", "VERIFY_STRICT": " ".join(strict), "CARGO": str(at / "bin/cargo")}


def by_name(crates: list[str]) -> list[str]:
    return [x for c in crates for x in ("-p", c)]


def wipe(crates: list[str], built: Path, env: dict[str, str]) -> None:
    """cargo-verus builds in a folder of its own below cargo's. Wiped there, a crate that a kept folder holds unproved is asked anew."""
    subprocess.run(["cargo", "clean", *by_name(crates)], cwd=WS, env=env | {"CARGO_TARGET_DIR": str(built / "verus-partial")}, check=True)


def focus(crates: list[str], seed: int, run: dict[str, str]) -> list[str]:
    code = subprocess.run(["cargo-verus", "verus", "focus", *by_name(crates), "--keep-going", "--", "--output-json", "--smt-option", f"smt.random_seed={seed}"], cwd=WS, env=run).returncode
    return [f"cargo verus focus ended with {code}"] if code else []


def skipped(crates: list[str], at: Path, impls: str, said: Path, env: dict[str, str]) -> list[str]:
    code = subprocess.run([impls, "--out", str(at / "impls"), "--artifacts", str(at / "artifacts.jsonl"), "--program", "coral-server-command", "--metadata", str(said), *crates], cwd=WS, env=env).returncode
    return ["verus-lint-impls: an impl that Verus skipped, or no verdict (named above)"] if code else []


def below(crates: list[str], said: str, at: Path, env: dict[str, str]) -> list[str]:
    """Builds, without a proof, what stands below CRATES and is not in the build folder as it is now; what is wrong. The crates on which no other of them stands are asked by name, and verify_rustc.sh ends their own
    compiler run at once: so all below is built as it will be used, for another crate, and they themselves are not built."""
    run = ready(at, env, []) | {"VERIFY_BELOW": "1"}
    words = subprocess.run(["cargo-verus", "verus", "focus", *by_name(verify_built.tops(json.loads(said), set(crates))), "--keep-going", "--", "--no-verify"], cwd=WS, env=run,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace").stderr
    units = [ln.split() for ln in (at / "units").read_text().splitlines()] if (at / "units").is_file() else []
    wrong = [f"{u[0]}, which stands below the asked crates, does not build" for u in units if u[4] != "0"]
    if wrong:  # else its last words are only that the asked crates were not built, which is so
        print(words, file=sys.stderr)
    return wrong


def own(c: str, copy: Path) -> None:
    """Takes out of the copy, which is made of links, what a run on C writes in place: else it would write where the others read. That is Verus's .vir of C, which cargo does not know as a file of C, and cargo's lock,
    by which all copies would wait for each other."""
    lib = c.replace("-", "_")
    for p in [p for name in (f"lib{lib}-*", f"{lib}-*", ".cargo-*lock") for p in copy.rglob(name) if p.is_file()]:
        p.unlink()


def in_room(order: list[str], gb: dict[str, float], one) -> dict:
    """ONE of each of ORDER, AT_ONCE at a time: whenever a place is free, the first that has room beside those at work. One that is alone always has room."""
    left, at_work, ended, free = list(order), [], {}, threading.Condition()
    size = lambda c: gb.get(c, SMALL_GB)

    def worker() -> None:
        while True:
            with free:
                while left and not (fits := [c for c in left if not at_work or sum(map(size, at_work)) + size(c) <= ROOM_GB]):
                    free.wait()
                if not left:
                    return
                left.remove(c := fits[0])
                at_work.append(c)
            try:
                ended[c] = one(c)
            finally:
                with free:
                    at_work.remove(c)
                    free.notify_all()
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for w in [pool.submit(worker) for _ in range(AT_ONCE)]:
            w.result()
    return ended


def apart(crates: list[str], seed: int, at: Path, env: dict[str, str], said: str, strict: list[str], impls: str) -> tuple[dict[str, int], list[str]]:
    """Each crate by itself, several at a time as memory allows, the longest first, each in a copy of the build folder that is made of links: cargo wipes the asked crate there and writes it anew, so what the others stand on stays."""
    if wrong := below(crates, said, at / "below", env):
        return dict.fromkeys(crates, 0), wrong
    cost = verify_plan.costs(verify_plan.COSTS)

    def one(c: str) -> tuple[int, list[str]]:
        mine, copy = at / "apart" / c, target(env).parent / "verify-apart" / c
        run = ready(mine, env, [c] if c in strict else []) | {"CARGO_TARGET_DIR": str(copy)}
        shutil.rmtree(copy, ignore_errors=True)
        copy.mkdir(parents=True)
        subprocess.run(["cp", "-al", str(target(env) / "verus-partial"), str(copy / "verus-partial")], check=True)
        own(c, copy)
        wipe([c], copy, env)
        red = focus([c], seed, run)
        n = judged(mine, [c])[c]
        if n and not red:
            red = skipped([c], mine, impls, at / "metadata.json", env)
        for p in (mine / "api-safety").iterdir():
            p.rename(at / "api-safety" / p.name)
        shutil.rmtree(copy)
        return n, [f"{c}: {w}" for w in red]
    order = sorted(crates, key=lambda c: (-cost.get(c, verify_plan.UNKNOWN)[1], c))
    ended = in_room(order, verify_plan.holds(verify_plan.COSTS), one)
    with (at / "units").open("a") as f:
        for u in (at / "below/units", *(at / "apart" / c / "units" for c in crates)):
            f.write(u.read_text() if u.is_file() else "")
    return {c: ended[c][0] for c in crates}, [w for c in crates for w in ended[c][1]]


def prove(crates: list[str], seed: int, at: Path, env: dict[str, str], by_itself: bool = False) -> tuple[dict[str, int], list[str]]:
    """The functions proved of each crate, and what is wrong."""
    said = metadata()
    (at / "metadata.json").write_text(said)
    asks = {p["name"] for p in json.loads(said)["packages"] if ((p.get("metadata") or {}).get("coral") or {}).get("check-api-safety") is True}
    strict = [c for c in crates if c in asks]
    run = ready(at, env, strict)
    tool = subprocess.run(["bash", str(HERE.parent / "lint.sh"), "tools", "verus-lint-impls"], cwd=WS, env=env, capture_output=True, text=True)
    if not (impls := re.search(r"^VERUS_LINT_IMPLS=(.+)$", tool.stdout, re.M)):
        return dict.fromkeys(crates, 0), [f"no program verus-lint-impls: {tool.stderr.strip()[-500:]}"]
    if by_itself:
        got, wrong = apart(crates, seed, at, env, said, strict, impls[1])
    else:
        wipe(crates, target(env), env)
        wrong = focus(crates, seed, run)
        got = judged(at, crates)
        if not wrong and all(got.values()):
            wrong = skipped(crates, at, impls[1], at / "metadata.json", env)
    if not wrong and all(got.values()) and strict and subprocess.run([sys.executable, str(HERE.parent / "api_safety.py"), "check", "--workspace", str(WS), "--shim", str(at), *strict], cwd=WS, env=env).returncode:
        wrong.append("tools/api_safety.py refuses a crate that plain Rust calls (named above)")
    return got, wrong


def outside(parts: list[str], env: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """The crates of these parts of tests/external, and what is wrong. The script proves every crate below a part or fails; its lines name them."""
    p = subprocess.Popen(["bash", str(HERE.parent / "external_build.sh"), "--verus", *parts], cwd=WS, env=env, stdout=subprocess.PIPE, text=True)
    lines = []
    for ln in p.stdout or ():
        print(ln, end="", flush=True)
        lines.append(ln)
    rc = p.wait()
    text = "".join(lines)
    at, got = 0, {}
    for m in OUTSIDE_PROVED.finditer(text):
        got[m[1]] = sum(int(n) for n in re.findall(r"^verification results:: (\d+) verified, 0 errors", text[at:m.start()], re.M))
        at = m.end()
    return got, ([] if rc == 0 else [f"tools/external_build.sh --verus {' '.join(parts)} ended with {rc}"]) + ([] if got else [f"no crate of {' '.join(parts)} is proved"])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--shard")
    ap.add_argument("--crates", nargs="+", default=[])
    ap.add_argument("--answer", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apart", action="store_true")
    a = ap.parse_args(argv)
    if bool(a.plan) == bool(a.crates) or bool(a.plan) != bool(a.shard):
        ap.error("--plan with --shard, or --crates")
    crates, parts = a.crates, []
    if a.plan:
        [s] = [s for s in json.loads(a.plan.read_text())["shards"] if s["name"] == a.shard]
        crates, parts = s["crates"], s["outside"]
    commit = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    begun, got, wrong = time.time(), {}, []
    with tempfile.TemporaryDirectory(prefix="verify-") as d:
        env = dict(os.environ)
        try:
            if crates:
                print(f"seed {a.seed}: {len(crates)} crates", flush=True)
                got, wrong = prove(crates, a.seed, Path(d), env, a.apart)
            if parts:
                of_parts, red = outside(parts, env)
                got, wrong = got | of_parts, [*wrong, *red]
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            wrong.append(f"{type(e).__name__}: {e}")
        units = (Path(d) / "units").read_text() if (Path(d) / "units").is_file() else ""
    missing = [c for c in crates if not got.get(c)]
    answer = {"commit": commit, "seed": a.seed, "asked": crates, "outside": parts, "proved": {c: n for c, n in got.items() if n}, "missing": missing, "wrong": wrong, "seconds": round(time.time() - begun)}
    a.answer.write_text(json.dumps(answer, indent=1) + "\n")
    for ln in units.splitlines():
        package, unit, s, e, rc = ln.split()
        print(f"unit {package} {unit} {float(s) - begun:.1f} {float(e) - float(s):.1f} {rc}")
    if crates:
        rest = sorted({ln.split()[0] for ln in units.splitlines() if ln.startswith(("coral-", "cargo-coral"))} - set(crates))
        print(f"DEPENDENCY BUILT, NOT PROVED HERE, {len(rest)} in this job, all others below these crates before it: {' '.join(rest)}")
    for c in [*crates, *sorted(set(got) - set(crates))]:
        print(f"PROVED {c}: {got[c]} functions, 0 errors" if got.get(c) else f"NOT PROVED {c}")
    for w in wrong:
        print(f"RED {w}")
    if not crates and not parts:
        print("nothing is asked: the plan says why")
        return 0
    print(" and ".join([*([f"{len(crates) - len(missing)} of {len(crates)} crates proved"] if crates else []), *([f"{len(set(answer['proved']) - set(crates))} crates of {len(parts)} outside parts proved"] if parts else [])]), f"in {answer['seconds']} s")
    return 1 if missing or wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
