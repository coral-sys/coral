#!/usr/bin/env python3
"""Proves the crates of one shard, each whole and in this run, and writes what Verus said of each. (Python 3 standard library; needs Verus.)

  verify_prove.py --plan plan.json --shard NAME --answer FILE [--seed N]
  verify_prove.py --crates CRATE.. --answer FILE [--seed N]                      by hand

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
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import verus_results  # noqa: E402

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


def prove(crates: list[str], seed: int, at: Path, env: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """The functions proved of each crate, and what is wrong."""
    said = metadata()
    (at / "metadata.json").write_text(said)
    asks = {p["name"] for p in json.loads(said)["packages"] if ((p.get("metadata") or {}).get("coral") or {}).get("check-api-safety") is True}
    strict = [c for c in crates if c in asks]
    for d in ("bin", "results", "api-safety", "impls"):
        (at / d).mkdir()
    for name in ("cargo", "rustc"):
        (at / "bin" / name).symlink_to(HERE / "verify_rustc.sh")
    named = [x for c in crates for x in ("-p", c)]
    # cargo-verus builds in a folder of its own below cargo's. Wiped there, a crate that a kept folder holds unproved is asked anew.
    subprocess.run(["cargo", "clean", *named], cwd=WS, env=env | {"CARGO_TARGET_DIR": str(target(env) / "verus-partial")}, check=True)
    run = env | {"VERIFY_AT": str(at), "VERIFY_CARGO": shutil.which("cargo") or "cargo", "VERIFY_STRICT": " ".join(strict), "CARGO": str(at / "bin/cargo")}
    r = subprocess.run(["cargo-verus", "verus", "focus", *named, "--keep-going", "--", "--output-json", "--smt-option", f"smt.random_seed={seed}"], cwd=WS, env=run)
    wrong = [] if r.returncode == 0 else [f"cargo verus focus ended with {r.returncode}"]
    got = judged(at, crates)
    if wrong or not all(got.values()):
        return got, wrong
    if strict and subprocess.run([sys.executable, str(HERE.parent / "api_safety.py"), "check", "--workspace", str(WS), "--shim", str(at), *strict], cwd=WS, env=env).returncode:
        wrong.append("tools/api_safety.py refuses a crate that plain Rust calls (named above)")
    tool = subprocess.run(["bash", str(HERE.parent / "lint.sh"), "tools", "verus-lint-impls"], cwd=WS, env=env, capture_output=True, text=True)
    impls = re.search(r"^VERUS_LINT_IMPLS=(.+)$", tool.stdout, re.M)
    if not impls:
        return got, [*wrong, f"no program verus-lint-impls: {tool.stderr.strip()[-500:]}"]
    r = subprocess.run([impls[1], "--out", str(at / "impls"), "--artifacts", str(at / "artifacts.jsonl"), "--program", "coral-server-command", "--metadata", str(at / "metadata.json"), *crates], cwd=WS, env=env)
    if r.returncode:
        wrong.append("verus-lint-impls: an impl that Verus skipped, or no verdict (named above)")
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
                got, wrong = prove(crates, a.seed, Path(d), env)
            elif parts:
                got, wrong = outside(parts, env)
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
    for c in crates or sorted(got):
        print(f"PROVED {c}: {got[c]} functions, 0 errors" if got.get(c) else f"NOT PROVED {c}")
    for w in wrong:
        print(f"RED {w}")
    if not crates and not parts:
        print("nothing is asked: the plan says why")
        return 0
    print(f"{len(crates) - len(missing)} of {len(crates)} crates proved" if crates else f"{len(answer['proved'])} crates of {len(parts)} outside parts proved", f"in {answer['seconds']} s")
    return 1 if missing or wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
