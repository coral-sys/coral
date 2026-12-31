#!/usr/bin/env python3
"""What the workflow `nightly` asks, shard by shard, and what it was answered. (Python 3.11 standard library; needs cargo and Verus.)

  nightly_run.py plan --out plan.json [--day N] [--github-output FILE]
  nightly_run.py run --plan plan.json --shard NAME --answer FILE
  nightly_run.py verdict --plan plan.json --answers DIR --commit SHA [--summary FILE]

  whole      every crate proved from nothing, at another seed of the solver each night (SEEDS in turn), and tests/external at seed 0
  faults     the planted faults: each has to be refused where its file says. All of them take TURNS nights; a night names how many it asks and how many it leaves
  manual     the planted faults that a test has to find (.verus-mutants.toml, `manual_mutant`)
  vacuity    whether the `requires` of each function can be met at all
  slow       the ignored tests of nightly_tests.tsv
  outside    tests/external: its tests, its planted faults, and a proof and a model from outside against the archives
  tests      the tests of every crate, in the shards of ci_plan.py; those of over 13 GB in a shard of their own, one after the other
  gpu        the programs that start servers on a pretend GPU, and what only runs by hand on a real one, which is compiled
  python     every Python suite of tools/
  strict     no warning at all, in the whole tree, of the lint rules that are errors (ci_strict.py)
  format     the form of every Rust file (tools/fmt_check.sh); main asks the changed ones
  links      the links of our pages to other sites; a red here is most often of the other site
  archives   each crate to publish, out of its own archive, and the outside crates against the archives (tools/release_rehearsal.py)

An answer names each thing asked and whether it was good. One that is missing is red, as is a shard without an answer: nothing is asked twice, and no limit of the solver is changed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ci_docs  # noqa: E402
import ci_plan  # noqa: E402
import ci_strict  # noqa: E402
import verify_plan  # noqa: E402

SEEDS = (1, 2, 3, 7, 11)
TURNS = 7  # nights until every planted fault was asked
FAULT_SHARDS, PIECE = 6, 2000.0  # shards a night; the seconds of one crate's faults that stand together, by tools/cli/mutants-costs.tsv
VACUITY_SHARDS, VACUITY_PIECE = 10, 200.0  # the seconds of a crate's whole proof that one piece stands for
SLOW_SHARDS, USER_PARTS = 2, 3
SLOWER = 4  # the tool's clocks are set for a faster machine: a run that they stop says nothing of a fault
GPU = {"FAKE_DRIVER_SERVERS": "1", "FAKE_DRIVER_ROOM_GB": "13", "FAKE_DRIVER_GB": "11", "FAKE_DRIVER_LANES": "3", "FAKE_DRIVER_BUILD_S": "2400", "FAKE_DRIVER_TEST_S": "1500", "FAKE_DRIVER_BY_HAND": "0"}  # for 16 GB and 4 processors
PYTHON = {"ci_python.py": ["python3", "tools/public_ci/ci_python.py"], "ci_python.py --in-folder": ["tools/public_ci/ci_in_folder.sh", "python3", "tools/public_ci/ci_python.py", "--in-folder"]}
KINDS = {"whole", "faults", "manual", "vacuity", "slow", "outside", "tests", "gpu", "python", "strict", "format", "links", "archives"}
REFUSED = {"killed-by-proof", "killed-by-compiler", "killed-by-test", "killed-by-policy"}
NO_PROBE = "no mutants in the selected packages, files or diff"  # verus-mutants, of a crate whose every `requires` stands on a declaration without a body
IGNORED = re.compile(r'#\[ignore(?:\s*=\s*"((?:[^"\\]|\\.)*)")?\s*\](?:\s*(?:#\[[^\n]*\]|//[^\n]*))*\s*(?:pub(?:\([a-z]+\))?\s+)?fn\s+(\w+)')


def deal(items: dict[str, float], bins: int) -> list[list[str]]:
    """ITEMS (name -> seconds) over BINS, the longest first into the emptiest."""
    out: list[tuple[float, list[str]]] = [(0.0, []) for _ in range(bins)]
    for i in sorted(items, key=lambda i: (-items[i], i)):
        k = min(range(bins), key=lambda k: (out[k][0], k))
        out[k] = (out[k][0] + items[i], [*out[k][1], i])
    return [sorted(b) for _, b in out]


def fault_ids(ws: Path) -> list[str]:
    return sorted(f.stem for f in (ws / "config/planted-faults").glob("PF-*.toml"))


def of_crate(fault: str) -> str:
    return fault.removeprefix("PF-").split(".")[0]


def fault_bins(ids: list[str], rows: list[list[str]]) -> list[list[str]]:
    """The faults of each shard of all TURNS nights: those of one crate together, up to PIECE seconds, for each piece proves the clean crate first."""
    own = {r[1]: float(r[2]) for r in rows if r[0] == "control"}
    crate = {r[0]: (float(r[1]), float(r[2])) for r in rows if len(r) == 3 and r[0] != "control"}
    base, each = crate["default"]
    pieces: dict[str, tuple[float, list[str]]] = {}
    for c in sorted({of_crate(i) for i in ids}):
        n, b = 1, crate.get(c, (base, each))[0]
        for i in (i for i in ids if of_crate(i) == c):
            s = own.get(i, crate.get(c, (base, each))[1])
            if f"{c} {n}" in pieces and pieces[f"{c} {n}"][0] + s > max(PIECE, b + s):
                n += 1
            t, had = pieces.get(f"{c} {n}", (b, []))
            pieces[f"{c} {n}"] = (t + s, [*had, i])
    return [[i for p in b for i in pieces[p][1]] for b in deal({p: t for p, (t, _) in pieces.items()}, TURNS * FAULT_SHARDS)]


def requires_in(ws: Path, at: str) -> bool:
    return any(re.search(r"\brequires\b", f.read_text(encoding="utf-8", errors="replace")) for f in (ws / at / "src").rglob("*.rs"))


def slow_rows(file: Path) -> list[list[str]]:
    return [ln.split("\t") for ln in file.read_text().splitlines() if ln and not ln.startswith("#")]


def ignored(ws: Path) -> dict[str, str]:
    """Each ignored test of the workspace, `file name` -> the reason that its source gives."""
    out = {}
    for at in subprocess.run(["git", "-C", str(ws), "grep", "-lz", "#\\[ignore", "--", "*.rs"], capture_output=True, text=True).stdout.split("\0"):
        if at and not at.startswith("tests/external/"):
            out |= {f"{at} {m[2]}": m[1] or "no reason given" for m in IGNORED.finditer((ws / at).read_text(encoding="utf-8"))}
    return out


def of_tests(ws: Path, metadata: dict) -> dict:
    """The tests of every crate in ci_plan.py's shards, and the parts of the pretend GPU."""
    return ci_plan.plan(ci_plan.for_tests(verify_plan.Tree(ws, metadata), metadata), {"every": "the night's run"}, ci_plan.costs(ci_plan.COSTS))


def plan(ws: Path, metadata: dict, day: int, commit: str, tests: dict | None = None) -> dict:
    tree = verify_plan.Tree(ws, metadata)
    whole = verify_plan.plan(tree, {"every": "the night's run"}, commit, verify_plan.costs(verify_plan.COSTS))
    seed, turn = SEEDS[day % len(SEEDS)], day % TURNS
    shards = [{"name": f"whole-{s['name']}", "kind": "whole", "asked": s["crates"] or [f"tests/external/{p}" for p in s["outside"]], "shard": s} for s in whole["shards"]]
    ids = fault_ids(ws)
    bins = fault_bins(ids, slow_rows(ws / "tools/cli/mutants-costs.tsv"))
    if sorted(i for b in bins for i in b) != ids or not ids:
        raise SystemExit("nightly_run: a planted fault is in no shard, or in two")
    tonight = bins[turn::TURNS]
    shards += [{"name": f"faults-{k}", "kind": "faults", "asked": b} for k, b in enumerate(tonight, 1) if b]
    manual = [m["id"] for m in tomllib.loads((ws / ".verus-mutants.toml").read_text())["manual_mutant"]]
    shards.append({"name": "manual", "kind": "manual", "asked": sorted(manual)})
    cost = verify_plan.costs(verify_plan.COSTS)
    items = {}
    for c in sorted(tree.proved):
        if requires_in(ws, tree.at[c]):
            s = cost.get(c, verify_plan.UNKNOWN)[1]
            n = max(1, -(-int(s) // int(VACUITY_PIECE)))
            items |= {f"{c} {k}/{n}": s / n for k in range(1, n + 1)}
    shards += [{"name": f"vacuity-{k}", "kind": "vacuity", "asked": b} for k, b in enumerate(deal(items, VACUITY_SHARDS), 1) if b]
    slow = {f"{r[1]} {r[2]}": float(r[4]) for r in slow_rows(HERE / "nightly_tests.tsv")}
    shards += [{"name": f"slow-{k}", "kind": "slow", "asked": b} for k, b in enumerate(deal(slow, SLOW_SHARDS), 1) if b]
    shards += [{"name": f"outside-{w}", "kind": "outside", "asked": [f"external_build.sh --{w}"]} for w in ("test", "mutants", "packaged")]
    tests = tests or of_tests(ws, metadata)
    shards += [{"name": s["name"], "kind": "tests", "asked": s["pieces"], "shard": {"why": tests["why"], "shards": [s]}} for s in tests["shards"]]
    shards += [{"name": f"gpu-{p}", "kind": "gpu", "asked": [f"tests/fake-driver {p}"]} for p in tests["gpu"]]
    shards.append({"name": "python", "kind": "python", "asked": list(PYTHON)})
    shards.append({"name": "strict", "kind": "strict", "asked": ["ci_strict.py whole"]})
    shards.append({"name": "format", "kind": "format", "asked": ["fmt_check.sh --all"]})
    shards.append({"name": "links", "kind": "links", "asked": ["ci_docs.py outside"]})
    shards.append({"name": "archives", "kind": "archives", "asked": ["release_rehearsal.py archives"]})
    shards += [{"name": f"archives-users-{k}", "kind": "archives", "asked": [f"release_rehearsal.py users --part {k}/{USER_PARTS}"]} for k in range(1, USER_PARTS + 1)]
    other = {k: why for k, why in ignored(ws).items() if k.split(" ")[1] not in {s.split(" ")[1].split("::")[-1] for s in slow}}
    return {"commit": commit, "day": day, "seed": seed, "shards": shards,
            "told": [f"solver seed of this night: {seed} (of {', '.join(map(str, SEEDS))}, in turn); tests/external is proved at seed 0",
                     f"planted faults: turn {turn + 1} of {TURNS}, {sum(map(len, tonight))} of {len(ids)} asked; {len(ids) - sum(map(len, tonight))} are for the other nights",
                     f"ignored tests: {len(slow)} asked, {len(other)} not: " + "; ".join(f"{k} ({why})" for k, why in sorted(other.items()))]}


def run(cmd: list[str], log: Path | None = None, **env: str) -> tuple[int, str]:
    """Runs CMD in the workspace, its words printed as they come: (exit code, those words)."""
    print("$ " + " ".join(cmd)[:300], flush=True)
    p = subprocess.Popen(cmd, cwd=WS, env=os.environ | env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    said = []
    for ln in p.stdout or ():
        print(ln, end="", flush=True)
        said.append(ln)
    return p.wait(), "".join(said)


def tool(name: str, variable: str) -> str:
    said = subprocess.run(["bash", "tools/lint.sh", "tools", name], cwd=WS, capture_output=True, text=True)
    if not (m := re.search(rf"^{variable}=(.+)$", said.stdout, re.M)):
        raise ValueError(f"no program {name}: {said.stderr[-400:]}")
    return m[1]


def slower_clocks(text: str) -> str:
    """The tool's configuration with SLOWER times the seconds after which it stops a run. The solver's limits are not in it."""
    out, n = re.subn(r"(?m)^((?:baseline_)?timeout_seconds = )(\d+)$", lambda m: f"{m[1]}{int(m[2]) * SLOWER}", text)
    if n < 2:
        raise ValueError("the tool's configuration does not have its clocks in the form that is read here")
    return out


def tests_passed(said: str) -> int:
    """How many tests ci_tests.py saw pass: by the words of a test program, and by its own for each test that it runs by itself."""
    return sum(map(int, re.findall(r"^test result: ok\. (\d+) passed; 0 failed", said, re.M))) + len(re.findall(r"^ci_tests: \S+: ok in \d+ s$", said, re.M))


def links_written(ws: Path) -> int:
    """How many links to other sites our pages hold, counted here, for ci_docs.py names only the dead ones: none dead of none asked is no answer."""
    return sum(len(re.findall(r"\bhttps?://", (ws / p).read_text(encoding="utf-8", errors="replace"))) for p in ci_docs.pages_of(ws))


def answers(summary: Path) -> list[dict]:
    return json.loads(summary.read_text())["results"] if summary.is_file() else []


def mutants(args: list[str]) -> tuple[int, list[dict], str]:
    """One run of verus-mutants, its results and its words."""
    vm, summary = tool("cargo-verus-mutants", "VERUS_MUTANTS"), WS / "target/verus-mutants/summary.json"
    summary.unlink(missing_ok=True)
    rc, said = run([vm, "verus-mutants", "run", *args, "--manifest-path", str(WS), "--worker-root", str(Path(os.environ.get("CARGO_TARGET_DIR") or WS / "target") / "mutants-worker")])
    return rc, answers(summary), said


def refused(asked: list[str], results: list[dict]) -> list[str]:
    """Those of ASKED that were refused, each by one result of its own."""
    said: dict[str, list[str]] = {}
    for r in results:
        said.setdefault(r["mutant"]["id"], []).append(r["outcome"])
    return [i for i in asked if len(said.get(i, [])) == 1 and said[i][0] in REFUSED]


def met(rc: int, results: list[dict], said: str) -> bool:
    """Whether every probe `assert(false)` was refused by a proof: then what stands above it can be met. No probe at all counts only where the tool says that it has none to put."""
    return rc == 0 and (all(r["outcome"] == "killed-by-proof" for r in results) if results else NO_PROBE in said)


def ask(s: dict, seed: int) -> tuple[list[str], list[str], list[str]]:
    """What of S["asked"] was good, what is wrong beside it, and what is told."""
    good, wrong, told = [], [], []
    if s["kind"] == "whole":
        with tempfile.TemporaryDirectory() as d:
            of, a = Path(d, "plan.json"), Path(d, "answer.json")
            of.write_text(json.dumps({"shards": [s["shard"]]}))
            rc, _ = run([sys.executable, str(HERE / "verify_prove.py"), "--plan", str(of), "--shard", s["shard"]["name"], "--answer", str(a), "--seed", str(seed)])
            got = json.loads(a.read_text())
        good = [c for c in s["asked"] if got["proved"].get(c)] if s["shard"]["crates"] else s["asked"] if rc == 0 and got["proved"] else []
        wrong = got["wrong"] + ([f"verify_prove.py ended with {rc}"] if rc and not got["wrong"] and len(good) == len(s["asked"]) else [])
        told.append(f"{sum(got['proved'].values())} functions of {len(got['proved'])} crates")
    elif s["kind"] in ("faults", "manual", "vacuity"):
        toml = WS / ".verus-mutants.toml"
        toml.write_text(slower_clocks(toml.read_text()))
        print(f"the clocks of verus-mutants: {SLOWER} times those of {toml.name}, for a machine of 4 processors; no limit of the solver is changed")
        if s["kind"] == "vacuity":
            n, none, unread = 0, [], set()
            for item in s["asked"]:
                crate, part = item.split(" ")
                rc, got, said = mutants(["--automatic-only", "--operator", "vacuous-requires", "-p", crate, "--shard", part])
                n += len(got)
                none += [] if got else [crate]
                unread |= set(re.findall(r"^warning: skipping (.+)$", said, re.M))
                good += [item] if met(rc, got, said) else []
                wrong += [f"{r['mutant']['file']}::{r['mutant']['function']}: {r['outcome']}" for r in got if r["outcome"] != "killed-by-proof"]
            told.append(f"{n} functions with a `requires`" + (f"; none with a body in {', '.join(none)}" if none else ""))
            told += [f"NOT SEARCHED, the tool cannot read it: {u}" for u in sorted(unread)]
        else:
            kind = ["--planted-only", "--planted-profile", "premerge", "--require-verified-baselines"] if s["kind"] == "faults" else ["--manual-only"]
            rc, got, _ = mutants([*kind, *(x for i in s["asked"] for x in ("--mutant", i))])
            good = refused(s["asked"], got)
            wrong = [f"{r['mutant']['id']}: {r['outcome']}" for r in got if r["outcome"] not in REFUSED]
            wrong += [f"verus-mutants ended with {rc}"] if rc and not wrong else []
    elif s["kind"] == "slow":
        rows = {f"{r[1]} {r[2]}": r for r in slow_rows(HERE / "nightly_tests.tsv")}
        for item in s["asked"]:
            package, _, name, target, _, _, prints = rows[item]
            rc, said = run(["cargo", "test", "--release", "-p", package, "--test", target, "--", "--ignored", "--exact", name, "--nocapture"])  # with one thread the test's name would stand before the first word that it prints
            ran = re.search(r"^test result: ok\. 1 passed; 0 failed", said, re.M)
            good += [item] if rc == 0 and ran and re.search(prints, said, re.M) else []
    elif s["kind"] == "outside":
        rc, said = run(["bash", "tools/external_build.sh", *s["asked"][0].split(" ")[1:]])
        good = s["asked"] if rc == 0 else []
        told += [ln.removeprefix("external: ") for ln in said.splitlines() if re.match(r"external: (every planted|the tests|\d+ of)", ln)]
    elif s["kind"] == "tests":
        with tempfile.TemporaryDirectory() as d:
            (of := Path(d, "plan.json")).write_text(json.dumps(s["shard"]))
            rc, said = run([sys.executable, str(HERE / "ci_tests.py"), "--plan", str(of), "--shard", s["shard"]["shards"][0]["name"]])
        passed = tests_passed(said)
        good = s["asked"] if rc == 0 and passed else []
        wrong = re.findall(r"^ci_tests: (.*\bFAILED\b.*)$", said, re.M) + sorted(set(re.findall(r"^test (.+) \.\.\. FAILED$", said, re.M)))
        told.append(f"{passed} tests passed")
    elif s["kind"] == "gpu":
        part = s["asked"][0].split(" ")[1]
        rc, said = run(["tests/fake-driver/run.sh", *(["--by-hand"] if part == "by-hand" else ["--part", f"{part}/4"])], **GPU)
        good = s["asked"] if rc == 0 else []
        told += re.findall(r"^fake-driver: (NOT RUN HERE.*)$", said, re.M)
    elif s["kind"] == "python":
        for item in s["asked"]:
            rc, said = run(PYTHON[item])
            ended = re.findall(r"^ci_python: ((\d+) of (\d+) suites passed, (\d+) tests ran)$", said, re.M)
            good += [item] if rc == 0 and len(ended) == 1 and ended[0][1] == ended[0][2] != "0" and ended[0][3] != "0" else []
            wrong += re.findall(r"^ci_python: RED: (.*)$", said, re.M)
            told += [e[0] for e in ended]
    elif s["kind"] == "strict":
        rc, said = run([sys.executable, str(HERE / "ci_strict.py"), "whole"])
        rules = re.findall(r"^  (\S+): (?:deny|warn), \d+ on this tree, ", said, re.M)
        good = s["asked"] if rc == 0 and tuple(rules) == ci_strict.RULES else []
        wrong = re.findall(r"^(error\[.*|NOT JUDGED.*)$", said, re.M)
        told.append(f"{len(rules)} rules asked")
    elif s["kind"] == "format":
        rc, said = run(["tools/fmt_check.sh", "--all"])
        judged = sum(map(int, re.findall(r"^rust_form: (\d+) files: ", said, re.M)))
        good = s["asked"] if rc == 0 and judged else []
        wrong = re.findall(r"^  (\S+\.rs)$", said, re.M)
        told.append(f"{judged} files judged")
    elif s["kind"] == "links":
        n = links_written(WS)
        rc, said = run([sys.executable, str(HERE / "ci_docs.py"), "outside"])
        ended = re.findall(r"^(\d+) links to other sites did not answer$", said, re.M)
        good = s["asked"] if rc == 0 and ended == ["0"] and n else []
        wrong = re.findall(r"^(OTHER SITE: .*)$", said, re.M) + ([] if n else ["our pages hold no link to another site, so none was asked"])
        told.append(f"{n} links to other sites stand in our pages")
    elif s["kind"] == "archives":
        with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as d:
            what, *more = s["asked"][0].split(" ")[1:]
            rc, said = run([sys.executable, "tools/release_rehearsal.py", what, d, *more])
        ended = re.findall(r"^rehearsal: (\d+) of (\d+) passed", said, re.M)
        good = s["asked"] if rc == 0 and len(ended) == 1 and ended[0][0] == ended[0][1] != "0" else []
        told += [f"{a} of {b} checks passed" for a, b in ended]
        wrong = re.findall(r"^FAIL .*$", said, re.M)
    else:
        raise ValueError(f"a kind that nobody asks: {s['kind']}")
    return good, wrong, told


def verdict(plan: dict, got: dict[str, dict], commit: str) -> tuple[list[str], list[str]]:
    """What is red, and the lines that say how many of how many."""
    red, told = [], list(plan["told"])
    if plan["commit"] != commit:
        red.append(f"the plan is of commit {plan['commit']}, and this run is of {commit}")
    if missing := KINDS - {s["kind"] for s in plan["shards"]}:
        red.append(f"the plan asks nothing of {sorted(missing)}")
    count: dict[str, list[int]] = {}
    for s in plan["shards"]:
        a, n = got.get(s["name"]), count.setdefault(s["kind"], [0, 0])
        n[1] += len(s["asked"])
        if not s["asked"]:
            red.append(f"{s['name']}: it asks nothing")
        if a is None:
            red.append(f"{s['name']}: no answer to {len(s['asked'])} asked")
            continue
        if a["commit"] != commit or a["asked"] != s["asked"]:
            red.append(f"{s['name']}: its answer is of another commit or of other things than the plan's")
            continue
        good = [i for i in s["asked"] if i in set(a["good"])]
        n[0] += len(good)
        red += [f"{s['name']}: {w}" for w in a["wrong"]] + [f"{s['name']}: not good: {i}" for i in s["asked"] if i not in set(good)]
        told += [f"{s['name']}: {t}, {a['seconds']} s" for t in a["told"] or ["done"]]
    if stray := sorted(set(got) - {s["name"] for s in plan["shards"]}):
        red.append(f"answers that the plan did not ask: {stray}")
    return red, [*(f"{k}: {a} of {b}" for k, (a, b) in count.items()), *told]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["plan", "run", "verdict"])
    ap.add_argument("--day", type=int, default=int(time.time()) // 86400)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--shard")
    ap.add_argument("--answer", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--github-output", type=Path)
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    head = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if a.what == "plan":
        meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(WS / "Cargo.toml")], capture_output=True, text=True, check=True).stdout
        made = plan(WS, json.loads(meta), a.day, head)
        a.out.write_text(json.dumps(made, indent=1) + "\n")
        print("\n".join([*made["told"], *(f"{s['name']}: {len(s['asked'])} asked" for s in made["shards"])]))
        if a.github_output:
            with a.github_output.open("a") as f:
                f.write(f"shards={json.dumps([s['name'] for s in made['shards']])}\n")
        return 0
    made = json.loads(a.plan.read_text())
    if a.what == "run":
        [s] = [s for s in made["shards"] if s["name"] == a.shard]
        t0 = time.time()
        print(f"{a.shard}: {len(s['asked'])} asked; solver seed {made['seed'] if s['kind'] == 'whole' else 0}", flush=True)
        try:
            good, wrong, told = ask(s, made["seed"])
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            good, wrong, told = [], [f"{type(e).__name__}: {e}"], []
        a.answer.write_text(json.dumps({"commit": head, "asked": s["asked"], "good": good, "wrong": wrong, "told": told, "seconds": round(time.time() - t0)}, indent=1) + "\n")
        print("\n".join([*(f"RED {w}" for w in wrong), *(f"NOT GOOD {i}" for i in s["asked"] if i not in good), *told, f"{a.shard}: {len(good)} of {len(s['asked'])} good"]))
        return 1 if wrong or len(good) != len(s["asked"]) else 0
    try:
        red, told = verdict(made, {f.stem: json.loads(f.read_text()) for f in sorted(a.answers.rglob("*.json"))}, a.commit)
    except (OSError, ValueError, KeyError, TypeError) as e:
        red, told = [f"an answer cannot be read: {type(e).__name__}: {e}"], []
    lines = [f"Nightly: {'red' if red else 'green'}", *(f"- RED {r}" for r in red), *(f"- {t}" for t in told)]
    print("\n".join(lines))
    if a.summary:
        with a.summary.open("a") as f:
            f.write("\n".join(lines) + "\n")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
