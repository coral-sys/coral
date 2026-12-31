#!/usr/bin/env python3
"""One round of comparisons on the MI210s: what is owed, the packs of its runs, their verdicts, and the lists of release/replays/mi210 written anew.

  round.py owed                          prints the files that a card owes a comparison, or `nothing`. Exit 0 nothing, 10 something
  round.py lay COMMIT LOGS OUT           makes OUT/<run>/ for each run of runs.toml, out of the logs of on-pool.sh in LOGS. Refused: another commit, a program whose bytes are not its sum, a compared
                                         plan that is not the commit's own, a code object of the commit that the folder of the settings lacks
  round.py judge OUT                     reads each run's raw logs again, prints a line a run and the sums. Exit 0 only if every run is there and clean
  round.py write OUT COMMIT              judges, and then writes the lists, programs.txt and compared/, and takes the lines of judged/ out. Nothing is written unless every run is clean
Settings (paths, folders of the cluster): the environment, which run.sh fills from a file outside the repository."""
from __future__ import annotations

import base64
import gzip
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # of the repository
LISTS = "coral/release/replays/mi210"
OURS = ("node.sh", "copies.py", "planted.py")
LEAST = {"the graph, four queued": 300, "the graph, one round at a time": 100, "its launches with no wait, four queued": 100}  # rounds of each kind, for each case


class Bad(Exception):
    """A refusal, in words for the one who reads the log."""


def table() -> dict:
    return tomllib.loads((HERE / "runs.toml").read_text(encoding="utf-8"))


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def sources(*args: str) -> list[str]:
    done = subprocess.run([sys.executable, "-I", str(ROOT / "coral/tools/replay_sources.py"), *args], capture_output=True, text=True)
    if done.returncode:
        raise Bad(f"replay_sources.py {' '.join(args)}: {done.stderr.strip()[-300:]}")
    return done.stdout.splitlines()


def owed(folder: Path) -> list[str]:
    """The files with an `owed` line."""
    return sorted(line.split()[1] for at in folder.glob("judged/*.txt") for line in at.read_text(encoding="utf-8").splitlines() if line.startswith("owed "))


def section(log: str, begin: str, end: str) -> str:
    parts = log.split(begin + "\n")
    if len(parts) != 2 or end not in parts[1]:
        raise Bad(f"the log does not have {begin} once, whole")
    return parts[1].split(end)[0]


def plans(log: str) -> dict[str, list[str]]:
    """{server: its plan lines} of on-pool.sh lines."""
    out: dict[str, list[str]] = {}
    at = None
    for line in log.splitlines():
        if line.startswith("SERVER "):
            at = out.setdefault(line.split()[1], [])
        elif line.startswith("PLAN ") and at is not None:
            at.append(line[5:])
    return out


def listed(text: str) -> list[str]:
    """The plan lines of a list: `<requests> <steps> <launches> <hash>`."""
    return [" ".join(w[:4]) for w in (line.split() for line in text.splitlines()) if len(w) == 7 and w[4] == "compared"]


def lay(commit: str, logs: Path, out: Path) -> None:
    said = table()
    programs, lines = ((logs / name).read_text(encoding="utf-8", errors="replace") for name in ("programs.log", "lines.log"))
    for name, log in (("programs.log", programs), ("lines.log", lines)):
        if f"COMMIT {commit}\n" not in log or not re.search(r"^ENDED 0$", log, re.M):
            raise Bad(f"{name} is not of {commit}, or did not end well")
    want = {line.split()[1] for line in lines.splitlines() if line.startswith("SERVED ")}
    have = set((logs / "objects.txt").read_text(encoding="utf-8").split())
    if not want or want - have:
        raise Bad(f"{len(want)} code objects are launched, {len(want - have)} are not in the folder: {sorted(want - have)[:3]}")
    built, moved = plans(lines), set()
    for run in said["runs"]:
        server = said["servers"][run["server"]]
        mine = built.get(run["server"], [])
        if not mine:
            raise Bad(f"{run['name']}: no plan line of {run['server']}")
        for line in listed((ROOT / LISTS / server["list"]).read_text(encoding="utf-8")):
            if line not in mine:
                moved.add(f"NEW PLAN {server['list']}: the commit has another one than {line[:40]}..")
        at = out / run["name"]
        at.mkdir(parents=True)
        program = gzip.decompress(base64.b64decode(section(programs, f"PROGRAM {server['program']}", f"END {server['program']}")))
        digest = hashlib.sha256(program).hexdigest()
        if f"SHA256 {server['program']} {digest}\n" not in programs:
            raise Bad(f"{server['program']}: the bytes are not those of its sum")
        (at / server["program"]).write_bytes(program)
        (at / server["program"]).chmod(0o755)
        for name in OURS:
            (at / name).write_bytes((HERE / name).read_bytes())
        (at / "plans.txt").write_text("".join(sorted(line + "\n" for line in mine)), encoding="utf-8")
        tree = git("archive", f"{commit}:coral", "std/kernels/mi210")
        (at / "coral").mkdir()
        subprocess.run(["tar", "-x", "-C", str(at / "coral")], input=tree, check=True)
        (at / "coral/TREE_COMMIT").write_text(commit + "\n", encoding="utf-8")
        env = {"COMMIT": commit, "TARGET": server["target"], "PROGRAM": server["program"], "SHA256": digest, "GPUS": server["gpus"], "CASES": ",".join(run["cases"]), "OTHERS": ",".join(run["others"]),
               "OPTIONS": " ".join(server["options"]), "ROUNDS": server.get("rounds", 300), "SECONDS_MOST": run["minutes"] * 60 - 240, "CKPT": os.environ[server["checkpoint"] + "_CKPT"],
               **{name: os.environ[name] for name in ("OBJECTS", "ROCM", "LT_ROOT", "RCCL", "TUNER", "SCRATCH")}}
        (at / "run.env").write_text("".join(f"{name}={shlex.quote(str(value))}\n" for name, value in env.items()), encoding="utf-8")
    print("".join(f"{line}\n" for line in sorted(moved)) + f"{len(said['runs'])} runs of {commit}, {len(want)} code objects, all there")


class Verdict(NamedTuple):
    """What a run's raw logs say, counted here."""

    why: list[str]
    rounds: int
    kinds: int
    begin: str
    end: str
    job: str
    firmware: str
    paid: list[str]  # the lines of the plans that the list gets from it


def judge(at: Path, run: dict, commit: str | None = None) -> Verdict:
    """Counts a run anew from the program's own lines. The last line of run.log is asked for too, and is not enough."""
    why: list[str] = []
    log, program = ((at / name).read_text(encoding="utf-8", errors="replace") if (at / name).is_file() else "" for name in ("run.log", "program.log"))
    if not log.rstrip().split("\n")[-1].startswith("ROUND GOOD"):
        why.append(f"its last line: {log.rstrip().splitlines()[-1][:160] if log.strip() else 'no log'}")
    begin = re.search(r"^node \S+ job (\S+), .*start (\S+), commit (\w{40}),", log, re.M)
    end = re.search(r"^program: exit \d+ at (\S+)$", log, re.M)
    firmware = re.search(r"^firmware MEC of the node's GPUs: (.*)$", log, re.M)
    if not begin or not end or commit and begin[3] != commit:
        why.append("no beginning or end, or another commit")
    lines = sorted({re.sub(r"^\[[^]]*\] ", "", line) for line in program.splitlines() if re.match(r"\[[^]]*\] LINE ", line)})
    rounds, kinds = Counter(), 0
    for line in lines:
        case, what, count = (x.strip() for x in line.removeprefix("LINE ").split("|")[:3])
        got = re.fullmatch(r"(ODD|SEEN) (\d+) of (\d+)", count)
        if not got:
            why.append(f"a line that is not read: {line[:120]}")
            continue
        a, b = int(got[2]), int(got[3])
        if got[1] == "ODD":
            if a:
                why.append(f"{case}: {what}: {a} of {b} rounds differ")
            if what in LEAST:
                rounds[case, what] += b
        else:
            kinds += 1
            if a != b or not b:
                why.append(f"{case}: {what}: seen in {a} of {b}")
    for case in run["cases"]:
        for what, least in LEAST.items():
            if rounds[case, what] < least:
                why.append(f"{case}: {what}: {rounds[case, what]} rounds, not {least}")
    if other := {case for case, _ in rounds} - set(run["cases"]):
        why.append(f"cases that nobody asked for: {sorted(other)}")
    if not kinds:
        why.append("no planted fault")
    # Two plans may have one size, a step with a picture and one without: the program says which one a case took.
    line_of = dict(re.findall(r"\] plan (\d+) has the line (\d+ \d+ \d+ \w{64})$", program, re.M))
    took = {case: line_of.get(plan, "") for case, plan in re.findall(r"\] ([\w-]+): plan (\d+) ", program)}
    if lack := [case for case in run["cases"] if not took.get(case)]:
        why.append(f"no plan is named for {lack}")
    paid = [took[case] for case in run["pays"] if took.get(case)]
    return Verdict(why, sum(rounds.values()), kinds, begin[2] if begin else "", end[1] if end else "", begin[1] if begin else "", firmware[1] if firmware else "not told", paid)


def judge_all(out: Path, commit: str | None = None) -> dict[str, Verdict]:
    got = {run["name"]: judge(out / run["name"], run, commit) for run in table()["runs"]}
    for name, v in got.items():
        print(f"{name}: {'CLEAN' if not v.why else 'NOT CLEAN'}, {v.rounds} rounds, {v.kinds} kinds of planted faults, job {v.job}, {v.begin} to {v.end}" + "".join(f"\n  {x}" for x in v.why[:6]))
    clean = [v for v in got.values() if not v.why]
    print(f"{len(clean)} of {len(got)} runs clean, {sum(v.rounds for v in clean)} rounds, {sum(v.kinds for v in clean)} kinds")
    return got


ROUND = "# round: "


def round_line(commit: str, some: list[Verdict]) -> str:
    """The one line of a list's head that a program writes."""
    begin, end = min(v.begin for v in some), max(v.end for v in some)
    kinds = sum(v.kinds for v in some)
    return (f"{ROUND}{begin[:10]} from {begin[11:16]} to {end[11:16]} (UTC), by the program of {commit[:8]}; {kinds} of {kinds} kinds of planted faults were seen in every round of theirs; "
            f"the GPUs' firmware: MEC {', '.join(sorted({v.firmware for v in some}))}")


def written(text: str, line: str, mine: list[str]) -> str:
    """A list with the round's line and with the plans `mine` in the place of the old, the smallest step first."""
    old = [x for x in text.splitlines() if len(x.split()) == 7 and x.split()[4] == "compared"]
    kept = [line if x.startswith(ROUND) else x for x in text.splitlines() if x not in old]
    if kept.count(line) != 1 or not mine or len({x.split()[3] for x in mine}) != len(mine):
        raise Bad(f"the list has {kept.count(line)} round lines, and {len(mine)} plans come, some of them twice")
    return "\n".join([*kept, *sorted(mine, key=lambda x: [int(n) for n in x.split()[:3]])]) + "\n"


def write(out: Path, commit: str) -> None:
    said, got = table(), judge_all(out, commit)
    if any(v.why for v in got.values()):
        raise Bad("nothing is written: a run is missing or not clean")
    folder = ROOT / LISTS
    new: dict[Path, str] = {}
    for name in sorted({s["list"] for s in said["servers"].values()}):
        runs = [run for run in said["runs"] if said["servers"][run["server"]]["list"] == name]
        mine = [f"{line} compared {got[run['name']].job} {commit}" for run in runs for line in got[run["name"]].paid]
        new[folder / name] = written((folder / name).read_text(encoding="utf-8"), round_line(commit, [got[run["name"]] for run in runs]), mine)
    *code, last = sources("--at", commit)
    digest, runtime = re.fullmatch(r"sources (\w{64}) runtime (\w{64})", last).groups()
    code = "\n".join(code) + "\n"
    if hashlib.sha256(code.encode()).hexdigest() != digest:
        raise Bad("the list of the compared code is not that of its digest")
    kept = [line for line in (folder / "programs.txt").read_text(encoding="utf-8").splitlines() if line and not line.startswith("program ")]
    new[folder / "programs.txt"] = "\n".join([*kept, f"program {commit} sources {digest} runtime {runtime}"]) + "\n"
    new[folder / f"compared/{digest}.txt"] = code
    for old in [*folder.glob("compared/*.txt"), *folder.glob("judged/*.txt")]:
        old.unlink()
    for path, text in new.items():
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"written: {len(new)} files; what changed on main since {commit[:8]} needs its lines again (replay_sources.py)")


def main(args: list[str]) -> int:
    match args:
        case ["owed"]:
            files = owed(ROOT / LISTS)
            print("\n".join(files) or "nothing")
            return 10 if files else 0
        case ["lay", commit, logs, out]:
            lay(commit, Path(logs), Path(out))
        case ["judge", out]:
            return int(any(v.why for v in judge_all(Path(out)).values()))
        case ["write", out, commit]:
            write(Path(out), commit)
        case _:
            print(__doc__, file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Bad as why:
        print(f"round.py: refused: {why}", file=sys.stderr)
        sys.exit(1)
