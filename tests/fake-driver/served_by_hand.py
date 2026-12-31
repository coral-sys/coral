#!/usr/bin/env python3
"""served_by_hand.py --no-run | --parts | --part K/N | --list: the servers on the fake driver that no check starts, for a start takes minutes and up to 44 GB (coral-main-served-daily.yml, once a day).

Beside them the comparisons of captured graphs (`PLAYS`; tests/graph_order/README.md), each on the pretend card with one small size: whether the program still takes every step of its server and comes to its end is seen nowhere else before a card is rented for it.

The servers are the names `fake_serve_*` in run.sh's list `by_hand_tests`, and their tests are the names in each program's own list `ALL`: read here, so a new program or test needs no line of its own.
run.sh compiles them for every push and runs none. Each test is asked alone, by its name, for DAILY_TEST_S seconds; a run that holds not exactly this one test, or in which it was not asked, is red like one that failed.
Built as run.sh builds (pretend_build.sh), in the same folders. --part K/N: every N-th test of the list from the K-th on, one behind the other. --parts: the numbers 1 to N as JSON, so many that each part fits its job; the workflow takes them, so a new test needs no edit there.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
CRATE = "coral-fake-driver"
DAILY_JOB_S = 540  # what a part may ask of its job of ten minutes
DAILY_TEST_S = 480  # one in a job of ten minutes, beside its set-up: 100 to 165 s on a host with room, over 270 s on one with twice as much at work as it has processors
# The programs of captured graphs, each with the words of its environment: one small size (CASES), behind every step that the server has; of V4 and of Llama on two GPUs one step alone (STEPS), for all their steps take some 8 minutes or more. Where every planted fault of one size takes that long, the comparison is ended before them (`SOONER`).
PLAY = "captured_graphs_leave_what_their_launches_leave"
PLAYS: dict[str, dict[str, str]] = {
    "graph_order": {"CASES": "prompt32x64"},
    "graph_order_gemma3": {"CASES": "prompt32x64", "GRAPH_ORDER": "--gpus 0,1 --pages 24000"},
    "graph_order_gemma3_pictures": {"CASES": "prompt32x64", "GRAPH_ORDER": "--gpus 0,1"},
    "graph_order_h100_deepseek": {"CASES": "prompt32", "GRAPH_ORDER": "--pages 4096"},
    "graph_order_h100_deepseek4_four_drafts": {"CASES": "prompt32", "STEPS": "prompt32", "GRAPH_ORDER": "--gpus 0,1,2,3", "TEXTS": "2051"},
    "graph_order_h100_qwen36_fp8": {"CASES": "prompt32x16"},
    "graph_order_h100_qwen36_fp8_drafts": {"CASES": "drafts2x8"},
    "graph_order_two": {"CASES": "prompt32", "STEPS": "prompt32", "GRAPH_ORDER": "--gpus 0,1"},
}
# How cargo starts a comparison: without the library path that it sets for its tests, which a server on MI210s refuses (tests/support/own_server.rs takes it away from its servers).
STARTED = {"CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER": "env -u LD_LIBRARY_PATH"}
# A comparison that is ended by us, as soon as its size's graph left the bytes of its launches.
SOONER = {"graph_order_gemma3", "graph_order_gemma3_pictures", "graph_order_h100_deepseek4_four_drafts", "graph_order_two"}
CARGO = '. "$here/pretend_build.sh"; mkdir -p "$pretend_target/fake-driver"; exec "${pretend_cargo[@]}" test "${pretend[@]}" "${pretend_server[@]}" "$@"'


def programs(run_sh: str) -> list[str]:
    """The servers in the text of run.sh's list of what is run by hand."""
    return re.findall(r"^ *(fake_serve_\w+)$", run_sh.split("\nby_hand_tests=(\n", 1)[1].split("\n)\n", 1)[0], re.M)


LIST = "const ALL: &[(&str, own_server::Test)] = &["


def names(main_rs: str, program: str = "a server") -> list[str]:
    """The names in a program's list `ALL`."""
    if LIST not in main_rs or "\n    ];" not in main_rs.split(LIST, 1)[1]:
        raise SystemExit(f"served-by-hand: coral/tests/fake-driver/tests/{program}/main.rs has no list of its tests in the form `{LIST}`, each test on a line of its own and `];` at four spaces: the daily run asks its tests by that list")
    return re.findall(r'\(\s*"(\w+)",', main_rs.split(LIST, 1)[1].split("\n    ];", 1)[0])


def every_test() -> list[tuple[str, str]]:
    return [(p, n) for p in programs((HERE / "run.sh").read_text()) for n in names((HERE / "tests" / p / "main.rs").read_text(), p)]


def everything() -> list[tuple[str, str]]:
    """The servers' tests and the comparisons, a program's side by side."""
    return every_test() + [(p, PLAY) for p in PLAYS]


def parts(tests: int) -> list[int]:
    """The parts 1 to N of so many tests: the fewest that each fit their job."""
    return list(range(1, -(-tests // (DAILY_JOB_S // DAILY_TEST_S)) + 1))


def cargo(*args: str) -> list[str]:
    return ["bash", "-c", CARGO, "served_by_hand", "-p", CRATE, *args]


OTHERS = "PARTIAL: only "  # what a comparison says of the sizes that nobody asked for; steps that were not taken are told otherwise


def like(out: str, size: str) -> bool:
    """Whether a line says that the size's graph left the bytes of its launches: some bytes, in some rounds."""
    return bool(re.search(rf"\] LINE {size} \| the graph, four queued \| ODD 0 of [1-9]\d* \| [1-9]\d* bytes a round", out))


def played(code: int, out: str, size: str) -> str:
    """Why a comparison of one size is not as it has to be, or nothing. It ends as failed by design, for the other sizes were not asked: that has to be its only fault."""
    if code == 124:
        return f"stopped after {DAILY_TEST_S} s"
    faults = re.findall(r"^\[ *[\d.]+ s\] FAILED: (.*)$", out, re.M)
    if faults[1:] or not all(f.startswith(OTHERS) for f in faults):
        return "; ".join(f for f in faults if not f.startswith(OTHERS))[:400] or "PARTIAL twice"
    if f'] COMPARED 1 of 1 sizes: ["{size}"]; without a result: []; not as it must be: []\n' not in out:
        return f"{size} was not compared, or not found right"
    if not like(out, size):
        return f"no line says that the graph of {size} left its launches' bytes"
    if "] closed: Ok(())\n" not in out:
        return "the session was not closed"
    return "" if faults and code == 101 else f"exit {code}, and {len(faults)} times PARTIAL"


def far_enough(size: str) -> str:
    """The line that a comparison of SOONER is ended at: the first one that says how often the size's graph left other bytes."""
    return f"] LINE {size} | the graph, four queued | "


def came_far(code: int, out: str, size: str) -> str:
    """Why a comparison of SOONER is not as it has to be, or nothing."""
    said = [ln for ln in out.splitlines() if far_enough(size) in ln]
    faults = re.findall(r"^\[ *[\d.]+ s\] FAILED: (.*)$", out, re.M)
    if faults:
        return "; ".join(faults)[:400]
    if not said:
        return f"stopped after {DAILY_TEST_S} s" if code == 124 else f"exit {code} before {size} was compared"
    return "" if like(said[0], size) else f"other bytes, or none: {said[0][:200]}"


def heard(args: list[str], env: dict[str, str], until: str) -> tuple[int, str]:
    """The exit code and the words of a run, which is ended, with all that it started, at the first line that holds `until`."""
    out = []
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True) as p:
        for line in p.stdout or ():
            out.append(line)
            if until in line:
                os.killpg(p.pid, signal.SIGKILL)
                break
    return p.returncode, "".join(out)


def verdict(code: int, out: str) -> str:
    """Why a run of one test is no pass, or nothing."""
    if code == 124:
        return f"stopped after {DAILY_TEST_S} s"
    if code:
        return f"exit {code}"
    if "\nrunning 1 tests\n" not in f"\n{out}" or not re.search(r"^test result: ok\. 1 passed; 0 failed$", out, re.M):
        return "it did not run this one test alone"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--no-run", action="store_true")
    what.add_argument("--list", action="store_true")
    what.add_argument("--parts", action="store_true")
    what.add_argument("--part")
    a = ap.parse_args()
    tests = everything()
    if a.list:
        print("\n".join(f"{p}\t{n}" for p, n in tests))
        return 0
    if a.parts:
        print(json.dumps(parts(len(tests))))
        return 0
    env = {**os.environ, "here": str(HERE), "ws": str(WORKSPACE), "cfg": "coral_fake_driver"}
    probe = {**env, "cfg_too": "coral_graph_probe"}
    if a.no_run:
        kinds = ((env, [p for p in dict(tests) if p not in PLAYS]), (probe, list(PLAYS)))
        return max(subprocess.run(cargo(*(x for p in ps for x in ("--test", p)), "--no-run"), env=e, check=False).returncode for e, ps in kinds)
    k, n = map(int, a.part.split("/"))
    mine, red = tests[k - 1 :: n], []
    if not 1 <= k <= n or not mine:
        sys.exit(f"served-by-hand: part {a.part} holds none of the {len(tests)} tests")
    for program, name in mine:
        begun = time.monotonic()
        run = ["timeout", "--kill-after=10", str(DAILY_TEST_S)]
        if program in PLAYS:  # thousands of lines, of which these say how it went
            size, words = PLAYS[program]["CASES"], {**{k: v for k, v in probe.items() if k not in ("STEPS", "CLASS", "TEXTS")}, **STARTED, "ROUNDS": "3", "LIMIT": "900", "GRAPH_ORDER": "", **PLAYS[program]}
            code, out = heard([*run, *cargo("--test", program, "--", "--ignored", "--nocapture", name)], words, far_enough(size) if program in SOONER else "\0")
            print("".join(x for x in out.splitlines(True) if re.search(r"^error|\] COMPARED |FAILED|closed: |STEPS TAKEN|panicked|^test result|graph, four queued", x)), end="")
            why = (came_far if program in SOONER else played)(code, out, size)
        else:
            r = subprocess.run([*run, *cargo("--test", program, "--", name)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False)
            print(r.stdout, end="")
            why = verdict(r.returncode, r.stdout)
        print(f"served-by-hand: {program} {name}: {'FAILED: ' + why if why else 'ok'}, {time.monotonic() - begun:.0f} s", flush=True)
        red += [f"{program}={name}"] if why else []
    print(f"served-by-hand: {'FAILED: ' + ' '.join(red) if red else 'ok'}: part {a.part}, {len(mine)} of {len(tests)} tests")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())
