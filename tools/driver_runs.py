#!/usr/bin/env python3
"""A pull request that trusts a GPU's driver with more names the driver's build and a run of `driver_probe` on it.

The driver pages are trust/assumptions/std/drivers/{cuda,hip,ffi}.md. A change that adds a sentence to one of them (against its merge base) passes
only if the pull request's body has, for each vendor of that page, a line of its own

    driver-run: <the driver's build>, <witness>

`<witness>` is an entry of release/hardware-witnesses.toml whose record is of `driver_probe` (tests/hardware/simt-capture), passed, on that build, at a commit
whose page has every sentence that is added: so the run is of the code that the new sentence is about. The build is what the program's line `driver:` says: for NVIDIA
the version, which must be the one that a server opens (std/devices/h100/served-driver.toml, held to the pins by a test there); for AMD the
SHA-256 of the list of pinned ROCm files (`runtime_files` of release/replays/mi210/runtime-files.toml), twelve or more of its digits.

A new wording that trusts the driver with nothing more says so instead:

    driver-run: no wider, <why>

and is disclosed for the Core lead, whose signature gives the class (trust_sign.py). Unlike that signature this rule is not advisory in the bar: on 28 December 2026 a
driver call was trusted on a script of one size, and it gave wrong bytes for a day.

Usage: driver_runs.py --workspace WS --base REV [--head REV]   (body: CORAL_PR with gh or GH_TOKEN, else CORAL_PR_BODY)
       driver_runs.py --workspace WS --record LOG --name WITNESS --program-sha256 HEX
           writes release/witness-runs/<WITNESS>-<vendor>.txt from the program's output LOG and prints the entry's `run` line. A log without all of its cases, each right
           and with every planted fault named, makes no record.
Exit status: 0 pass, 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trust_sign  # noqa: E402

PAGES = {"std/drivers/cuda": ("cuda",), "std/drivers/hip": ("hip",), "std/drivers/ffi": ("cuda", "hip")}  # each page, and the vendors that it is about
WITNESSES = "release/hardware-witnesses.toml"
RECORDS = "release/witness-runs"
NVIDIA_DRIVER = "std/devices/h100/served-driver.toml"
AMD_FILES = "release/replays/mi210/runtime-files.toml"
LINE = re.compile(r"^[\s`>*-]*driver-run:\s*(?P<build>[^,]+?)\s*,\s*(?P<rest>.*?)[\s`]*$", re.M | re.I)
FORM = "driver-run: <the driver's build>, <witness>"


def added(ws: Path, base: str, head: str) -> dict[str, list[str]]:
    """The sentences that the change adds to each driver page."""
    out = {}
    for page in PAGES:
        lines = trust_sign.assumption_delta(ws, base, head, page)
        if new := [ln[1:] for ln in lines if ln.startswith("+")]:
            out[page] = new
    return out


def record_of(ws: Path, head: str, name: str) -> tuple[dict, dict[str, list[str]], str]:
    """The entry `name`, its record's lines by their first word, and what is wrong with either ("")."""
    entry = tomllib.loads(trust_sign.show(ws, head, WITNESSES) or "").get("witness", {}).get(name)
    if entry is None:
        return {}, {}, f"{WITNESSES} has no entry `{name}`"
    vendor = entry.get("vendor", "")
    stem = name if name.endswith(f"-{vendor}") else f"{name}-{vendor}"
    text = trust_sign.show(ws, head, f"{RECORDS}/{stem}.txt")
    if text is None:
        return entry, {}, f"{RECORDS}/{stem}.txt is not there"
    if entry.get("run") != f"record sha256:{hashlib.sha256(text.encode()).hexdigest()}":
        return entry, {}, f"`run` of `{name}` is not the digest of {RECORDS}/{stem}.txt"
    lines: dict[str, list[str]] = {}
    for ln in text.splitlines():
        key, _, rest = ln.partition(": ")
        lines.setdefault(key, []).append(rest)
    return entry, lines, ""


def unfit(ws: Path, head: str, build: str, name: str, page: str, new: list[str]) -> tuple[str, str]:
    """The vendor of the run `name`, and why it does not show the sentences `new` of `page` on `build` ("")."""
    entry, rec, why = record_of(ws, head, name)
    vendor = entry.get("vendor", "")
    if why:
        return vendor, why
    if not any(c.startswith("driver_probe sha256:") for c in rec.get("code", [])):
        return vendor, f"`{name}` is no run of driver_probe"
    if not any(v.startswith("VERDICT PASS") for v in rec.get("verdict", [])):
        return vendor, f"`{name}` did not pass"
    said = " ".join(rec.get("driver", []))
    if vendor == "cuda":
        served = tomllib.loads(trust_sign.show(ws, head, NVIDIA_DRIVER) or "").get("build")
        if build != served:
            return vendor, f"no server opens driver `{build}` ({NVIDIA_DRIVER}: `{served}`)"
        if not re.search(rf"(?<![\w.]){re.escape(build)}(?![\w.])", said):
            return vendor, f"`{name}` ran on another driver: `{said}`"
    else:
        files = tomllib.loads(trust_sign.show(ws, head, AMD_FILES) or "").get("runtime_files", "")
        pinned = hashlib.sha256((trust_sign.show(ws, head, files) or "").encode()).hexdigest()
        if not re.fullmatch(r"[0-9a-f]{12,64}", build) or not pinned.startswith(build):
            return vendor, f"no server opens ROCm files `{build}` ({files}: {pinned[:12]})"
        if pinned not in said:
            return vendor, f"`{name}` ran on other ROCm files: `{said}`"
    commit = "".join(rec.get("commit", []))
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not trust_sign.have_commit(ws, commit):
        return vendor, f"`{name}` ran at `{commit}`, a commit that this repository does not have"
    then = trust_sign.sentences(trust_sign.assumption_text(ws, commit, page) or "")
    if lacks := [s for s in new if s not in then]:
        return vendor, f"`{name}` ran at {commit[:12]}, whose page does not say yet: `{lacks[0][:160]}`"
    return vendor, ""


def verdict(ws: Path, base: str, head: str, read_body) -> tuple[bool, list[str]]:
    """Whether the change passes, and the lines to print. `read_body` as trust_sign.verdict's."""
    new = added(ws, trust_sign.change_base(ws, base, head), head)
    if not new:
        return True, ["driver-runs: no sentence is added to a driver's page"]
    pre = f"error[driver-runs]: this change adds to {', '.join(f'{p}.md ({len(s)} sentences)' for p, s in new.items())}"
    fix = (f"Trusting a driver with more needs a run of driver_probe (tests/hardware/simt-capture) at a commit with the new sentence, and in the body `{FORM}` for each vendor "
           "of the page; a wording that trusts it with nothing more says `driver-run: no wider, <why>`")
    body, source = read_body()
    if body is None:
        return False, [f"{pre}, and the pull request's body cannot be read ({source}). {fix}"]
    runs = [(m["build"], m["rest"]) for m in LINE.finditer(trust_sign.parts(body)[0])]
    if not runs:
        return False, [f"{pre}, and the body ({source}) has no `driver-run:` line. {fix}"]
    if any(b.lower() == "no wider" for b, _ in runs):
        if len(runs) > 1 or not re.search(r"\w{3}.*\s.*\w{3}", runs[0][1]):
            return False, [f"{pre}: `no wider` stands alone and says why. {fix}"]
        return True, [f"DISCLOSE: driver-runs {p} changed and is said to trust the driver with nothing more: {runs[0][1]}" for p in new]
    bad = []
    for page, said in new.items():
        shown = set()
        whys = []
        for build, name in runs:
            vendor, why = unfit(ws, head, build, name.strip("` "), page, said)
            if why:
                whys.append(why)
            else:
                shown.add(vendor)
        if lacks := [v for v in PAGES[page] if v not in shown]:
            bad.append(f"{pre}; for {page} no run on {' and '.join(lacks)} shows it: {'; '.join(whys) or 'none is named'}. {fix}")
    return not bad, bad or [f"driver-runs: {', '.join(new)}: shown by {', '.join(f'{n} on {b}' for b, n in runs)}"]


CASE = re.compile(r"^CASE (?P<name>\S+): PASS: (?P<said>[1-9]\d* rounds, .*: 0 rounds wrong); planted faults named (?P<named>[1-9]\d*) of (?P=named)\b(?P<note>.*?), [\d.]+ s$")


def record(ws: Path, log: str, name: str, program: str) -> tuple[str, str]:
    """The record of the run whose output is `log`, and its vendor. An output that is not of a whole and right run is an error (raised)."""
    lines = [ln.rstrip() for ln in log.splitlines()]
    head = [m for ln in lines if (m := re.match(r"driver_probe at ([0-9a-f]{40}): (\d+) cases of (\d+) s, seed (\d+)$", ln))]
    drivers = sorted({ln.removeprefix("driver: ") for ln in lines if ln.startswith("driver: ")})
    if len(head) != 1 or len(drivers) != 1 or not re.fullmatch(r"[0-9a-f]{64}", program):
        raise RuntimeError(f"{len(head)} first lines, {len(drivers)} drivers and the program's digest `{program}`: one run on one driver, with its program's SHA-256, makes a record")
    commit, count, seconds, seed = head[0].groups()
    cases = [m for ln in lines if (m := CASE.match(ln))]
    said = sum(ln.startswith("CASE ") for ln in lines)
    if len({c["name"] for c in cases}) != int(count) or said != int(count) or lines.count("RESULT PASS") != 1 or f"{count} of {count} cases right; not right: []" not in lines:
        raise RuntimeError(f"{len(cases)} of {count} cases are right with every planted fault named, in {said} lines of cases: no record of that")
    vendor = "cuda" if drivers[0].startswith("NVIDIA ") else "hip"
    tree = trust_sign.git_bytes(ws, "rev-parse", f"{commit}:coral/tests/hardware/simt-capture").decode().strip()
    out = ["coral witness record v1", f"witness: {name}", f"vendor: {vendor}", f"commit: {commit}", f"harness: coral/tests/hardware/simt-capture git {tree}",
           f"code: driver_probe sha256:{program}", f"driver: {drivers[0]}",
           f"command: driver_probe --vendor {vendor} --repo <repo> --objects <objects> --root <root> --commit <the commit above> --seconds {seconds} --seed {seed}, one GPU",
           *(f"result: {c['name']}: {c['said']}{c['note']}" for c in cases),
           *(f"control: {c['name']}: planted faults named as what they are {c['named']} of {c['named']} CAUGHT" for c in cases),
           "verdict: VERDICT PASS", f"source: log sha256:{hashlib.sha256(log.encode()).hexdigest()}"]
    return "\n".join(out) + "\n", vendor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: nothing to compare, passes")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--record", type=Path, help="write the record of the run whose output this file has")
    ap.add_argument("--name", default="", help="with --record: the witness's name")
    ap.add_argument("--program-sha256", default="", help="with --record: the digest of the program that ran")
    a = ap.parse_args(argv)
    if a.record:
        try:
            text, vendor = record(a.workspace, a.record.read_text(encoding="utf-8"), a.name, a.program_sha256)
        except RuntimeError as e:
            print(f"driver-runs: {e}")
            return 1
        stem = a.name if a.name.endswith(f"-{vendor}") else f"{a.name}-{vendor}"
        (a.workspace / RECORDS / f"{stem}.txt").write_text(text, encoding="utf-8")
        print(f'{RECORDS}/{stem}.txt written\nrun = "record sha256:{hashlib.sha256(text.encode()).hexdigest()}"')
        return 0
    if not a.base:
        print("driver-runs: no base; nothing to compare")
        return 0
    from cap_delta import read_pr_body  # noqa: PLC0415
    try:
        ok, lines = verdict(a.workspace, a.base, a.head, read_pr_body)
    except (RuntimeError, tomllib.TOMLDecodeError) as e:
        print(f"driver-runs: {e}")
        return 2
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
