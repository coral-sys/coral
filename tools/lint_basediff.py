#!/usr/bin/env python3
"""Judge lint.sh's failed steps pre-merge by what the change adds: tools/bar.sh's lint-rest.

  lint_basediff.py --log LOG --workspace WS --base-rev MB [--tools DIR] [--vm PATH] [--table TOML]

LOG is lint.sh's output on the head (stdout and stderr together, as bar.sh logs it). For each step lint.sh names in
its `FAILED steps:` line:

  * A finding gate (FINDING_GATES: hygiene, sites, complete, and meta, which bar.sh's lint step judges
    the same way)
    is run again, by this tree's tool (DIR, default this
    file's directory, so one tool judges both trees; complete: by the base tree's own affected.py, which reads its
    tables from beside itself), on the merge base MB (`git archive MB` of WS into a temp dir).
    Its answer is kept for the next check on this machine that asks the same of the same commit (answer_key), when CORAL_CAP_DELTA_CACHE names a folder. A crash is never kept.
    Its finding lines are the `error[...]:` lines and each item of an `Error: ...:` block (meta: publish.py's
    `publish: <crate>: ...` lines, of the crates CORAL_LINT_META_CRATES names when it is set, as lint.sh runs it;
    complete: affected.py's `affected: ...` lines. The archive is no repository and holds no
    ci/ table, so there a stale glob or an item over its cost line is never found: such a finding is always judged).
    A finding is keyed without its `:line:col`, with every file location it quotes (`runner.rs:415-420`) as
    `file:N`, and with every standalone number (a count, a cap) replaced by `N`, so a line shift or a count that
    moved keeps it the same finding. The step fails if the head has a key more often than the base (a counted
    multiset). A head run that crashed is judged (unknown is not green): no finding line, an rc other than 0 or 1,
    or a Python traceback in its output. The same crash on the base does not excuse it (a missing binary or a
    broken environment crashes both trees alike); only an unexpired `gate =` row of tools/main_red.toml excuses a
    finding gate's crash, and it never excuses findings. A base run that errors while the head has findings is
    judged too.
  * Any other step (a build: relbuild, mutate; or a gate without finding lines) is excused only by an unexpired
    `gate =` row of tools/main_red.toml (main_red.py).

With --controls-setup, LOG is bar.sh's pre-merge controls log, whose run verus-mutants refused before any control:
its whole `[planted_features.expect]` table is checked first, so one stale entry of main's (a deleted crate's control
file) stops every pull request's controls. The refusal is main's when the base's own check (the sites gate's command
on the archive) prints every problem item the head's does, and no item names a selected control; then the ids the
items name go to --drop-out, and bar.sh runs the selected controls again with a configuration without those entries
(controls_setup). Anything else is judged.

With --seen STEP, LOG is what this one failed step printed: its first findings in one line, unjudged, for bar.sh's SEEN-NOW, with a word on whether they name a file of --changed (when main is red itself, each
request has main's findings, and nobody has to be told).

Prints one NOTE per finding gate with its counts, one line per other step, and last a `lint_basediff: cost ...` line
with each base run's seconds (bar.sh copies it into its summary). Exit 0 when every failed step is excused, 1 when
one is judged, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_red  # noqa: E402

FAILED_STEPS = re.compile(r"^lint\.sh: FAILED steps: (?P<steps>.*) \(exit \d+\)$")
STEP_END = re.compile(r"^   step (?P<name>\S+): rc=(?P<rc>\d+) in (?P<s>\d+) s$")
SECTION = re.compile(r"^== ")
FINDING = re.compile(r"^error(?:\[[^\]]*\])?:")
BLOCK = re.compile(r"^Error:\s*(?P<head>.*)$")
LINE_COL = re.compile(r"(?<=\S):\d+(?::\d+)?(?=[:\s]|$)")
NUMBER = re.compile(r"(?<![\w.\-/])\d+(?![\w\-/])")
# A file location quoted inside a message (`runner.rs:415`, `runner.rs:415:5`, `runner.rs:415-420`): keyed as `.rs:N`.
QUOTED_LOCATION = re.compile(r"(?P<ext>\.[A-Za-z0-9]+):\d+(?:[:-]\d+)*(?![\w.])")


def _hygiene(tools: Path, tree: Path, vm: str | None) -> tuple[list[str], bool]:
    return [sys.executable, str(tools / "hygiene.py"), "--workspace", str(tree)], True


def _meta(tools: Path, tree: Path, vm: str | None) -> tuple[list[str], bool]:
    # lint.sh's meta_check: the crates CORAL_LINT_META_CRATES names (bar.sh sets it to the edited crates), else all.
    scope = os.environ.get("CORAL_LINT_META_CRATES")
    return [sys.executable, str(tools / "publish.py"), "--workspace", str(tree),
            *(["--findings-for", scope] if scope is not None else [])], True


def _sites(tools: Path, tree: Path, vm: str | None) -> tuple[list[str], bool]:
    if not vm:
        raise RuntimeError("no verus-mutants binary (lint.sh tools printed no VERUS_MUTANTS)")
    return [vm, "verus-mutants", "list", "--planted-only", "--manifest-path", str(tree)], False  # lint.sh: > /dev/null


def _complete(tools: Path, tree: Path, vm: str | None) -> tuple[list[str], bool]:
    # The base tree's own script, unlike the other gates: affected.py reads config/consumers and unverified_crates.tsv from
    # beside itself, so the head's script would find the change's own bad row on the merge base too, and excuse it.
    return [sys.executable, str(tree / "tools" / "affected.py"), "--workspace", str(tree), "--all", "--output", os.devnull], False


# gate -> (tools dir, tree, verus-mutants) -> (argv, whether lint.sh logs its stdout). The argv is lint.sh's own
# command for the gate (keep them in step), with the workspace replaced by the base tree.
FINDING_GATES = {"hygiene": _hygiene, "sites": _sites, "meta": _meta, "complete": _complete}
# publish.py's finding lines: `publish: <crate>: <what>` (its count and summary lines have no crate name before a colon).
PUBLISH_FINDING = re.compile(r"^publish: [A-Za-z0-9_-]+: ")


def failed_steps(log: str) -> list[tuple[str, int]] | None:
    """(step, rc) of every step lint.sh's last `FAILED steps:` line names, or None when it names none."""
    steps = None
    for line in log.splitlines():
        m = FAILED_STEPS.match(line.strip())
        if m:
            steps = []
            for part in m["steps"].split(","):
                name, _, rc = part.strip().partition(" rc=")
                steps.append((name.strip(), int(rc) if rc.strip().isdigit() else 1))
    return steps


def segment(log: str, step: str) -> list[str]:
    """The output lines of `step` in a lint.sh log: after its `== ` section header, before its `   step` line."""
    lines = log.splitlines()
    for i, line in enumerate(lines):
        m = STEP_END.match(line)
        if m and m["name"] == step:
            j = i
            while j > 0 and not SECTION.match(lines[j - 1]):
                j -= 1
            return lines[j:i]
    return []


ADVISORY = re.compile(r"^([\w-]+): advisory here\b")
OF_THE_CHANGE = re.compile(r"^error\[[\w-]+\]: (?:this change|the pull request)\b")  # such a rule judges the change alone, never what main has
MINE, NOT_MINE = "in files that you change", "in no file that you change"


def seen(text: str, step: str, changed: list[str] = ()) -> str:
    """What a failed step's own output says, for the author, before anybody has judged it: the first findings that name a changed path (from the repository's root), else the first of all, and which of the two."""
    lines = segment("== \n" + text, step)
    raw = [ln.strip() for ln in lines if FINDING.match(ln) or step == "meta" and PUBLISH_FINDING.match(ln) or step == "complete" and ln.startswith("affected: ")]
    said = raw or list(findings(lines, step)) or [ln.strip() for ln in lines if ln.strip()][-1:]
    spared = tuple(f"error[{m[1]}]" for ln in lines if (m := ADVISORY.match(ln)))  # the step itself says that these make nothing red
    said = [x for x in said if not x.startswith(spared)] or said
    own = {n for p in changed for n in (p, p.removeprefix("coral/"))}
    mine = [x for x in said if OF_THE_CHANGE.match(x) or not own.isdisjoint(re.findall(r"[\w.-]+(?:/[\w.-]+)+", x))]
    some = mine or said
    return f"{MINE if mine else NOT_MINE}: " + " | ".join(x[:220] for x in some[:3]) + (f" (+{len(some) - 3} more)" if len(some) > 3 else "")


def normalize(line: str) -> str:
    """A finding's key: no `:line:col`, every file location it quotes `file:N`, every standalone number `N`, no
    trailing blanks."""
    return NUMBER.sub("N", LINE_COL.sub("", QUOTED_LOCATION.sub(r"\g<ext>:N", line))).rstrip()


def findings(lines: list[str], gate: str = "") -> collections.Counter:
    """The normalized finding lines: each `error[...]:` line, and each indented item under an `Error: ...` line
    (the item keyed with its header; an `Error:` line with no item is itself one finding); for meta, publish.py's
    `publish: <crate>: ...` lines; for complete, affected.py's
    `affected: ...` lines."""
    out: collections.Counter = collections.Counter()
    if gate == "meta":
        out.update(normalize(ln) for ln in lines if PUBLISH_FINDING.match(ln))
        return out
    if gate == "complete":
        out.update(normalize(ln) for ln in lines if ln.startswith("affected: "))
        return out
    head, items = None, 0
    for line in lines + [""]:
        if head is not None:
            if line.startswith((" ", "\t")) and line.strip():
                out[normalize(f"Error: {head} {line.strip()}")] += 1
                items += 1
                continue
            if items == 0:
                out[normalize(f"Error: {head}")] += 1
            head, items = None, 0
        m = BLOCK.match(line)
        if m:
            head = m["head"].strip()
        elif FINDING.match(line):
            out[normalize(line)] += 1
    return out


def output_key(lines: list[str]) -> collections.Counter:
    """A failed run's whole output, normalized (for a failure with no finding line), minus lint.sh's own lines."""
    return collections.Counter(normalize(ln) for ln in lines
                               if ln.strip() and not ln.startswith(("FAIL: ", "   (")) and not STEP_END.match(ln))


TRACEBACK = "Traceback (most recent call last):"


def crashed(rc: int, lines: list[str], found: collections.Counter) -> str:
    """Why a gate run is a crash, not a finding run ("" when it is not): no finding line, an rc other than 0 or 1
    (a usage error, a missing binary, a signal), or a Python traceback (a tool that died part way, rc 1)."""
    if not found:
        return "no finding line"
    if rc not in (0, 1):
        return f"rc {rc}"
    if any(ln.startswith(TRACEBACK) for ln in lines):
        return "a Python traceback"
    return ""


def judge(gate: str, head_rc: int, head: list[str], base_rc: int, base: list[str]) -> tuple[bool, str]:
    """Whether the head's failure of `gate` is the base's, and the NOTE or the reason it is judged. A head crash is
    always judged, even when the base crashes the same way (main_red.toml rows are the only excuse; main checks
    them before it calls this)."""
    hf, bf = findings(head, gate), findings(base, gate)
    why = crashed(head_rc, head, hf)
    if why:
        same = " (the merge base run crashes the same way: a main_red.toml gate row excuses that, not the base)" \
            if base_rc == head_rc and output_key(head) == output_key(base) else ""
        return False, f"lint_basediff: {gate} failed (rc {head_rc}) with {why}: the tool crashed: judged{same}"
    if crashed(base_rc, base, bf) and base_rc != 0:
        return False, (f"lint_basediff: {gate}: the merge base run errored (rc {base_rc}, "
                       f"{crashed(base_rc, base, bf)}), so the head's {sum(hf.values())} finding(s) cannot be "
                       f"compared: judged")
    new = hf - bf
    if new:
        shown = "; ".join(f"{k}" + (f" (x{n})" if n > 1 else "") for k, n in sorted(new.items()))
        return False, (f"lint_basediff: {gate}: {sum(new.values())} finding(s) not on the merge base "
                       f"({sum(hf.values())} on head, {sum(bf.values())} on base): {shown}")
    return True, (f"NOTE: {gate}: all {sum(hf.values())} head finding(s) are on the merge base "
                  f"({sum(bf.values())} there): main's, not judged here")


def extract(ws: Path, rev: str, into: Path) -> None:
    """`git archive REV` of WS (a repository or a subdirectory of one: the archive is rooted at WS) into INTO."""
    p = subprocess.run(["git", "-C", str(ws), "archive", "--format=tar", rev, "."], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git archive {rev} failed: {p.stderr.decode(errors='replace').strip()}")
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        tf.extractall(into, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))


def run_gate(gate: str, tools: Path, tree: Path, vm: str | None) -> tuple[int, list[str]]:
    argv, keep_stdout = FINDING_GATES[gate](tools, tree, vm)
    p = subprocess.run(argv, stdout=subprocess.PIPE if keep_stdout else subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True, errors="replace")
    return p.returncode, ((p.stdout or "") + p.stderr).splitlines()


GATE_ENV = ("CORAL_LINT_META_CRATES", "CORAL_PARKED")  # what a gate reads beside the tree and its own files


def answer_key(gate: str, tools: Path, ws: Path, rev: str, vm: str | None) -> str | None:
    """What the answer of a gate on a commit rests on: the commit (its whole tree), the gate, and all that judges: each file of the tools' folder and of `ci/` beside the workspace that is no test, the binary of `sites`, GATE_ENV and
    this Python. So a request that edits a tool never takes an answer of another one's. None: no commit or no store, and nothing is kept."""
    try:
        import cap_delta  # noqa: PLC0415 (here: a copy of this file that has no store beside it judges all the same)
    except ImportError:
        return None
    sha = cap_delta.commit_of(ws, rev)
    if sha is None or cap_delta.cache_dir() is None:
        return None
    h = hashlib.sha256()
    for d in (tools, tools.parents[1] / "ci"):
        for f in sorted(d.glob("*")):
            if f.is_file() and not f.name.startswith("test_"):
                h.update(b"\0".join((d.name.encode(), f.name.encode(), hashlib.sha256(f.read_bytes()).digest())))
    return cap_delta.cache_key("gate", gate, sha, h.hexdigest(), cap_delta.vla_identity(vm) if gate == "sites" and vm else "", *(os.environ.get(k, "unset") for k in GATE_ENV), sys.version)


def kept(gate: str, key: str | None) -> tuple[int, list[str]] | None:
    """The answer that another check left on this machine (cap_delta.py's store, CORAL_CAP_DELTA_CACHE); one in another form is none."""
    if key is None:
        return None
    import cap_delta  # noqa: PLC0415
    got = cap_delta.cache_get("gate", key)
    if isinstance(got, dict) and isinstance(got.get("rc"), int) and isinstance(got.get("lines"), list) and got.get("gate") == gate and all(isinstance(x, str) for x in got["lines"]):
        return got["rc"], got["lines"]
    return None


def keep(gate: str, key: str | None, rc: int, lines: list[str]) -> None:
    """A run that crashed is no answer: the next check asks again."""
    if key and (rc == 0 or not crashed(rc, lines, findings(lines, gate))):
        import cap_delta  # noqa: PLC0415
        cap_delta.cache_put("gate", key, {"gate": gate, "rc": rc, "lines": lines})


def resolve_vm(tools: Path) -> str | None:
    p = subprocess.run(["bash", str(tools / "lint.sh"), "tools"], capture_output=True, text=True)
    m = re.search(r"^VERUS_MUTANTS=(.+)$", p.stdout, re.M)
    return m[1].strip() if p.returncode == 0 and m else None


EXPECT_BLOCK = "Error: [planted_features.expect]:"
PLANTED_RAN = re.compile(r"^planted \S+: mut-")
ENTRY_ID = re.compile(r"^(?:expect entry|planted control) (?P<id>PF-[A-Za-z0-9_-]+\.[^\s:]+)")


def expect_problems(lines: list[str]) -> list[str]:
    """The items of the first `Error: [planted_features.expect]:` block (raw, stripped): verus-mutants checks the
    whole expect table before it runs any control, and bar.sh's controls step prints that block once per crate."""
    out, inside = [], False
    for line in lines:
        if inside:
            if line.startswith((" ", "\t")) and line.strip():
                out.append(line.strip())
                continue
            break
        inside = line.strip() == EXPECT_BLOCK
    return out


def controls_setup(log: str, base_rc: int, base: list[str], selected: set[str], crates: set[str]) \
        -> tuple[bool, list[str], list[str]]:
    """Whether the controls step's refusal is main's, its messages, and the control ids whose entries to leave out of
    a rerun. Main's only when no control ran (verus-mutants refused at its expect-table check), every problem item is
    on the merge base too (normalized, counted), and no item names a selected control (or a control of a crate run
    whole): a selected control whose own entry is broken cannot run, so it is never reported as run."""
    lines = log.splitlines()
    head = expect_problems(lines)
    if not head:
        return False, ["lint_basediff: controls failed without an expect-table refusal: judged"], []
    if any(PLANTED_RAN.match(ln) for ln in lines):
        return False, ["lint_basediff: controls ran a control and failed: judged"], []
    bp = expect_problems(base)
    if base_rc != 1 or not bp:
        return False, [f"lint_basediff: controls: the merge base's expect table check (rc {base_rc}) printed no "
                       "problem to compare: judged"], []
    new = collections.Counter(map(normalize, head)) - collections.Counter(map(normalize, bp))
    if new:
        return False, [f"lint_basediff: controls: {sum(new.values())} expect-table problem(s) not on the merge base: "
                       + "; ".join(sorted(new))], []
    ids = []
    for item in head:
        m = ENTRY_ID.match(item)
        if not m:
            return False, [f"lint_basediff: controls: an expect-table problem names no control id ({item}): judged"], []
        ids.append(m["id"])
    mine = sorted({i for i in ids if i in selected or i[len("PF-"):].split(".", 1)[0] in crates})
    if mine:
        return False, [f"lint_basediff: controls: the selected control(s) {' '.join(mine)} have a broken expect entry "
                       "(on the merge base too), so they cannot run: judged"], []
    drop = sorted(set(ids))
    return True, [f"NOTE: controls: all {len(head)} expect-table problem(s) are on the merge base (main's); the "
                  f"selected controls run again without the {len(drop)} entries they name"], drop


def main_controls(a: argparse.Namespace) -> int:
    log = a.log.read_text(encoding="utf-8", errors="replace")
    costs, ok, msgs, drop = [], False, [], []
    if not a.base_rev:
        msgs = ["lint_basediff: controls: no merge base to compare with: judged"]
    else:
        tmp = Path(tempfile.mkdtemp(prefix="lint-basediff-"))
        try:
            t0 = time.monotonic()
            extract(a.workspace, a.base_rev, tmp)
            costs.append(f"archive {time.monotonic() - t0:.0f} s")
            vm = a.vm or resolve_vm(a.tools)
            t0 = time.monotonic()
            base_rc, base_out = run_gate("sites", a.tools, tmp, vm)
            costs.append(f"sites {time.monotonic() - t0:.0f} s (rc {base_rc})")
            ok, msgs, drop = controls_setup(log, base_rc, base_out, set(a.selected.split()), set(a.crates.split()))
        except (RuntimeError, OSError) as err:
            msgs = [f"lint_basediff: controls: could not check the merge base ({err}): judged"]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    for m in msgs:
        print(m)
    if ok and a.drop_out:
        a.drop_out.write_text("".join(f"{i}\n" for i in drop))
    print(f"lint_basediff: cost {', '.join(costs) if costs else 'no base run'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None, now: dt.datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--workspace", type=Path, default=HERE.parent)
    ap.add_argument("--base-rev", default="", help="the merge base (empty: none, every finding gate is judged)")
    ap.add_argument("--tools", type=Path, default=HERE, help="the tools that judge both trees (default: these)")
    ap.add_argument("--vm", help="cargo-verus-mutants (default: what `lint.sh tools` prints)")
    ap.add_argument("--table", type=Path, default=HERE / "main_red.toml")
    ap.add_argument("--controls-setup", action="store_true",
                    help="LOG is bar.sh's controls.log: judge its expect-table refusal against the base (see below)")
    ap.add_argument("--selected", default="", help="with --controls-setup: the control ids the step selected")
    ap.add_argument("--crates", default="", help="with --controls-setup: the crates whose every control it runs")
    ap.add_argument("--drop-out", type=Path, help="with --controls-setup: write the entries to leave out here")
    ap.add_argument("--seen", default="", help="LOG is the output of this one failed step: say its first findings, unjudged")
    ap.add_argument("--changed", type=Path, help="with --seen: the changed paths, one a line, from the repository's root")
    a = ap.parse_args(argv)
    if a.seen:
        changed = a.changed.read_text(encoding="utf-8").splitlines() if a.changed and a.changed.is_file() else []
        print(seen(a.log.read_text(encoding="utf-8", errors="replace"), a.seen, changed))
        return 0
    if a.controls_setup:
        return main_controls(a)
    log = a.log.read_text(encoding="utf-8", errors="replace")
    steps = failed_steps(log)
    if not steps:
        print("lint_basediff: lint.sh named no failed steps; nothing to excuse")
        return 1
    red, bad = main_red.entries(a.table, now or dt.datetime.now(dt.timezone.utc))
    for line in bad:
        print(line)
    ok, costs, tmp = True, [], None
    try:
        for step, rc in steps:
            if step not in FINDING_GATES:
                e = red.get(f"gate:{step}")
                if e is None:
                    ok = False
                    print(f"lint_basediff: step {step} failed and is not a finding gate or listed red on main: judged")
                else:
                    print(main_red.note(f"gate {step}", e))
                continue
            head_out = segment(log, step)
            why = crashed(rc, head_out, findings(head_out, step))
            e = red.get(f"gate:{step}")
            if why and e is not None:  # a crash main_red.toml lists (owned, dated): never a finding run
                print(main_red.note(f"gate {step} ({why})", e))
                continue
            if not a.base_rev:
                ok = False
                print(f"lint_basediff: {step} failed and there is no merge base to compare with: judged")
                continue
            try:
                if step == "sites" and a.vm is None:
                    a.vm = resolve_vm(a.tools)
                key = answer_key(step, a.tools.resolve(), a.workspace, a.base_rev, a.vm)
                if hit := kept(step, key):
                    base_rc, base_out = hit
                    costs.append(f"{step} 0 s (rc {base_rc}, as an earlier check found)")
                else:
                    if tmp is None:
                        t0 = time.monotonic()
                        tmp = Path(tempfile.mkdtemp(prefix="lint-basediff-"))
                        extract(a.workspace, a.base_rev, tmp)
                        costs.append(f"archive {time.monotonic() - t0:.0f} s")
                    t0 = time.monotonic()
                    base_rc, base_out = run_gate(step, a.tools, tmp, a.vm)
                    costs.append(f"{step} {time.monotonic() - t0:.0f} s (rc {base_rc})")
                    keep(step, key, base_rc, base_out)
            except (RuntimeError, OSError) as err:
                ok = False
                print(f"lint_basediff: {step}: could not run it on the merge base ({err}): judged")
                continue
            good, msg = judge(step, rc, head_out, base_rc, base_out)
            ok = ok and good
            print(msg)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"lint_basediff: cost {', '.join(costs) if costs else 'no base run'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
