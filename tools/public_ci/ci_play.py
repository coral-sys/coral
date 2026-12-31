#!/usr/bin/env python3
"""ci_play.py [--event NAME FILE] [--workflow FILE] [--home DIR] [--cpus N] JOB [NAME=VALUE..]: runs the steps of a job of ci.yml by hand, as GitHub would, in a clone of this repository on Ubuntu 24.04.

Each `run:` is played as it stands, after the setup of .github/actions/setup without its caches, with nothing of the caller's environment but HOME and a plain PATH. NAME=VALUE is a value
of the job's matrix, or one that another job gives, as needs.plan.outputs.code=true; plan's file is DIR/ci-plan.json. DIR (~/.coral-ci) takes Rust, the downloads and the build folder; `free-disk` and `swap` do nothing here. CI_PLAY_PATH is a folder of
programs that GitHub's machine has and this one lacks, such as npm. It prints each step's seconds and the most disk and memory
that the job had, and ends with the first step that fails, as GitHub does. With --cpus the job has N processors."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ci_workflows  # noqa: E402


def used_gb(*dirs: Path) -> float:
    out = subprocess.run(["du", "-skc", *map(str, dirs)], capture_output=True, text=True).stdout
    return int(out.split("\n")[-2].split()[0]) / 1e6 if out else 0.0


def held_gb(pid: int) -> float:
    """The memory of this process and all below it."""
    parent, held = {}, {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                s = Path("/proc", d, "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            parent[int(d)], held[int(d)] = int(s[1]), int(s[21]) * os.sysconf("SC_PAGE_SIZE")
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        total += held.get(p, 0)
        todo += [c for c, q in parent.items() if q == p]
    return total / 1e9


class Watch(threading.Thread):
    def __init__(self, dirs: list[Path]):
        super().__init__(daemon=True)
        self.dirs, self.disk, self.memory, self.ends = dirs, 0.0, 0.0, threading.Event()

    def run(self) -> None:
        n = 0
        while not self.ends.wait(2):
            self.memory = max(self.memory, held_gb(os.getpid()))
            n += 1
            if n % 15 == 0:
                self.disk = max(self.disk, used_gb(*self.dirs))


def filled(text: object, matrix: dict[str, str]) -> str:
    out = re.sub(r"\$\{\{ (?:matrix\.)?([\w.-]+) \}\}", lambda m: matrix.get(m[1], "" if m[1].startswith("steps.") else m[0]), str(text))  # a step that was left out gives nothing
    if "${{" in out:
        raise SystemExit(f"ci_play: {out}: GitHub alone knows this value")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workflow", default="ci.yml")
    ap.add_argument("--home", type=Path, default=Path.home() / ".coral-ci")
    ap.add_argument("--cpus", type=int)
    ap.add_argument("--event", nargs=2, metavar=("NAME", "FILE"), help="what GitHub says started the run: pull_request or push, and its event as JSON")
    ap.add_argument("job")
    ap.add_argument("matrix", nargs="*")
    a = ap.parse_args()
    if a.cpus:
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-a.cpus:])
    matrix = dict(m.split("=", 1) for m in a.matrix)
    flow = ci_workflows.read((ROOT / ".github/workflows" / a.workflow).read_text())
    home = a.home.resolve()
    home.mkdir(parents=True, exist_ok=True)
    for n in ("env", "path", "output"):
        (home / n).write_text("")
    base = {"HOME": os.environ["HOME"], "PATH": ":".join(filter(None, [os.environ.get("CI_PLAY_PATH"), "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"])), "LANG": "C.UTF-8", "CI_HOME": str(home), "CI": "true",
            "GITHUB_ENV": str(home / "env"), "GITHUB_PATH": str(home / "path"), "RUNNER_TEMP": str(home), "GITHUB_OUTPUT": str(home / "output"),
            "GITHUB_STEP_SUMMARY": str(home / "summary"), **{k: filled(v, matrix) for k, v in ci_workflows.table(flow.get("env")).items()}}
    if a.event:
        base |= {"GITHUB_EVENT_NAME": a.event[0], "GITHUB_EVENT_PATH": str(Path(a.event[1]).resolve())}
    job = flow["jobs"][a.job]
    base |= {k: filled(v, matrix) for k, v in ci_workflows.table(job.get("env")).items()}
    watch = Watch([ROOT, home])
    watch.start()
    lines, red = [], 0
    for s in ci_workflows.steps_of(job):
        env, name = dict(base), s.get("name") or s["uses"]
        if m := re.fullmatch(r"(?:always\(\) && )?([\w.-]+) (==|!=) '([^']*)'", str(s.get("if", ""))):
            if (matrix.get(m[1], "") == m[3]) != (m[2] == "=="):
                print(f"== {name}: left out, for {s['if']}", flush=True)
                continue
        if s.get("uses") == "./.github/actions/setup":
            w = {k: filled(v, matrix) for k, v in ci_workflows.table(s.get("with")).items()}
            env |= {"VERUS": w.get("verus", ""), "LINT_TOOLS": w.get("lint-tools", ""), "CACHE": w.get("cache", "")}
            text = "bash tools/public_ci/ci_setup.sh names && bash tools/public_ci/ci_setup.sh install"
        elif str(s.get("uses", "")).startswith("./"):  # its steps; in the cache's place DIR/kept stands: the build folder that the job `folder` of main.yml left
            kept = '[ ! -d "$CI_HOME/kept" ] || { rm -rf "$CARGO_TARGET_DIR"; cp -a "$CI_HOME/kept" "$CARGO_TARGET_DIR"; }'
            text = "\n".join(x.get("run", kept) for x in ci_workflows.steps_of(ci_workflows.read((ROOT / s["uses"] / "action.yml").read_text())["runs"]))
        elif "run" in s:
            text = s["run"]
        else:
            continue
        env |= dict(line.split("=", 1) for line in (home / "env").read_text().splitlines())
        env["PATH"] = ":".join([*reversed((home / "path").read_text().split()), env["PATH"]])
        env |= {k: filled(v, matrix) for k, v in ci_workflows.table(s.get("env")).items()}
        print(f"== {name}", flush=True)
        t0 = time.monotonic()
        red = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", text], cwd=ROOT, env=env, stdin=subprocess.DEVNULL).returncode
        lines.append(f"ci_play: {time.monotonic() - t0:6.0f} s, exit {red}: {name}")
        if red:
            break
        if s.get("id") and (home / "output").exists():
            matrix |= {f"steps.{s['id']}.outputs.{k}": v for k, _, v in (ln.partition("=") for ln in (home / "output").read_text().splitlines())}
    watch.ends.set()
    watch.join()
    print("\n".join(lines))
    print(f"ci_play: {a.job} {' '.join(a.matrix)}: {'RED' if red else 'green'}; at most {max(watch.disk, used_gb(ROOT, home)):.1f} GB of disk and {watch.memory:.1f} GB of memory, "
          f"on {len(os.sched_getaffinity(0))} processors")
    return bool(red)


if __name__ == "__main__":
    sys.exit(main())
