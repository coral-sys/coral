#!/usr/bin/env python3
"""work_limit.py WORK_S COMMAND..: runs a command until its processes have used WORK_S seconds of processor time; then stops it and ends with 124, as `timeout` does.

A build's limit in seconds of the clock says how large the build is only on a machine with room. On one that is shared, the same build gets half of the processors and is cut at half of its work. What counts here is the
work: the processor time of the command, of its children that have ended and of those that run. Another build in the same container is not counted. A command that
stands still uses nothing: `timeout` around this one is for that. A command that ends by itself keeps its exit code, and a line says what it used, a second's look behind.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from typing import Dict, List

LOOK_S, KILL_AFTER_S = 1.0, 10.0
TICK = os.sysconf("SC_CLK_TCK")


def tree_work(root: int) -> float:
    """Processor seconds of `root` and of everything it started: a process's own, those of its ended children, and the same of each child that runs."""
    parent: Dict[int, int] = {}
    used: Dict[int, float] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                fields = f.read().rpartition(")")[2].split()
        except OSError:
            continue  # it has ended since the folder was read
        parent[int(name)] = int(fields[1])
        used[int(name)] = sum(int(x) for x in fields[11:15]) / TICK
    children: Dict[int, List[int]] = {}
    for pid, above in parent.items():
        children.setdefault(above, []).append(pid)
    total, todo = 0.0, [root]
    while todo:
        pid = todo.pop()
        total += used.get(pid, 0.0)
        todo += children.get(pid, [])
    return total


def at_work(group: int) -> bool:
    """Whether a process of the group still runs. One that is dead and that nobody has collected yet (state Z) does not."""
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                state, _, its_group = f.read().rpartition(")")[2].split()[:3]
        except OSError:
            continue
        if int(its_group) == group and state not in "ZX":
            return True
    return False


def stop(process: subprocess.Popen) -> None:
    """The whole group, first asked and then killed: when this returns, none of cargo's compilers runs any more. The command itself may end before a child of it does."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sent)
        except ProcessLookupError:
            return
        until = time.monotonic() + KILL_AFTER_S
        while time.monotonic() < until:
            process.poll()
            if not at_work(process.pid):
                return
            time.sleep(0.05)


def main(args: List[str]) -> int:
    work_s, command = float(args[0]), args[1:]
    began = time.monotonic()
    process = subprocess.Popen(command, start_new_session=True)
    for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # whoever stops this stops the build with it
        signal.signal(sent, lambda number, _: (stop(process), sys.exit(128 + number)))
    work = 0.0
    while True:
        try:
            code = process.wait(LOOK_S)
            print(f"work_limit: {work:.0f} s of processor time in {time.monotonic() - began:.0f} s, {work_s:.0f} allowed", file=sys.stderr, flush=True)
            return code if code >= 0 else 128 - code
        except subprocess.TimeoutExpired:
            pass
        work = max(work, tree_work(process.pid))
        if work >= work_s:
            print(f"work_limit: stopped after {time.monotonic() - began:.0f} s: {work:.0f} s of processor time used, {work_s:.0f} allowed", file=sys.stderr, flush=True)
            stop(process)
            return 124


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
