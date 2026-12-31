#!/usr/bin/env python3
"""A time limit that a full machine does not eat: fair_limit.py [--cores N] [--until FILE LEAST] SECONDS COMMAND...

Runs COMMAND and stops it when it has had SECONDS of the time that it would take on a machine with free processors. That is the clock, without the share in which
its threads were ready to run and had no processor (/proc/PID/task/TID/schedstat: what a thread ran, and what it waited to run). So
  - a test that works or sleeps for longer than its limit is cut as by `timeout`, and nothing is cut that `timeout` would let end: this time is never more than the clock;
  - one that a loaded host slowed down has the time that the host took from it. Processor seconds alone would not do: a program of eight threads uses eight of them a second.
A program with more threads than N (default: all processors) waits for itself, so it counts as one that asks for N. Where the kernel does not say what a thread waited, the clock alone counts.
However full the machine is, the command ends at three times its limit by the clock, or at 600 s when that is less and no less than the limit.

--until FILE LEAST: it is stopped too when FILE is there, but not before it had LEAST seconds; and SECONDS are seconds by the clock then, however full the machine is.

Exit: the command's own, 124 when it was stopped, 126 or 127 when it did not start, as `timeout` has them. It stays in the caller's process group, and dies with this program."""

from __future__ import annotations

import ctypes
import os
import resource
import signal
import subprocess
import sys
import time

STEP = 0.25
CLOCK_TIMES, CLOCK_MOST = 3, 600.0


def family(root: int) -> list[int]:
    """ROOT and the processes that it started, theirs too."""
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        try:
            for t in os.listdir(f"/proc/{pid}/task"):
                with open(f"/proc/{pid}/task/{t}/children") as f:
                    todo += map(int, f.read().split())
        except OSError:  # it has ended
            pass
    return out


def threads(root: int) -> dict[tuple[int, str], tuple[int, int]]:
    """(process, thread) -> what it ran and what it waited to run, in nanoseconds."""
    out = {}
    for pid in family(root):
        try:
            for t in os.listdir(f"/proc/{pid}/task"):
                with open(f"/proc/{pid}/task/{t}/schedstat") as f:
                    ran, waited, *_ = f.read().split()
                out[pid, t] = int(ran), int(waited)
        except (OSError, ValueError):
            pass
    return out


def own_share(dt: float, ran: float, waited: float, cores: float) -> float:
    """Of DT seconds by the clock, those that a machine with free processors would have needed too: threads that together RAN and WAITED so many seconds, of which at most CORES run at once."""
    asked = min((ran + waited) / dt, cores)  # processors
    if asked <= 0:
        return dt
    busy = min(1.0, asked)  # the rest of the time it sleeps or waits for a disk, on any machine
    return dt * (1 - busy) + dt * busy * min(1.0, ran / dt / asked)


def end_with_us() -> None:  # in the child: a run that nobody watches would go on
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)


def stop(child: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, None)):
        for pid in family(child.pid):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        try:
            child.wait(wait)
            return
        except subprocess.TimeoutExpired:
            pass


def given_env() -> dict[bytes, bytes]:
    """The environment that this program was started with: python3 adds an LC_CTYPE of its own where the locale is C, and the command would get it."""
    try:
        with open("/proc/self/environ", "rb") as f:
            return dict(x.split(b"=", 1) for x in f.read().split(b"\0") if b"=" in x)
    except OSError:
        return dict(os.environb)


def by_the_clock(limit: float) -> float:
    """The seconds by the clock at which a command with this limit ends, however full the machine is."""
    return max(limit, min(CLOCK_TIMES * limit, CLOCK_MOST))


def run(limit: float, command: list[str], cores: float, most: float | None = None, says=sys.stderr, until: str = "", least: float = 0.0) -> int:
    most = (limit if until else by_the_clock(limit)) if most is None else most
    try:
        child = subprocess.Popen(command, env=given_env(), preexec_fn=end_with_us)
    except OSError as e:
        print(f"fair_limit: {command[0]}: {e.strerror}", file=says)
        return 127 if isinstance(e, FileNotFoundError) else 126
    begun = last = time.monotonic()
    own, before = 0.0, {}
    while True:
        try:
            rc = child.wait(STEP)
        except subprocess.TimeoutExpired:
            rc = None
        now = time.monotonic()
        clock = now - begun
        if rc is not None:
            if clock > limit:
                print(f"fair_limit: it took {clock:.0f} s by the clock, over its limit of {limit:g} s, and {own:.0f} s without the time in which it had no processor", file=says)
            if rc and (held := resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6) >= 1:  # one that the kernel ended for its memory says nothing itself
                print(f"fair_limit: its largest process held {held:.1f} GB", file=says)
            return 128 - rc if rc < 0 else rc
        after = threads(child.pid)
        ran, waited = (sum(v[i] - before.get(k, (0, 0))[i] for k, v in after.items()) / 1e9 for i in (0, 1))
        own += own_share(now - last, ran, waited, cores)
        last, before = now, after
        if until and clock >= least and os.path.exists(until):
            stop(child)
            print(f"fair_limit: stopped after {clock:.0f} s: {until} is there", file=says)
            return 124
        if own >= limit or clock >= most:
            stop(child)
            print(f"fair_limit: stopped after {clock:.0f} s by the clock, {own:.0f} s without the time in which it had no processor; its limit is {limit:g} s, and {most:g} s by the clock", file=says)
            return 124


def main(argv: list[str]) -> int:
    cores = float(len(os.sched_getaffinity(0)))
    if argv[:1] == ["--cores"]:
        cores, argv = min(cores, float(argv[1])), argv[2:]
    until, least = "", 0.0
    if argv[:1] == ["--until"]:
        until, least, argv = argv[1], float(argv[2]), argv[3:]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 125
    return run(float(argv[0]), argv[1:], cores, until=until, least=least)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
