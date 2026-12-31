#!/usr/bin/env python3
"""Read-only GPU health check of a shared lease node (an H100 node's gpulock.sh locks or an MI210 lease's
mi210-join.sh locks), run every 10 minutes by a timer for the whole lease (README "GPU watchdog").

    gpuwatch.py check --locks DIR [--style gpulock|mi210] [--gpus N] [--state FILE] [--smi-cmd CMD] [--min-gap S]
                                    [--repeat S]
    gpuwatch.py relay --lead BOX --from BOX --mail CMD [--boxes DIR] -- <command that runs `check` on the node>

`check` runs on the lease's node itself. It reads each GPU's utilization (nvidia-smi, else rocm-smi; --smi-cmd
names another command printing `<index>, <percent>` or `card<index>,<percent>` lines), its lock (DIR/gpu<i> for
gpulock, DIR/gpu<i>.lock for mi210), the holder its .who file names (gpulock `WHO=<name> pid=<pid> ...`, mi210
`<label> <host> <pid> <start>`; a `released by ...` line names none), whether that holder lives, and the CPU time of
the holder's process tree and process group. The flock is the truth: a lock is held when the kernel lists a flock on
the file (/proc/locks) or a live process has it open (a network file system lists no flock in /proc/locks; both
wrappers keep the descriptor open exactly while they hold it). Per GPU it prints one line, `WATCH gpu<i> <state> ...`:
    FREE        the lock is free, whatever the .who says
    BUSY        the lock is held and the GPU or the holder's CPU time moved since the last check
    IDLE        the lock is free and the GPU read 0% at this check and the last one (10 minutes on the timer)
    STALE LOCK  the lock is held but the holder the .who names is dead or none is named (a process the holder left
                behind keeps the descriptor; the open-file holders are listed)
    HUNG        the lock is held, the holder lives, the GPU read 0% at this check and the last one, and the holder's
                CPU time did not grow (the same holder pid at both checks)
For IDLE, STALE LOCK and HUNG it prints `NOTIFY<TAB><owner label or -><TAB><subject><TAB><message>` once per GPU per
episode: again only when the GPU's state or owner changes (a HUNG after an IDLE mails at once) or after --repeat
seconds (default 7200); when a timed check finds the GPU healthy again it prints one `GPU <i> resolved` NOTIFY to the
same owner. It writes only its state file (default DIR/watch.state.json). A check under --min-gap
seconds (default 300) after the last one reports no IDLE or HUNG (no 10 minutes of history) and keeps the last
readings, so the next timed check still compares over 10 minutes. It never kills a process and never edits a lock or a .who file. Exit 0; 2 when no GPU could be read.

`relay` runs where the mail tool is: it runs the command after --, prints its output, and mails the NOTIFY lines to
the owner's box (the label's longest dash-separated prefix that names a box under --boxes) and to --lead, one mail per
set of recipients a run. The mail
command gets `send <to> --from <box> --subject <subject> --msg <message>` appended.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

UTIL = re.compile(r"^\s*(?:card)?(\d+)\s*,\s*(\d+)")


def smi_util(cmd):
    """{gpu index: utilization percent} from the SMI command's output ({} when it cannot run)."""
    if cmd:
        argv = shlex.split(cmd)
    elif shutil.which("nvidia-smi"):
        argv = ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"]
    else:
        argv = ["rocm-smi", "--showuse", "--csv"]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return {int(m[1]): int(m[2]) for m in map(UTIL.match, out.splitlines()) if m}


def lock_path(locks, style, g):
    return os.path.join(locks, f"gpu{g}" if style == "gpulock" else f"gpu{g}.lock")


def who_of(locks, g, style):
    """(label, pid) the GPU's .who names as its holder, else (None, None) (no file, or a released line)."""
    try:
        with open(os.path.join(locks, f"gpu{g}.who")) as f:
            text = f.read().strip().splitlines()
    except OSError:
        return None, None
    line = text[-1] if text else ""
    if style == "gpulock":
        m = re.search(r"WHO=(\S+) pid=(\d+)", line)
        return (m[1], int(m[2])) if m else (None, None)
    w = line.split()
    if len(w) >= 3 and w[0] != "released" and w[2].isdigit():
        return w[0], int(w[2])
    return None, None


def kernel_flocks():
    """(major, minor, inode) of every file the kernel lists a flock on (/proc/locks)."""
    out = set()
    try:
        with open("/proc/locks") as f:
            for line in f:
                w = line.split()
                if len(w) >= 6 and w[1] == "FLOCK":
                    maj, mnr, ino = w[5].split(":")
                    out.add((int(maj, 16), int(mnr, 16), int(ino)))
    except OSError:
        pass
    return out


def open_holders(path):
    """The live pids that have `path` open."""
    real, pids = os.path.realpath(path), set()
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            fds = os.listdir(f"/proc/{p}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{p}/fd/{fd}") == real:
                    pids.add(int(p))
                    break
            except OSError:
                continue
    return pids


def lock_state(path, flocks):
    """(held, open-file holder pids) of the lock file."""
    holders = open_holders(path) if os.path.exists(path) else set()
    try:
        st = os.stat(path)
        listed = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in flocks
    except OSError:
        listed = False
    return listed or bool(holders), holders


def proc_table():
    """{pid: (ppid, pgrp, CPU ticks incl. waited-for children)} from /proc/<pid>/stat."""
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                w = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        out[int(p)] = (int(w[1]), int(w[2]), sum(int(x) for x in w[11:15]))
    return out


def cpu_ticks(pid, table):
    """CPU ticks of `pid`'s process tree and process group (a server started with setsid is still in the tree)."""
    if pid not in table:
        return None
    kids, seen, todo = {}, set(), [pid]
    for q, (pp, _, _) in table.items():
        kids.setdefault(pp, []).append(q)
    while todo:
        q = todo.pop()
        if q not in seen:
            seen.add(q)
            todo += kids.get(q, [])
    seen |= {q for q, (_, pg, _) in table.items() if pg == table[pid][1]}
    return sum(table[q][2] for q in seen)


def judge(util, held, holders, label, pid, ticks, prev):
    """(state, detail) of one GPU from this check and the last one's record `prev` ({} for none); `ticks` is None when
    the holder `pid` is dead or none is named."""
    zero_twice = util == 0 and prev.get("util") == 0
    if not held:
        return ("IDLE", "0% at this check and the last, no lock") if zero_twice else ("FREE", f"{util}%")
    if pid is None or ticks is None:
        who = f"holder {label} pid {pid} is dead" if pid is not None else "no holder named"
        return "STALE LOCK", f"{who}; open by pids {sorted(holders) or 'none listed'}"
    if zero_twice and prev.get("pid") == pid and prev.get("ticks") is not None and ticks <= prev["ticks"]:
        return "HUNG", f"holder {label} pid {pid} alive, 0% GPU and no CPU progress since the last check"
    return "BUSY", f"{util}% holder {label} pid {pid}"


def cmd_check(a):
    state_path = a.state or os.path.join(a.locks, "watch.state.json")
    try:
        with open(state_path) as f:
            prev = json.load(f)
    except (OSError, ValueError):
        prev = {}
    now = time.time()
    util = smi_util(a.smi_cmd)
    if not util:
        print("WATCH ERROR no GPU utilization read (nvidia-smi / rocm-smi / --smi-cmd)")
        return 2
    gpus = range(a.gpus) if a.gpus else sorted(util)
    fresh = now - prev.get("t", 0) >= a.min_gap
    table, flocks = proc_table(), kernel_flocks()
    # The open episodes: {gpu: {"state", "owner", "t" (last mailed)}}; episodes that a state file
    # holds as anything but a dict start fresh.
    sent = prev.get("episodes", {}) if isinstance(prev.get("episodes"), dict) else {}
    rec, episodes = {}, {}
    for g in gpus:
        u = util.get(g)
        held, holders = lock_state(lock_path(a.locks, a.style, g), flocks)
        label, pid = who_of(a.locks, g, a.style)
        ticks = cpu_ticks(pid, table) if pid is not None else None
        # The 10-minute findings compare with the last check only when it is at least --min-gap old.
        last = prev.get("gpus", {}).get(str(g), {}) if fresh else {}
        state, detail = judge(u, held, holders, label, pid, ticks, last)
        print(f"WATCH gpu{g} {state} {detail}")
        rec[str(g)] = {"util": u, "pid": pid, "ticks": ticks}
        old = sent.get(str(g))
        if state in ("IDLE", "STALE LOCK", "HUNG"):
            owner = label if state != "IDLE" and label else "-"
            # One mail per GPU per episode: again only when its state or owner changes, or after --repeat seconds.
            if old is None or (old["state"], old["owner"]) != (state, owner) or now - old["t"] >= a.repeat:
                print(f"NOTIFY\t{owner}\tGPU {g} {state}\tGPU {g}: {state}: {detail}. Owner: stop your own process by "
                      "PID or release the lock if done; the lease lead reassigns a GPU that stays idle. (gpuwatch: "
                      "read-only, it never kills or edits a lock)")
                old = {"state": state, "owner": owner, "t": now}
            episodes[str(g)] = old
        elif old is not None and fresh:
            # The episode ended at a timed check: one line saying so, to whoever was told it began.
            print(f"NOTIFY\t{old['owner']}\tGPU {g} resolved\tGPU {g}: resolved: {old['state']} is over, now {state} "
                  f"{detail}. (gpuwatch)")
        elif old is not None:
            episodes[str(g)] = old  # a quick rerun judges no 10-minute finding: the episode stays open
    out = {"t": now, "gpus": rec} if fresh else {"t": prev.get("t", 0), "gpus": prev.get("gpus", {})}
    with open(state_path + ".new", "w") as f:
        json.dump(dict(out, episodes=episodes), f)
    os.replace(state_path + ".new", state_path)
    return 0


def box_of(label, boxes):
    if not label or label == "-" or not boxes:
        return None
    parts = label.lower().split("-")
    for n in range(len(parts), 0, -1):
        if os.path.isdir(os.path.join(boxes, "-".join(parts[:n]))):
            return "-".join(parts[:n])
    return None


def cmd_relay(a):
    r = subprocess.run(a.cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    mails = {}  # recipients -> [(subject, message)]: one mail per recipient set a run
    for line in r.stdout.splitlines():
        if not line.startswith("NOTIFY\t"):
            continue
        _, label, subject, msg = (line.split("\t", 3) + ["", "", ""])[:4]
        owner = box_of(label, a.boxes)
        to = ",".join(sorted({b for b in (owner, a.lead) if b}))
        if label != "-" and not owner:
            msg += f" (holder label {label} names no mail box: lead only)"
        mails.setdefault(to, []).append((subject, msg))
    for to, items in mails.items():
        subject = "; ".join(s for s, _ in items)
        subprocess.run(shlex.split(a.mail) + ["send", to, "--from", a.sender, "--subject",
                                              f"[gpuwatch {time.strftime('%H:%M')}] {subject}", "--msg",
                                              "\n".join(m for _, m in items)])
    return r.returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd_name", required=True)
    c = sub.add_parser("check")
    c.add_argument("--locks", required=True, help="the lock dir (gpulock's LEASE_LOCKS, or the MI210 lease dir)")
    c.add_argument("--style", choices=("gpulock", "mi210"), default="gpulock")
    c.add_argument("--gpus", type=int, default=0, help="GPUs 0..N-1 (default: every GPU the SMI lists)")
    c.add_argument("--state")
    c.add_argument("--smi-cmd")
    c.add_argument("--min-gap", type=float, default=300.0)
    c.add_argument("--repeat", type=float, default=7200.0, help="seconds before an unchanged episode is mailed again")
    r = sub.add_parser("relay")
    r.add_argument("--lead", required=True)
    r.add_argument("--from", dest="sender", required=True)
    r.add_argument("--mail", required=True, help="the mail command, e.g. 'python3 <mail.py>'")
    r.add_argument("--boxes", help="the mail boxes dir (owner boxes are its subdirs)")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.cmd_name == "relay":
        if a.cmd[:1] == ["--"]:
            a.cmd = a.cmd[1:]
        if not a.cmd:
            p.error("relay needs the check command after --")
        return cmd_relay(a)
    return cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
