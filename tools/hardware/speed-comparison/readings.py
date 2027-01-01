#!/usr/bin/env python3
"""readings.py FILE [--every SECONDS]: a TPU machine's own readings, one line each time, added to FILE until this process is ended (TERM); fair.py's head says what stands in a line. One FILE serves all starts of a comparison: begin it before the first server, end it behind the last question.
Heat, clock and power of a chip are not in it: the chips are given to one process whole (vfio), so the machine's own files do not have them, and each line says so. What the machine does not tell is written as unknown or none, never as a number.
In a container /proc shows its own processes alone, which each line says too, and the memory is the container's. Root alone sees who holds a chip, so anybody else is refused. Exit 0 ended by TERM, INT or --times; 2 not begun. It names no machine and no path.
--every 5 (fair.py asks for no hole over 15 s); --times N readings, then an end; --under DIR, where proc, sys and dev are looked for, for the test."""
import argparse, collections, os, re, signal, sys, time

BUILDERS = re.compile(r"rustc|cargo|cargo-verus|rust_verify|verus|z3|gcc|g\+\+|c\+\+|cc|cc1|cc1plus|clang([-+\d.]*)|ld|ld\.lld|lld|ld\.gold|mold|collect2|as|ninja|make|cmake|bazel|go|nvcc|hipcc")
CLIENT = re.compile(r"/((?:coral|vllm)/c\d+)/(?:now-)?((?:start|alone)\d+)(?:/|$)")  # what a client.py writes to: whose load it plays
CHIP = re.compile(r"/dev/vfio/(?:devices/vfio)?(\d+)")


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def names(path):
    try:
        return os.listdir(path)
    except OSError:
        return []


def process(root, pid):
    """(session, begun in clock ticks behind the machine's start, name), or None if it is gone. The name may hold blanks and brackets."""
    m = re.match(r"\d+ \((.*)\) \S (.*)", read(f"{root}/proc/{pid}/stat"), re.S)
    return (int(m[2].split()[2]), int(m[2].split()[18]), re.sub(r"[^\w:.+-]", "_", m[1]) or "_") if m else None


def processors(root, pid):
    """The processors that any thread of a process may run on."""
    found = set()
    for path in [f"{root}/proc/{pid}/task/{t}/status" for t in names(f"{root}/proc/{pid}/task")] or [f"{root}/proc/{pid}/status"]:
        for part in filter(None, (re.search(r"^Cpus_allowed_list:\s*(\S*)", read(path), re.M) or ["", ""])[1].split(",")):
            a, _, b = part.partition("-")
            found.update(range(int(a), int(b or a) + 1))
    return found


def spans(found):
    """0-15,90: a set of numbers in words."""
    parts = []
    for n in sorted(found):
        if parts and parts[-1][1] == n - 1:
            parts[-1][1] = n
        else:
            parts.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts) or "unknown"


def allowed(root, there):
    """How many processors the container may use at once, and for how many microseconds it was held back for having used them up, or unknown."""
    quota, period = (read(f"{root}/sys/fs/cgroup/cpu.max").split() + ["", ""])[:2] if read(f"{root}/sys/fs/cgroup/cpu.max") else (read(f"{root}/sys/fs/cgroup/cpu/cpu.cfs_{x}_us").strip() for x in ("quota", "period"))
    most = min(there, int(quota) // int(period)) if quota.isdigit() and period.isdigit() else there
    new, old = re.search(r"^throttled_usec (\d+)", read(f"{root}/sys/fs/cgroup/cpu.stat"), re.M), re.search(r"^throttled_time (\d+)", read(f"{root}/sys/fs/cgroup/cpu/cpu.stat"), re.M)
    return most, new[1] if new else str(int(old[1]) // 1000) if old else "unknown"


def reading(root, now):
    booted = int((re.search(r"^btime (\d+)", read(f"{root}/proc/stat"), re.M) or [0, 0])[1])
    memory = dict(re.findall(r"^(\w+):\s+(\d+) kB", read(f"{root}/proc/meminfo"), re.M))
    held, sessions, builders, size, members, clients = [], set(), collections.Counter(), collections.Counter(), {}, {}
    for pid in filter(str.isdigit, names(f"{root}/proc")):
        if not (who := process(root, pid)):
            continue
        if BUILDERS.fullmatch(who[2]):
            builders[who[2]] += 1
        members.setdefault(who[0], []).append(pid)
        words = read(f"{root}/proc/{pid}/cmdline").split("\0")
        if any(w.endswith("client.py") for w in words) and "--out" in words[:-1] and (m := CLIENT.search(words[words.index("--out") + 1])):
            clients.setdefault(f"{m[1]}/{m[2]}", set()).update(processors(root, pid))
        size[who[0]] += int((re.search(r"^VmRSS:\s+(\d+) kB", read(f"{root}/proc/{pid}/status"), re.M) or [0, 0])[1])
        chips = set()
        for fd in names(f"{root}/proc/{pid}/fd"):
            try:
                m = CHIP.fullmatch(os.readlink(f"{root}/proc/{pid}/fd/{fd}"))
            except OSError:
                continue
            chips |= {int(m[1])} if m else set()
        if chips:
            held.append((sorted(chips), int(pid), who[0], booted + who[1] // os.sysconf("SC_CLK_TCK"), who[2]))
            sessions.add(who[0])
    chips = sorted(int(m[1]) for d in ("dev/vfio", "dev/vfio/devices") for f in names(f"{root}/{d}") if (m := CHIP.fullmatch(f"/{d}/{f}")))
    links = set()
    for f in names(f"{root}/sys/bus/pci/drivers/vfio-pci"):
        speed, width = (read(f"{root}/sys/bus/pci/drivers/vfio-pci/{f}/current_link_{x}").split() for x in ("speed", "width"))
        if speed and width and re.fullmatch(r"[\d.]+", speed[0]) and width[0] not in ("0", "255"):
            links.add(f"{speed[0]}x{width[0]}")
    clocks = [float(x) for x in re.findall(r"^cpu MHz\s*: ([\d.]+)", read(f"{root}/proc/cpuinfo"), re.M)]
    shm = os.statvfs(f"{root}/dev/shm")
    free = int(memory["MemAvailable"]) >> 10
    for most, now_, kept in (("memory.max", "memory.current", "memory.stat"), ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat")):
        if (limit := read(f"{root}/sys/fs/cgroup/{most}").strip()).isdigit():  # what the container may still take; the files' pages it has not touched lately count as free
            idle = re.search(r"^(?:total_)?inactive_file (\d+)", read(f"{root}/sys/fs/cgroup/{kept}"), re.M)
            free = min(free, int(limit) - int(read(f"{root}/sys/fs/cgroup/{now_}")) + int(idle[1] if idle else 0) >> 20)
    most, held_back = allowed(root, len(re.findall(r"^processor\s*:", read(f"{root}/proc/cpuinfo"), re.M)))
    servers = {s: set().union(*(processors(root, pid) for pid in members[s])) for s in sessions}
    listed = lambda x: ",".join(map(str, x))
    return " ".join([
        f"{now} tpu linux {read(root + '/proc/sys/kernel/osrelease').strip() or 'unknown'}",
        f"sees {'machine' if read(root + '/proc/2/comm').strip() == 'kthreadd' else 'container'} chips {listed(chips) or 'none'} link {'+'.join(sorted(links)) or 'unknown'}",
        f"held {';'.join(f'{listed(c)}@{pid}/{session}/{begun}/{name}' for c, pid, session, begun, name in sorted(held, key=lambda x: x[1])) or 'none'}",
        f"load {(read(root + '/proc/loadavg').split() or ['unknown'])[0]} cores {f'{min(clocks):.0f}-{max(clocks):.0f}Mhz' if clocks else 'unknown'}",
        f"free {free}MiB shm {shm.f_bavail * shm.f_frsize >> 20}MiB server {sum(size[x] for x in sessions) >> 10}MiB",
        f"builds {','.join(f'{k}*{n}' for k, n in sorted(builders.items())) or 'none'}",
        f"cpus {most} throttled {held_back} servers {';'.join(f'{s}:{spans(v)}' for s, v in sorted(servers.items())) or 'none'} clients {';'.join(f'{s}:{spans(v)}' for s, v in sorted(clients.items())) or 'none'} heat,clock,power not-readable",
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file"), p.add_argument("--every", type=float, default=5), p.add_argument("--times", type=int, default=0), p.add_argument("--under", default="")
    a = p.parse_args()
    if not a.under and os.geteuid() != 0:
        p.error("only root sees which process holds a chip")
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: sys.exit(0))
    if not re.search(r" chips \d", first := reading(a.under, int(time.time()))):
        p.error("no chip under /dev/vfio")
    print(first, flush=True)
    n, due = 0, time.monotonic()
    while True:
        with open(a.file, "a") as f:
            f.write(reading(a.under, int(time.time())) + "\n")
        n, due = n + 1, max(due + a.every, time.monotonic())
        if n == a.times:
            return
        time.sleep(max(0, due - time.monotonic()))


if __name__ == "__main__":
    main()
