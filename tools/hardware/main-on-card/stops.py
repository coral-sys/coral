#!/usr/bin/env python3
"""stops.py FILE: until SIGTERM, notes in FILE each time this machine stood still for 5 ms or more, then the seconds it looked.

It sleeps 1 ms at a time and looks how late it wakes, so it takes no processor from the server. The time that it was ready and waited
for a busy processor is Linux's own count (/proc/self/schedstat, the second number) and is taken off: that is no stop of the machine.
It stays on the last processor: one that moves could wake on a processor that did not stop.

stops.py often FILE SECONDS: exit 0 when FILE has more than OFTEN of them a second so far, 1 when not."""
import os
import signal
import sys
import time

NAP, LATE = 0.001, 0.005
OFTEN = 0.5   # a second; from there on a pass's times say little


def often(path, seconds):
    with open(path) as f:
        return sum(line.startswith("STOP ") for line in f) > OFTEN * float(seconds)


def stops(readings):
    """What the file says of a list of readings, each (the clock, the time waited for a processor so far), in seconds."""
    readings = iter(readings)
    begin, before = next(readings)
    last = begin
    for now, waited in readings:
        late = now - last - NAP - (waited - before)
        if late >= LATE:
            yield f"STOP {last - begin:.3f} {1e3 * late:.1f}"
        last, before = now, waited
    yield f"LOOKED {last - begin:.1f}"


def read_until_told():
    on = [True]
    signal.signal(signal.SIGTERM, lambda *_: on.clear())
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    waits = os.open("/proc/self/schedstat", os.O_RDONLY)
    while True:
        yield time.monotonic(), int(os.pread(waits, 100, 0).split()[1]) / 1e9
        if not on:
            return
        time.sleep(NAP)


def main(path):
    with open(path, "w", buffering=1) as f:
        for line in stops(read_until_told()):
            f.write(line + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "often":
        sys.exit(0 if often(*sys.argv[2:4]) else 1)
    main(sys.argv[1])
