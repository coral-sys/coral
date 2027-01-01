#!/usr/bin/env python3
"""stayed.py LOG   does a server's log say that no long copy of a weight stayed on the host?
The start reckons the host's memory without the copies of 4 MiB or more, so that there are none has to be seen at every start. The device tells it in one line, "tpu: weights on the chips before the first launch: ..",
and names each long copy that stayed: "; a copy of N bytes stayed: why". rc 0: there is such a line, and none names a copy of 4 MiB or more. rc 1: one does, or there is no such line, for then nothing was seen."""
import re, sys

LONG = 4 << 20   # HOST_KEEPS of coral-backend-compiled


def verdict(text):
    lines = [l for l in text.splitlines() if "weights on the chips before the first launch: " in l]
    if not lines:
        return 1, "FAIL: the log does not say what the host still holds of the weights"
    copies = [(int(n), why.strip()) for l in lines for n, why in re.findall(r"a copy of (\d+) bytes stayed: ([^;]*)", l)]
    if len(copies) != sum(l.count(" stayed") for l in lines):
        return 1, "FAIL: a copy that stayed is named in words that this script does not know"
    long = [c for c in copies if c[0] >= LONG]
    if long:
        return 1, f"FAIL: {len(long)} copies of 4 MiB or more stayed on the host, {sum(n for n, _ in long)} bytes: " + "; ".join(f"{n} bytes: {why}" for n, why in long[:5])
    holds = re.search(r"the host still holds ([\d.]+ GB)", lines[-1])
    return 0, f"PASS: 0 copies of 4 MiB or more stayed on the host, in {len(lines)} starts; it still holds {holds[1] if holds else 'an unknown number'} in short ones"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rc, says = verdict(open(sys.argv[1], errors="replace").read())
    print("HOST COPIES", says)
    sys.exit(rc)
