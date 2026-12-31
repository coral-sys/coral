"""Makes the folder that runs on a machine with a card: `python3 pack.py OUT RECORD HELPER STAND_IN OBJECTS.. [--plans=0,1,..]`.

RECORD: steps.txt and memory.bin of `record_h100_deepseek4`. HELPER: helper.cubin. STAND_IN: stand_in.so. OBJECTS: folders with code objects. Each kernel that the steps launch is taken by the SHA-256 that its manifest in this
checkout says, whatever its file is called; one that is in no folder ends the program by name.
--plans: the steps of these plans alone, by their numbers in the server's list: the model's own stand first, its drafter's passes behind them.
`python3 pack.py --thin OUT RECORD [--plans=0,1,..]`: the recording alone as the folder has it, some hundredth of its size, for a machine that sends it home. RECORD may be one of these."""
import hashlib, os, shutil, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs import cut  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# The pages of the first store of the server that was recorded: the tensor map of the index's kernel has as many.
PAGES = 35840
TREE = os.path.join(HERE, "../../../std/kernels/h100/kernels")


def whole(lines, plans):
    """`lines` with one step for the graphs that a step was recorded in, each a `STEP` of the same plan behind the other: a graph reads lists that the one before it made. Of the plans whose numbers stand in `plans`
    alone, if it is given."""
    head, steps = [], []
    for l in lines:
        w = l.split()
        if w[0] == "STEP":
            if not steps or steps[-1]["plan"] != w[3]:
                steps.append({"plan": w[3], "calls": [], "mem": []})
            before = sum(x.split()[0] in "KPC" for x in steps[-1]["calls"])
        elif not steps:
            head.append(l)
        elif w[0] == "MEM":
            steps[-1]["mem"].append(l)
        elif w[0] in "KPC":
            steps[-1]["calls"].append(" ".join([w[0], str(int(w[1]) + before), *w[2:]]))
        else:
            steps[-1]["calls"].append(l)
    out, left, mem = list(head), [], []
    for s in steps:
        n = sum(x.split()[0] in "KPC" for x in s["calls"])
        # What the pages of a step that is left out hold stays for those behind it.
        mem += s["mem"]
        if plans and s["plan"] not in plans:
            left.append(f"plan {s['plan']}, {n} calls")
            continue
        out += [f"STEP {len(steps) - len(left)} plan {s['plan']} calls {n}", *s["calls"], *mem]
        mem = []
    print(f"{len(steps) - len(left)} steps, left out: {left}")
    return out


def placed(lines):
    """`lines` with a place for each `T ? <allocation> <from> <to> <buffer>`: an allocation that no launch has a plain pointer to, for it stands in a struct or is an operand of a library's product. The call was given it all the same, so
    of the allocations that the call's words point into it is the one that no line with a place names and that is as long. None or two of them: refused. Such a touch is a read: what is written has a plain pointer elsewhere."""
    allocs = [(int(w[1]), int(w[2])) for w in map(str.split, lines) if w[0] == "ALLOC"]
    of = lambda a: next((x for x in allocs if x[0] <= a < x[0] + x[1]), None)
    begins = [i for i, l in enumerate(lines) if l.startswith("STEP ")] + [len(lines)]
    out = lines[: begins[0]]
    # Each step is another plan, with numbers of its own.
    for step in (lines[a:b] for a, b in zip(begins, begins[1:])):
        known = {of(int(w[2])) for w in map(str.split, step) if w[0] == "T" and w[1] != "?"}
        sizes, found = {}, {}
        for w in map(str.split, step):
            if w[:2] == ["T", "?"]:
                if w[6:] == ["w"]:
                    sys.exit(f"{step[0]}: a launch writes allocation {w[2]}, whose place no plain pointer says")
                sizes[w[2]] = max(sizes.get(w[2], 0), int(w[4]))
        for k, size in sizes.items():
            call, some = set(), None
            for w in map(str.split, step):
                if w[0] == "K":
                    raw = [bytes.fromhex(x) for x in w[8].split(",")]
                    call = {of(struct.unpack_from("<Q", b, x)[0]) for b in raw for x in range(0, len(b) - 7, 8)}
                elif w[0] == "P":
                    call = {of(int(x)) for x in w[3:7]}
                elif w[:3] == ["T", "?", k]:
                    here = {x for x in call - known - {None} if size <= x[1] < size + 4096}
                    some = here if some is None else some & here
            if len(some) != 1:
                sys.exit(f"{step[0]}: allocation {k} of the plan, {size} bytes: {len(some)} places")
            found[k] = next(iter(some))[0]
        if len(set(found.values())) != len(found):
            sys.exit(f"{step[0]}: two allocations of the plan at one place")
        for l in step:
            w = l.split()
            out.append(f"T r {found[w[2]] + int(w[3])} {int(w[4]) - int(w[3])} {w[5]} b" if w[:2] == ["T", "?"] else l)
    return out


def thin(record, out, plans):
    """The recording without its large tables of floats (the angles, 134 MB each, which no zip makes smaller): pages in a range of over 100 MB that launches only read. pairs.py makes numbers up there. And a line `POOL <pages> <first>
    <last>`: of the store whose pages the first table numbers, how many it has and which the steps use, read from that table."""
    lines = placed(whole(open(os.path.join(record, "steps.txt")).read().splitlines(), plans))
    spans = {("r", int(w[2]), int(w[3]), int(w[4])) if w[1] == "r" else ("w", int(w[2]), int(w[3]), int(w[4])) for l in lines if l.startswith("T ") for w in [l.split()] if w[1] in "rw"}
    large = [(a, a + n) for rw, a, n, _ in spans if rw == "r" and n > 100 << 20 and not any(x == "w" and y < a + n and a < y + m for x, y, m, _ in spans)]
    first = min(b for rw, _, _, b in spans if rw == "r")
    tables = [(a, a + n) for rw, a, n, b in spans if rw == "r" and b == first]
    allocs = [(int(w[1]), int(w[2])) for w in map(str.split, lines) if w[0] == "ALLOC"]
    kept, data, numbers = [], open(os.path.join(record, "memory.bin"), "rb"), set()
    with open(os.path.join(out, "memory.bin"), "wb") as to:
        for l in lines:
            w = l.split()
            for a, n, f in cut([[int(x) for x in w[1:]]], allocs) if w[0] == "MEM" else []:
                data.seek(f)
                got = data.read(n)
                run = None
                for x in range(0, n, 4096):
                    page = got[x : x + 4096]
                    if any(lo <= a + x < hi for lo, hi in tables):
                        numbers.update(struct.unpack(f"<{len(page) // 4}i", page))
                    if any(lo <= a + x and a + x + len(page) <= hi for lo, hi in large):
                        run = None
                        continue
                    if run is None:
                        run = [a + x, 0, to.tell()]
                        kept.append(run)
                    run[1] += len(page)
                    to.write(page)
            if w[0] != "MEM":
                kept.append(l)
    numbers.discard(0)
    with open(os.path.join(out, "steps.txt"), "w") as to:
        to.write(f"POOL {PAGES} {min(numbers)} {max(numbers)}\n")
        for x in kept:
            to.write((x if isinstance(x, str) else "MEM " + " ".join(map(str, x))) + "\n")


def main(out, record, helper, stand_in, *objects):
    plans = [n for o in objects if o.startswith("--plans=") for n in o[8:].split(",")]
    objects = [o for o in objects if not o.startswith("--plans=")]
    entries = {n for l in open(os.path.join(record, "steps.txt")) if l.startswith("K ") for n in l.split()[3].split("|")}
    manifests = {}
    for d, _, files in os.walk(TREE):
        for f in files:
            if f.endswith(".manifest") and f[:-9] in entries:
                manifests[f[:-9]] = os.path.join(d, f)
    have = {}
    for o in objects:
        for f in sorted(os.listdir(o)):
            p = os.path.join(o, f)
            if os.path.isfile(p) and f.endswith(".cubin"):
                have[hashlib.sha256(open(p, "rb").read()).hexdigest()] = p
    os.makedirs(os.path.join(out, "objects"))
    os.makedirs(os.path.join(out, "record"))
    lack = []
    for e in sorted(entries):
        text = open(manifests[e]).read()
        sha = dict(l.split(" ", 1) for l in text.splitlines() if " " in l)["code-sha256"]
        if sha not in have:
            lack.append(f"{e} ({sha})")
            continue
        shutil.copy(have[sha], os.path.join(out, "objects", e + ".cubin"))
        shutil.copy(manifests[e], os.path.join(out, "objects"))
    if lack:
        sys.exit("in no folder: " + ", ".join(lack))
    if open(os.path.join(record, "steps.txt")).readline().startswith("POOL "):
        for f in ("steps.txt", "memory.bin"):
            shutil.copy(os.path.join(record, f), os.path.join(out, "record"))
    else:
        thin(record, os.path.join(out, "record"), plans)
    for f in ("pairs.py", "README.md", "helper.cu"):
        shutil.copy(os.path.join(HERE, f), out)
    shutil.copy(helper, os.path.join(out, "helper.cubin"))
    shutil.copy(stand_in, os.path.join(out, "stand_in.so"))
    names = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for n in names:
            f.write(f"{hashlib.sha256(open(os.path.join(out, n), 'rb').read()).hexdigest()}  {n}\n")
    print(f"{len(entries)} kernels, {len(names)} files")


if __name__ == "__main__":
    if sys.argv[1] == "--thin":
        os.makedirs(sys.argv[2])
        thin(sys.argv[3], sys.argv[2], [n for o in sys.argv[4:] for n in o.removeprefix("--plans=").split(",")])
    else:
        main(*sys.argv[1:])
