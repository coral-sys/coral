#!/usr/bin/env python3
"""exchange.py FROM TO A B: a copy of the model folder FROM in which the tensors A and B have changed places. Files without them are links."""
import json, os, shutil, struct, sys
of, to, a, b = sys.argv[1:]
os.makedirs(to)
at = {}
for f in sorted(os.listdir(of)):
    if f in ("coral.pins", "rope.safetensors"):
        continue
    p = os.path.realpath(os.path.join(of, f))
    if f.endswith(".safetensors"):
        with open(p, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            head = json.loads(h.read(n))
        for t in {a, b} & head.keys():
            at[t] = (f, 8 + n + head[t]["data_offsets"][0], head[t]["data_offsets"][1] - head[t]["data_offsets"][0], head[t]["shape"], head[t]["dtype"])
    os.symlink(p, os.path.join(to, f))
assert at[a][2:] == at[b][2:], at
for f in {at[a][0], at[b][0]}:
    p = os.path.join(to, f)
    s = os.path.realpath(p)
    os.remove(p)
    shutil.copyfile(s, p)
def read(t):
    with open(os.path.join(of, at[t][0]), "rb") as h:
        h.seek(at[t][1])
        return h.read(at[t][2])
x = {a: read(b), b: read(a)}
assert x[a] != x[b]
for t, d in x.items():
    with open(os.path.join(to, at[t][0]), "r+b") as h:
        h.seek(at[t][1]), h.write(d)
print(f"{a} and {b} exchanged, {at[a][2]} bytes each")
