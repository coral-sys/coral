#!/usr/bin/env python3
"""What the server's own loader and one step put on each chip, by the bytes read back from it: placed.py MODEL FOLDER [--rope FILE.safetensors] [--out FILE.json]

FOLDER/placed.jsonl, written by the process that held the chips, a line an array:
  {"what": "weight", "chip", "element", "shape", "sha256", "program"}                every weight array on every chip, copies included; it does not say which weight: that is found here, by the bytes
                 If it says "tensor" or "rank" these are held against what is found. "read": false: the plan has it and no chip got it, a failure.
  {"what": "keep", "layer", "chip", "page", "written", "before", "after", "k", "v", "slots"}   a page of the pool before and behind a step, and the rows that the step stored there
  {"what": "end", "weights": N, "keeps": K, "tokens": [..], "positions": [..]}       the step's live rows
The slices are cut here, out of the checkpoint, by the plan's rule: rank r has the r-th eighth of the outputs of q, k, v, gate, up and the head, the r-th eighth of the inputs of o and down, and the whole of all others; rank r is chip r.
Nothing of Coral's code is used. A weight that a chip does not have, bytes that are no part of any weight, a part on another rank's chip, no line at all: failures. A chip may have a part twice, for two programs.
Behind the comparison it is made three times more with a planted slice: rank r + 1's in place of rank r's, for a weight that is cut by its outputs, one that is cut by its inputs, and the head. Each has to fail by that weight and chip alone.
numpy alone. Code 0 right, 1 wrong, 2 missing."""
import argparse, collections, glob, hashlib, json, mmap, os, re, struct, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

N, ROPE = 8, "rope.cos_sin"
AXIS = {"q_proj": 0, "k_proj": 0, "v_proj": 0, "gate_proj": 0, "up_proj": 0, "lm_head": 0, "o_proj": 1, "down_proj": 1}


def num(x):
    """f64; bf16 comes as its bits."""
    x = np.asarray(x)
    return ((x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else x).astype(np.float64)


def bf16(x):
    b = np.asarray(x, np.float32).view(np.uint32)
    low, up = b & 0xFFFF, (b >> 16).astype(np.uint16)
    return up + ((low > 0x8000) | ((low == 0x8000) & (up & 1 == 1))).astype(np.uint16)


def rope(rows, half):
    """Llama 3.1's angles: a row `half` cosines, then `half` sines, bits of bf16 (rounded to even)."""
    f = 1.0 / 500000.0 ** (np.arange(half) / half)
    wave = 2 * np.pi / f
    s = (8192 / wave - 1) / 3
    f = np.where(wave > 8192, f / 8, np.where(wave < 2048, f, (1 - s) * f / 8 + s * f))
    t = np.arange(rows)[:, None] * f
    return bf16(np.concatenate([np.cos(t), np.sin(t)], 1))


def norm(x, w, eps=1e-5):
    x = num(x)
    return x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * num(w)


def turn(x, cos, sin):
    """The rotary turn of rows of heads of 128 numbers."""
    cos, sin = num(cos)[:, None], num(sin)[:, None]
    x = num(x).reshape(len(cos), -1, 128)
    return x * cos + np.concatenate([-x[..., 64:], x[..., :64]], 2) * sin


def keep(before, after, k, v, slots):
    """One chip's pool, [P, C, 2, g, d] bits: position slots[t] holds row t's key and value, every other bit is as it was. (positions written, why it is wrong)"""
    want = {int(s): t for t, s in enumerate(slots) if s >= 0}
    P, C = before.shape[:2]
    a, b = before.reshape(P * C, -1), after.reshape(P * C, -1)
    other = np.flatnonzero((a.view(np.uint64) != b.view(np.uint64)).any(1))
    stray = [int(s) for s in other if int(s) not in want]
    if stray:
        return len(want), f"{len(stray)} positions that the step does not write have other bits, first position {stray[0]} (page {stray[0] // C})"
    for s, t in want.items():
        if not np.array_equal(b[s], np.concatenate([k[t].reshape(-1), v[t].reshape(-1)])):
            return len(want), f"position {s} does not hold row {t}'s key and value"
    return len(want), ""


def kind(name):
    return re.sub(r"model\.layers\.\d+\.", "layer ", name)


def axis(name):
    return next((a for k, a in AXIS.items() if k in name), None)


def tensors(files):
    out = {}
    for name in files:
        with open(name, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            head = json.loads(h.read(n))
            m = mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
        for k, v in head.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                if v["dtype"] != "BF16":
                    raise SystemExit(f"{k} is {v['dtype']}, not BF16")
                out[k] = np.frombuffer(m, "<u2", (b - a) // 2, 8 + n + a).reshape(v["shape"])
    return out


def part(name, x, rank):
    a = axis(name)
    if a is None:
        return x
    size = x.shape[a] // N
    return x[rank * size : (rank + 1) * size] if a == 0 else x[:, rank * size : (rank + 1) * size]


def digests(have):
    """(SHA-256, shape) -> the parts of weights that have these bytes"""
    parts = [(t, r) for t in have for r in range(N if axis(t) is not None else 1)]
    with ThreadPoolExecutor(min(24, os.cpu_count() or 1)) as pool:
        digest = dict(zip(parts, pool.map(lambda p: (hashlib.sha256(np.ascontiguousarray(part(p[0], have[p[0]], p[1])).tobytes()).hexdigest(), part(p[0], have[p[0]], p[1]).shape), parts)))
    of = collections.defaultdict(list)
    for p, d in digest.items():
        of[d].append(p)
    return of


def weights(lines, have, of, plant=None):
    """(tensor, chip) -> why it is wrong, or nothing; and what lies on a chip that has no place there"""
    there, strange = collections.defaultdict(set), []
    for l in lines:
        if l.get("read") is False:
            strange.append(f"{l.get('tensor')} of rank {l.get('rank')} was laid on no chip")
            continue
        ps = of.get((l["sha256"], tuple(l["shape"])), []) if l["element"] in ("bf16", "ui16") else []
        if not ps:
            strange.append(f"chip {l['chip']} has an array {l['element']} {l['shape']} for {l.get('program')} with the bytes of no part of any weight")
        if ps and ("tensor" in l and l["tensor"] not in [t for t, _ in ps] or l.get("rank") is not None and all(axis(t) is not None and r != l["rank"] for t, r in ps)):
            strange.append(f"chip {l['chip']} has rank {ps[0][1]}'s part of {ps[0][0]}, and its line calls it rank {l.get('rank')}'s of {l.get('tensor')}")
        for t, r in ps:
            there[t, l["chip"]].add(r)
    out = {}
    for t in have:
        for c in range(N):
            due, got = 0 if axis(t) is None else (c + 1) % N if plant == (t, c) else c, there.pop((t, c), set())
            out[t, c] = "" if got == {due} else f"it has rank {', '.join(map(str, sorted(got)))}'s part, rank {due}'s is due" if got else "it is not there"
    strange += [f"there is a part of {t} on chip {c}, and no such chip" for t, c in there]
    return out, strange


def reference(have, tokens, positions):
    """Layer 0's keys and values of these rows, [rows, 8 heads, 128] each, in f64 from the embedding on."""
    x = num(have["model.embed_tokens.weight"][np.asarray(tokens)])
    x = norm(bf16(x), have["model.layers.0.input_layernorm.weight"])
    k, v = (x @ num(have[f"model.layers.0.self_attn.{z}_proj.weight"]).T for z in "kv")
    rows = num(have[ROPE][np.asarray(positions)])
    cos, sin = (bf16(np.tile(h, 2)) for h in np.split(rows, 2, 1))
    return turn(bf16(k), cos, sin), v.reshape(len(x), 8, 128)


def keeps(folder, lines, end, have):
    """(name, why it is wrong): the page behind the step is the page before it but for the rows' own places, which hold this chip's keys and values; in layer 0 these are nearer to this rank's head than to any other's."""
    refer, out = reference(have, end["tokens"], end["positions"]) if end.get("tokens") else None, []
    for l in lines:
        name, read = f"layer {l['layer']} chip {l['chip']} page {l['page']}", lambda n: np.fromfile(folder / l[n], "<u2")
        k, v = read("k").reshape(-1, 128), read("v").reshape(-1, 128)
        before, after = (read(n).reshape(1, 128, 2, 1, 128) for n in ("before", "after"))
        own = [s - l["page"] * 128 if s // 128 == l["page"] else -1 for s in l["slots"]]
        count, why = keep(before, after, k, v, own)
        if not why and bool(count) != l["written"]:
            why = f"the step stored {count} rows there, the line says written: {l['written']}"
        if not why and l["layer"] == 0:
            if refer is None:
                why = "no tokens of the step, so nobody knows whose keys these are"
            else:
                live = len(end["tokens"])
                for what, got, ref in (("keys", k, refer[0]), ("values", v, refer[1])):
                    d = np.linalg.norm(num(got[:live])[:, None] - ref, axis=2)
                    wrong = np.flatnonzero(d.argmin(1) != l["chip"])
                    if len(wrong):
                        why = f"the {what} of row {wrong[0]} are those of head {int(d[wrong[0]].argmin())}"
        out.append((name, why))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model"), a.add_argument("folder"), a.add_argument("--rope"), a.add_argument("--out")
    a = a.parse_args()
    folder = Path(a.folder)
    lines = [json.loads(l) for l in open(folder / "placed.jsonl")] if (folder / "placed.jsonl").exists() else []
    have = tensors(sorted(glob.glob(f"{a.model}/model*.safetensors")))
    have = {k: v for k, v in have.items() if k != ROPE}
    have[ROPE] = tensors([a.rope])[ROPE] if a.rope else rope(131072, 64)
    end = lines[-1] if lines and lines[-1]["what"] == "end" else None
    w, k = ([l for l in lines if l["what"] == x] for x in ("weight", "keep"))
    if not end or end["weights"] != sum(l.get("read") is not False for l in w) or end["keeps"] != len(k) or not w:
        print(f"MISSING: {len(w)} weights and {len(k)} pages, last line {end and 'end' or 'not there'}: the readout is cut off or empty")
        sys.exit(2)
    parts = digests(have)
    for l in lines:
        if l["what"] == "about":
            print("read by", json.dumps(l))
    found, strange = weights(w, have, parts)
    kinds = collections.defaultdict(lambda: [0, 0])
    for (t, c), why in found.items():
        kinds[kind(t)][0] += not why
        kinds[kind(t)][1] += 1
    for n, (good, of) in sorted(kinds.items()):
        print(f"{'right' if good == of else 'WRONG'} {n}: {good} of {of}")
    bad = [(t, c, why) for (t, c), why in found.items() if why]
    for t, c, why in bad[:20]:
        print(f"WRONG {t} on chip {c}: {why}")
    for x in strange[:20]:
        print(f"WRONG {x}")
    pages = keeps(folder, k, end, have)
    for n, why in pages:
        if why:
            print(f"WRONG {n}: {why}")
    both = {l["written"] for l in k} == {True, False}
    good = len(found) - len(bad)
    print(f"{good} of {len(found)} weights times chips hold their rank's bytes, {len(strange)} arrays of {len(w)} are strange; {sum(not x for _, x in pages)} of {len(pages)} pages right{'' if both else ', and NOT both a written page and one beside it: nothing shown of the store'}")
    plants = []
    for what, t, c in (("cut by outputs", next((t for t in have if t.endswith("k_proj.weight")), None), 2), ("cut by inputs", next((t for t in have if t.endswith("o_proj.weight")), None), 5), ("the head", "lm_head.weight", 3)):
        out, _ = weights(w, have, parts, (t, c))
        # what is wrong with the planted slice and was not without it
        new = [k for k in out if out[k] != found.get(k)]
        seen = new == [(t, c)]
        plants.append(dict(what=what, tensor=t, chip=c, seen=seen))
        print(f"PLANTED, {what}: rank {(c + 1) % N}'s slice is taken for rank {c}'s of {t}: {'SEEN, by that weight and chip alone: ' + out[t, c] if seen else f'NOT SEEN as it should be: {new[:3]}'}")
    if a.out:
        json.dump(dict(weights=[good, len(found)], strange=len(strange), pages=[sum(not x for _, x in pages), len(pages)], both=both, layers=sorted({l["layer"] for l in k}), plants=plants,
                       wrong=[f"{t} on chip {c}: {why}" for t, c, why in bad[:5]] + strange[:5] + [f"{n}: {x}" for n, x in pages if x][:5]), open(a.out, "w"), indent=1)
    sys.exit(1 if bad or strange or not all(p["seen"] for p in plants) or any(x for _, x in pages) else 0 if both else 2)


if __name__ == "__main__":
    main()
