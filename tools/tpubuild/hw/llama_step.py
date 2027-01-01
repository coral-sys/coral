"""Llama 3.1 8B as one compiled step over a paged store, on n TPU chips (BF16, tensor parallel).

The step is the shape a compiled-step backend would run: every table is an argument of fixed shape, the pages are
given away and come back, a padded row writes page 0 and is read by nobody.

  step(params, pages[32], prev, t) -> pages[32], next
    t.tok[T]  t.src[T]     token ids; a row with src >= 0 takes prev[src] instead (a step sent before the last one ended)
    t.pos[T]               the row's position in its text
    t.page[T] t.off[T]     where the row's key and value go (0, 0 for a padded row)
    t.klen[S] t.table[S,P] t.cuq[S+1] t.dist[3]   texts: length with this step's rows, pages, first row, kinds
    t.out[S]               the row whose word is asked, for each text

Attention: --attn rpa is tpu-inference's Pallas kernel, taken as it is; --attn gather reads the pages by plain XLA
(rows of the first D texts are one word each, the rest is one chunk a text).
"""
import argparse, functools, glob, json, mmap, struct, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

L, H, KH, HD, DIM, FF, VOCAB = 32, 32, 8, 128, 4096, 14336, 128256
BF = jnp.bfloat16


# ---------- weights
class Files:
    def __init__(self, d):
        self.at = {}
        for f in sorted(glob.glob(d + "/*.safetensors")):
            fh = open(f, "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
            m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            for k, v in head.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.at[k] = np.frombuffer(m, np.uint16, (b - a) // 2, 8 + n + a).reshape(v["shape"])

    def __getitem__(self, k):
        return self.at[k]


NAMES = {  # name -> (tensor in the files, the axis that is cut over the chips)
    "q": ("self_attn.q_proj", 1), "k": ("self_attn.k_proj", 1), "v": ("self_attn.v_proj", 1), "o": ("self_attn.o_proj", 0),
    "up": ("mlp.up_proj", 1), "gate": ("mlp.gate_proj", 1), "down": ("mlp.down_proj", 0)}


def load(d, mesh, random):
    """The files hold [out, in]; the step wants [in, out]. Made weights are all 0.01: for times alone."""
    f = None if random else Files(d)

    def put(name, shape, turn, axis):
        spec = [None] * len(shape)
        if axis is not None:
            spec[axis] = "d"
        s = NamedSharding(mesh, P(*spec))
        if random:
            a = np.broadcast_to(np.full((), 0.01, np.float32).astype(BF).view(np.uint16), shape)
        else:
            a = f[name].T if turn else f[name]
        assert a.shape == tuple(shape), (name, a.shape, shape)

        def cut(i):
            return np.ascontiguousarray(a[i]).view(BF)
        return jax.make_array_from_callback(tuple(shape), s, cut)

    sizes = {"q": (DIM, H * HD), "k": (DIM, KH * HD), "v": (DIM, KH * HD), "o": (H * HD, DIM), "up": (DIM, FF), "gate": (DIM, FF), "down": (FF, DIM)}
    with ThreadPoolExecutor(48) as pool:
        go = lambda *x: pool.submit(put, *x)
        p = {"emb": go("model.embed_tokens.weight", (VOCAB, DIM), False, 0), "norm": go("model.norm.weight", (DIM,), False, None),
             "head": go("lm_head.weight", (DIM, VOCAB), True, 1), "l": []}
        for i in range(L):
            q = {k: go(f"model.layers.{i}.{n}.weight", sizes[k], True, ax) for k, (n, ax) in NAMES.items()}
            q["n1"] = go(f"model.layers.{i}.input_layernorm.weight", (DIM,), False, None)
            q["n2"] = go(f"model.layers.{i}.post_attention_layernorm.weight", (DIM,), False, None)
            p["l"].append(q)
        p = jax.tree.map(lambda f: f.result(), p)
    jax.block_until_ready(p)
    return p


# ---------- the parts of the model; every function sees one chip's share
def rope(pos):
    inv = 500000.0 ** (-np.arange(0, HD, 2) / HD)
    wl = 2 * np.pi / inv
    lo, hi, old, fac = 1.0, 4.0, 8192, 8.0
    sm = (old / wl - lo) / (hi - lo)
    inv = np.where(wl > old / lo, inv / fac, np.where(wl < old / hi, inv, (1 - sm) * inv / fac + sm * inv))
    a = pos[..., None].astype(jnp.float32) * jnp.asarray(inv, jnp.float32)
    return jnp.cos(a), jnp.sin(a)


def turn(x, cs):  # x [.., heads, HD]
    c, s = cs[0][..., None, :], cs[1][..., None, :]
    a, b = jnp.split(x.astype(jnp.float32), 2, -1)
    return jnp.concatenate([a * c - b * s, b * c + a * s], -1).astype(BF)


def rms(x, w):
    f = x.astype(jnp.float32)
    return (f * lax.rsqrt(jnp.mean(f * f, -1, keepdims=True) + 1e-5)).astype(BF) * w


LEFT_OUT = set()  # for times alone: parts of the step that are left out, to see what they cost ("sum", "attention", "mlp")


def total(x):  # the sum over the chips
    return x if "sum" in LEFT_OUT else lax.psum(x, "d")


def embed(w, tok):
    n = w.shape[0]
    at = tok - lax.axis_index("d") * n
    x = jnp.where(((at >= 0) & (at < n))[..., None], w[jnp.clip(at, 0, n - 1)], 0)
    return total(x)


def mlp(p, x):
    return total((jax.nn.silu(x @ p["gate"]) * (x @ p["up"])) @ p["down"])


def pick(w, x):  # the word of the largest score, the smallest id among equals
    s = (x @ w).astype(jnp.float32)
    i = jnp.argmax(s, -1)
    m = jnp.take_along_axis(s, i[..., None], -1)[..., 0]
    ms, ids = lax.all_gather(m, "d"), lax.all_gather(i + lax.axis_index("d") * w.shape[1], "d")
    return jnp.take_along_axis(ids, jnp.argmax(ms, 0)[None], 0)[0].astype(jnp.int32)


def best_two(w, x):  # the two best words and their scores
    s, i = lax.top_k((x @ w).astype(jnp.float32), 2)
    s, i = lax.all_gather(s, "d", axis=-1, tiled=True), lax.all_gather(i + lax.axis_index("d") * w.shape[1], "d", axis=-1, tiled=True)
    s, j = lax.top_k(s, 2)
    return s, jnp.take_along_axis(i, j, -1)


def plain_attention(q, k, v, mask):  # [B, Q, h, d] [B, K, kh, d]; softmax in f32
    r = q.shape[2] // k.shape[2]
    q = q.reshape(*q.shape[:2], k.shape[2], r, HD)
    s = jnp.einsum("bqhrd,bkhd->bhrqk", q, k, preferred_element_type=jnp.float32) * HD ** -0.5
    s = jax.nn.softmax(jnp.where(mask[:, None, None], s, -jnp.inf), -1).astype(BF)
    return jnp.einsum("bhrqk,bkhd->bqhrd", s, v).reshape(q.shape[0], q.shape[1], -1)


def make_step(a):
    n, T, S, PP, PG, D, C = a.chips, a.rows, a.texts, a.per_text, a.page, a.decode, a.chunk
    h, kh = H // n, KH // n
    if a.attn == "rpa":
        from tpu_inference.kernels.ragged_paged_attention.v3.kernel import ragged_paged_attention

    def attend(q, k, v, kv, t):
        if "attention" in LEFT_OUT:
            return q.reshape(T, -1), kv
        if a.attn == "rpa":
            o, kv = ragged_paged_attention(q, k, v, kv, t["klen"], t["table"].reshape(-1), t["cuq"], t["dist"], sm_scale=HD ** -0.5,
                                           **({"d_block_sizes": a.dbs} if a.dbs else {}), **({"m_block_sizes": a.mbs} if a.mbs else {}))
            return o.reshape(T, -1), kv
        kv = kv.at[t["page"], t["off"]].set(jnp.stack([k, v], 2).reshape(T, kh, 2, HD))
        have = kv[t["table"]].reshape(S, PP * PG, kh, 2, HD)
        at = jnp.arange(PP * PG)
        out = []
        for lo, hi, first, w in ((0, D, 0, 1), (D, S, D, C)):
            if hi > lo:
                qq = q[first:first + (hi - lo) * w].reshape(hi - lo, w, h, HD)
                pos = t["pos"][first:first + (hi - lo) * w].reshape(hi - lo, w)
                out.append(plain_attention(qq, have[lo:hi, :, :, 0], have[lo:hi, :, :, 1], at <= pos[..., None]).reshape(-1, h * HD))
        return jnp.concatenate(out), kv

    def step(p, pages, prev, t):
        x = embed(p["emb"], jnp.where(t["src"] >= 0, prev[jnp.maximum(t["src"], 0)], t["tok"]))
        cs = rope(t["pos"])
        new = []
        for q, kv in zip(p["l"], pages):
            y = rms(x, q["n1"])
            kv = lax.bitcast_convert_type(kv, BF)
            o, kv = attend(turn((y @ q["q"]).reshape(T, h, HD), cs), turn((y @ q["k"]).reshape(T, kh, HD), cs), (y @ q["v"]).reshape(T, kh, HD), kv, t)
            x = x + total(o @ q["o"])
            x = x if "mlp" in LEFT_OUT else x + mlp(q, rms(x, q["n2"]))
            new.append(lax.bitcast_convert_type(kv, a.pool))
        return new, pick(p["head"], rms(x[t["out"]], p["norm"]))
    return step


def make_whole(p, ids, n, ask=None):  # no pages, no store: every word of [B, K] from the whole text
    B, K = ids.shape
    x, cs = embed(p["emb"], ids), rope(jnp.broadcast_to(jnp.arange(K), (B, K)))
    mask = jnp.broadcast_to(jnp.tril(jnp.ones((K, K), bool)), (B, K, K))
    for q in p["l"]:
        y = rms(x, q["n1"])
        o = plain_attention(turn((y @ q["q"]).reshape(B, K, -1, HD), cs), turn((y @ q["k"]).reshape(B, K, -1, HD), cs), (y @ q["v"]).reshape(B, K, -1, HD), mask)
        x = x + total(o @ q["o"])
        x = x + mlp(q, rms(x, q["n2"]))
    x = rms(x, p["norm"])
    if ask is not None:  # the scores of the words asked, [B, K, 2]
        w = p["head"].shape[1]
        at = ask - lax.axis_index("d") * w
        s = jnp.take_along_axis((x @ p["head"]).astype(jnp.float32), jnp.clip(at, 0, w - 1), -1)
        return lax.psum(jnp.where((at >= 0) & (at < w), s, 0.0), "d")
    return pick(p["head"], x), *best_two(p["head"], x)


def specs(p):
    return jax.tree.map(lambda x: x.sharding.spec, p)


class Engine:
    """The step, its store and the smallest book-keeping that can drive it."""

    def __init__(self, a, mesh, p):
        self.a, self.mesh, self.p = a, mesh, p
        self.shape = (a.pages, a.page, KH, 2, HD)
        ks = NamedSharding(mesh, P(None, None, "d"))
        self.pages = [jax.jit(lambda: jnp.zeros(self.shape, a.pool), out_shardings=ks)() for _ in range(L)]
        self.whole = NamedSharding(mesh, P())
        self.prev = jax.device_put(np.zeros(a.texts, np.int32), self.whole)
        ts = {k: P() for k in self.tables([])}
        f = jax.shard_map(make_step(a), mesh=mesh, in_specs=(specs(p), [P(None, None, "d")] * L, P(), ts), out_specs=([P(None, None, "d")] * L, P()), check_vma=False)
        t0 = time.time()
        low = jax.jit(f, donate_argnums=(1,)).lower(p, self.pages, self.prev, self.send(self.tables([])))
        t1 = time.time()
        self.fn = low.compile()
        t2 = time.time()
        m = self.fn.memory_analysis()
        b = self.fn.runtime_executable().serialize()
        self.facts = dict(trace_s=round(t1 - t0, 2), compile_s=round(t2 - t1, 2), serialized_mb=round(len(b) / 1e6, 2), stablehlo_mb=round(len(low.as_text()) / 1e6, 2),
                          temp_mb=round(m.temp_size_in_bytes / 1e6, 1), alias_mb=round(m.alias_size_in_bytes / 1e6, 1), args_mb=round(m.argument_size_in_bytes / 1e6, 1))
        if a.save:
            open(a.save, "wb").write(b)

    def send(self, t):
        return jax.device_put(t, self.whole)

    def tables(self, rows):
        """rows: one (tokens or [src], position, page list, takes the last step's word) a text; the first a.decode places are for one word."""
        a = self.a
        z = lambda *s: np.zeros(s, np.int32)
        t = dict(tok=z(a.rows), src=z(a.rows) - 1, pos=z(a.rows), page=z(a.rows), off=z(a.rows), klen=z(a.texts), table=z(a.texts, a.per_text), cuq=z(a.texts + 1), dist=z(3), out=z(a.texts))
        ones, longer = [r for r in rows if r[4] < a.decode], [r for r in rows if r[4] >= a.decode]
        rpa = a.attn == "rpa"
        at = 0
        order = ones + longer
        self.slot = []
        for i, (ids, pos, pages, src, place) in enumerate(order):
            n = len(ids)
            s = i if rpa else place  # the Pallas kernel wants texts and rows without a gap, one-word texts first
            lo = at if rpa else (place if place < a.decode else a.decode + (place - a.decode) * a.chunk)
            assert lo + n <= a.rows and (place >= a.decode or n == 1)
            t["tok"][lo:lo + n], t["pos"][lo:lo + n] = ids, np.arange(pos, pos + n)
            if src is not None:
                t["src"][lo] = src
            t["page"][lo:lo + n] = [pages[x // a.page] for x in range(pos, pos + n)]
            t["off"][lo:lo + n] = np.arange(pos, pos + n) % a.page
            t["klen"][s], t["table"][s, :len(pages)], t["out"][s] = pos + n, pages, lo + n - 1
            at += n
            t["cuq"][s + 1:] = at
            self.slot.append(s)
        t["dist"][:] = len(ones), len(ones), len(order)
        return t

    def run(self, t):
        self.pages, self.prev = self.fn(self.p, self.pages, self.prev, self.send(t))
        return self.prev


PROMPTS = ["The capital of France is", "Write one sentence about the sea.", "def fibonacci(n):\n", "1, 2, 3, 5, 8, 13,",
           "Explain in simple words why the sky is blue, and then name three other things in nature that have the same cause. " * 6,
           "Once upon a time, in a small village by the river,"]


def words(a, mesh, p):
    """Greedy words by pages (mixed steps, padded rows, chunked prompts) beside the plain forward."""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.weights + "/tokenizer.json")
    ids = [tk.encode(x).ids for x in PROMPTS]
    n = a.words
    K = 256
    whole = jax.jit(jax.shard_map(functools.partial(make_whole, n=a.chips), mesh=mesh, in_specs=(specs(p), P()), out_specs=(P(), P(), P()), check_vma=False))
    want, near = [list(x) for x in ids], [[] for _ in ids]
    for _ in range(n):
        b = np.zeros((len(ids), K), np.int32)
        for i, x in enumerate(want):
            b[i, :len(x)] = x
        o, sc, two = map(np.asarray, whole(p, b))
        for i, x in enumerate(want):
            at = len(x) - 1
            near[i].append((round(float(sc[i, at, 0] - sc[i, at, 1]), 4), int(two[i, at, 1])))
            x.append(int(o[i, at]))
    if a.reference:  # for each prompt its ids, the greedy words, and by how much each was ahead of the next best word
        json.dump([dict(text=PROMPTS[i], ids=ids[i], words=want[i][len(ids[i]):], ahead_by=[m for m, _ in near[i]], next_best=[w for _, w in near[i]],
                        says=tk.decode(want[i][len(ids[i]):])) for i in range(len(ids))], open(a.reference, "w"), indent=1)
    e = Engine(a, mesh, p)
    print("facts", json.dumps(e.facts))
    r = np.random.default_rng(0)
    free = list(r.permutation(np.arange(1, a.pages)))
    st = []
    for i, x in enumerate(ids):
        need = (len(x) + n + a.page - 1) // a.page
        st.append(dict(ids=list(x), done=0, pages=[int(free.pop()) for _ in range(need)], got=[], start=i * 2, last=None))
    k = mixed = 0
    while any(len(s["got"]) < n for s in st):
        rows, who, chunk_places = [], [], list(range(a.decode, a.texts))
        for i, s in enumerate(st):
            if k < s["start"] or len(s["got"]) >= n:
                continue
            todo = s["ids"][s["done"]:]
            if s["got"]:
                rows.append(([0], s["done"], s["pages"], s["last"], i))  # the word itself never comes from the host
            elif chunk_places:
                c = todo[:a.chunk]
                rows.append((c, s["done"], s["pages"], None, chunk_places.pop(0)))
            else:
                continue
            who.append((i, len(rows[-1][0]), rows[-1][4]))
        t = e.tables(rows)
        if a.plant:  # a planted fault: one text reads another one's page
            t["table"][0, 0] = t["table"][-1, 0] or a.pages - 1
        mixed += len({w[2] < a.decode for w in who}) == 2
        o = np.asarray(e.run(t))
        order = [w for w in who if w[2] < a.decode] + [w for w in who if w[2] >= a.decode]
        for (i, c, _), slot in zip(order, e.slot):
            s = st[i]
            s["done"] += c
            if s["done"] >= len(s["ids"]):
                s["got"].append(int(o[slot]))
                s["ids"].append(int(o[slot]))
                s["last"] = slot
        k += 1
    same = 0
    for i, s in enumerate(st):
        w = want[i][len(ids[i]):]
        d = next((j for j in range(n) if w[j] != s["got"][j]), n)
        same += d == n
        print(f"  ours {s['got']}")
        why = "" if d == n else f" (there the plain forward's word was ahead by {near[i][d][0]}, its next best {'IS' if near[i][d][1] == s['got'][d] else 'is NOT'} the word taken)"
        print(f"prompt {i} ({len(ids[i])} words): equal for {d} of {n}{why}; {tk.decode(s['got'])[:70]!r}")
    print(f"WORDS chips {a.chips} attn {a.attn}: {same} of {len(st)} texts equal over {n} words; {k} steps, {mixed} with prompts and single words together")


def own_words(a):
    """(name, prompt's ids, words) of each request in a log of words: "  ours [..]" in the order of the reference's prompts,
    "request 7 prompt 1 ours [..]", or "request 0 long ids [..] ours [..]"."""
    ref, out = json.load(open(a.reference)), []
    for l in open(a.log):
        if "ours [" not in l:
            continue
        head, w = l.split("ours", 1)
        w = json.loads(w)
        if " long ids [" in head:
            name, ids = head.split(" long ids", 1)
            out.append((name + " long", json.loads(ids), w))
        elif head.startswith("request "):
            f = head.split()
            out.append((" ".join(f[:4]), ref[int(f[3])]["ids"], w))
        elif not head.strip():
            out.append((f"text {len(out)}", ref[len(out)]["ids"], w))
    assert out, "no words in the log"
    return out


def extend(a, mesh, p):
    """Adds one prompt of over 512 ids to the reference: the made-up long prompt of serve/own.py, with the plain forward's own words, leads and next best words. The other entries stay."""
    from tokenizers import Tokenizer
    tk, ref = Tokenizer.from_file(a.weights + "/tokenizer.json"), json.load(open(a.reference))
    short = [r for r in ref if len(r["ids"]) <= 512]
    fill = [t for r in short for t in r["ids"][1:] + r["words"]]
    ids = short[0]["ids"][:1] + (fill * 9)[:1200] + short[3]["ids"][1:]
    K = -(-(len(ids) + a.words) // 128) * 128
    f = jax.jit(jax.shard_map(functools.partial(make_whole, n=a.chips), mesh=mesh, in_specs=(specs(p), P()), out_specs=(P(), P(), P()), check_vma=False))
    x, lead, two_ = list(ids), [], []
    for _ in range(a.words):
        b = np.zeros((1, K), np.int32)
        b[0, :len(x)] = x
        o, sc, two = map(np.asarray, f(p, b))
        at = len(x) - 1
        lead.append(round(float(sc[0, at, 0] - sc[0, at, 1]), 4))
        two_.append(int(two[0, at, 1]))
        x.append(int(o[0, at]))
    w = x[len(ids):]
    json.dump(short + [dict(text="made up, see serve/own.py", ids=ids, words=w, ahead_by=lead, next_best=two_, says=tk.decode(w))], open(a.save, "w"), indent=1)
    print(f"REFERENCE {len(short)} prompts kept, 1 added: {len(ids)} ids, {len(w)} words, least lead {min(lead)}; {tk.decode(w)[:80]!r}")


def judge(a, mesh, p):
    """Words that another program made, each against the plain forward over that same text. The limit of 0.5 is the 99 % point of how far a lead moves between two right runs (spread)."""
    own = own_words(a)
    if a.plant:  # one word of the first text changed: it and only it must be found far off
        own[0][2][5] = 17
    fs, n = {}, 0
    best = far = 0
    own.sort(key=lambda x: len(x[1]) + len(x[2]))
    for lo in range(0, len(own), 8):
        part = own[lo:lo + 8]
        K = -(-max(len(i) + len(w) for _, i, w in part) // 128) * 128
        b = np.zeros((8, K), np.int32)
        for r, (_, i, w) in enumerate(part):
            b[r, :len(i) + len(w)] = i + w
        f = fs.setdefault(K, jax.jit(jax.shard_map(functools.partial(make_whole, n=a.chips), mesh=mesh, in_specs=(specs(p), P()), out_specs=(P(), P(), P()), check_vma=False)))
        o, sc, two = map(np.asarray, f(p, b))
        for r, (name, ids, w) in enumerate(part):
            miss = []
            for j, x in enumerate(w):
                at = len(ids) + j - 1
                n += 1
                best += x == o[r, at]
                if x != o[r, at]:  # behind the best by this much if it is the second best; else further than that
                    gap = float(sc[r, at, 0] - sc[r, at, 1])
                    second = x == two[r, at, 1]
                    far += not second or gap > 0.5
                    miss.append(f"word {j}: {'second best, behind by' if second else 'NOT among the two best, which lie apart by'} {gap:.3f}")
            if miss or len(own) < 9:
                print(f"{name} ({len(ids)} words before): {len(w) - len(miss)} of {len(w)} are the plain forward's best; {'; '.join(miss[:12])}{' ..' if len(miss) > 12 else ''}")
    few = a.expect and [len(own), n] != [int(x) for x in a.expect.split(":")]
    if few:
        print(f"JUDGED FEWER THAN ASKED: {len(own)} of {a.expect.split(':')[0]} texts, {n} of {a.expect.split(':')[1]} words")
    print(f"JUDGED {len(own)} texts, {n} words: {best} are the plain forward's best, {n - best} another word, {far} of them far off: {'FAIL' if far or few or not n else 'PASS'}")
    raise SystemExit(bool(far or few or not n))


def spread(a, mesh, p):
    """By how much two right runs of the reference differ: the plain forward cut over 8, 4 and 2 chips, over the texts of a log. The number
    that decides a word is the lead of the best word over the second, so its change from one run to the other is what is taken."""
    ref = json.load(open(a.reference))
    own = [json.loads(l.split("ours", 1)[1]) for l in open(a.log) if l.startswith("  ours [")]
    K = 256
    b, live = np.zeros((len(own), K), np.int32), np.zeros((len(own), K), bool)
    for i, (r, w) in enumerate(zip(ref, own)):
        t = r["ids"] + w
        b[i, :len(t)], live[i, :len(t) - 1] = t, True
    run = lambda m, q, f, *x: np.asarray(jax.jit(jax.shard_map(f, mesh=m, in_specs=(specs(q), *[P()] * len(x)), out_specs=P(), check_vma=False))(q, *x))
    two = run(mesh, p, lambda p, x: make_whole(p, x, a.chips)[2], b)
    lead = {}
    for n in (a.chips, 4, 2):
        m = mesh if n == a.chips else Mesh(np.array(jax.devices()[:n]), ("d",))
        q = p if n == a.chips else load(a.weights, m, False)
        s = run(m, q, lambda p, x, t: make_whole(p, x, n, t), b, two)
        lead[n] = (s[..., 0] - s[..., 1])[live]
        if n != a.chips:
            del q
    pos = np.argwhere(live)
    for x, y in ((8, 4), (8, 2), (4, 2)):
        d = np.abs(lead[x] - lead[y])
        near = np.sign(lead[x]) != np.sign(lead[y])
        most = np.abs(np.stack([lead[x], lead[y]])).max(0)[near]
        print(f"SPREAD plain on {x} chips beside {y}: over {d.size} places the lead moves by median {np.median(d):.4f}, 99 % {np.quantile(d, .99):.4f}, most {d.max():.4f} at {pos[d.argmax()].tolist()}; "
              f"another best word at {near.sum()} places, there with a lead of at most {most.max() if near.any() else 0:.4f}")
    if a.places:
        for i, j in (map(int, x.split(":")) for x in a.places.split(",")):
            at = len(ref[i]["ids"]) + j - 1
            k = int(np.flatnonzero((pos == [i, at]).all(1))[0])
            print(f"text {i} word {j}: the lead is " + ", ".join(f"{lead[n][k]:.4f} on {n} chips" for n in lead))


def times(a, mesh, p):
    e = Engine(a, mesh, p)
    print("facts", json.dumps(e.facts))
    r = np.random.default_rng(0)
    ctx = a.per_text * a.page

    def batch(ones, chunks):
        rows = []
        for i in range(ones):
            rows.append(([5], min(a.length, ctx - 1), [int(x) for x in r.integers(1, a.pages, (min(a.length, ctx - 1)) // a.page + 1)], None, i))
        left = a.rows - (ones if a.attn == "rpa" else a.decode)
        for j in range(chunks):
            c = min(a.chunk, left)
            left -= c
            if c > 0:
                pos = min(a.length, ctx - c)
                rows.append(([7] * c, pos, [int(x) for x in r.integers(1, a.pages, (pos + c - 1) // a.page + 1)], None, a.decode + j))
        return e.tables(rows), sum(len(x[0]) for x in rows)

    for name, ones, chunks in (("single words", a.decode, 0), ("prompt alone", 0, a.texts - a.decode), ("mixed", a.decode, a.texts - a.decode), ("nothing", 0, 0)):
        t, used = batch(ones, chunks)
        for _ in range(3):
            np.asarray(e.run(t))
        one = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            np.asarray(e.run(t))
            one.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            last = e.run(t)
        np.asarray(last)
        row = (time.perf_counter() - t0) / a.reps
        print(f"TIME chips {a.chips} attn {a.attn} rows {a.rows} texts {a.texts} ctx {ctx} page {a.page} length {a.length} without [{a.without}]: {name}: {used} rows used, "
              f"one at a time {np.median(one) * 1e3:.2f} ms (min {min(one) * 1e3:.2f}, max {max(one) * 1e3:.2f}), in a row {row * 1e3:.2f} ms, {a.reps} steps", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=["words", "times", "judge", "spread", "extend"])
    q.add_argument("--weights", required=True, help="folder of the checkpoint")
    q.add_argument("--random", action="store_true")
    q.add_argument("--chips", type=int, default=8)
    q.add_argument("--attn", choices=["rpa", "gather"], default="gather")
    q.add_argument("--rows", type=int, default=0)
    q.add_argument("--decode", type=int, default=16)
    q.add_argument("--texts", type=int, default=18)
    q.add_argument("--chunk", type=int, default=64)
    q.add_argument("--page", type=int, default=16)
    q.add_argument("--per-text", type=int, default=16)
    q.add_argument("--pages", type=int, default=512)
    q.add_argument("--length", type=int, default=128)
    q.add_argument("--words", type=int, default=32)
    q.add_argument("--reps", type=int, default=30)
    q.add_argument("--dbs", type=lambda s: tuple(map(int, s.split(","))))
    q.add_argument("--mbs", type=lambda s: tuple(map(int, s.split(","))))
    q.add_argument("--without", default="", help="sum, attention, mlp: left out, for times alone")
    q.add_argument("--pool", type=jnp.dtype, default=BF, help="uint16: the pages are integers in the program's signature")
    q.add_argument("--save")
    q.add_argument("--reference")
    q.add_argument("--log")
    q.add_argument("--expect", help="TEXTS:WORDS that the log has to hold; another number is a failure")
    q.add_argument("--places", help="TEXT:WORD,..")
    q.add_argument("--plant", action="store_true")
    a = q.parse_args()
    LEFT_OUT.update(x for x in a.without.split(",") if x)
    assert not (LEFT_OUT and a.what == "words")
    a.rows = a.rows or a.decode + (a.texts - a.decode) * a.chunk
    mesh = Mesh(np.array(jax.devices()[:a.chips]), ("d",))
    t0 = time.time()
    p = load(a.weights, mesh, a.random)
    print(f"jax {jax.__version__} weights on {a.chips} chips in {time.time() - t0:.1f} s; in use {jax.devices()[0].memory_stats()['bytes_in_use'] / 1e9:.2f} GB", flush=True)
    {"words": words, "times": times, "judge": judge, "spread": spread, "extend": extend}[a.what](a, mesh, p)
