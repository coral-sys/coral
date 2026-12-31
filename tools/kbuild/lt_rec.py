#!/usr/bin/env python3
"""Records cuBLASLt picks for bf16 products with a bf16 or f32 result, and tries each on the card.

    env -u LD_LIBRARY_PATH python3 lt_rec.py LIB PRODUCTS OUT      on an H100 (numpy; no Coral build, no torch)
    python3 lt_rec.py --dry MANIFESTS                              on any host: the same program over a made-up library

A product is a line of PRODUCTS ([`asked`]), y[m x n] = x[m x k] W[n x k]^T or a batch of such. For each row class (0, 1], (1, 2], (2, 4] .. up to `most`, or between the edges that it names, the library's
own heuristic names candidates at the class's top, then at its bottom. The first one is taken that the library's check admits at both ends within
32 MiB of workspace and that does not reduce its parts in place. OUT/manifests/ gets its manifest, in the form of the ones on main. Then it runs
at both ends, twice, over two fills of the result and the workspace: the same bits, nothing written beside them, inputs unchanged, and each number within
k * 2^-24 * sum|x w| (and half a unit of bf16) of the exact sum. The same result judged against a sum without its largest term must be refused.
Exit 0 only when every class has a pick and every check held."""
import ctypes as C, glob, hashlib, json, os, re, sys, time
import numpy as np

LIB_SHA = '5cd9d979d72807f61cd22a5583659a3a0e7988a50e9b051416c46d1d8be31cc8'
LIB_FILE, WS_MAX, BF16, F32, COMPUTE_32F, GUARD = 'libcublasLt.so.13', 32 << 20, 14, 0, 68, 4096
IN_PLACE = 1  # cublasLtReductionScheme_t: 0 none, 1 in place, 2 the parts in the compute type (f32), 3 in the result's


def classes(most):
    """The row classes up to `most`; or, of a list of edges `8192,12288,16384`, those between each two."""
    if isinstance(most, (list, tuple)):
        yield from zip(most, most[1:])
        return
    lo, hi = 0, 1
    while lo < most:
        yield lo, min(hi, most)
        lo, hi = hi, hi * 2


class Batch:
    """`count` products side by side in one call: D_i[n x m] = op(A_i) B_i in the library's column-major terms, matrix i of A, B and D `sa`, `sb` and `sd` elements after the one before, their columns `lda`, `ldb` and `ldd` apart. `ta`: `n`,
    A_i is n x k; `t`, A_i is k x n and read transposed. A plain product is one, with A read transposed."""
    def __init__(s, n, k, ta='t', lda=None, sa=0, ldb=None, sb=0, ldd=None, sd=0, count=1):
        s.n, s.k, s.ta, s.lda, s.sa, s.ldb, s.sb, s.ldd, s.sd, s.count = n, k, ta, lda or k, sa, ldb or k, sb, ldd or n, sd, count

    def a_cols(s):
        return s.n if s.ta == 't' else s.k

    def a_len(s):
        return (s.count - 1) * s.sa + s.a_cols() * s.lda

    def a(s, buf, i):
        """Matrix i of A as n x k numbers."""
        t = buf[i * s.sa:i * s.sa + s.a_cols() * s.lda].reshape(s.a_cols(), s.lda)
        return t[:, :s.k] if s.ta == 't' else t[:, :s.n].T


def manifest(name, p, out, lo, hi, algo, ws, recorder):
    d, n, k, tr = {'bf16': BF16, 'f32': F32}[out], p.n, p.k, int(p.ta == 't')
    words = b''.join(w.to_bytes(8, 'little') for w in algo).hex()
    return (f'coral-code-object 1\nentry lt_{name}_m{hi}_{LIB_SHA[:8]}\ntarget cuda:sm_90a:32\ncode-sha256 {LIB_SHA}\nvendor-lib {LIB_FILE}\n'
            f'rows {lo} {hi}\nfamily lt-algo {words}\nfamily lt-workspace-max {ws}\nfamily lt-op {COMPUTE_32F} 0 {tr} 0 0\n'
            f'family lt-matrix a {BF16} {k if tr else n} {p.a_cols()} {p.lda} fixed\nfamily lt-matrix b {BF16} {k} 0 {p.ldb} cols\n'
            f'family lt-matrix c {d} {n} 0 {p.ldd} cols\nfamily lt-matrix d {d} {n} 0 {p.ldd} cols\nfamily lt-batch {p.count} {p.sa} {p.sb} {p.sd} {p.sd}\n'
            f'provenance recorder {recorder}\n')


class Heur(C.Structure):
    _fields_ = [('algo', C.c_uint64 * 8), ('ws', C.c_size_t), ('state', C.c_int), ('waves', C.c_float), ('res', C.c_int * 4)]


class Live:
    """The pinned library on card 0, by the driver alone."""
    recorder = 'tools/kbuild/lt_rec.py'

    def __init__(s, path):
        assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == LIB_SHA, f'{path} is not the pinned library'
        s.cu, s.lt = C.CDLL('libcuda.so.1'), C.CDLL(path)
        ctx, name = C.c_void_p(), C.create_string_buffer(96)
        s.ok(s.cu.cuInit(0)); s.ok(s.cu.cuDevicePrimaryCtxRetain(C.byref(ctx), 0)); s.ok(s.cu.cuCtxSetCurrent(ctx))
        s.ok(s.cu.cuDeviceGetName(name, 96, 0)); print('card', name.value.decode(), flush=True)
        s.st, s.h = C.c_void_p(), C.c_void_p()
        s.ok(s.cu.cuStreamCreate(C.byref(s.st), 0)); s.ok(s.lt.cublasLtCreate(C.byref(s.h)))

    @staticmethod
    def ok(r):
        assert r == 0, f'the call answered {r}'

    def make(s, f, *a):
        p = C.c_void_p(); s.ok(getattr(s.lt, f)(C.byref(p), *a)); return p

    def plan(s, p, m, out):
        d = s.make('cublasLtMatmulDescCreate', COMPUTE_32F, F32)
        if p.ta == 't':
            t = C.c_int(1); s.ok(s.lt.cublasLtMatmulDescSetAttribute(d, 3, C.byref(t), C.c_size_t(4)))  # A is read transposed
        def lay(ty, r, c, ld, apart):
            q = s.make('cublasLtMatrixLayoutCreate', ty, C.c_uint64(r), C.c_uint64(c), C.c_int64(ld))
            if p.count > 1:
                n, o = C.c_int(p.count), C.c_int64(apart)
                s.ok(s.lt.cublasLtMatrixLayoutSetAttribute(q, 5, C.byref(n), C.c_size_t(4)))
                s.ok(s.lt.cublasLtMatrixLayoutSetAttribute(q, 6, C.byref(o), C.c_size_t(8)))
            return q
        o = {'bf16': BF16, 'f32': F32}[out]
        return d, lay(BF16, p.k if p.ta == 't' else p.n, p.a_cols(), p.lda, p.sa), lay(BF16, p.k, m, p.ldb, p.sb), lay(o, p.n, m, p.ldd, p.sd)

    def heur(s, p, m, out):
        d, a, b, c = s.plan(p, m, out)
        pref, w, r, got = s.make('cublasLtMatmulPreferenceCreate'), C.c_uint64(WS_MAX), (Heur * 8)(), C.c_int()
        s.ok(s.lt.cublasLtMatmulPreferenceSetAttribute(pref, 1, C.byref(w), C.c_size_t(8)))
        e = s.lt.cublasLtMatmulAlgoGetHeuristic(s.h, d, a, b, c, c, pref, 8, r, C.byref(got))
        return [] if e else [list(r[i].algo) for i in range(got.value) if r[i].state == 0]

    def check(s, p, m, out, algo):
        """(why not, the workspace)."""
        d, a, b, c = s.plan(p, m, out)
        r, al = Heur(), (C.c_uint64 * 8)(*algo)
        e = s.lt.cublasLtMatmulAlgoCheck(s.h, d, a, b, c, c, al, C.byref(r))
        if e or r.state:
            return f'the check answered {e}, state {r.state}', 0
        v, w = C.c_int(-1), C.c_size_t()
        s.ok(s.lt.cublasLtMatmulAlgoConfigGetAttribute(al, 3, C.byref(v), C.c_size_t(4), C.byref(w)))
        return ('its parts are summed in place' if v.value == IN_PLACE else ''), r.ws

    def run(s, p, m, out, algo, ws, w, x, d0, ws0):
        d, a, b, c = s.plan(p, m, out)
        ps = []
        for buf in (w, x, d0, ws0):
            q = C.c_uint64(); s.ok(s.cu.cuMemAlloc_v2(C.byref(q), C.c_size_t(buf.nbytes))); ps.append(q)
            s.ok(s.cu.cuMemcpyHtoD_v2(q, C.c_void_p(buf.ctypes.data), C.c_size_t(buf.nbytes)))
        one, zero, v = C.c_float(1), C.c_float(0), lambda q: C.c_void_p(q.value)
        go = lambda: s.lt.cublasLtMatmul(s.h, d, C.byref(one), v(ps[0]), a, v(ps[1]), b, C.byref(zero), v(ps[2]), c, v(ps[2]), c, (C.c_uint64 * 8)(*algo),
                                 v(ps[3]) if ws else None, C.c_size_t(ws), s.st)
        e = go(); s.ok(s.cu.cuStreamSynchronize(s.st))
        # What is judged is what this one launch left, over the fill that it was given.
        back = [np.empty_like(buf) for buf in (w, x, d0, ws0)]
        for q, buf in zip(ps, back):
            s.ok(s.cu.cuMemcpyDtoH_v2(C.c_void_p(buf.ctypes.data), q, C.c_size_t(buf.nbytes)))
        # Behind it, for the time alone: twelve one behind the other, the middle of three such rows, in ms a launch.
        t = []
        for _ in range(0 if e else 3):
            t0 = time.perf_counter()
            for _ in range(12):
                e = e or go()
            s.ok(s.cu.cuStreamSynchronize(s.st)); t.append((time.perf_counter() - t0) / 12 * 1e3)
        s.ms = sorted(t)[1] if t else None
        for q in ps:
            s.ok(s.cu.cuMemFree_v2(q))
        return e, back


def bf16(v):
    """float32 to the nearest bf16, ties to even, as its 16 bits."""
    b = v.astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def real(raw, out):
    return (raw.view(np.float32) if out == 'f32' else (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)).astype(np.float64)


ROWS = 1024  # so many rows are judged at once


def tried(lib, p, m, out, algo, ws):
    """Why the pick is wrong at m rows, or ''; and the largest share of the bound that it used."""
    n, k = p.n, p.k
    rng = np.random.default_rng([n, k, m])
    w, x = bf16(rng.uniform(-1, 1, p.a_len())), bf16(rng.uniform(-1, 1, (m, p.ldb)))
    each, runs = 4 if out == 'f32' else 2, []
    size = m * p.ldd * each
    for fill in (0x7F, 0xC3):
        d0, ws0 = np.full(size + GUARD, fill, np.uint8), np.full(ws + GUARD, fill, np.uint8)
        e, (w1, x1, d1, ws1) = lib.run(p, m, out, algo, ws, w, x, d0, ws0)
        if e:
            return f'the launch answered {e}', 0
        if not (np.array_equal(w, w1) and np.array_equal(x, x1)):
            return 'an input was changed', 0
        if (d1[size:] != fill).any() or (ws1[ws:] != fill).any():
            return 'a byte beside the result or the workspace was written', 0
        runs.append(d1[:size])
    if not np.array_equal(*runs):
        return 'two runs over different fills differ', 0
    got_raw, most = runs[0].reshape(m, p.ldd * each), 0.
    del runs
    for i in range(p.count):
        wd = real(np.ascontiguousarray(p.a(w, i)).reshape(-1), 'bf16').reshape(n, k)
        for at in range(0, m, ROWS):
            to = min(at + ROWS, m)
            xd = real(np.ascontiguousarray(x[at:to, i * p.sb:i * p.sb + k]).reshape(-1), 'bf16').reshape(to - at, k)
            got = real(np.ascontiguousarray(got_raw[at:to, i * p.sd * each:(i * p.sd + n) * each]).reshape(-1), out).reshape(to - at, n)
            ref, mass = xd @ wd.T, np.abs(xd) @ np.abs(wd).T
            unit = np.exp2(np.floor(np.log2(np.maximum(np.abs(ref), 2.0**-126))) - 8) if out == 'bf16' else 0
            bound = k * 2.0**-24 * mass + unit
            share = np.abs(got - ref) / bound
            if not (share <= 1).all():
                return f'a number is off by {np.nanmax(share):.3g} times the bound' if np.isfinite(share).all() else 'a number is not finite', 0
            most = max(most, float(share.max()))
            # The planted fault: for some rows, the sum without its largest term, or without one for each 4,096 begun of a longer sum: the bound grows with the square of the length, and one term of 10,944 lies inside it.
            # The bound must refuse the kernel's own number against it.
            for r in {0, m // 2, m - 1} & set(range(at, to)):
                terms = xd[r - at] * wd  # n x k
                few = -(-k // 4096)  # of one sign, so that they do not cancel
                worst = np.partition(terms, k - few, 1)[:, k - few:].sum(1)
                if not (np.abs(got[r - at] - (ref[r - at] - worst)) > bound[r - at]).all():
                    return f'PLANT NOT SEEN: {few} lost terms are inside the bound', 0
    return '', most


def record(lib, products, folder, tried_to=1 << 40):
    os.makedirs(folder + '/manifests', exist_ok=True)
    bad, control, t0, log = [], False, time.time(), open(folder + '/results.jsonl', 'w')
    for name, p, out, most in products:
        for lo, hi in classes(most):
            why, taken = [], None
            for at in dict.fromkeys((hi, lo + 1)):
                for algo in lib.heur(p, at, out):
                    ends = [lib.check(p, m, out, algo) for m in (lo + 1, hi)]
                    if not any(w for w, _ in ends):
                        taken = algo, max(ws for _, ws in ends)
                        break
                    why.append(next(w for w, _ in ends if w))
                if taken:
                    break
            if not taken:
                bad.append(f'{name} ({lo}, {hi}]: no candidate admitted: {why or "none offered"}'); print('FAIL', bad[-1]); continue
            algo, ws = taken
            if not control:
                other = list(algo); other[1] ^= 0x5A5A
                control = bool(lib.check(p, hi, out, other)[0])
                print('control: a changed algorithm word is', 'refused' if control else 'ADMITTED')
            open(f'{folder}/manifests/lt_{name}_m{hi}_{LIB_SHA[:8]}.manifest', 'w').write(manifest(name, p, out, lo, hi, algo, ws, lib.recorder))
            for m in dict.fromkeys(m for m in (lo + 1, hi) if m <= tried_to):
                said, share = tried(lib, p, m, out, algo, ws)
                if said:
                    bad.append(f'{name} at {m} rows: {said}')
                print(f'{"FAIL" if said else "ok  "} {name} ({lo}, {hi}] at {m} rows, workspace {ws}, {len(why)} refused first, {share:.4f} of the bound, {getattr(lib, "ms", None) or 0:.3f} ms a launch {said}', flush=True)
                log.write(json.dumps(dict(name=name, lo=lo, hi=hi, m=m, ws=ws, said=said, share=share, ms=getattr(lib, 'ms', None), refused=why)) + '\n')
    if not control:
        bad.append('the changed algorithm word was not refused')
    print(f'{len(glob.glob(folder + "/manifests/*"))} manifests, {len(bad)} faults, {time.time() - t0:.1f} s'); print('DONE' if not bad else 'FAILED')
    return bad


class Made:
    """A made-up library: its heuristic gives the recorded picks of `like`, and its product is numpy's. `fault` plants one error."""
    recorder = 'kernel-litmus cublaslt_record'  # who made the picks on main

    def __init__(s, folder, like, fault=''):
        s.fault, s.picks = fault, {}
        for f in glob.glob(f'{folder}/lt_{like}_m*_{LIB_SHA[:8]}.manifest'):
            t = open(f).read(); a = bytes.fromhex(re.search(r'lt-algo (\w+)', t)[1])
            hi = int(re.search(r'^rows \d+ (\d+)', t, re.M)[1])
            s.picks[hi] = [int.from_bytes(a[i:i + 8], 'little') for i in range(0, 64, 8)], int(re.search(r'lt-workspace-max (\d+)', t)[1])

    def heur(s, p, m, out):
        if s.fault == 'bottom' and m not in (1, 2, 3, 5, 9):
            return []
        top = min(h for h in s.picks if h >= m)
        return ([[1] * 8] if s.fault == 'first refused' else []) + ([] if s.fault == 'none' else [s.picks[top][0]])

    def check(s, p, m, out, algo):
        for h, (a, ws) in sorted(s.picks.items()):
            if a == algo and h >= m:
                return ('its parts are summed in place' if s.fault == 'in place' else ''), ws
        return ('' if s.fault == 'admits all' else 'the check answered 7, state 0'), 0

    def run(s, p, m, out, algo, ws, w, x, d0, ws0):
        w, x, d, ws1 = w.copy(), x.copy(), d0.copy(), ws0.copy()
        if s.fault == 'launch':
            return 7, (w, x, d, ws1)
        n, k, each = p.n, p.k, 4 if out == 'f32' else 2
        rows = d[:m * p.ldd * each].reshape(m, p.ldd * each)
        for i in range(p.count):
            at = i if s.fault != 'swapped matrices' else (i ^ 1) % p.count
            a = real(np.ascontiguousarray(p.a(w, at)).reshape(-1), 'bf16').reshape(n, k).copy()
            b = real(np.ascontiguousarray(x[:, i * p.sb:i * p.sb + k]).reshape(-1), 'bf16').reshape(m, k)
            if s.fault == 'lost term' and i == p.count - 1:
                a[n // 2, k // 2] = 0
            y = (b.astype(np.float32) @ a.astype(np.float32).T)
            if s.fault == 'swapped rows' and m > 1:
                y[[0, 1]] = y[[1, 0]]
            rows[:, i * p.sd * each:(i * p.sd + n) * each] = (y if out == 'f32' else bf16(y)).view(np.uint8).reshape(m, n * each)
        size = m * p.ldd * each
        if s.fault == 'short':
            d[size - 4:size] = d0[size - 4:size]
        if s.fault == 'long':
            d[size] ^= 1
        if s.fault == 'workspace':
            ws1[ws] ^= 1
        if s.fault == 'input':
            x[0, 0] ^= 1
        return 0, (w, x, d, ws1)


MLA = {'dsv2_mla_uk': Batch(512, 128, 'n', 512, 131072, 3072, 192, 8192, 512, 16), 'dsv2_mla_uv': Batch(128, 512, 't', 512, 131072, 8192, 512, 2048, 128, 16)}


def dry(folder):
    import tempfile, contextlib, io
    def go(name, p, out, most, like, fault='', tried_to=1 << 40):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            bad = record(Made(folder, like, fault), [(name, p, out, most)], t, tried_to)
            return bad, {os.path.basename(f): open(f).read() for f in glob.glob(t + '/manifests/*')}
    dense = [('dsv2_router', Batch(64, 2048), 'bf16'), ('q36_shared_gate', Batch(1, 2048), 'f32'), ('q36_router', Batch(256, 2048), 'bf16'), ('dsv2_kv_a', Batch(576, 2048), 'bf16')]
    for name, p, out in dense + [(name, p, 'bf16') for name, p in MLA.items()]:
        bad, got = go(name, p, out, 8192, name, tried_to=64)
        want = {f: open(f'{folder}/{f}').read() for f in got}
        assert not bad and len(got) == 14 and got == want, (name, bad, [(got[f], want[f]) for f in got if got[f] != want[f]][:1])
        print(f'{name}: 14 manifests, byte for byte the ones on main; every check held up to 64 rows')
    bad, got = go('dsv2_router_f32', Batch(64, 2048), 'f32', 8192, 'dsv2_router')
    assert not bad and len(got) == 14, bad
    print('dsv2_router_f32: 14 manifests, every check held')
    bad, got = go('dsv2_kv_a', Batch(576, 2048), 'bf16', [2048, 3072, 4096], 'dsv2_kv_a')
    assert not bad and sorted(got) == ['lt_dsv2_kv_a_m3072_5cd9d979.manifest', 'lt_dsv2_kv_a_m4096_5cd9d979.manifest'] and 'rows 3072 4096\n' in got['lt_dsv2_kv_a_m4096_5cd9d979.manifest'], (bad, list(got))
    print('named edges: two classes, tried at their ends in pieces of', ROWS, 'rows')
    faults = (('lost term', 'times the bound'), ('swapped rows', 'times the bound'), ('short', 'fills differ'), ('long', 'beside the result'), ('workspace', 'beside the result'),
              ('input', 'input was changed'), ('launch', 'answered 7'), ('in place', 'summed in place'), ('none', 'none offered'), ('admits all', 'word was not refused'))
    for fault, said in faults:
        for out in ('f32', 'bf16'):
            bad, _ = go('p', Batch(64, 2048), out, 16, 'dsv2_router', fault)
            assert any(said in b for b in bad), (fault, out, bad)
    for name, p in MLA.items():
        for fault, said in faults + (('swapped matrices', 'times the bound'),):
            bad, _ = go('p', p, 'bf16', 16, name, fault)
            assert any(said in b for b in bad), (fault, name, bad)
    for fault in ('first refused', 'bottom'):
        bad, got = go('p', Batch(64, 2048), 'f32', 16, 'dsv2_router', fault)
        assert not bad and len(got) == 5, (fault, bad)
    print('10 planted faults seen in both formats, 11 in both batched products; a refused first candidate and a candidate from the bottom are taken as they should'); return 0


def asked(line):
    """A line of PRODUCTS: `name n k result most`, or as in products.txt `dense name n k result most` or `batched name ta n k lda sa ldb sb ldd sd count result most`. `most` may be a list of edges with commas."""
    w = line.split()
    most = [int(x) for x in w[-1].split(',')] if ',' in w[-1] else int(w[-1])
    if w[0] == 'batched':
        return w[1], Batch(int(w[3]), int(w[4]), w[2], *map(int, w[5:12])), w[12], most
    w = w[1:] if w[0] == 'dense' else w
    return w[0], Batch(int(w[1]), int(w[2])), w[3], most


if __name__ == '__main__':
    if sys.argv[1] == '--dry':
        sys.exit(dry(sys.argv[2]))
    rows = [l for l in open(sys.argv[2]) if l.strip() and not l.startswith('#')]
    sys.exit(bool(record(Live(sys.argv[1]), [asked(l) for l in rows], sys.argv[3])))
