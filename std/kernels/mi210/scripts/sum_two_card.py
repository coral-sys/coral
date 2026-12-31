#!/usr/bin/env python3
"""sum_two_card.py: the tuner's file with our sums of two cards in it (sum_two), as the driver uses it, on two MI210s with the real RCCL beside it. (1) Sums of 1, 8, 13 and 128 rows in captured graphs, new numbers at every replay,
bit for bit against RCCL's own sum of the same numbers and card against card; steps that follow at once; numbers that are not finite. (2) What goes to RCCL. (3) An abort while one card's thread stands inside HIP's wait for its stream
and the other card never came. A test, no receipt, no time of a server.

HIPLIB and RCCLLIB name the two libraries, NCCL_TUNER_PLUGIN the built file; the rest of the environment is `rccl_env` of std/backends/hip/src/rccl.rs, with the table BANDS_TREE of std/devices/mi210/src/pins.rs. Two cards of one node.
WIDTH: the numbers of a row, 5,376 without it. EVERY: only the part with every number of rows."""
import ctypes as C, os, sys, threading, time
import numpy as np
P, U, I, Z = C.c_void_p, C.c_uint, C.c_int, C.c_size_t; T0 = time.time(); bad = []
H = C.CDLL(os.environ["HIPLIB"], mode=C.RTLD_GLOBAL); R = C.CDLL(os.environ["RCCLLIB"]); S = C.CDLL(os.environ["NCCL_TUNER_PLUGIN"])
class Id(C.Structure): _fields_ = [("b", C.c_char * 128)]
def die(w): print("FAIL", w, flush=True); os._exit(3)
def ok(r, w):
    if r: die(f"{w}: error {r}")
def wrong(w): bad.append(w); print("WRONG", w, flush=True)
f = lambda n: C.cast(getattr(R, n), P)
inside = {}; ABORT = C.CFUNCTYPE(I, P)
@ABORT
def rccls_abort(c): inside[c] = [time.perf_counter(), None]; x = R.ncclCommAbort(P(c)); inside[c][1] = time.perf_counter(); return x
S.coral_sum_take.argtypes = [P, P, P]; S.coral_sum_take.restype = None; S.coral_sum_take(f("ncclCommInitRank"), C.cast(rccls_abort, P), f("ncclAllReduce"))
S.coral_sum_join.argtypes = [C.POINTER(P), I, Id, I]; S.coral_sum_abort.argtypes = [P]; S.coral_sum_reduce.argtypes = [P, P, Z, I, I, P, P]
KEEP_TEMPLATE = False; W, SUMS = int(os.environ.get("WIDTH", "5376")), 62; ROWS = 1376256 // (W * 2); SIZES = (1, 8, 13, ROWS); MOST = max(SUMS, (ROWS + 1) // 2 + 1) * ROWS * W * 2
gate = threading.Barrier(2)
def both(work):
    """work(rank) on a thread a card"""
    out = [None, None]
    def go(r):
        try: ok(H.hipSetDevice(r), "device"); out[r] = work(r)
        except threading.BrokenBarrierError: pass
        except Exception as e: print("FAIL", repr(e), flush=True); os._exit(3)
    t = [threading.Thread(target=go, args=(r,)) for r in (0, 1)]; [x.start() for x in t]; [x.join() for x in t]; return out
class Card: pass
D = [Card(), Card()]
def join(ident):
    def one(r):
        c = P(); ok(S.coral_sum_join(C.byref(c), 2, ident, r), "join"); return c.value
    return both(one)
def new_id(): i = Id(); ok(R.ncclGetUniqueId(C.byref(i)), "id"); return i
comm = join(new_id())
def memory(r):
    d = D[r]; d.s = P(); ok(H.hipStreamCreate(C.byref(d.s)), "stream")
    for n in ("part", "ours", "theirs"): p = P(); ok(H.hipMalloc(C.byref(p), Z(MOST)), "malloc"); setattr(d, n, p.value)
both(memory)
def up(r, p, a): ok(H.hipMemcpyWithStream(P(p), a.ctypes.data_as(P), Z(a.nbytes), 1, D[r].s), "up")
def down(r, p, n): a = np.empty(n, np.uint16); ok(H.hipMemcpyWithStream(a.ctypes.data_as(P), P(p), Z(a.nbytes), 2, D[r].s), "down"); return a
def reduce(r, a, b, n, c=None): return S.coral_sum_reduce(P(a), P(b), Z(n), 9, 0, P((c or comm)[r]), D[r].s)
def graph(r, calls):
    s, t, e = D[r].s, P(), P(); ok(H.hipStreamBeginCapture(s, 1), "begin")
    for x in calls: ok(x(), "a sum in a graph")
    ok(H.hipStreamEndCapture(s, C.byref(t)), "end"); ok(H.hipGraphInstantiate(C.byref(e), t, None, None, Z(0)), "instantiate"); KEEP_TEMPLATE or ok(H.hipGraphDestroy(t), "destroy the template"); return e
def play(r, e): ok(H.hipGraphLaunch(e, D[r].s), "replay")
def wait(r): ok(H.hipStreamSynchronize(D[r].s), "wait")
def numbers(seed, r, n):
    g = np.random.default_rng([seed, r]); x = (g.standard_normal(n, np.float32) * np.exp2(g.integers(-20, 20, n)).astype(np.float32)).view(np.uint32)
    return (x >> 16).astype(np.uint16)
def test(rows, times=20):
    n = rows * W; res = [None, None]; count = [0]
    def one(r):
        d = D[r]
        # A third of the sums stand in place, as a plan has them.
        e = graph(r, [lambda k=k: reduce(r, (d.ours if k % 3 == 2 else d.part) + k * n * 2, d.ours + k * n * 2, n) for k in range(SUMS)])
        if S.coral_sum_by_library(): wrong(f"{rows} rows: RCCL made a sum of the graph")
        for t in range(times):
            a = numbers(rows * 1000 + t, r, n * SUMS)
            if t == times - 1:  # not finite: a NaN in one part, infinities, and infinity minus infinity
                a[0::97] = 0x7F80; a[1::97] = 0x7F80 if r else 0xFF80; a[2::97] = 0x7FC0 if r else 0x3F80; a[3::97] = 0xFF80 if r else 0x4000
            up(r, d.part, a); up(r, d.ours, a); up(r, d.theirs, a); steps = 3 if t % 4 == 3 and t != times - 1 else 1
            gate.wait(); time.sleep((r * 7 + t * 3) % 5 * 2e-4)
            for _ in range(steps): play(r, e)   # those in place add again each time; the others say the same
            wait(r)
            for i in range(steps): ok(reduce(r, d.theirs, d.theirs, n * SUMS), "RCCL's")
            if not S.coral_sum_by_library(): wrong("a sum outside a graph was not RCCL's")
            wait(r); x, y = down(r, d.ours, n * SUMS), down(r, d.theirs, n * SUMS)
            if steps > 1:
                once = [np.arange(k * n, (k + 1) * n) for k in range(SUMS) if k % 3 != 2]; keep = np.setdiff1d(np.arange(n * SUMS), np.concatenate(once)); x, y = x[keep], y[keep]
            nan = lambda v: (v & 0x7FFF) > 0x7F80
            res[r] = x; gate.wait()
            if r == 0:
                if not np.array_equal(res[0], res[1]): wrong(f"{rows} rows, replay {t}: the cards differ in {int((res[0] != res[1]).sum())} numbers")
            m = int(((x != y) & ~(nan(x) & nan(y))).sum())
            if m: wrong(f"{rows} rows, replay {t}, card {r}: {m} of {x.size} numbers are not RCCL's")
            if t == times - 1 and r == 0: print(f"{rows:4} rows, not finite: {int(nan(y).sum())} NaN, {int(((y & 0x7FFF) == 0x7F80).sum())} infinities; NaN with other bits than RCCL's: {int((nan(x) & nan(y) & (x != y)).sum())}")
            count[0] += r == 0
            gate.wait()
        return e
    es = both(one); print(f"{rows:4} rows: {SUMS} sums a graph, {count[0]} rounds of new numbers, every fourth of three steps at once: {'right' if not bad else 'WRONG'}", flush=True); return es
def every(rounds=5):
    """a sum of every number of rows in one graph, 1 to ROWS, bit for bit against RCCL's"""
    at = [k * (k - 1) // 2 * W for k in range(1, ROWS + 2)]; n = at[-1]
    def one(r):
        d = D[r]; e = graph(r, [lambda k=k: reduce(r, d.part + at[k - 1] * 2, d.ours + at[k - 1] * 2, k * W) for k in range(1, ROWS + 1)])
        if S.coral_sum_by_library(): wrong("RCCL made the last sum of the graph")
        for t in range(rounds):
            a = numbers(9000 + t, r, n); up(r, d.part, a); up(r, d.theirs, a); gate.wait(); play(r, e); wait(r)
            ok(reduce(r, d.theirs, d.theirs, n), "RCCL's"); wait(r); x, y = down(r, d.ours, n), down(r, d.theirs, n)
            m = [k for k in range(1, ROWS + 1) if not np.array_equal(x[at[k - 1]:at[k]], y[at[k - 1]:at[k]])]
            if m: wrong(f"every size, round {t}, card {r}: not RCCL's at {m[:20]} rows")
            gate.wait()
    both(one); print(f"every number of rows from 1 to {ROWS} of {W}, {rounds} rounds of new numbers:", "WRONG" if bad else "right", flush=True)
every()
if os.environ.get("EVERY"): print("RESULT:", "WRONG " + "; ".join(bad) if bad else "right", f"{time.time() - T0:.0f} s", flush=True); os._exit(bool(bad))
last = [test(rows, 5) for rows in SIZES]  # the many rounds: run1.log and run2.log
def large(r):
    n = (ROWS + 1) * W; e = graph(r, [lambda: reduce(r, D[r].part, D[r].part, n)])
    if not S.coral_sum_by_library(): wrong("a row more was not RCCL's")
    gate.wait(); play(r, e); wait(r); ok(H.hipGraphExecDestroy(e), "destroy"); return "ended"
print(ROWS + 1, "rows of", W, "go to RCCL:", both(large))
def odd(r):
    s, t = D[r].s, P(); ok(H.hipStreamBeginCapture(s, 1), "begin"); x = reduce(r, D[r].part + 2, D[r].part, W); H.hipStreamEndCapture(s, C.byref(t)); t.value and H.hipGraphDestroy(t); return x
o = both(odd); print("in a graph, off 16 bytes:", o, "(3 = refused)"); o == [3, 3] or wrong("memory off 16 bytes")
# The control: RCCL's own sum in a graph that still lives, nothing of ours in it and no card that waits. Does RCCL's abort come back before the graph is destroyed, and what if only the template still lives?
def control(name, keep):
    global KEEP_TEMPLATE
    KEEP_TEMPLATE = keep; ours = join(new_id()); n = (ROWS + 1) * W
    def lib(r): e = graph(r, [lambda: reduce(r, D[r].part, D[r].part, n, ours)]); gate.wait(); play(r, e); wait(r); return e
    es = both(lib); back = [None, None]
    if keep: both(lambda r: ok(H.hipGraphExecDestroy(es[r]), "destroy"))
    def end2(r): back[r] = S.coral_sum_abort(P(ours[r]))
    ts = [threading.Thread(target=end2, args=(r,), daemon=True) for r in (0, 1)]; [x.start() for x in ts]; [x.join(3) for x in ts]; before = list(back)
    if not keep: both(lambda r: ok(H.hipGraphExecDestroy(es[r]), "destroy")); [x.join(10) for x in ts]
    KEEP_TEMPLATE = False; print(f"control, RCCL's sum, {name}: aborts back after 3 s {before}, later {back}", flush=True)
control("the graph alone lives", False); control("the template alone lives", True)
# The end: card 1 never comes. Card 0's thread stands in the wait for its stream, as a server's does, while other threads end both ranks.
took = []
for turn in (0, 3):
    ours = comm if turn == 0 else join(new_id()); g = None
    n = SIZES[turn] * W
    def cap(r): return graph(r, [lambda k=k: reduce(r, D[r].part + k * n * 2, D[r].ours + k * n * 2, n, ours) for k in range(SUMS)])
    es = last[0] if turn == 0 else both(cap); ended = [0.0]; begun = threading.Event()
    def stand():
        ok(H.hipSetDevice(0), "device"); [play(0, es[0]) for _ in range(3)]; begun.set(); wait(0); ended[0] = time.perf_counter()
    w = threading.Thread(target=stand); w.start(); begun.wait(20) or die("three replays did not go in"); time.sleep(0.3)
    if ended[0]: wrong("a sum ended without the other card")
    at = time.perf_counter(); rcs = [None, None]
    def end(r): rcs[r] = (S.coral_sum_abort(P(ours[r])), time.perf_counter())
    ts = [threading.Thread(target=end, args=(r,)) for r in (0, 1)]; [x.start() for x in ts]; [x.join(20) for x in ts]; w.join(20)
    if w.is_alive() or any(x.is_alive() for x in ts): die(f"turn {turn}: 20 s after the abort: wait inside {w.is_alive()}, aborts inside {[x.is_alive() for x in ts]}; RCCL's own, by rank: {[('never entered' if c not in inside else 'inside' if inside[c][1] is None else 'left') for c in ours]}")
    if [x[0] for x in rcs] != [0, 0]: wrong(f"aborts gave {rcs}")
    took.append((round((ended[0] - at) * 1e3, 2), round((max(x[1] for x in rcs) - at) * 1e3, 1)))
print("aborts, three graphs of", SUMS, "sums queued, 1 and the most rows: ms to the end of the wait and of both aborts:", took)
print("RESULT:", "WRONG " + "; ".join(bad) if bad else "right", f"{time.time() - T0:.0f} s", flush=True); os._exit(bool(bad))
