#!/usr/bin/env python3
"""copies.py <dir> [<size,size,..> [<gpus>]]: a second judge of GRAPH-2G, not the program's code. Reads both copies of one round a size (alone / graph / moved) and the list of what each byte is; compares
every byte that counts; plants faults into the graph's copy, each of which it must tell by name. Exit 0 only if all sizes are there, equal, the moved pointer is seen and every planted fault is told."""
import collections, glob, os, sys, numpy as np
def load(p): return np.fromfile(p, np.uint8)
def regions(p): return [(int(at), int(n), int(x), k, name if k not in 'KV' else '%s of page %s, layer %s' % (k, page, layer)) for _, x, n, at, k, layer, page, name in (l.split() for l in open(p))]
def unlike(R, a, b):
    out = []
    for at, n, addr, kind, name in R:
        if kind == 'scratch': continue
        d = np.flatnonzero(a[at:at + n] != b[at:at + n])
        if len(d): i = int(d[0]); out.append((name or kind, hex(addr + i), len(d), int(a[at + i]), int(b[at + i])))
    return out
def main():
    D = sys.argv[1]; names = sorted(os.path.basename(p)[:-4] for p in glob.glob(D + '/*.idx')); want = sys.argv[2].split(',') if len(sys.argv) > 2 else []; G = int(sys.argv[3]) if len(sys.argv) > 3 else 1; host = collections.Counter(); moved = collections.Counter(); bad = ['no copies of ' + w for w in [w + x + '.g%d' % g for w in want for x in ('.0', '.1') for g in range(G)] if w not in names]
    for n in names:
        R = regions('%s/%s.idx' % (D, n)); a = load('%s/%s.one.bin' % (D, n)); wa = load('%s/%s.one.words' % (D, n)); f = '%s/%s.graph.bin' % (D, n)
        if not os.path.exists(f): bad.append(n + ': no copy of the graph\'s round'); continue
        b, wb = load(f), load(f[:-4] + '.words'); assert len(a) == len(b) and len(wa) == len(wb); u = unlike(R, a, b); u and bad.append('%s: the graph left other bytes than its launches alone, in %d places, first %s' % (n, len(u), u[:2])); len(wa) and (wa != wb).any() and bad.append(n + ': other words on the host'); by = collections.Counter(); [by.update({r[3]: r[1]}) for r in R]; (by['K'] and by['V'] and by['own']) or bad.append(n + ': no K, V or own storage in the list: %s' % dict(by)); host[n.rsplit('.g', 1)[0]] += bool(by['words']) and len(wa) > 0
        # Every byte of the copy is in one line of the list, but for the fill up to the next 256 between two regions.
        S = sorted((r[0], r[0] + r[1], r[4]) for r in R); at = 0
        for lo, hi, name in S + [(len(a), len(a), 'the end')]:
            if lo != at and lo != -(-at // 256) * 256: bad.append('%s: bytes %d to %d before %s are in no line of the list, or in two' % (n, at, lo, name)); break
            at = hi
        const = [r[4] for r in R if r[3] != 'scratch' and r[1] >= 4096 and (a[r[0]:r[0] + r[1]] == a[r[0]]).all()]; const and print('  one value in every byte (written at all?): %s' % const[:6])
        m = '%s/%s.moved.bin' % (D, n)
        if os.path.exists(m): um = unlike(R, a, load(m)); print('  moved pointer: %d buffers or pages unlike, first %s' % (len(um), um[:1])); moved[n.rsplit('.g', 1)[0]] += len(um)
        else: bad.append(n + ': no copy of the moved pointer')
        seen = tried = 0; rng = np.random.default_rng(len(a)); T = [r for r in R if r[3] != 'scratch' and r[1] > 0]
        for r in [T[0], T[-1]] + [T[i] for i in rng.integers(0, len(T), 6)]:   # one bit in the first, the last and any other byte of a part that counts
            for i in (r[0], r[0] + r[1] - 1, r[0] + int(rng.integers(r[1]))): tried += 1; old = b[i]; b[i] ^= 1; q = unlike([r], a, b); seen += len(q) == len(unlike([r], a, a)) + 1; b[i] = old
        S = [r for r in R if r[3] == 'scratch']; quiet = True
        if S: i = S[0][0]; old = b[i]; b[i] ^= 1; quiet = unlike(R, a, b) == u; b[i] = old
        print('  one bit planted: told %d of %d; in a scratch buffer: %s' % (seen, tried, 'not told, as the rule says' if quiet else 'TOLD')); (seen != tried or not quiet) and bad.append(n + ': planted faults')
    bad += ['%s: words on %d GPUs, not one' % x for x in host.items() if x[1] != 1] + [x + ': the last control is not seen on any GPU' for x in host if not moved[x]]
    print('COPIES: ' + ('NOT CLOSED\n  ' + '\n  '.join(bad) if bad or not names else 'every byte that counts is equal, by a second program')); return bool(bad) or not names
sys.exit(main())
