"""Let earlier solutions guide the search.

Counts which operations appeared in solved loop bodies and tries likely bodies first instead of short ones
first. Compared with the same search without the counts and with the plain search by size.
"""
import heapq
import math
import time
from collections import defaultdict

import lists as L
import task_fold as TF
import task_tenure as TT

SYMS = ('a', 'e', 'c0', 'c1', 'LIB', '+', '-', '*')
CTXS = ('root',) + tuple((op, i) for op in TF.OPS for i in (0, 1))


def sym_of(t):
    h = t[0]
    if h == 'c':
        return 'c0' if t[1] == 0 else 'c1'
    if h == 'lib':
        return 'LIB'
    return h


def count_tree(t, ctx, counts):
    counts[(ctx, sym_of(t))] += 1.0
    if t[0] in ('+', '-', '*'):
        count_tree(t[1], (t[0], 0), counts)
        count_tree(t[2], (t[0], 1), counts)


def fit(corpus):
    counts = defaultdict(float)
    for t in corpus:
        count_tree(t, 'root', counts)
    model = {}
    for ctx in CTXS:
        tot = sum(counts[(ctx, s)] for s in SYMS) + 0.5 * len(SYMS)
        for s in SYMS:
            model[(ctx, s)] = -math.log2((counts[(ctx, s)] + 0.5) / tot)
    return model


def uniform_model():
    c = -math.log2(1.0 / len(SYMS))
    return {(ctx, s): c for ctx in CTXS for s in SYMS}


def harvest():
    """replay the system's own task streams and collect every solved body (self-history)."""
    streams = [TT.STREAM, [
        ('sum z^2 tf', lambda l: sum(z ** 2 for z in l)),
        ('sum z^3 tf', lambda l: sum(z ** 3 for z in l)),
        ('sum z^4 tf', lambda l: sum(z ** 4 for z in l)),
        ('sum z^2+z tf', lambda l: sum(z ** 2 + z for z in l)),
        ('sum z^6 tf', lambda l: sum(z ** 6 for z in l)),
    ]]
    corpus = []
    for stream in streams:
        lib = {}
        TF.MINT_N[0] = 0
        for name, fn in stream:
            body, init = TF.solve(fn, lib, log=[])
            if body is not None:
                corpus.append((body, tuple(fn(list(xs)) for xs in L.EX)))
    return corpus


def loo(corpus, tgt):
    return [b for b, beh in corpus if beh != tuple(tgt)]


def op_vec(op, xv, yv):
    if op == '+':
        return tuple(a + b for a, b in zip(xv, yv))
    if op == '-':
        return tuple(a - b for a, b in zip(xv, yv))
    return tuple(a * b for a, b in zip(xv, yv))


def leaf_vecs(lib):
    """fingerprint vectors on AE_SMP for every leaf; lib fragments evaluated ONCE."""
    vecs = {}
    for t in [('a',), ('e',), ('c', 0), ('c', 1)] + [('lib', k) for k in lib]:
        vecs[t] = tuple(TF.evb(t, a, e, lib) for a, e in TF.AE_SMP)
    return vecs


def spec_check(t, lib, tgt, ecache):
    for init in (0, 1):
        ok = True
        for xs, tt in zip(L.EX, tgt):
            acc = init
            for e in xs:
                acc = TF.evb(t, acc, e, lib)
            if acc != tt:
                ok = False
                break
        if ok:
            return init
    return None


def guided_probe(model, lib, tgt, cap, ceil=30.0):
    """uniform-cost enumeration under the prior. Fingerprints are COMPOSED (elementwise op of
    the parents' cached vectors, O(samples) per candidate), never recomputed from the tree.
    constructed counts every composition attempted (heap pushes) -- the same unit the
    size-order enumerator charges. Returns (body, init, constructed)."""
    libpen = math.log2(len(lib)) if lib else 0.0
    heap, best, trees, tie, constructed = [], {}, [], 0, 0
    for t, fpv in leaf_vecs(lib).items():
        sym = sym_of(t)
        inner = libpen if sym == 'LIB' else 0.0
        heapq.heappush(heap, (inner, tie, t, sym, fpv))
        tie += 1
        constructed += 1
    while heap:
        if constructed >= cap:
            return None, None, constructed
        inner, _, t, sym, fpv = heapq.heappop(heap)
        if fpv in best:
            continue
        best[fpv] = inner
        init = spec_check(t, lib, tgt, None)
        if init is not None:
            return t, init, constructed
        trees.append((t, sym, inner, fpv))
        for u, usym, uinner, ufpv in trees:
            for op in TF.OPS:
                c0, c1 = model[((op, 0), sym)], model[((op, 1), usym)]
                d0, d1 = model[((op, 0), usym)], model[((op, 1), sym)]
                ni = c0 + inner + c1 + uinner
                if ni <= ceil:
                    constructed += 1
                    heapq.heappush(heap, (ni, tie, (op, t, u), op, op_vec(op, fpv, ufpv)))
                    tie += 1
                ni = d0 + uinner + d1 + inner
                if ni <= ceil:
                    constructed += 1
                    heapq.heappush(heap, (ni, tie, (op, u, t), op, op_vec(op, ufpv, fpv)))
                    tie += 1
    return None, None, constructed


def sized_probe(lib, tgt, cap, maxs=13):
    """size-ordered exhaustive enumeration, same constructed unit, same composed
    fingerprints (wall-clock fairness)."""
    best, banks, constructed = {}, {1: []}, 0
    for t, fpv in leaf_vecs(lib).items():
        constructed += 1
        if fpv not in best:
            best[fpv] = t
            banks[1].append((t, fpv))
            init = spec_check(t, lib, tgt, None)
            if init is not None:
                return t, init, constructed
    for s in range(2, maxs + 1):
        banks[s] = []
        for sa in range(1, s - 1):
            for x, xv in banks.get(sa, []):
                for y, yv in banks.get(s - 1 - sa, []):
                    for op in TF.OPS:
                        if constructed >= cap:
                            return None, None, constructed
                        constructed += 1
                        fpv = op_vec(op, xv, yv)
                        if fpv not in best:
                            t = (op, x, y)
                            best[fpv] = t
                            banks[s].append((t, fpv))
                            init = spec_check(t, lib, tgt, None)
                            if init is not None:
                                return t, init, constructed
    return None, None, constructed


TERMINAL_LIB = {
    'g0': ('-', ('e',), ('*', ('e',), ('e',))),
    'g1': ('+', ('e',), ('*', ('e',), ('e',))),
    'g4': ('+', ('lib', 'g0'), ('*', ('e',), ('lib', 'g1'))),
    'g5': ('+', ('lib', 'g0'), ('*', ('e',), ('lib', 'g4'))),
    'g6': ('*', ('e',), ('-', ('lib', 'g0'), ('lib', 'g1'))),
    'g7': ('+', ('e',), ('-', ('c', 1), ('lib', 'g0'))),
    'g8': ('+', ('e',), ('-', ('c', 1), ('lib', 'g4'))),
}


W1 = {'w1a': (TERMINAL_LIB, lambda l: sum(z ** 6 for z in l), 'z^6 @ 7-skill lib (THE WALL)'),
      'w1b': ({}, lambda l: sum(z ** 4 for z in l), 'z^4 @ empty lib (soft wall)')}


if __name__ == '__main__':
    import sys
    job = sys.argv[1] if len(sys.argv) > 1 else 'w2'
    corpus = harvest()
    CAP = 2_000_000
    if job.startswith('w1'):
        case, arm = job.split(':')
        lib, fn, tag = W1[case]
        tgt = [fn(list(xs)) for xs in L.EX]
        t0 = time.time()
        if arm == 'size':
            body, init, n = sized_probe(lib, tgt, CAP)
        else:
            m = fit(loo(corpus, tgt)) if arm == 'learned' else uniform_model()
            body, init, n = guided_probe(m, lib, tgt, CAP)
        st = (f"FOUND fold({TF.show(body)}, {init}) after {n:,}" if body is not None
              else f"NOT FOUND within {n:,}")
        print(f"  {tag} / {arm}: {st} candidates  ({time.time() - t0:.1f}s; "
              f"corpus {len(corpus)} bodies, LOO)")
    else:
        print("  W2 matched-work solve rate, 19-task stream from scratch (no decompose):")
        for cap in (2_000, 10_000, 50_000):
            row = {}
            for arm in ('learned', 'uniform', 'size'):
                ns = 0
                for name, fn in TT.STREAM:
                    tgt = [fn(list(xs)) for xs in L.EX]
                    if arm == 'size':
                        body, init, n = sized_probe({}, tgt, cap)
                    else:
                        m = fit(loo(corpus, tgt)) if arm == 'learned' else uniform_model()
                        body, init, n = guided_probe(m, {}, tgt, cap)
                    ns += body is not None
                row[arm] = ns
            print(f"    cap {cap:>6,}: learned {row['learned']:2d}/19   "
                  f"uniform {row['uniform']:2d}/19   size-order {row['size']:2d}/19")
        print("  reading: learned-vs-uniform isolates what the SELF-HISTORY contributes;")
        print("  uniform-vs-size isolates the cost-ordered machinery itself.")
