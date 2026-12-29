"""Remember searches that were already done.

The list of candidate loop bodies depends only on which named pieces exist. This engine stores the list for
each such set, so going back to an earlier set costs nothing, and a task never looks at the same candidate twice.
Work is counted as candidates built plus candidates compared. Running the file checks the stored lists
against a fresh search.
"""
import lists as L
import task_fold as TF

ELS = tuple(sorted({e for xs in L.EX for e in xs}))   # every element a probe fold can see


def _evl(t, a, e, lv):
    """evb with ('lib', k) resolved by per-configuration lookup instead of re-expanding
    the fragment tree (sound because every minted fragment is e-only; asserted at build).
    Same fix-class as composed fingerprints: the naive re-expansion made probe scans pay
    the EXPANDED tree size per element per candidate."""
    h = t[0]
    if h == 'a': return a
    if h == 'e': return e
    if h == 'c': return t[1]
    if h == 'lib': return lv[t[1]][e]
    x, y = _evl(t[1], a, e, lv), _evl(t[2], a, e, lv)
    return x + y if h == '+' else x - y if h == '-' else x * y


class Engine:
    def __init__(self, lib, budget):
        self.lib = lib                    # the run's LIVE library dict (mutated by the caller)
        self.budget = budget
        self.cache = {}                   # frozenset(lib) -> [seq, cursors]
        self.builds = 0

    def _fp(self, t):
        return tuple(TF.evb(t, a, e, self.lib) for a, e in TF.AE_SMP)

    def _build(self):
        # fingerprints are COMPOSED from the parents' cached vectors (elementwise op), never
        # recomputed from the tree -- semantically identical, ~two orders of magnitude faster
        # (the naive recursive evaluator re-expanded library fragments per sample per
        # candidate; that artifact alone once masqueraded as an expressiveness wall)
        self.builds += 1
        best, banks, seq = {}, {1: []}, []
        for t in [('a',), ('e',), ('c', 0), ('c', 1)] + [('lib', k) for k in self.lib]:
            TF.WORK[0] += 1
            fpv = self._fp(t)
            if fpv not in best:
                best[fpv] = t
                banks[1].append((t, fpv))
                seq.append(t)
        for s in range(2, self.budget + 1):
            banks[s] = []
            for sa in range(1, s - 1):
                for x, xv in banks.get(sa, []):
                    for y, yv in banks.get(s - 1 - sa, []):
                        for op in TF.OPS:
                            TF.WORK[0] += 1
                            if op == '+':
                                fpv = tuple(p + q for p, q in zip(xv, yv))
                            elif op == '-':
                                fpv = tuple(p - q for p, q in zip(xv, yv))
                            else:
                                fpv = tuple(p * q for p, q in zip(xv, yv))
                            if fpv not in best:
                                t = (op, x, y)
                                best[fpv] = t
                                banks[s].append((t, fpv))
                                seq.append(t)
        lv = {}

        def ev(t, e):
            h = t[0]
            if h == 'e': return e
            if h == 'c': return t[1]
            if h == 'lib':
                d = lv.setdefault(t[1], {})
                if e not in d:
                    d[e] = ev(self.lib[t[1]], e)
                return d[e]
            x, y = ev(t[1], e), ev(t[2], e)
            return x + y if h == '+' else x - y if h == '-' else x * y

        for k, frag in self.lib.items():
            assert TF.e_only(frag), f"non-e-only lib fragment {k}"
            for e in ELS:
                ev(('lib', k), e)
        return [seq, {}, banks, lv]

    def banks(self):
        """per-size banks (trees only) for the CURRENT configuration (built if needed)."""
        key = frozenset(self.lib)
        entry = self.cache.get(key)
        if entry is None:
            entry = self.cache[key] = self._build()
        return {s: [t for t, _ in b] for s, b in entry[2].items()}

    def probe(self, tid, tgt):
        """scan bodies this task has not seen in the CURRENT library configuration; return a
        verified (body, init) or None."""
        key = frozenset(self.lib)
        entry = self.cache.get(key)
        if entry is None:
            entry = self.cache[key] = self._build()
        seq, cursors, lv = entry[0], entry[1], entry[3]
        for idx in range(cursors.get(tid, 0), len(seq)):
            body = seq[idx]
            TF.WORK[0] += 1
            for init in (0, 1):
                ok = True
                for xs, t in zip(L.EX, tgt):
                    acc = init
                    for e in xs:
                        acc = _evl(body, acc, e, lv)
                    if acc != t:
                        ok = False
                        break
                if ok:
                    cursors[tid] = idx + 1
                    return body, init
        cursors[tid] = len(seq)
        return None


if __name__ == '__main__':
    import task_tenure as TT
    print("inc_engine self-test: config-cached banks == fresh enumeration; cache economics\n")

    def fps_of(bodies, lib):
        return {tuple(TF.evb(t, a, e, lib) for a, e in TF.AE_SMP) for t in bodies}

    for budget in (TF.BASE, TF.MAXB):
        lib = {}
        eng = Engine(lib, budget)
        steps = [('mint', 'g0', ('*', ('e',), ('*', ('e',), ('e',)))),
                 ('mint', 'g1', ('+', ('e',), ('*', ('e',), ('e',)))),
                 ('prune', 'g1', None),
                 ('recall', 'g1', ('+', ('e',), ('*', ('e',), ('e',)))),   # ping-pong back
                 ('mint', 'g2', ('+', ('c', 1), ('+', ('e',), ('e',))))]
        tgt0 = [sum(z ** 3 for z in xs) for xs in L.EX]
        for kind, name, frag in steps:
            if kind in ('mint', 'recall'):
                lib[name] = frag
            else:
                del lib[name]
            TF.WORK[0] = 0
            b0 = eng.builds
            got = eng.probe(0, tgt0)
            w = TF.WORK[0]
            key = frozenset(lib)
            assert fps_of(eng.cache[key][0], lib) == fps_of(TF.enum_bodies(lib, budget), lib), \
                "cached bank diverged from fresh enumeration"
            built = eng.builds - b0
            print(f"  budget {budget} {kind:6s} {name}: bank == fresh EXACT; "
                  f"{'BUILT' if built else 'cache hit'}; probe work {w:,}; "
                  f"z^3 {'solved' if got else 'not solved'}")
        # ping-pong economics: the recall step must be a cache hit with tiny work
        print()

    # operational agreement with the naive enumerator across the real stream
    lib = {'g0': ('*', ('e',), ('*', ('e',), ('e',)))}
    eng = Engine(lib, TF.MAXB)
    dis = 0
    for tid, (name, fn) in enumerate(TT.STREAM):
        tgt = [fn(list(xs)) for xs in L.EX]
        got = eng.probe(tid, tgt) is not None
        naive = any(all(TF.fold(b, init, list(xs), lib) == t for xs, t in zip(L.EX, tgt))
                    for init in (0, 1) for b in TF.enum_bodies(lib, TF.MAXB))
        dis += (got != naive)
    print(f"  stream solve-agreement vs naive enumerator: {len(TT.STREAM) - dis}/{len(TT.STREAM)}")
    assert dis == 0
    print("\n  self-test PASSED")
