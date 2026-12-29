"""Split a loop body that is too big, and remember the piece.

If the body is out of reach for the small search budget, look for it with a bigger budget, cut out its largest
piece that uses only the list element, name that piece, and try again. Later tasks can reuse it.
"""
import lists as L

BASE, MAXB = 5, 9
WORK = [0]                       # candidates constructed across enum_bodies calls (search cost)
E_SMP = (0, 1, 2, 3, 4, -1, -2)
AE_SMP = ((0, 0), (1, 2), (2, 1), (3, 2), (1, 1), (0, 3), (2, 0), (4, 1))
OPS = ('+', '-', '*')


def evb(t, a, e, lib):
    h = t[0]
    if h == 'a': return a
    if h == 'e': return e
    if h == 'c': return t[1]
    if h == 'lib': return evb(lib[t[1]], a, e, lib)
    x, y = evb(t[1], a, e, lib), evb(t[2], a, e, lib)
    return x + y if h == '+' else x - y if h == '-' else x * y


def fold(body, init, xs, lib):
    acc = init
    for e in xs:
        acc = evb(body, acc, e, lib)
    return acc


def bsize(t):
    return 1 if t[0] in ('a', 'e', 'c', 'lib') else 1 + bsize(t[1]) + bsize(t[2])


def bsubs(t, acc=None):
    if acc is None: acc = []
    if t[0] not in ('a', 'e', 'c', 'lib'):
        bsubs(t[1], acc); bsubs(t[2], acc)
    acc.append(t)
    return acc


def e_only(t):
    if t[0] == 'a': return False
    if t[0] in ('e', 'c', 'lib'): return True
    return e_only(t[1]) and e_only(t[2])


def enum_bodies(lib, maxs):
    leaves = [('a',), ('e',), ('c', 0), ('c', 1)] + [('lib', k) for k in lib]
    best, banks = {}, {1: []}
    for t in leaves:
        b = tuple(evb(t, a, e, lib) for a, e in AE_SMP)
        if b not in best:
            best[b] = t; banks[1].append(t)
    for s in range(2, maxs + 1):
        banks[s] = []
        for sa in range(1, s - 1):
            for x in banks.get(sa, []):
                for y in banks.get(s - 1 - sa, []):
                    for op in OPS:
                        t = (op, x, y)
                        WORK[0] += 1
                        b = tuple(evb(t, a, e, lib) for a, e in AE_SMP)
                        if b not in best:
                            best[b] = t; banks[s].append(t)
    return list(best.values())


def show(t):
    h = t[0]
    if h in ('a', 'e'): return h
    if h == 'c': return str(t[1])
    if h == 'lib': return t[1]
    return f"({show(t[1])}{h}{show(t[2])})"


def frag_beh(f, lib):
    return tuple(evb(f, 0, e, lib) for e in E_SMP)


MINT_N = [0]                     # monotone name counter: retired names are never reused


def mint(witness_body, lib):
    """learn the largest NEW reusable e-only fragment of a witness body; returns its name."""
    known = {frag_beh(v, lib) for v in lib.values()}
    subs = [s for s in bsubs(witness_body) if e_only(s) and bsize(s) >= 2
            and frag_beh(s, lib) not in known]
    if not subs:
        return None
    frag = max(subs, key=bsize)
    name = f"g{MINT_N[0]}"
    MINT_N[0] += 1
    lib[name] = frag
    return name


def solve(target_fn, lib, log):
    tgt = [target_fn(list(xs)) for xs in L.EX]
    for _ in range(6):
        for budget, wide in ((BASE, False), (MAXB, True)):
            bodies = enum_bodies(lib, budget)
            for init in (0, 1):
                for body in bodies:
                    if all(fold(body, init, list(xs), lib) == t for xs, t in zip(L.EX, tgt)):
                        if not wide:
                            return body, init                    # solved within base budget
                        witness = (body, init); break
                else:
                    continue
                break
            else:
                witness = None
            if wide:
                break
        if witness is None:
            log.append("unsolvable"); return None, None
        wb, _ = witness
        name = mint(wb, lib)
        if name is None:
            log.append("stuck (no new fragment)"); return None, None
        log.append(f"plan: body too big -> learn fragment {name} = {show(lib[name])}")
    return None, None


if __name__ == '__main__':
    print("noesis -- splitting a loop body that is too big\n")
    stream = [
        ('sum of x^2',        lambda l: sum(z ** 2 for z in l)),
        ('sum of x^3',        lambda l: sum(z ** 3 for z in l)),
        ('sum of x^4',        lambda l: sum(z ** 4 for z in l)),
        ('sum of x^2 + x',    lambda l: sum(z ** 2 + z for z in l)),
        ('sum of x^6',        lambda l: sum(z ** 6 for z in l)),
    ]
    lib, decomps = {}, 0
    for name, fn in stream:
        log = []
        body, init = solve(fn, lib, log)
        acq = sum(1 for x in log if x.startswith('plan'))
        decomps += acq
        st = f"SOLVED = fold({show(body)}, {init})" if body else "unsolved"
        print(f"TASK '{name:14s}': {st}   ({acq} skill{'s' if acq != 1 else ''} learned)")
        for x in log:
            print("     " + x)
    print(f"\n  library of learned body-fragments: {[f'{k}={show(v)}' for k, v in lib.items()]}")
    print(f"  total skills learned across the stream: {len(lib)} (reused on later tasks -> {decomps} "
          f"decomposition steps for {len(stream)} general tasks). Every solution interpreter-verified.")
