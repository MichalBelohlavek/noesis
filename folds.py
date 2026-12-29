"""Search for the body of a loop.

A program is fold(body, init): start from init and update an accumulator once per list element. The search
finds the body. Sum, length, product and sums of small polynomials all fit this one shape.
"""
import lists as L

SAMPLES = [(0, 0), (1, 2), (2, 1), (3, 2), (1, 1), (0, 3), (2, 0), (4, 1)]   # (acc, elem) probes
OPS = ('+', '-', '*')


def evb(t, a, e, b=0):
    h = t[0]
    if h == 'a': return a
    if h == 'e': return e
    if h == 'b': return b
    if h == 'c': return t[1]
    x, y = evb(t[1], a, e, b), evb(t[2], a, e, b)
    if h == '+': return x + y
    if h == '-': return x - y
    if h == '*': return x * y
    if h == 'max': return x if x >= y else y
    if h == 'gt': return 1 if x > y else 0
    raise ValueError(f"unknown op {h!r}")


def fold(body, init, xs):
    acc = init
    for e in xs:
        acc = evb(body, acc, e)
    return acc


def bsize(t):
    return 1 if t[0] in ('a', 'e', 'b', 'c') else 1 + bsize(t[1]) + bsize(t[2])


LEAVES = (('a',), ('e',), ('c', 0), ('c', 1))


def enumerate_bodies(maxs, leaves=LEAVES, samples=None, ops=OPS):
    """bottom-up synthesis of body expressions, obs-equiv deduped on sample probes.
    samples: (a, e) pairs or (a, e, b) triples; defaults reproduce the original substrate."""
    smp = [s if len(s) == 3 else (s[0], s[1], 0) for s in (samples or SAMPLES)]
    best, banks = {}, {1: []}
    for t in leaves:
        beh = tuple(evb(t, a, e, b) for a, e, b in smp)
        if beh not in best:
            best[beh] = t; banks[1].append(t)
    for s in range(2, maxs + 1):
        banks[s] = []
        for sa in range(1, s - 1):
            sb = s - 1 - sa
            for x in banks.get(sa, []):
                for y in banks.get(sb, []):
                    for op in ops:
                        t = (op, x, y)
                        beh = tuple(evb(t, a, e, b) for a, e, b in smp)
                        if beh not in best:
                            best[beh] = t; banks[s].append(t)
    return list(best.values())


def show(t):
    h = t[0]
    if h in ('a', 'e', 'b'): return h
    if h == 'c': return str(t[1])
    if h in ('max', 'gt'): return f"{h}({show(t[1])},{show(t[2])})"
    return f"({show(t[1])}{h}{show(t[2])})"


def solve(target_fn, bodies):
    """find fold(body, init) reproducing target on the example lists -> a verified program."""
    tgt = [target_fn(list(xs)) for xs in L.EX]
    for init in (0, 1):
        for body in bodies:
            if all(fold(body, init, list(xs)) == t for xs, t in zip(L.EX, tgt)):
                return body, init
    return None, None


if __name__ == '__main__':
    print("noesis -- searching for the body of a loop\n")
    BUDGET = 7
    bodies = enumerate_bodies(BUDGET)
    print(f"  synthesised {len(bodies)} distinct fold-bodies up to size {BUDGET}\n")

    SUITE = {
        'sum':          lambda l: sum(l),
        'length':       lambda l: len(l),
        'product':      lambda l: __import__('math').prod(l) if l else 1,
        'sum of squares': lambda l: sum(z * z for z in l),
        'sum of cubes': lambda l: sum(z ** 3 for z in l),
        'sum of doubles': lambda l: sum(2 * z for z in l),
        'sum of x^2 + x': lambda l: sum(z * z + z for z in l),
        'sum of x^2 - 1': lambda l: sum(z * z - 1 for z in l),
    }
    solved = 0
    for name, fn in SUITE.items():
        body, init = solve(fn, bodies)
        if body is not None:
            solved += 1
            print(f"  '{name:16s}' SOLVED  =  fold(body = a{'' } -> {show(body)},  init = {init})  [verified]")
        else:
            print(f"  '{name:16s}' unsolved within body size {BUDGET}")
    print(f"\n  solved {solved}/{len(SUITE)} list tasks, each as one loop.")
    print("  The search is given example lists and their answers, and nothing else about the task.")
    print("  Each loop it found was run on those examples to check it.")
