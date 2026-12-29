"""A harder playground: small programs over lists of integers.

Programs combine list-to-list steps (add one, double, square, tail, reverse) with list-to-number steps (sum,
length, max, head) and + - *. A program counts as a solution only if it reproduces the target on the
example lists. The bidding from blackboard.py is compared with fixed turns and random order here too.
"""
import random
import statistics
from collections import Counter

EX = [(1, 2, 3), (2, 0, 1), (3,), (4, 2, 1, 1), (1, 1), (0, 2), (2, 3, 0, 1)]   # example lists
INT_UNARY = ('sum', 'len', 'max0', 'head0')      # list -> int
LIST_UNARY = ('tail', 'rev', 'msucc', 'mdbl', 'msq')   # list -> list
INT_BINARY = ('+', '-', '*')                     # int x int -> int


def ev(t, xs, lib):
    h = t[0]
    if h == 'xs': return xs
    if h == 'c': return t[1]
    if h == 'lib': return ev(lib[t[1]], xs, lib)
    if h in INT_BINARY:
        a, b = ev(t[1], xs, lib), ev(t[2], xs, lib)
        return a + b if h == '+' else a - b if h == '-' else a * b
    a = ev(t[1], xs, lib)
    if h == 'sum': return sum(a)
    if h == 'len': return len(a)
    if h == 'max0': return max(a) if a else 0
    if h == 'head0': return a[0] if a else 0
    if h == 'tail': return a[1:]
    if h == 'rev': return a[::-1]
    if h == 'msucc': return tuple(z + 1 for z in a)
    if h == 'mdbl': return tuple(z * 2 for z in a)
    if h == 'msq': return tuple(z * z for z in a)


def typ(t, lib):
    h = t[0]
    if h == 'xs': return 'list'
    if h == 'c': return 'int'
    if h == 'lib': return typ(lib[t[1]], lib)
    if h in INT_BINARY or h in INT_UNARY: return 'int'
    return 'list'                                 # list-unary


def size(t):
    if t[0] in ('xs', 'c', 'lib'): return 1
    return 1 + sum(size(c) for c in t[1:])


def subterms(t, acc=None):
    if acc is None: acc = []
    if t[0] not in ('xs', 'c', 'lib'):
        for c in t[1:]:
            subterms(c, acc)
    acc.append(t)
    return acc


def behavior(t, lib):
    v = [ev(t, xs, lib) for xs in EX]
    return tuple(v) if typ(t, lib) == 'int' else tuple(tuple(x) for x in v)


def enumerate_int(lib, maxs):
    """Typed bottom-up synthesis (observational-equivalence). Returns int-behavior -> term."""
    li = [('c', 0), ('c', 1)] + [('lib', k) for k in lib if typ(('lib', k), lib) == 'int']
    ll = [('xs',)] + [('lib', k) for k in lib if typ(('lib', k), lib) == 'list']
    bi, bl = {}, {}                                # behavior -> smallest term
    Bi, Bl = {1: []}, {1: []}

    def put(t, bank, best):
        b = behavior(t, lib)
        if b not in best or size(t) < size(best[b]):
            best[b] = t
            if size(t) == len_of(t):
                pass
        if b not in best or best[b] is t:
            bank.append(t)

    # simpler seeding
    for t in li:
        b = behavior(t, lib)
        if b not in bi:
            bi[b] = t; Bi[1].append(t)
    for t in ll:
        b = behavior(t, lib)
        if b not in bl:
            bl[b] = t; Bl[1].append(t)

    def add(t, best, bank):
        b = behavior(t, lib)
        if b not in best:
            best[b] = t; bank.append(t)

    for s in range(2, maxs + 1):
        Bi[s], Bl[s] = [], []
        for a in Bl.get(s - 1, []):
            for op in INT_UNARY:
                add((op, a), bi, Bi[s])
            for op in LIST_UNARY:
                add((op, a), bl, Bl[s])
        for sa in range(1, s - 1):
            sb = s - 1 - sa
            for a in Bi.get(sa, []):
                for b2 in Bi.get(sb, []):
                    for op in INT_BINARY:
                        add((op, a, b2), bi, Bi[s])
    return bi


def len_of(t):    # placeholder to satisfy the unused helper above
    return size(t)


TASKS = {
    'sum': lambda l: sum(l), 'len': lambda l: len(l),
    'head0': lambda l: l[0] if l else 0, 'max0': lambda l: max(l) if l else 0,
    'sumSq': lambda l: sum(z * z for z in l), 'maxSq': lambda l: max((z * z for z in l), default=0),
    'sumDbl': lambda l: sum(2 * z for z in l), 'sumSucc': lambda l: sum(z + 1 for z in l),
    'sumTail': lambda l: sum(l[1:]),
    'sumSqSucc': lambda l: sum((z + 1) ** 2 for z in l),
    'maxSqSucc': lambda l: max(((z + 1) ** 2 for z in l), default=0),
    'sumSqTail': lambda l: sum(z * z for z in l[1:]),
    'maxSqTail': lambda l: max((z * z for z in l[1:]), default=0),
    'sumSqDbl': lambda l: sum((2 * z) ** 2 for z in l),
    'maxSqDbl': lambda l: max(((2 * z) ** 2 for z in l), default=0),
    'sumRevSq': lambda l: sum(z * z for z in l[::-1]),
}
B = 3               # base solve budget (deep compositions exceed it -> need learned concepts)


def competence(lib):
    best = enumerate_int(lib, B)
    return sum(1 for fn in TASKS.values() if tuple(fn(list(xs)) for xs in EX) in best)


def nontrivial(t):
    return [s for s in subterms(t) if s[0] not in ('xs', 'c') and size(s) >= 2]


def best_abstraction(acc):
    freq = Counter(s for t in acc.values() for s in nontrivial(t))
    best, bg = None, 0
    for s, n in freq.items():
        if n >= 2 and n * (size(s) - 1) > bg:
            bg, best = n * (size(s) - 1), s
    return best, bg


def rewrite(t, c, name):
    if t == c: return ('lib', name)
    if t[0] in ('xs', 'c', 'lib'): return t
    return (t[0],) + tuple(rewrite(x, c, name) for x in t[1:])


def sample_goal(sz, lib, rng):
    """sample a random INT-typed term of size sz (its behavior = a self-set goal)."""
    li = [('c', 0), ('c', 1)] + [('lib', k) for k in lib if typ(('lib', k), lib) == 'int']

    def s_list(n):
        if n <= 1:
            return ('xs',)
        return (rng.choice(LIST_UNARY), s_list(n - 1))

    def s_int(n):
        if n <= 1:
            return rng.choice(li)
        if rng.random() < 0.6:                     # reducer over a list
            return (rng.choice(INT_UNARY), s_list(n - 1))
        sa = rng.choice(range(1, n - 1, 2)) if n >= 3 else 1
        return (rng.choice(INT_BINARY), s_int(sa), s_int(n - 1 - sa))
    return s_int(sz)


def run(mode, seed, budget=18, K=3, w=(1.0, 1.0, 1.0), lib0=None, return_lib=False):
    """w = per-compartment bid gains (curiosity, consolidator, compressor) -- the editable
    control policy self_tuning_brain.py changes. The default is (1,1,1).
    lib0 = starting concepts (semantic memory persisting / migrating across a population);
    return_lib -> also return the learned library (for lemma exchange)."""
    rng = random.Random(seed)
    lib, acc, pool = (dict(lib0) if lib0 else {}), {}, Counter()

    def curiosity():
        cands = {}
        for _ in range(250):
            t = sample_goal(rng.choice([4, 5, 6]), lib, rng)
            if size(t) > B:
                cands.setdefault(behavior(t, lib), t)
        cl = list(cands.values())
        if not cl:
            return
        batch = Counter(st for t in cl for st in nontrivial(t))
        chosen = sorted(cl, key=lambda t: -sum(pool[st] + batch[st] for st in nontrivial(t)))[:K]
        for term in chosen:
            acc[len(acc)] = term
            for st in nontrivial(term):
                pool[st] += 1

    def consol():
        nonlocal acc, pool
        res = best_abstraction(acc)
        if res[0] is not None:
            name = f"a{len(lib)}"; lib[name] = res[0]
            acc = {i: rewrite(t, res[0], name) for i, t in acc.items()}
            pool = Counter(st for t in acc.values() for st in nontrivial(t))

    def compressible():
        lb = {behavior(v, lib): k for k, v in lib.items()}
        return sum(size(s) - 1 for t in acc.values() for s in subterms(t)
                   if size(s) >= 3 and s[0] != 'lib' and behavior(s, lib) in lb)

    def compress():
        nonlocal acc, pool
        lb = {behavior(v, lib): k for k, v in lib.items()}

        def rw(t):
            if size(t) >= 3 and t[0] != 'lib' and behavior(t, lib) in lb:
                return ('lib', lb[behavior(t, lib)])
            if t[0] in ('xs', 'c', 'lib'): return t
            return (t[0],) + tuple(rw(x) for x in t[1:])
        acc = {i: rw(t) for i, t in acc.items()}
        pool = Counter(st for t in acc.values() for st in nontrivial(t))

    organs = [('curiosity', lambda: w[0] * 3.0, curiosity),
              ('consol', lambda: w[1] * float(best_abstraction(acc)[1]), consol),
              ('compress', lambda: w[2] * float(compressible()), compress)]

    for step in range(budget):
        if mode == 'fixed':
            organs[step % 3][2]()
        elif mode == 'random':
            rng.choice(organs)[2]()
        else:
            max(((b(), a) for _, b, a in organs), key=lambda x: x[0])[1]()
    return (competence(lib), lib) if return_lib else competence(lib)


if __name__ == '__main__':
    print("noesis -- bidding for the next step, on list programs")
    print(f"  {len(TASKS)} tasks, base budget {B}, base competence (empty lib) = {competence({})}/{len(TASKS)}")
    print(f"  18 activations/lifetime, paired 12 seeds\n")
    SEEDS = 12
    data = {m: [run(m, s) for s in range(SEEDS)] for m in ('auction', 'fixed', 'random')}
    for m in ('auction', 'fixed', 'random'):
        print(f"  {m:8s}: {data[m]}  mean {statistics.mean(data[m]):.2f}")

    def paired(a, b):
        d = [x - y for x, y in zip(data[a], data[b])]
        se = (statistics.pstdev(d) / SEEDS ** 0.5) or 1e-9
        return statistics.mean(d), statistics.mean(d) / se, sum(1 for x in d if x > 0)

    print("\n  --- paired comparison ---")
    for c in ('fixed', 'random'):
        md, z, w = paired('auction', c)
        print(f"  auction - {c:6s}: mean {md:+.2f}  (z {z:+.1f}, auction wins {w}/{SEEDS})")
