"""Loops with a second variable.

Some tasks, such as an alternating sum or counting records, are out of reach with one accumulator. This
file adds a second accumulator, and separately the operations max and greater-than, and tries all four
combinations on the same eight tasks. Solutions are also tried on 40 random lists that the search did not see.
"""
import random
import time

import lists as L
import folds as F

BASE_OPS = ('+', '-', '*')
EXT_OPS = ('+', '-', '*', 'max', 'gt')
SINGLE_SZ, MAIN_SZ, AUX_SZ = 7, 5, 3
PAIR_LEAVES = (('a',), ('e',), ('b',), ('c', 0), ('c', 1))
TRI = [(0, 0, 0), (1, 2, 1), (2, 1, 3), (3, 2, 1), (1, 1, 2), (0, 3, 5),
       (2, 0, 2), (4, 1, 0), (1, 3, 4), (5, 2, 3), (7, 3, 2), (2, 5, 6)]   # (a, e, b) probes
OUTS = (('a',), ('b',), ('+', ('a',), ('b',)), ('-', ('a',), ('b',)), ('*', ('a',), ('b',)))


def alt_sum(l):
    s, sg = 0, 1
    for z in l:
        s, sg = s + sg * z, -sg
    return s


def idx_weighted_sum(l):
    return sum((i + 1) * z for i, z in enumerate(l))


def sum_prefix_sums(l):
    t = p = 0
    for z in l:
        p += z
        t += p
    return t


def sum_running_max(l):
    m = s = 0
    for z in l:
        m = max(m, z)
        s += m
    return s


def count_records(l):
    c = m = 0
    for z in l:
        if z > m:
            c, m = c + 1, z
    return c


SUITE = [
    ('sum minus length',    lambda l: sum(l) - len(l)),
    ('max of list',         lambda l: max(l) if l else 0),
    ('alternating sum',     alt_sum),
    ('index-weighted sum',  idx_weighted_sum),
    ('sum of prefix sums',  sum_prefix_sums),
    ('sum times length',    lambda l: sum(l) * len(l)),
    ('sum of running max',  sum_running_max),
    ('count of records',    count_records),
]


def as_b(t):
    """rename the aux body's accumulator leaf 'a' to 'b' for display."""
    if t[0] == 'a': return ('b',)
    if t[0] in ('e', 'c'): return t
    return (t[0], as_b(t[1]), as_b(t[2]))


def aux_chains(ops):
    """self-contained second-accumulator chains b' = aux(b, e), deduped by their value
    TRACE on the spec lists. traces[li][t] = b before consuming element t; [-1] = final b."""
    seen, out = set(), []
    for body in F.enumerate_bodies(AUX_SZ, ops=ops):
        for init in (0, 1):
            traces = []
            for xs in L.EX:
                b, tr = init, [init]
                for e in xs:
                    b = F.evb(body, b, e)
                    tr.append(b)
                traces.append(tuple(tr))
            key = tuple(traces)
            if key not in seen:
                seen.add(key)
                out.append((body, init, traces))
    return out


def solve_single(tfn, bodies):
    body, init = F.solve(tfn, bodies)
    return ('single', body, init) if body is not None else None


def solve_pair(tfn, mains, auxes):
    tgt = [tfn(list(xs)) for xs in L.EX]
    for aux_body, ib, traces in auxes:
        for ia in (0, 1):
            for main in mains:
                alive = list(range(len(OUTS)))
                for li, xs in enumerate(L.EX):
                    a, tr = ia, traces[li]
                    for t, e in enumerate(xs):
                        a = F.evb(main, a, e, tr[t])
                    bf = tr[-1]
                    alive = [oi for oi in alive if F.evb(OUTS[oi], a, 0, bf) == tgt[li]]
                    if not alive:
                        break
                if alive:
                    return ('pair', main, ia, aux_body, ib, OUTS[alive[0]])
    return None


def run_prog(prog, xs):
    if prog[0] == 'single':
        _, body, init = prog
        return F.fold(body, init, list(xs))
    _, main, ia, aux, ib, out = prog
    a, b = ia, ib
    for e in xs:
        a, b = F.evb(main, a, e, b), F.evb(aux, b, e)
    return F.evb(out, a, 0, b)


def heldout(prog, tfn, n=40):
    """generalization beyond the spec lists: random lists incl. lengths 0..6, values 0..5."""
    rng = random.Random(0)
    ok = 0
    for _ in range(n):
        xs = [rng.randint(0, 5) for _ in range(rng.randint(0, 6))]
        if run_prog(prog, xs) == tfn(list(xs)):
            ok += 1
    return ok, n


def show_prog(prog):
    if prog[0] == 'single':
        _, body, init = prog
        return f"fold(a <- {F.show(body)}, a0={init})"
    _, main, ia, aux, ib, out = prog
    return (f"fold2(a <- {F.show(main)}, a0={ia};  b <- {F.show(as_b(aux))}, b0={ib};  "
            f"out={F.show(out)})")


if __name__ == '__main__':
    print("noesis -- pair-fold (second accumulator), 2x2 ablation: structure x op-set\n")
    ARMS = [('single+base', False, BASE_OPS), ('single+ext', False, EXT_OPS),
            ('pair+base', True, BASE_OPS), ('pair+ext', True, EXT_OPS)]
    results, infos = {}, {}
    for arm, is_pair, ops in ARMS:
        t0 = time.time()
        if not is_pair:
            bodies = F.enumerate_bodies(SINGLE_SZ, ops=ops)
            space = f"{len(bodies)} bodies<=size {SINGLE_SZ}"
            solved = {name: solve_single(fn, bodies) for name, fn in SUITE}
        else:
            mains = F.enumerate_bodies(MAIN_SZ, leaves=PAIR_LEAVES, samples=TRI, ops=ops)
            auxes = aux_chains(ops)
            space = (f"{len(mains)} mains<=size {MAIN_SZ} x {len(auxes)} aux-chains<=size "
                     f"{AUX_SZ} x {len(OUTS)} outs")
            solved = {name: solve_pair(fn, mains, auxes) for name, fn in SUITE}
        results[arm] = solved
        infos[arm] = (space, time.time() - t0)
        print(f"  arm {arm:12s}: search space {space}  ({infos[arm][1]:.1f}s)")

    print(f"\n  {'task':22s}" + "".join(f"{arm:>14s}" for arm, _, _ in ARMS))
    for name, fn in SUITE:
        row = ""
        for arm, _, _ in ARMS:
            p = results[arm][name]
            if p is None:
                row += f"{'.':>14s}"
            else:
                ok, n = heldout(p, fn)
                row += f"{f'S {ok}/{n}':>14s}"
        print(f"  {name:22s}{row}")
    counts = {arm: sum(1 for p in results[arm].values() if p) for arm, _, _ in ARMS}
    print(f"\n  solved: " + "  ".join(f"{arm} {counts[arm]}/{len(SUITE)}" for arm, _, _ in ARMS))

    # harness integrity: op-set and structure monotonicity (supersets must not lose tasks)
    for a_lo, a_hi in (('single+base', 'single+ext'), ('pair+base', 'pair+ext'),
                       ('single+base', 'pair+base'), ('single+ext', 'pair+ext')):
        lost = [n for n in results[a_lo] if results[a_lo][n] and not results[a_hi][n]]
        print(f"  invariant {a_lo} <= {a_hi}: {'OK' if not lost else 'VIOLATED ' + str(lost)}")

    print("\n  programs found by the full arm (pair+ext), interpreter-verified on the spec:")
    for name, fn in SUITE:
        p = results['pair+ext'][name]
        if p:
            ok, n = heldout(p, fn)
            print(f"    {name:22s} {show_prog(p)}   [held-out {ok}/{n}]")
    print("\n  reading: pair+base unlocks what needs a SECOND ACCUMULATOR; +ext unlocks what")
    print("  needs comparison (max/gt). Attribution is per-task, same suite everywhere.")
