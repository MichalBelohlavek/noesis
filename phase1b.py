"""Let the program pick its own practice problems.

It samples targets from what it can already build and picks some to work on, either those that share many
building blocks or at random. It is then tested on x^2 to x^9, which it does not see while choosing.
"""
import random
from collections import Counter
import phase1 as p1

p1.INPUTS = list(range(-3, 7))                     # 10 points -> sound to degree 9
B, E, K, ROUNDS = 5, 11, 3, 7
BENCH = {f'x^{k}': (lambda k: lambda x: x ** k)(k) for k in range(2, 10)}   # held-out


def nontrivial_subterms(t):
    return [st for st in p1.subterms(t) if st[0] not in ('x', 'c') and p1.size(st) >= 2]


def competence(lib):
    best = p1.enumerate_terms(lib, B)              # cheap: budget B only
    return sum(1 for fn in BENCH.values() if p1.solve(fn, best) is not None)


def sample_term(sz, leaves, rng):
    if sz <= 1:
        return rng.choice(leaves)
    sa = rng.choice(range(1, sz - 1, 2))           # children sizes are odd (sz is odd)
    return (rng.choice(p1.OPS), sample_term(sa, leaves, rng), sample_term(sz - 1 - sa, leaves, rng))


def sample_candidates(lib, rng, n=400):
    """The seed proposes its own goals: sampled programs just beyond the solve budget."""
    leaves = list(p1.BASE_LEAVES) + [('lib', name) for name in lib]
    goal_sizes = [s for s in range(B + 1, E + 1) if s % 2 == 1]   # odd sizes > B
    out = {}
    for _ in range(n):
        t = sample_term(rng.choice(goal_sizes), leaves, rng)
        if p1.size(t) <= B:
            continue
        out.setdefault(p1.behavior(t, lib), t)     # dedupe by behaviour, keep first
    return list(out.items())


def rewrite(t, c, name):
    if t == c: return ('lib', name)
    if t[0] in ('x', 'c', 'lib'): return t
    return (t[0], rewrite(t[1], c, name), rewrite(t[2], c, name))


def run(select, rounds=ROUNDS, seed=0):
    rng = random.Random(seed)
    lib, pool, acc, hist = {}, Counter(), {}, []
    for r in range(rounds):
        hist.append(competence(lib))
        cands = sample_candidates(lib, rng)
        if not cands:
            continue
        if select == 'lp':
            batch = Counter(st for _, t in cands for st in nontrivial_subterms(t))
            chosen = sorted(cands, key=lambda bt: -sum(pool[st] + batch[st]
                            for st in nontrivial_subterms(bt[1])))[:K]
        else:  # random
            chosen = rng.sample(cands, min(K, len(cands)))
        for beh, term in chosen:
            acc[len(acc)] = term
            for st in nontrivial_subterms(term):
                pool[st] += 1
        res = p1.abstract(lib, acc)                # promote best-compressing subterm
        if res:
            name, c, _ = res
            acc = {i: rewrite(t, c, name) for i, t in acc.items()}
            pool = Counter(st for t in acc.values() for st in nontrivial_subterms(t))
    hist.append(competence(lib))
    return hist, lib


if __name__ == '__main__':
    print("noesis -- picking its own practice problems")
    print(f"  held-out competence = # of {list(BENCH)} solvable within budget {B}")
    print(f"  base competence (empty library): {competence({})}/{len(BENCH)}\n")

    # PAIRED ablation over seeds (goal selection is stochastic -> demand rigor, not one lucky seed)
    import statistics
    SEEDS = 12
    lp_f, rnd_f, diffs = [], [], []
    for s in range(SEEDS):
        lp_h, _ = run('lp', seed=s)
        rnd_h, _ = run('random', seed=s)
        lp_f.append(lp_h[-1]); rnd_f.append(rnd_h[-1]); diffs.append(lp_h[-1] - rnd_h[-1])
    md = statistics.mean(diffs)
    sd = statistics.pstdev(diffs)
    se = sd / (SEEDS ** 0.5)
    wins = sum(1 for d in diffs if d > 0); ties = sum(1 for d in diffs if d == 0)
    print(f"  lp     finals: {lp_f}  mean={statistics.mean(lp_f):.2f}")
    print(f"  random finals: {rnd_f}  mean={statistics.mean(rnd_f):.2f}")
    print(f"  paired diff (lp - random): {diffs}")
    print("\n  --- result (paired, {} seeds) ---".format(SEEDS))
    print(f"  mean paired advantage = {md:+.2f} tasks  (sd {sd:.2f}, se {se:.2f}, ~z {md/se if se else 0:.1f})")
    print(f"  lp wins {wins}/{SEEDS}, ties {ties}  (base competence {competence({})}/{len(BENCH)})")
    verdict = ("picking shared goals scored higher in this run, with a lot of noise between seeds"
               ""
               "" if md > 0 else "no clear difference in this run")
    print(f"  -> {verdict}.")
