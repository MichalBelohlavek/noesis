"""Who gets to act next? Version one, on formulas.

A few helpers (solve, explore, name a piece) bid for each step, and the highest bid acts. The bid is the
expected number of symbols saved per step. Compared with taking turns and with a random order.
"""
import random
import statistics
from collections import Counter
import phase1 as p1
import phase1b as pb

B = pb.B                       # solve budget (5)


def best_abstraction(acc):
    """Best MDL abstraction available now (subterm, bits-gain) -- Consolidator's bid/act."""
    freq = Counter(s for t in acc.values() for s in pb.nontrivial_subterms(t))
    best, bg = None, 0
    for s, n in freq.items():
        if n >= 2 and n * (p1.size(s) - 1) > bg:
            bg, best = n * (p1.size(s) - 1), s
    return best, bg


def lib_behaviours(lib):
    return {p1.behavior(v, lib): k for k, v in lib.items()}


def compressible(acc, lib):
    """Bits saveable by rewriting acc subterms into an EXISTING concept -- Compressor's bid."""
    lb = lib_behaviours(lib)
    save = 0
    for t in acc.values():
        for s in p1.subterms(t):
            if p1.size(s) >= 3 and s[0] != 'lib' and p1.behavior(s, lib) in lb:
                save += p1.size(s) - 1
    return save


def compress_acc(acc, lib):
    lb = lib_behaviours(lib)

    def rw(t):
        if p1.size(t) >= 3 and t[0] != 'lib' and p1.behavior(t, lib) in lb:
            return ('lib', lb[p1.behavior(t, lib)])
        if t[0] in ('x', 'c', 'lib'):
            return t
        return (t[0], rw(t[1]), rw(t[2]))
    return {i: rw(t) for i, t in acc.items()}


def run(mode, seed, budget=15, K=pb.K):
    """One 'lifetime': `budget` activations under the given control mode."""
    rng = random.Random(seed)
    lib, acc, pool = {}, {}, Counter()

    # ---- the three bidding compartments (Verify is implicit: phase1 only emits verified terms)
    def curiosity_bid():
        return 3.0                                     # gathering baseline (bits it will enable)

    def curiosity_act():
        nonlocal pool
        cands = pb.sample_candidates(lib, rng)
        if not cands:
            return
        batch = Counter(st for _, t in cands for st in pb.nontrivial_subterms(t))
        chosen = sorted(cands, key=lambda bt: -sum(pool[st] + batch[st]
                        for st in pb.nontrivial_subterms(bt[1])))[:K]
        for _, term in chosen:
            acc[len(acc)] = term
            for st in pb.nontrivial_subterms(term):
                pool[st] += 1

    def consol_bid():
        return float(best_abstraction(acc)[1])         # exact MDL bits

    def consol_act():
        nonlocal acc, pool
        res = p1.abstract(lib, acc)
        if res:
            name, c, _ = res
            acc = {i: pb.rewrite(t, c, name) for i, t in acc.items()}
            pool = Counter(st for t in acc.values() for st in pb.nontrivial_subterms(t))

    def compress_bid():
        return float(compressible(acc, lib))

    def compress_act():
        nonlocal acc, pool
        acc = compress_acc(acc, lib)
        pool = Counter(st for t in acc.values() for st in pb.nontrivial_subterms(t))

    organs = [('curiosity', curiosity_bid, curiosity_act),
              ('consol', consol_bid, consol_act),
              ('compress', compress_bid, compress_act)]

    for step in range(budget):
        if mode == 'fixed':
            organs[step % len(organs)][2]()            # round-robin == pipeline
        elif mode == 'random':
            rng.choice(organs)[2]()
        else:                                          # auction: fire argmax marginal-bits bid
            max(((b(), a) for _, b, a in organs), key=lambda x: x[0])[1]()

    comp = pb.competence(lib)
    mdl = sum(p1.size(t) for t in acc.values()) or 1
    return comp, mdl


if __name__ == '__main__':
    print("noesis -- bidding for the next step, on formulas")
    print(f"  held-out competence (of {len(pb.BENCH)}), 15 activations/lifetime, paired 12 seeds\n")

    SEEDS = 12
    data = {m: [] for m in ('auction', 'fixed', 'random')}
    mdls = {m: [] for m in ('auction', 'fixed', 'random')}
    for s in range(SEEDS):
        for m in data:
            c, mdl = run(m, seed=s)
            data[m].append(c); mdls[m].append(mdl)
    for m in ('auction', 'fixed', 'random'):
        print(f"  {m:8s}: competence {data[m]}  mean {statistics.mean(data[m]):.2f}  "
              f"(corpus MDL mean {statistics.mean(mdls[m]):.1f})")

    def paired(a, b):
        d = [x - y for x, y in zip(data[a], data[b])]
        se = (statistics.pstdev(d) / SEEDS ** 0.5) or 1e-9
        return statistics.mean(d), statistics.mean(d) / se, sum(1 for x in d if x > 0)

    print("\n  --- paired comparison ---")
    for ctrl in ('fixed', 'random'):
        md, z, w = paired('auction', ctrl)
        print(f"  auction - {ctrl:6s}: mean {md:+.2f}  (z {z:+.1f}, auction wins {w}/{SEEDS})")
    print("  expected before running: auction above fixed and above random.")
    print("  If auction is close to random, the bids are not doing much.")
