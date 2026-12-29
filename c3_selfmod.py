"""The program tunes its own goal picking.

It proposes small random changes to four weights. In one version a change is kept if it looks better once.
In the other it must look better on average over several paired runs. The result is scored on other seeds.
"""
import random
import statistics
from collections import Counter
import phase1 as p1
import phase1b as pb

FEATS = 4                      # [shared-structure, size, novelty, #distinct-subterms]
ACC_SEEDS = list(range(200, 206))     # seeds the acceptance gate may use
HELD = list(range(300, 306))          # TRUE objective seeds (never used for acceptance)


def episode(w, seed, rounds=6, n_cand=200):
    """One self-directed run; goal-selection scored by w; abstraction greedy (fixed)."""
    rng = random.Random(seed)
    lib, pool, acc, acc_beh = {}, Counter(), {}, set()
    for r in range(rounds):
        cands = pb.sample_candidates(lib, rng, n=n_cand)
        if cands:
            batch = Counter(st for _, t in cands for st in pb.nontrivial_subterms(t))

            def score(bt):
                beh, t = bt
                subs = pb.nontrivial_subterms(t)
                f = [sum(pool[s] + batch[s] for s in subs) / 10.0,
                     p1.size(t) / 10.0,
                     1.0 if beh not in acc_beh else 0.0,
                     len(set(subs)) / 5.0]
                return sum(wi * fi for wi, fi in zip(w, f))

            for beh, term in sorted(cands, key=lambda bt: -score(bt))[:pb.K]:
                acc[len(acc)] = term; acc_beh.add(beh)
                for st in pb.nontrivial_subterms(term):
                    pool[st] += 1
        res = p1.abstract(lib, acc)
        if res:
            name, c, _ = res
            acc = {i: pb.rewrite(t, c, name) for i, t in acc.items()}
            pool = Counter(st for t in acc.values() for st in pb.nontrivial_subterms(t))
    return pb.competence(lib)


def true_comp(w):
    return statistics.mean(episode(w, s) for s in HELD)


def accept_ungated(wp, w, rng):
    s = rng.choice(ACC_SEEDS)                      # ONE noisy sample
    return episode(wp, s) >= episode(w, s)


def accept_gated(wp, w, z_thr=1.5):
    diffs = [episode(wp, s) - episode(w, s) for s in ACC_SEEDS]   # PAIRED
    md, sd = statistics.mean(diffs), (statistics.pstdev(diffs) or 1e-9)
    se = sd / len(diffs) ** 0.5
    return md > 0 and md / se > z_thr


def selfmod(mode, iters=8, seed=0):
    rng = random.Random(seed)
    w = [0.3, 0.0, 0.3, 0.0]                        # mediocre untuned start (room to climb AND to drift)
    start, accepts = true_comp(w), 0
    for _ in range(iters):
        wp = [wi + rng.gauss(0, 0.5) for wi in w]
        ok = accept_ungated(wp, w, rng) if mode == 'ungated' else accept_gated(wp, w)
        if ok:
            w = wp; accepts += 1
    return start, true_comp(w), accepts, w


if __name__ == '__main__':
    print("noesis -- careful and careless self-tuning")
    print(f"  TRUE objective = held-out competence (of {len(pb.BENCH)}), seeds {HELD[0]}..{HELD[-1]}")
    print(f"  acceptance seeds {ACC_SEEDS[0]}..{ACC_SEEDS[-1]} (disjoint)\n")

    RUNS = 4
    for mode in ['ungated', 'gated']:
        starts, ends, accs = [], [], []
        for s in range(RUNS):
            st, en, a, w = selfmod(mode, iters=8, seed=s)
            starts.append(st); ends.append(en); accs.append(a)
        d = [e - st for e, st in zip(ends, starts)]
        print(f"  {mode:8s}: start {statistics.mean(starts):.2f} -> end {statistics.mean(ends):.2f}  "
              f"(Delta {statistics.mean(d):+.2f}, sd {statistics.pstdev(d):.2f})  "
              f"accepts/12 = {statistics.mean(accs):.1f}")
    print("\n  expected before running: the careless version accepts more changes and ends lower,")
    print("  the careful one accepts few and does not get worse.")
