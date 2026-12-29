"""The trading learners of c5_population.py on a larger set of tasks.

Asks whether several learners do better than one learner with the same total number of steps when there is
more to find.
"""
import statistics
import lists as L
import c5_population as C5

# ---- a bigger, multi-family benchmark (each family needs its own learned concepts) ----
BIG = {
    # base
    'sum': lambda l: sum(l), 'len': lambda l: len(l),
    'head0': lambda l: l[0] if l else 0, 'max0': lambda l: max(l) if l else 0,
    # SQUARE family (needs msq compositions)
    'sumSq': lambda l: sum(z * z for z in l), 'maxSq': lambda l: max((z * z for z in l), default=0),
    'sumSqSucc': lambda l: sum((z + 1) ** 2 for z in l),
    'maxSqSucc': lambda l: max(((z + 1) ** 2 for z in l), default=0),
    'sumSqTail': lambda l: sum(z * z for z in l[1:]),
    'sumSqSq': lambda l: sum(z ** 4 for z in l),
    # DOUBLE family (needs mdbl compositions)
    'sumDbl': lambda l: sum(2 * z for z in l), 'maxDbl': lambda l: max((2 * z for z in l), default=0),
    'sumDblSucc': lambda l: sum(2 * (z + 1) for z in l),
    'sumDblDbl': lambda l: sum(4 * z for z in l),
    'sumDblTail': lambda l: sum(2 * z for z in l[1:]),
    'headDbl': lambda l: (2 * l[0]) if l else 0,
    # REVERSE / TAIL family
    'sumTail': lambda l: sum(l[1:]), 'lenTail': lambda l: max(len(l) - 1, 0),
    'lastEl': lambda l: l[-1] if l else 0,               # head0(rev)
    'maxTail': lambda l: max(l[1:], default=0),
    'sumTailTail': lambda l: sum(l[2:]),
    'headTail': lambda l: l[1] if len(l) > 1 else 0,
    # SUCC family
    'sumSucc': lambda l: sum(z + 1 for z in l), 'maxSucc': lambda l: max((z + 1 for z in l), default=0),
    'sumSuccSucc': lambda l: sum(z + 2 for z in l),
    'headSucc': lambda l: (l[0] + 1) if l else 0,
    'sumSuccSq': lambda l: sum((z * z) + 1 for z in l),
}

if __name__ == '__main__':
    L.TASKS = BIG                          # monkeypatch: every lists.competence now scores the big set
    C5.P, C5.EPOCHS, C5.ACTS = 6, 4, 4     # more brains, less compute each -> expose the tail
    print("noesis -- several learners on a larger set of tasks")
    print(f"  {len(BIG)} tasks across 4 families; P={C5.P} brains, {C5.EPOCHS} epochs, "
          f"{C5.ACTS} acts/brain/epoch; base competence {L.competence({})}/{len(BIG)}\n")

    RUNS = 4
    ex, iso, sng = [], [], []
    for s in range(RUNS):
        ex.append(C5.population('exchange', s))
        iso.append(C5.population('isolated', s))
        sng.append(C5.single(s))

    ex_t = [round(statistics.mean(r[ep][0] for r in ex), 1) for ep in range(C5.EPOCHS)]
    iso_t = [round(statistics.mean(r[ep][0] for r in iso), 1) for ep in range(C5.EPOCHS)]
    sng_t = [round(statistics.mean(r[ep] for r in sng), 1) for ep in range(C5.EPOCHS)]
    ef = statistics.mean(r[-1][0] for r in ex)
    exmax = statistics.mean(r[-1][1] for r in ex)
    isf = statistics.mean(r[-1][0] for r in iso)
    sf = statistics.mean(r[-1] for r in sng)
    print(f"  exchange pop-mean / epoch: {ex_t}   (final best-brain {exmax:.1f})")
    print(f"  isolated pop-mean / epoch: {iso_t}")
    print(f"  single   lineage  / epoch: {sng_t}")
    print(f"\n  --- result (of {len(BIG)}, mean over {RUNS} runs) ---")
    print(f"  final: exchange {ef:.2f} | isolated {isf:.2f} | single {sf:.2f}")
    print(f"  exchange vs isolated {ef - isf:+.2f}  |  exchange vs single {ef - sf:+.2f}")
    verdict = ("several learners scored higher than one in this run"
               "" if ef > sf + 0.2 else
               "one learner did as well or better in this run"
               "")
    print(f"  -> {verdict}.")
