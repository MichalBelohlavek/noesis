"""The same tuning as c3_selfmod.py, applied to the bids of lists.py.

Starts from deliberately poor bid weights so that there is room to improve.
"""
import random
import statistics
import lists as L

HELD = list(range(500, 506))       # TRUE objective seeds (never used for acceptance)
ACC = list(range(600, 606))        # acceptance-gate seeds (disjoint)
DEFAULT = (1.0, 1.0, 1.0)          # set by hand, for reference
START = [1.0, 0.2, 0.2]            # deliberately suboptimal: barely consolidates/compresses


def true_comp(w):
    return statistics.mean(L.run('auction', s, w=tuple(w)) for s in HELD)


def gated(wp, w, z_thr=1.0):
    d = [L.run('auction', s, w=tuple(wp)) - L.run('auction', s, w=tuple(w)) for s in ACC]
    md, sd = statistics.mean(d), (statistics.pstdev(d) or 1e-9)
    return md > 0 and md / (sd / len(d) ** 0.5) > z_thr


def ungated(wp, w, rng):
    s = rng.choice(ACC)
    return L.run('auction', s, w=tuple(wp)) >= L.run('auction', s, w=tuple(w))


def selftune(mode, iters=6, seed=0):
    rng = random.Random(seed)
    w = list(START)
    start, accepts = true_comp(w), 0
    for _ in range(iters):
        wp = [max(0.0, wi + rng.gauss(0, 0.4)) for wi in w]
        ok = ungated(wp, w, rng) if mode == 'ungated' else gated(wp, w)
        if ok:
            w = wp; accepts += 1
    return start, true_comp(w), accepts, w


if __name__ == '__main__':
    print("noesis -- tuning its own bid weights")
    dcomp = true_comp(DEFAULT)
    scomp = true_comp(START)
    print(f"  reference: hand-set default w=(1,1,1) -> {dcomp:.2f}/{len(L.TASKS)};  "
          f"suboptimal start w={START} -> {scomp:.2f}\n")
    RUNS = 3
    for mode in ['ungated', 'gated']:
        st, en, ac, ws = [], [], [], []
        for s in range(RUNS):
            a, b, c, w = selftune(mode, iters=6, seed=s)
            st.append(a); en.append(b); ac.append(c); ws.append([round(x, 2) for x in w])
        print(f"  {mode:8s}: start {statistics.mean(st):.2f} -> end {statistics.mean(en):.2f}  "
              f"(Delta {statistics.mean(en) - statistics.mean(st):+.2f}, sd {statistics.pstdev(en):.2f})  "
              f"accepts/6 = {statistics.mean(ac):.1f}   policies {ws}")
    print("\n  expected before running: the careful version climbs towards the default weights,")
    print("  the careless one does not climb reliably.")
