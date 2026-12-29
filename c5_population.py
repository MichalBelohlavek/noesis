"""Several learners that trade named pieces.

Each learner keeps its own library. Between rounds they either share all pieces or keep to themselves. A
single learner with the same total number of steps is run beside them.
"""
import random
import statistics
import lists as L

P, EPOCHS, ACTS = 4, 4, 6          # brains, epochs, activations per brain per epoch


def expand(t, lib):
    """inline all learned-concept references -> a pure base-DSL term (name-safe for sharing)."""
    if t[0] == 'lib':
        return expand(lib[t[1]], lib)
    if t[0] in ('xs', 'c'):
        return t
    return (t[0],) + tuple(expand(c, lib) for c in t[1:])


def merge_verified(libs):
    """pool every concept from every brain, deduped by BEHAVIOUR (the immune-checked identity)."""
    pool = {}
    for lib in libs:
        for name, defn in lib.items():
            base = expand(defn, lib)                 # self-contained, verified subterm
            pool[L.behavior(base, {})] = base        # dedupe by function computed
    return {f"s{i}": base for i, base in enumerate(pool.values())}


def population(mode, base_seed):
    """mode in {exchange, isolated}. Returns per-epoch (mean, max) competence over P brains."""
    libs = [{} for _ in range(P)]
    traj = []
    for ep in range(EPOCHS):
        comps = []
        for i in range(P):
            c, lib = L.run('auction', seed=base_seed * 1000 + ep * 10 + i,
                           budget=ACTS, lib0=libs[i], return_lib=True)
            libs[i] = lib; comps.append(c)
        if mode == 'exchange':
            shared = merge_verified(libs)            # verified-lemma migration to ALL brains
            libs = [dict(shared) for _ in range(P)]
        traj.append((statistics.mean(comps), max(comps)))
    return traj


def single(base_seed):
    """one lineage with the SAME total compute (P x EPOCHS x ACTS activations)."""
    lib, traj = {}, []
    for ep in range(EPOCHS):
        c, lib = L.run('auction', seed=base_seed * 7 + ep, budget=ACTS * P, lib0=lib, return_lib=True)
        traj.append(c)
    return traj


if __name__ == '__main__':
    print("noesis -- several learners that trade named pieces")
    print(f"  P={P} brains, {EPOCHS} epochs, {ACTS} activations/brain/epoch, hard substrate "
          f"({len(L.TASKS)} tasks)\n")
    RUNS = 4
    ex, iso, sng = [], [], []
    for s in range(RUNS):
        ex.append(population('exchange', s))
        iso.append(population('isolated', s))
        sng.append(single(s))

    def mean_final(runs, idx):   # idx 0=mean-competence, 1=max
        return statistics.mean(r[-1][idx] for r in runs)

    ex_mean_traj = [round(statistics.mean(r[ep][0] for r in ex), 1) for ep in range(EPOCHS)]
    iso_mean_traj = [round(statistics.mean(r[ep][0] for r in iso), 1) for ep in range(EPOCHS)]
    sng_traj = [round(statistics.mean(r[ep] for r in sng), 1) for ep in range(EPOCHS)]
    print(f"  exchange  population MEAN competence / epoch: {ex_mean_traj}  (final max {mean_final(ex,1):.1f})")
    print(f"  isolated  population MEAN competence / epoch: {iso_mean_traj}  (final max {mean_final(iso,1):.1f})")
    print(f"  single    lineage    competence / epoch: {sng_traj}")

    ef, isf = mean_final(ex, 0), mean_final(iso, 0)
    sf = statistics.mean(r[-1] for r in sng)
    print(f"\n  --- result (of {len(L.TASKS)}, mean over {RUNS} runs) ---")
    print(f"  final: exchange mean {ef:.2f}  |  isolated mean {isf:.2f}  |  single {sf:.2f}")
    print(f"  sharing against not sharing {ef - isf:+.2f}, "
          f"{ef - sf:+.2f} against one learner with the same total steps.")
    print("  (shared pieces are checked by running them,")
    print("   so a wrong piece cannot spread.)")
