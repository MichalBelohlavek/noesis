"""Who gets to act next? Version three, on loops.

For each step the program chooses between a cheap attempt at a task and an expensive attempt that also names a
new piece. Four ways to choose are compared on the same 19 tasks:

    auction   the highest expected gain per unit of work
    sweep     all cheap attempts first, then the earliest failed task
    fixed     tasks in order, cheap attempt then expensive one, repeated while it helps
    random    any allowed action

Every way has the same work budget. Pieces that go unused are moved to an archive and can come back. An
earlier version deleted them, and sometimes got stuck when a deleted piece was needed later.
"""
import random
import sys
import time

import lists as L
import task_fold as TF
import task_tenure as TT
from inc_engine import Engine

STREAM = TT.STREAM           # TT also pins TF.MAXB = 7 (same decompose budget as the tenure run)
BITS = 32.0                  # MDL reward per solved spec (constant; only ratios enter the bids)
DECAY = 0.7                  # decayed mean for the cost estimates
P0 = 0.5                     # success-belief prior; per-task belief = P0 * 0.5^failures(task)
CD0 = 10_000.0               # pessimistic budget-independent cost prior for DECOMPOSE
AGE = TT.AGE


def credit_and_prune(body, lib, meta, new, archive):
    """tenure gate with an ARCHIVE: retired skills leave the bank (search stays lean) but are
    recoverable. Deleting them outright could leave later tasks unsolvable."""
    refs = {}
    TT.lib_refs(body, refs)              # a raw witness body contains any minted subtree, so
    for k, c in refs.items():            # crediting the body alone counts each use exactly once
        if k in meta and k not in new:
            meta[k][1] += c
    for k in meta:
        if k not in new:
            meta[k][0] += 1
    pruned = False
    while True:                          # never orphan a skill referenced by a survivor
        held = {}
        for v in lib.values():
            TT.lib_refs(v, held)
        dead = [k for k in lib if meta[k][0] >= AGE and meta[k][1] == 0 and k not in held]
        if not dead:
            break
        pruned = True
        for k in dead:
            archive[k] = lib[k]
            del lib[k]
            del meta[k]
    return pruned


def run_policy(policy, order, W, seed=0):
    rng = random.Random(seed)
    tasks = [STREAM[i] for i in order]
    n = len(tasks)
    lib, meta = {}, {}
    solved = [False] * n
    base_fail, dec_fail = {}, {}         # task -> mint-epoch of last failure at that budget
    bf, df = [0] * n, [0] * n            # per-task failure counts (persist across epochs)
    mints = 0
    cE, cD = 1.0, CD0                    # optimistic-cheap vs pessimistic cost priors
    fixed_ptr, trace, solve_at = 0, [], []
    TF.WORK[0] = 0
    TF.MINT_N[0] = 0
    engB, engW = Engine(lib, TF.BASE), Engine(lib, TF.MAXB)
    tgts = [[fn(list(xs)) for xs in L.EX] for _, fn in tasks]
    archive = {}                         # cold storage: retired skills, recoverable on recall
    cons_left = 3                        # consolidation events are expensive: hard cap per run
    while TF.WORK[0] < W and not all(solved):
        ep = [i for i in range(n) if not solved[i] and base_fail.get(i, -1) < mints]
        dp = [i for i in range(n) if not solved[i] and i in base_fail
              and dec_fail.get(i, -1) < mints]
        if not ep and not dp:
            break
        if policy == 'auction':
            ie = min(ep, key=lambda i: bf[i]) if ep else None
            idc = min(dp, key=lambda i: df[i]) if dp else None
            be = P0 * 0.5 ** bf[ie] * BITS / cE if ep else float('-inf')
            bd = P0 * 0.5 ** df[idc] * BITS / cD if dp else float('-inf')
            act = ('E', ie) if be >= bd else ('D', idc)
        elif policy == 'sweep':
            act = ('E', ep[0]) if ep else ('D', dp[0])
        elif policy == 'random':
            cands = [('E', i) for i in ep] + [('D', i) for i in dp]
            act = cands[rng.randrange(len(cands))]
        else:                            # fixed: stream-order multi-pass pipeline
            act = None
            for step in range(n):
                i = (fixed_ptr + step) % n
                if not solved[i] and base_fail.get(i, -1) < mints:
                    act, fixed_ptr = ('E', i), i
                    break
                if not solved[i] and i in base_fail and dec_fail.get(i, -1) < mints:
                    act, fixed_ptr = ('D', i), i
                    break
        kind, i = act
        gained = 0.0
        w0 = TF.WORK[0]
        if kind == 'E':
            r = engB.probe(i, tgts[i])
            if r is not None:
                solved[i], gained = True, BITS
                credit_and_prune(r[0], lib, meta, set(), archive)
            else:
                base_fail[i] = mints
                bf[i] += 1
            cE = DECAY * cE + (1 - DECAY) * (TF.WORK[0] - w0)
        else:
            # scan SUCCESSIVE witnesses (cursor advances past each) until one yields a NEW
            # fragment -- the first witness may be built entirely from known fragments, and
            # minting nothing from it wedges the whole agenda (found via stalled fixed runs:
            # the canonical fragment-bearing witness is always further down the bank)
            pre = set(lib)
            r, name = None, None
            recalled = False
            while True:
                rw = engW.probe(i, tgts[i])
                if rw is None:
                    if archive and not recalled:
                        recalled = True          # RECALL: re-instate cold storage
                        for k, v in archive.items():
                            lib[k] = v
                            meta[k] = [0, 0]
                        archive.clear()
                        continue
                    # TRUE last resort: consolidate a missing atom only when this action is
                    # the only eligible one left (otherwise a ~400k event mid-run would eat
                    # a tight budget that ordinary probing could still spend)
                    if cons_left and not ep and dp == [i]:
                        cons_left -= 1
                        cw = consolidate(engW, lib, tgts[i])
                        if cw is not None:
                            atom, shape, init = cw
                            name = mint_atom(atom, lib)
                            body = subst_q(shape, name)
                            if all(TF.fold(body, init, list(xs), lib) == t
                                   for xs, t in zip(L.EX, tgts[i])):
                                r = (body, init)
                            else:
                                del lib[name]
                                name = None
                    break
                r = rw
                name = TF.mint(rw[0], lib)
                if name is not None:
                    break
            if r is not None:
                solved[i], gained = True, BITS
                new = set()
                if name is not None:
                    meta[name] = [0, 0]
                    new = {name}
                if recalled:                     # retain only what the solution used; the
                    keep = pre | trefs(r[0], lib, set()) | new   # rest goes straight back cold
                    for k in [k for k in lib if k not in keep]:
                        archive[k] = lib.pop(k)
                        meta.pop(k)
                credit_and_prune(r[0], lib, meta, new, archive)
            else:
                if recalled:                     # recall did not help: revert to the lean
                    for k in [k for k in lib if k not in pre]:   # config (a cache hit)
                        archive[k] = lib.pop(k)
                        meta.pop(k)
                dec_fail[i] = mints
                df[i] += 1
            if set(lib) - pre:
                # the epoch advances ONLY on real library growth. Bumping it on a recall that
                # was then reverted livelocked the agenda: two exhausted tasks re-enable each
                # other forever through zero-work cache-hit probes, freezing WORK below the
                # budget (adversarial review, reproduced) -- a reverted config is the SAME
                # configuration, so nothing was re-enabled.
                mints += 1
            cD = DECAY * cD + (1 - DECAY) * (TF.WORK[0] - w0)
        if gained:
            solve_at.append(TF.WORK[0])
        trace.append(kind + ('+' if gained else '-'))
    strict = sum(1 for x in solve_at if x <= W)   # no credit for the overshooting last action
    return strict, TF.WORK[0], len(lib), trace


def evq(t, a, e, lib, qv):
    h = t[0]
    if h == 'q': return qv
    if h == 'a': return a
    if h == 'e': return e
    if h == 'c': return t[1]
    if h == 'lib': return TF.evb(lib[t[1]], a, e, lib)
    x, y = evq(t[1], a, e, lib, qv), evq(t[2], a, e, lib, qv)
    return x + y if h == '+' else x - y if h == '-' else x * y


def subst_q(t, name):
    if t[0] == 'q': return ('lib', name)
    if t[0] in ('a', 'e', 'c', 'lib'): return t
    return (t[0], subst_q(t[1], name), subst_q(t[2], name))


def consolidate(eng, lib, tgt, budget=5):
    """CONSOLIDATOR: mint the ATOM the library representation is missing. The library can
    converge to holding a needed atom only as a derived expression (e^3 trapped as g4-e),
    leaving tasks one node over budget forever -- witness minting cannot fix that because it
    only abstracts from witnesses of solved tasks. Here: enumerate size-3 e-only candidate
    atoms with NEW behavior over the current leaves (differences of skills first -- that is
    where trapped atoms hide), and for each search SHALLOW witnesses (<= budget) that use the
    atom as an opaque leaf q -- exploiting repetition (a+(q*q) at size 5 stands in for a
    size-9 raw body) at a fraction of a deeper bank's cost. Returns (atom, shape, init)."""
    banks = eng.banks()
    lib_leaves = [('lib', k) for k in lib]
    leaves = lib_leaves + [('e',), ('c', 0), ('c', 1)]
    known = set()
    for l in leaves + list(lib.values()):
        known.add(TF.frag_beh(l, lib))
    cands, seen = [], set()
    for op in ('-', '+', '*'):
        for x in lib_leaves + [('e',)]:
            for y in leaves:
                c = (op, x, y)
                TF.WORK[0] += 1
                beh = TF.frag_beh(c, lib)
                if beh not in known and beh not in seen:
                    seen.add(beh)
                    cands.append(c)
    es = {e for xs in L.EX for e in xs} | {e for _, e in TF.AE_SMP}
    for cand in cands:
        qm = {e: TF.evb(cand, 0, e, lib) for e in es}

        def fp(t):
            TF.WORK[0] += 1
            return tuple(evq(t, a, e, lib, qm[e]) for a, e in TF.AE_SMP)

        sfp, newb = {fp(('q',))}, {1: [('q',)]}
        for s in range(2, budget + 1):
            newb[s] = []
            for sa in range(1, s - 1):
                sb = s - 1 - sa
                for op in TF.OPS:
                    for x in newb.get(sa, []):
                        for y in banks.get(sb, []) + newb.get(sb, []):
                            t = (op, x, y)
                            f = fp(t)
                            if f not in sfp:
                                sfp.add(f)
                                newb[s].append(t)
                    for x in banks.get(sa, []):
                        for y in newb.get(sb, []):
                            t = (op, x, y)
                            f = fp(t)
                            if f not in sfp:
                                sfp.add(f)
                                newb[s].append(t)
        for s in range(1, budget + 1):
            for body in newb.get(s, []):
                TF.WORK[0] += 1
                for init in (0, 1):
                    ok = True
                    for xs, t in zip(L.EX, tgt):
                        acc = init
                        for e in xs:
                            acc = evq(body, acc, e, lib, qm[e])
                        if acc != t:
                            ok = False
                            break
                    if ok:
                        return cand, body, init
    return None


def mint_atom(atom, lib):
    name = f"g{TF.MINT_N[0]}"
    TF.MINT_N[0] += 1
    lib[name] = atom
    return name


def trefs(t, lib, acc):
    refs = {}
    TT.lib_refs(t, refs)
    for k in refs:
        if k in lib and k not in acc:
            acc.add(k)
            trefs(lib[k], lib, acc)
    return acc


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    sd = (sum((x - m) ** 2 for x in d) / max(1, len(d) - 1)) ** 0.5
    se = sd / len(d) ** 0.5
    return m, sd, (m / se if se > 0 else float('inf') if m else 0.0), sum(1 for x in d if x > 0)


if __name__ == '__main__':
    spec = sys.argv[1:] or ['60000:8', '150000:8', '400000:4']
    print("noesis -- cheap attempt or expensive one? four ways to choose\n")
    print(f"  stream {len(STREAM)} tasks, decompose budget {TF.MAXB}, reflex tenure prune "
          f"(age {AGE}) in ALL arms\n")
    ordrng = random.Random(11)
    all_orders = [ordrng.sample(range(len(STREAM)), len(STREAM)) for _ in range(8)]
    if spec == ['cal']:
        works = []
        for oi, order in enumerate(all_orders):
            ns, work, libsz, trace = run_policy('fixed', order, 10 ** 9, seed=oi)
            works.append(work)
            print(f"  cal order {oi}: fixed to completion {ns}/{len(STREAM)}, work {work:,}")
        print(f"  mean work to completion: {sum(works) / len(works):,.0f}")
        sys.exit(0)
    ARMS = ('auction', 'sweep', 'fixed', 'random')
    for s in spec:
        W, R = (int(x) for x in s.split(':'))
        orders = all_orders[:R]
        sol = {p: [] for p in ARMS}
        wk = {p: [] for p in ARMS}
        t0 = time.time()
        for oi, order in enumerate(orders):
            for p in ARMS:
                ns, work, libsz, trace = run_policy(p, order, W, seed=oi)
                sol[p].append(ns)
                wk[p].append(work)
        avg = {p: sum(v) / len(v) for p, v in sol.items()}
        awk = {p: sum(v) / len(v) for p, v in wk.items()}
        print(f"  budget {W:>7,}: " + "  ".join(f"{p} {avg[p]:5.2f}" for p in ARMS)
              + f"   (of {len(STREAM)}; {len(orders)} orderings, {time.time() - t0:.0f}s)")
        print(f"                realized work: " + "  ".join(f"{p} {awk[p]:,.0f}" for p in ARMS))
        for other in ('fixed', 'sweep', 'random'):
            m, sd, t, wins = paired(sol['auction'], sol[other])
            print(f"                auction-{other:6s} paired: {m:+.2f} (sd {sd:.2f}, "
                  f"t {t:+.1f} on {len(orders) - 1} dof, wins {wins}/{len(orders)})")
        print(f"                per-order: A{sol['auction']} S{sol['sweep']} F{sol['fixed']} "
              f"R{sol['random']}")
    ns, work, libsz, trace = run_policy('auction', all_orders[0], 60000, seed=0)
    print(f"\n  sample auction action trace (budget 60k, order 0, E=execute D=decompose, "
          f"+=solved): {' '.join(trace)}")
    print("  reading: E-before-D ordering is partly the cost prior (the SWEEP control has it")
    print("  scripted); what the bids ADD beyond sweep is per-task failure discounting.")
