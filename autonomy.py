"""The program sets its own goals.

Each tick it samples loops from what it can currently build, keeps those it cannot solve cheaply, and works
on them with everything from the earlier files. Now and then it takes a fixed exam of 24 tasks that it does
not use for choosing goals. The score is the number of exam tasks its library brings within the small budget.

    full        keeps only goals that are not cheap to solve
    random      keeps any goal
    no-tenure   never drops a piece
    no-consol   never rewrites its library when stuck
"""
import random
import time

import lists as L
import task_fold as TF
import task_agora as TA
from inc_engine import Engine

BENCH = TA.STREAM + [
    ('sum z^5',     lambda l: sum(z ** 5 for z in l)),
    ('sum 2z^4',    lambda l: sum(2 * z ** 4 for z in l)),
    ('sum z^4+z^2', lambda l: sum(z ** 4 + z * z for z in l)),
    ('sum z^3+z^2', lambda l: sum(z ** 3 + z * z for z in l)),
    ('sum z^7',     lambda l: sum(z ** 7 for z in l)),
]
BENCH_TGTS = [[fn(list(xs)) for xs in L.EX] for _, fn in BENCH]
PROBE_CAP = 4_000                 # curiosity filter: 'cheaply solvable' means within this
SIZES_FIXED = (7, 9, 11)          # the shipped goal-size grid (10-tick experiment of record)
SIZES_WIDE = (5, 7, 9, 11, 13)    # wider grid for the size-policy ablation arms
EPS_ADAPT = 0.10                  # exploration floor so no size's weight hits zero


class Agent:
    def __init__(self, seed, curiosity=True, tenure=True, consolidator=True,
                 size_policy='fixed'):
        self.rng = random.Random(seed)
        self.curiosity, self.tenure = curiosity, tenure
        self.size_policy = size_policy
        self.lib, self.meta, self.archive = {}, {}, {}
        TF.MINT_N[0] = 0
        self.engB, self.engW = Engine(self.lib, TF.BASE), Engine(self.lib, TF.MAXB)
        self.engM = Engine(self.lib, TF.BASE)   # measurement-only: separate cache so the
        self.comp_memo = {}                     # agenda never rides on uncharged bank builds
        self.tgts, self.solved, self.goal_sizes = [], [], []
        # per-size difficulty data: sampled counts every informative proposal (trivial-
        # rejected = below the edge, accepted = at-or-beyond), solved/mint count outcomes
        self.size_sampled, self.size_acc, self.size_solved, self.size_mint = {}, {}, {}, {}
        self.base_fail, self.dec_fail, self.bf, self.df = {}, {}, [], []
        self.mints, self.cons_left = 0, (8 if consolidator else 0)
        self.cE, self.cD = 1.0, TA.CD0
        self.behaviors = set()
        self.stats = {'proposed': 0, 'solves': 0, 'minted': 0, 'recalls': 0, 'consols': 0,
                      'prunes': 0}

    def sample_body(self, size):
        if size <= 1:
            leaves = [('a',), ('e',), ('c', 0), ('c', 1)] + [('lib', k) for k in self.lib]
            return self.rng.choice(leaves)
        sa = self.rng.choice([s for s in range(1, size - 1, 2)])
        return (self.rng.choice(TF.OPS), self.sample_body(sa), self.sample_body(size - 1 - sa))

    def goal_size(self):
        """difficulty policy for sampled goal bodies. 'fixed' is the shipped grid
        (RNG-identical to the 10-tick experiment of record); 'uniform' widens the grid
        (isolates grid width from adaptation); 'adaptive' tracks the competence edge:
        weight w_s = Laplace fraction of size-s samples that became SOLVED goals --
        trivial samples (curiosity-rejected, below the edge) and never-solved goals
        (beyond it) both suppress w_s, so the peak sits where sampling yields goals the
        system can actually crack with effort. 'adaptive-yield' weights by realized MINT
        fraction instead (the diagnosed frontier driver is minting, not solving). Both
        use whole-run counts: the edge estimate LAGS a moving frontier (stated bound)."""
        if self.size_policy == 'fixed':
            return self.rng.choice(SIZES_FIXED)
        if self.size_policy == 'uniform':
            return self.rng.choice(SIZES_WIDE)
        ws = []
        for s in SIZES_WIDE:
            n = self.size_sampled.get(s, 0)
            num = (self.size_mint if self.size_policy == 'adaptive-yield'
                   else self.size_solved).get(s, 0)
            ws.append((num + 1) / (n + 2) + EPS_ADAPT)
        x = self.rng.random() * sum(ws)
        for s, w in zip(SIZES_WIDE, ws):
            x -= w
            if x <= 0:
                return s
        return SIZES_WIDE[-1]

    def propose(self, k=3, tries=60):
        got = 0
        for _ in range(tries):
            if got >= k:
                break
            size = self.goal_size()
            body = self.sample_body(size)
            init = self.rng.choice((0, 1))
            tgt = [TF.fold(body, init, list(xs), self.lib) for xs in L.EX]
            key = tuple(tgt)
            if len(set(tgt)) == 1 or key in self.behaviors:
                continue                          # no difficulty information: not counted
            if self.curiosity:
                probe_id = ('cur', len(self.behaviors))
                if self.engB.probe(probe_id, tgt) is not None:
                    self.size_sampled[size] = self.size_sampled.get(size, 0) + 1
                    continue                      # cheaply solvable already: not at the edge
            self.behaviors.add(key)
            self.tgts.append(tgt)
            self.solved.append(False)
            self.goal_sizes.append(size)
            self.size_sampled[size] = self.size_sampled.get(size, 0) + 1
            self.size_acc[size] = self.size_acc.get(size, 0) + 1
            self.bf.append(0)
            self.df.append(0)
            got += 1
        self.stats['proposed'] += got
        return got

    def credit_prune(self, body, new):
        if self.tenure:
            if TA.credit_and_prune(body, self.lib, self.meta, new, self.archive):
                self.stats['prunes'] += 1
        else:
            refs = {}
            TA.TT.lib_refs(body, refs)
            for kk, c in refs.items():
                if kk in self.meta and kk not in new:
                    self.meta[kk][1] += c

    def tick(self, W, k_goals=3):
        """one autonomy tick: refill the agenda by curiosity, spend W search-work on it."""
        deadline = TF.WORK[0] + W
        self.propose(k_goals)
        while TF.WORK[0] < deadline:
            n = len(self.tgts)
            ep = [i for i in range(n) if not self.solved[i]
                  and self.base_fail.get(i, -1) < self.mints]
            dp = [i for i in range(n) if not self.solved[i] and i in self.base_fail
                  and self.dec_fail.get(i, -1) < self.mints]
            if not ep and not dp:
                if not self.propose(k_goals):
                    break                        # nothing new samplable: genuinely idle
                continue
            # the same expected-compression-per-work auction as task_agora
            ie = min(ep, key=lambda i: self.bf[i]) if ep else None
            idc = min(dp, key=lambda i: self.df[i]) if dp else None
            be = TA.P0 * 0.5 ** self.bf[ie] * TA.BITS / self.cE if ep else float('-inf')
            bd = TA.P0 * 0.5 ** self.df[idc] * TA.BITS / self.cD if dp else float('-inf')
            w0 = TF.WORK[0]
            if be >= bd:
                i = ie
                r = self.engB.probe(i, self.tgts[i])
                if r is not None:
                    self.solved[i] = True
                    self.stats['solves'] += 1
                    sz = self.goal_sizes[i]
                    self.size_solved[sz] = self.size_solved.get(sz, 0) + 1
                    self.credit_prune(r[0], set())
                else:
                    self.base_fail[i] = self.mints
                    self.bf[i] += 1
                self.cE = TA.DECAY * self.cE + (1 - TA.DECAY) * (TF.WORK[0] - w0)
            else:
                i = idc
                pre = set(self.lib)
                r, name, recalled = None, None, False
                while True:
                    rw = self.engW.probe(i, self.tgts[i])
                    if rw is None:
                        if self.archive and not recalled:
                            recalled = True
                            self.stats['recalls'] += 1
                            for kk, v in self.archive.items():
                                self.lib[kk] = v
                                self.meta[kk] = [0, 0]
                            self.archive.clear()
                            continue
                        if self.cons_left and not ep and dp == [i]:
                            self.cons_left -= 1
                            cw = TA.consolidate(self.engW, self.lib, self.tgts[i])
                            if cw is not None:
                                atom, shape, init = cw
                                name = TA.mint_atom(atom, self.lib)
                                body = TA.subst_q(shape, name)
                                if all(TF.fold(body, init, list(xs), self.lib) == t
                                       for xs, t in zip(L.EX, self.tgts[i])):
                                    r = (body, init)
                                    self.stats['consols'] += 1
                                else:
                                    del self.lib[name]
                                    name = None
                        break
                    r = rw
                    name = TF.mint(rw[0], self.lib)
                    if name is not None:
                        break
                if r is not None:
                    self.solved[i] = True
                    self.stats['solves'] += 1
                    sz = self.goal_sizes[i]
                    self.size_solved[sz] = self.size_solved.get(sz, 0) + 1
                    new = set()
                    if name is not None:
                        self.meta[name] = [0, 0]
                        new = {name}
                        self.stats['minted'] += 1
                        self.size_mint[sz] = self.size_mint.get(sz, 0) + 1
                    if recalled:
                        keep = pre | TA.trefs(r[0], self.lib, set()) | new
                        for kk in [kk for kk in self.lib if kk not in keep]:
                            self.archive[kk] = self.lib.pop(kk)
                            self.meta.pop(kk)
                    self.credit_prune(r[0], new)
                else:
                    if recalled:
                        for kk in [kk for kk in self.lib if kk not in pre]:
                            self.archive[kk] = self.lib.pop(kk)
                            self.meta.pop(kk)
                    self.dec_fail[i] = self.mints
                    self.df[i] += 1
                if set(self.lib) - pre:
                    self.mints += 1
                self.cD = TA.DECAY * self.cD + (1 - TA.DECAY) * (TF.WORK[0] - w0)

    def competence(self):
        """held-out base-competence: benchmark tasks solvable within the base budget under
        the CURRENT library. Measurement is uncharged (WORK saved/restored) and memoized
        per library CONFIGURATION -- solvability is a pure function of the configuration,
        so revisiting one (long-horizon runs measure every tick) reuses the recorded count
        instead of rebuilding banks; engM's cache is separate from the agenda engines so
        no uncharged build ever leaks into the run's economics."""
        key = frozenset(self.lib)
        ns = self.comp_memo.get(key)
        if ns is None:
            w0 = TF.WORK[0]
            ns = sum(1 for bi, tgt in enumerate(BENCH_TGTS)
                     if self.engM.probe(('bench', bi), tgt) is not None)
            TF.WORK[0] = w0
            self.comp_memo[key] = ns
        return ns


def run(seed, arm, ticks=10, W=40_000):
    ag = Agent(seed,
               curiosity=(arm != 'random'),
               tenure=(arm != 'no-tenure'),
               consolidator=(arm != 'no-consol'))
    TF.WORK[0] = 0
    curve = [ag.competence()]
    for _ in range(ticks):
        ag.tick(W)
        curve.append(ag.competence())
    return curve, ag


if __name__ == '__main__':
    import sys
    arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ['full', 'random', 'no-tenure',
                                                             'no-consol']
    seeds = range(5)
    print(f"noesis -- CLOSED LOOP: self-proposed goals, {len(BENCH)}-task held-out benchmark\n")
    finals = {}
    for arm in arms:
        rows = []
        t0 = time.time()
        for seed in seeds:
            curve, ag = run(seed, arm)
            rows.append((curve, ag))
        avg = [sum(c[t] for c, _ in rows) / len(rows) for t in range(len(rows[0][0]))]
        finals[arm] = [c[-1] for c, _ in rows]
        s = rows[0][1].stats
        print(f"  arm {arm:9s}: held-out competence curve (mean/5 seeds) "
              f"{[f'{x:.1f}' for x in avg]}  ({time.time() - t0:.0f}s)")
        print(f"                seed0 detail: {s['proposed']} proposed, {s['solves']} solved, "
              f"{s['minted']} minted, {s['recalls']} recalls, {s['consols']} consolidations, "
              f"lib {len(rows[0][1].lib)}")
    if 'full' in finals:
        for other in arms:
            if other == 'full':
                continue
            m, sd, t, wins = TA.paired(finals['full'], finals[other])
            print(f"  full - {other:9s} final paired: {m:+.2f} (sd {sd:.2f}, t {t:+.1f} on "
                  f"{len(list(seeds)) - 1} dof, wins {wins}/{len(list(seeds))})")
