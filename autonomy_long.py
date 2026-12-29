"""The same loop as autonomy.py, ten times longer.

    fixed           the goal sizes of autonomy.py
    no-tenure       never drops a piece
    uniform         a wider range of goal sizes, picked evenly
    adaptive        the wider range, leaning to sizes that were solved but not trivial
    adaptive-yield  the wider range, leaning to sizes that produced new pieces
    wipe-warrants   every ten ticks forgets everything except the library
    wipe-destruct   every ten ticks forgets the library as well

Running the file with "analyze" prints the summary of runs/long100.jsonl.
"""
import json
import multiprocessing as mp
import os
import sys
import time

import task_fold as TF
import task_agora as TA
import autonomy as A

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
ARMS = {
    'fixed':          dict(size_policy='fixed'),
    'no-tenure':      dict(size_policy='fixed', tenure=False),
    'uniform':        dict(size_policy='uniform'),
    'adaptive':       dict(size_policy='adaptive'),
    'adaptive-yield': dict(size_policy='adaptive-yield'),
    'wipe-warrants':  dict(size_policy='fixed', wipe='warrants'),
    'wipe-destruct':  dict(size_policy='fixed', wipe='destructive'),
}
WIPE_EVERY = 10


def wipe(ag, kind):
    """the nightly wipe (P4/P5): destroy unwarranted soft state -- agenda + goal memory,
    cost beliefs, engine caches, competence memo. 'warrants' keeps what was earned
    through the verified core (library, tenure meta, archive); 'destructive' takes the
    library too. Telemetry (stats, size histograms) and the RNG stream are untouched --
    they are the experiment's record, not the agent's knowledge. Fresh engines mean the
    next probes rebuild banks, charged to the arm's own budget: forgetting has a price
    and the arm pays it inside the same W."""
    if kind == 'destructive':
        ag.lib.clear()
        ag.meta.clear()
        ag.archive.clear()
    ag.tgts, ag.solved, ag.goal_sizes = [], [], []
    ag.bf, ag.df = [], []
    ag.base_fail, ag.dec_fail = {}, {}
    ag.behaviors = set()
    ag.cE, ag.cD = 1.0, TA.CD0
    ag.comp_memo = {}
    ag.engB, ag.engW = A.Engine(ag.lib, TF.BASE), A.Engine(ag.lib, TF.MAXB)
    ag.engM = A.Engine(ag.lib, TF.BASE)


def run_long(arm, seed, ticks, W):
    cfg = dict(ARMS[arm])
    wipe_kind = cfg.pop('wipe', None)
    ag = A.Agent(seed, **cfg)
    TF.WORK[0] = 0
    t0 = time.time()
    rows = [dict(arm=arm, seed=seed, tick=0, comp=ag.competence(), work=0, lib=0, arch=0,
                 goals=0, unsolved=0, wall=0.0, **ag.stats)]
    for t in range(1, ticks + 1):
        ag.tick(W)
        rows.append(dict(arm=arm, seed=seed, tick=t, comp=ag.competence(), work=TF.WORK[0],
                         lib=len(ag.lib), arch=len(ag.archive), goals=len(ag.tgts),
                         unsolved=len(ag.tgts) - sum(ag.solved),
                         wall=round(time.time() - t0, 1), **ag.stats))
        if wipe_kind and t % WIPE_EVERY == 0 and t < ticks:
            wipe(ag, wipe_kind)
    rows.append(dict(arm=arm, seed=seed, tick=-1,             # run summary: size histograms
                     size_sampled=ag.size_sampled, size_acc=ag.size_acc,
                     size_solved=ag.size_solved, size_mint=ag.size_mint,
                     cons_left=ag.cons_left, final_lib=sorted(ag.lib)))
    return rows


def _worker(job):
    return run_long(*job)


def main_run(arms, seeds, ticks, W, procs, out):
    jobs = [(arm, seed, ticks, W) for arm in arms for seed in seeds]
    os.makedirs(RUNS, exist_ok=True)
    t0 = time.time()
    with open(out, 'a') as f, mp.Pool(procs, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(_worker, jobs):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            r1 = rows[-2]
            print(f"  done {r1['arm']:14s} seed {r1['seed']:2d}: comp {r1['comp']:2d}/24 "
                  f"lib {r1['lib']:3d} solves {r1['solves']:4d} minted {r1['minted']:3d} "
                  f"prunes {r1['prunes']:3d} consols {r1['consols']} "
                  f"work {r1['work']:,} wall {r1['wall']:,.0f}s "
                  f"[{time.time() - t0:,.0f}s total]", flush=True)
    print(f"ALL DONE {time.time() - t0:,.0f}s -> {out}", flush=True)


def analyze(out, arms=None):
    by = {}
    with open(out) as f:
        for line in f:
            r = json.loads(line)
            if r.get('tick', -1) >= 0:
                by.setdefault((r['arm'], r['seed']), {})[r['tick']] = r
    arms = arms or sorted({a for a, _ in by})
    seeds = sorted({s for _, s in by})
    T = max(t for run in by.values() for t in run)
    fin, auc, wps = {}, {}, {}
    print(f"long-horizon autonomy: {T} ticks, seeds {seeds}\n")
    for arm in arms:
        fin[arm] = [by[(arm, s)][T]['comp'] for s in seeds]
        auc[arm] = [sum(by[(arm, s)][t]['comp'] for t in range(1, T + 1)) / T for s in seeds]
        wps[arm] = [by[(arm, s)][T]['work'] / max(1, by[(arm, s)][T]['solves'])
                    for s in seeds]
        lib = [by[(arm, s)][T]['lib'] for s in seeds]
        pru = [by[(arm, s)][T]['prunes'] for s in seeds]
        con = [by[(arm, s)][T]['consols'] for s in seeds]
        rec = [by[(arm, s)][T]['recalls'] for s in seeds]
        uns = [by[(arm, s)][T]['unsolved'] for s in seeds]
        wk = [by[(arm, s)][T]['work'] for s in seeds]
        n = len(seeds)
        print(f"  {arm:14s} final comp {sum(fin[arm]) / n:5.2f}/24  AUC {sum(auc[arm]) / n:5.2f}"
              f"  work/solve {sum(wps[arm]) / n:7,.0f}  realized work {sum(wk) / n:10,.0f}"
              f"  lib {sum(lib) / n:5.1f}  prunes {sum(pru) / n:4.1f}  consols {sum(con) / n:3.1f}"
              f"  recalls {sum(rec) / n:4.1f}  unsolved {sum(uns) / n:5.1f}")
    print()
    for tag, a, b in (('P1 adaptive-uniform', 'adaptive', 'uniform'),
                      ('P2 adaptive-fixed  ', 'adaptive', 'fixed'),
                      ('P3 fixed-(no-tenure)', 'fixed', 'no-tenure'),
                      ('P4 fixed-(wipe-warr)', 'fixed', 'wipe-warrants'),
                      ('P5 (wipe-warr)-(destruct)', 'wipe-warrants', 'wipe-destruct')):
        if a in fin and b in fin:
            for nm, d in (('final', fin), ('AUC  ', auc), ('w/s  ', wps)):
                m, sd, t, wins = TA.paired(d[a], d[b])
                print(f"  {tag} {nm}: {m:+8.2f} (sd {sd:6.2f}, t {t:+5.1f} on "
                      f"{len(seeds) - 1} dof, wins {wins}/{len(seeds)})")
    return by


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if mode == 'run':
        arms = sys.argv[2].split(',') if len(sys.argv) > 2 else list(ARMS)[:4]
        seeds = range(int(sys.argv[3])) if len(sys.argv) > 3 else range(12)
        ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 100
        W = int(sys.argv[5]) if len(sys.argv) > 5 else 40_000
        procs = int(sys.argv[6]) if len(sys.argv) > 6 else 5
        out = sys.argv[7] if len(sys.argv) > 7 else os.path.join(RUNS, 'long100.jsonl')
        print(f"noesis -- long-horizon autonomy: arms {arms}, {len(list(seeds))} seeds, "
              f"{ticks} ticks x {W:,}, {procs} procs -> {out}\n", flush=True)
        main_run(arms, seeds, ticks, W, procs, out)
    else:
        analyze(sys.argv[2] if len(sys.argv) > 2 else os.path.join(RUNS, 'long100.jsonl'))
