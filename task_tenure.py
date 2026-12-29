"""Does it help to forget?

Every named piece makes each later search larger. Here a piece that goes unused for a few tasks is dropped.
Compared with keeping everything and with keeping nothing, on one stream of 19 tasks.
"""
import time

import task_fold as TF

TF.MAXB = 7          # decompose budget for this stream (symmetric across arms)
AGE = 4              # tenure window: retire a skill with zero reuse after AGE tasks

STREAM = [
    ('sum',       lambda l: sum(l)),
    ('sum z^3',   lambda l: sum(z ** 3 for z in l)),            # family birth: g = e^3
    ('sum z^2+z', lambda l: sum(z * z + z for z in l)),         # one-off
    ('sum z^2',   lambda l: sum(z * z for z in l)),
    ('sum z^3+z', lambda l: sum(z ** 3 + z for z in l)),        # reuse
    ('sum z^2-z', lambda l: sum(z * z - z for z in l)),         # one-off
    ('sum 2z^3',  lambda l: sum(2 * z ** 3 for z in l)),        # reuse
    ('length',    lambda l: len(l)),
    ('sum 2z^2',  lambda l: sum(2 * z * z for z in l)),         # one-off
    ('sum z^3-1', lambda l: sum(z ** 3 - 1 for z in l)),        # reuse
    ('sum z^2+1', lambda l: sum(z * z + 1 for z in l)),         # one-off
    ('sum 2z',    lambda l: sum(2 * z for z in l)),
    ('sum z^4',   lambda l: sum(z ** 4 for z in l)),            # reuse
    ('sum 2z+1',  lambda l: sum(2 * z + 1 for z in l)),         # one-off
    ('sum z-1',   lambda l: sum(z - 1 for z in l)),
    ('sum z^4+z', lambda l: sum(z ** 4 + z for z in l)),        # reuse (via new fragment)
    ('sum 3z',    lambda l: sum(3 * z for z in l)),             # one-off
    ('sum z+1',   lambda l: sum(z + 1 for z in l)),
    ('sum z^6',   lambda l: sum(z ** 6 for z in l)),            # late reuse: g^2
]


def lib_refs(t, counts):
    if t[0] == 'lib':
        counts[t[1]] = counts.get(t[1], 0) + 1
        return
    if t[0] not in ('a', 'e', 'c'):
        lib_refs(t[1], counts)
        lib_refs(t[2], counts)


def run_arm(mode):
    TF.WORK[0] = 0
    TF.MINT_N[0] = 0
    lib, meta = {}, {}                    # meta[k] = [birth_index, reuse_count]
    solves, sizes, t0 = 0, [], time.time()
    for i, (name, fn) in enumerate(STREAM):
        if mode == 'none':
            lib, meta = {}, {}
        before = set(lib)
        body, init = TF.solve(fn, lib, log=[])
        for k in set(lib) - before:
            meta[k] = [i, 0]
        if body is not None:
            solves += 1
            refs = {}
            lib_refs(body, refs)
            for k in set(lib) - before:   # a new fragment built on old skills counts as reuse
                lib_refs(lib[k], refs)
            for k, c in refs.items():
                if k in meta and meta[k][0] < i:
                    meta[k][1] += c
        if mode == 'gated':
            while True:                   # never orphan a skill referenced by a survivor
                held = {}
                for v in lib.values():
                    lib_refs(v, held)
                dead = [k for k in lib if i - meta[k][0] >= AGE and meta[k][1] == 0
                        and k not in held]
                if not dead:
                    break
                for k in dead:
                    del lib[k]
                    del meta[k]
        sizes.append(len(lib))
    return solves, TF.WORK[0], sizes, dict(lib), meta, time.time() - t0


if __name__ == '__main__':
    print("noesis -- skill tenure at scale: does 'keep only what earns its place' pay?\n")
    print(f"  stream: {len(STREAM)} tasks (families + one-offs), decompose budget {TF.MAXB}, "
          f"tenure age {AGE}\n")
    rows = {}
    for mode in ('keep-all', 'gated', 'none'):
        solves, work, sizes, lib, meta, secs = run_arm('none' if mode == 'none' else mode)
        rows[mode] = (solves, work, sizes, lib, meta, secs)
        print(f"  arm {mode:9s}: solved {solves}/{len(STREAM)}  work {work:>12,} candidates  "
              f"final library {sizes[-1]:2d} skills  ({secs:.1f}s)")

    ka, ga = rows['keep-all'], rows['gated']
    print(f"\n  library-size curve (per task):")
    print(f"    keep-all: {ka[2]}")
    print(f"    gated:    {ga[2]}")
    print(f"\n  gated library: {[f'{k}={TF.show(v)}' for k, v in ga[3].items()]}")
    print(f"  reuse counts (gated): { {k: m[1] for k, m in ga[4].items()} }")
    if ga[0] >= ka[0] and ga[1] < ka[1] and ga[2][-1] < ka[2][-1]:
        print(f"\n  in this stream: dropping unused pieces solves as many tasks with "
              f"{100 * (1 - ga[1] / ka[1]):.0f}% less search work and a "
              f"{ka[2][-1]}->{ga[2][-1]} piece library.")
    else:
        print("\n  dropping unused pieces did not help here, see the numbers above.")
