"""Does it help to remember?

Runs task_agent.py over a stream of twelve tasks, once with a library of named pieces that persists and once
starting fresh every time, and counts how often a task had to be split.
"""
import lists as L
import task_agent as TA


def show(t):
    h = t[0]
    if h == 'xs': return 'xs'
    if h == 'c': return str(t[1])
    if h == 'lib': return t[1]
    return f"{h}({','.join(show(c) for c in t[1:])})"


L.show_ = show

# a rich stream: msq / mdbl families + nesting, engineered so skills RECUR (learning is possible)
STREAM = [
    ('sumSq',      lambda l: sum(z * z for z in l)),
    ('sumSqSucc',  lambda l: sum((z + 1) ** 2 for z in l)),
    ('maxSqSucc',  lambda l: max(((z + 1) ** 2 for z in l), default=0)),
    ('sumSq4',     lambda l: sum((z + 1) ** 4 for z in l)),
    ('sumSqTail',  lambda l: sum(z * z for z in l[1:])),
    ('maxSqTail',  lambda l: max((z * z for z in l[1:]), default=0)),
    ('sumSqDbl',   lambda l: sum((2 * z) ** 2 for z in l)),
    ('maxSqDbl',   lambda l: max(((2 * z) ** 2 for z in l), default=0)),
    ('sumDblSucc', lambda l: sum(2 * (z + 1) for z in l)),
    ('sumSqSuccTail', lambda l: sum((z + 1) ** 2 for z in l[1:])),
    ('maxSq4',     lambda l: max(((z + 1) ** 4 for z in l), default=0)),
    ('sumSqDblSucc', lambda l: sum((2 * (z + 1)) ** 2 for z in l)),
]


def n_acquired(log):
    return sum(1 for line in log if 'acquired skill' in line)


def run_stream(persistent):
    lib, curve, solved = {}, [], 0
    for name, fn in STREAM:
        use_lib = lib if persistent else {}
        log = []
        prog, out = TA.solve_task(fn, dict(use_lib), log=log)
        curve.append(n_acquired(log))
        if prog is not None:
            solved += 1
            if persistent:
                lib = out                              # keep learned skills
    return curve, solved, lib


if __name__ == '__main__':
    print("noesis task brain -- does it help to remember?\n")
    p_curve, p_solved, lib = run_stream(persistent=True)
    n_curve, n_solved, _ = run_stream(persistent=False)

    print(f"  stream of {len(STREAM)} tasks; solved (persistent) {p_solved}/{len(STREAM)}\n")
    print("  decompositions (new pieces) per task:")
    print(f"    persistent library: {p_curve}   total {sum(p_curve)}")
    print(f"    no library (fresh): {n_curve}   total {sum(n_curve)}")
    early = sum(p_curve[:len(STREAM)//2]); late = sum(p_curve[len(STREAM)//2:])
    print(f"\n  learning: first-half decompositions {early}  ->  second-half {late}  "
          f"({'FALLS -> learns' if late < early else 'no drop'})")

    # how much did each learned skill get reused?
    reuse = {k: 0 for k in lib}
    lib2, s = {}, 0
    for name, fn in STREAM:                            # replay counting reuse of final skills
        log = []
        prog, lib2 = TA.solve_task(fn, lib2, log=log)
        if prog:
            for k in lib2:
                if ('lib', k) in L.subterms(prog) or any(('lib', k) == st for st in L.subterms(prog)):
                    reuse[k] = reuse.get(k, 0) + 1
    kept = [k for k in lib if reuse.get(k, 0) >= 2]
    print(f"\n  final library: {len(lib)} skills {[f'{k}={show(v)}' for k, v in lib.items()]}")
    print(f"  reuse counts: {reuse}")
    print(f"  used at least twice: {len(kept)}/{len(lib)} skills "
          f"in the library.")
    print(f"\n  in this stream: with a library {sum(n_curve)} -> {sum(p_curve)} "
          f"decompositions ({100*(1-sum(p_curve)/max(1,sum(n_curve))):.0f}% less).")
