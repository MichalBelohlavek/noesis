"""Give it a task and watch it plan.

A task is a target behaviour on example lists. The program tries a small search first. If that fails it
finds a larger solution, picks the missing piece, solves that piece as its own task, and retries.
"""
import lists as L

BASE_B = 3          # what the agent can synthesise directly (a single "thought")
MAX_E = 7           # how far it will look for a witness before decomposing


def solve_task(target_fn, lib, depth=0, log=None, budget=BASE_B):
    """Solve one task-spec, acquiring skills into `lib` as needed. Returns (program|None, lib)."""
    if log is None:
        log = []
    b = tuple(target_fn(list(xs)) for xs in L.EX)     # the spec = target behaviour
    pad = '  ' * depth

    for _ in range(8):                                # bounded skill-acquisition steps
        best = L.enumerate_int(lib, budget)           # EVALUATE / EXECUTE
        if b in best:
            return best[b], lib

        witness = None                                # PLAN: find a reachable witness
        for E in range(budget + 1, MAX_E + 1):
            wide = L.enumerate_int(lib, E)
            if b in wide:
                witness = wide[b]; break
        if witness is None:
            log.append(f"{pad}UNSOLVABLE (beyond budget {MAX_E})")
            return None, lib

        lib_behs = {L.behavior(v, lib) for v in lib.values()}
        subs = [s for s in L.subterms(witness)
                if s is not witness and L.size(s) >= 2 and L.behavior(s, lib) not in lib_behs]
        if not subs:
            log.append(f"{pad}stuck: no new sub-skill to acquire")
            return None, lib
        skill = max(subs, key=L.size)                 # the biggest missing sub-computation

        # REPLICATE: a sub-solver acquires the skill (recursively if it too is hard)
        log.append(f"{pad}plan: target needs skill {L.show_(skill)} (size {L.size(skill)}) "
                   f"-> spawning sub-solver")
        if L.size(skill) > budget and depth < 4:
            sub_prog, lib = solve_task(lambda xs, s=skill: L.ev(s, tuple(xs), lib),
                                       lib, depth + 1, log, budget)
            defn = sub_prog if sub_prog is not None else skill
        else:
            defn = skill                              # base case: directly synthesisable
        name = f"k{len(lib)}"
        lib[name] = defn                              # verified skill (computes skill's behaviour)
        log.append(f"{pad}  acquired skill {name} = {L.show_(defn)}")
    return None, lib


if __name__ == '__main__':
    # a small helper to pretty-print terms
    def show_(t):
        h = t[0]
        if h == 'xs': return 'xs'
        if h == 'c': return str(t[1])
        if h == 'lib': return t[1]
        return f"{h}({','.join(show_(c) for c in t[1:])})"
    L.show_ = show_

    print("noesis task-agent -- I write specs; it evaluates / plans / executes / replicates\n")
    # a stream of task-specs (deep compositions the base budget can't reach directly)
    stream = [
        ('sum of squares',        lambda l: sum(z * z for z in l)),
        ('sum of (x+1) squared',  lambda l: sum((z + 1) ** 2 for z in l)),   # acquires msq(succ)
        ('max of (x+1) squared',  lambda l: max(((z + 1) ** 2 for z in l), default=0)),  # REUSES it
        ('sum of (x+1) to the 4', lambda l: sum((z + 1) ** 4 for z in l)),    # REUSES it (nested)
        ('sum of squares of tail', lambda l: sum(z * z for z in l[1:])),      # acquires msq(tail)
    ]
    lib = {}
    for name, fn in stream:
        log = []
        prog, lib = solve_task(fn, lib, log=log)
        status = f"SOLVED as {show_(prog)}" if prog else "unsolved"
        print(f"TASK '{name}':  {status}")
        for line in log:
            print("   " + line)
        print(f"   library now: {[f'{k}={show_(v)}' for k, v in lib.items()]}\n")

    print(f"final skill library ({len(lib)} learned skills): "
          f"{[f'{k}={show_(v)}' for k, v in lib.items()]}")
    print("note: later tasks reused earlier skills -> fewer splits.")
