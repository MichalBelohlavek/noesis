"""Find formulas, then give names to the useful pieces.

Tasks are polynomials given by their values. A bottom-up search looks for a formula over {x, 0, 1, +, -, *}
that matches. After each round the piece that shortens the solved formulas most gets a name and becomes a
building block. Naming is then switched off to see what it did. Targets have degree at most 6 and are
checked on 7 points, which pins such a polynomial down.
"""
from itertools import product as iproduct

# ---- DSL: term = ('x',) | ('c', n) | (op, a, b) with op in {+,-,*} | ('lib', name)
BASE_LEAVES = [('x',), ('c', 0), ('c', 1)]
OPS = ['+', '-', '*']
INPUTS = list(range(-2, 5))            # 7 points -> sound for deg<=6 polynomials


def ev(t, x, lib):
    h = t[0]
    if h == 'x': return x
    if h == 'c': return t[1]
    if h == 'lib': return ev(lib[t[1]], x, lib)
    a, b = ev(t[1], x, lib), ev(t[2], x, lib)
    return a + b if h == '+' else a - b if h == '-' else a * b


def behavior(t, lib):
    return tuple(ev(t, x, lib) for x in INPUTS)


def size(t):
    h = t[0]
    if h in ('x', 'c', 'lib'): return 1
    return 1 + size(t[1]) + size(t[2])


def subterms(t, acc=None):
    if acc is None: acc = []
    if t[0] not in ('x', 'c', 'lib'):
        subterms(t[1], acc); subterms(t[2], acc)
    acc.append(t)
    return acc


def enumerate_terms(lib, max_size):
    """Bottom-up synthesis with observational-equivalence pruning: build the smallest
    term for every distinct behavior, up to max_size. Returns beh -> term."""
    leaves = list(BASE_LEAVES) + [('lib', name) for name in lib]
    banks = {1: []}
    best = {}                              # behavior -> smallest term
    for t in leaves:
        b = behavior(t, lib)
        banks[1].append(t)
        if b not in best or size(t) < size(best[b]):
            best[b] = t
    for s in range(2, max_size + 1):
        banks[s] = []
        for sa in range(1, s - 1):
            sb = s - 1 - sa
            for a, b in iproduct(banks.get(sa, []), banks.get(sb, [])):
                for op in OPS:
                    t = (op, a, b)
                    beh = behavior(t, lib)
                    if beh not in best:
                        best[beh] = t; banks[s].append(t)
                    elif size(t) < size(best[beh]):
                        best[beh] = t
    return best


def solve(target_fn, best):
    """Return the smallest known term reproducing target_fn on INPUTS, or None."""
    tb = tuple(target_fn(x) for x in INPUTS)
    return best.get(tb)


# ---- the tasks (a curriculum spanning below and above the search budget)
TASKS = {
    'x^2':       lambda x: x**2,
    'x^3':       lambda x: x**3,
    'x^4':       lambda x: x**4,
    'x^2+x':     lambda x: x**2 + x,
    'x^2+1':     lambda x: x**2 + 1,
    '2x^2':      lambda x: 2 * x**2,
    'x^5':       lambda x: x**5,
    'x^6':       lambda x: x**6,
    '(x+1)^2':   lambda x: (x + 1)**2,
    'x^4+x^2':   lambda x: x**4 + x**2,
    'x^6+x^3':   lambda x: x**6 + x**3,
    'x^4+x^3+x': lambda x: x**4 + x**3 + x,
}


def abstract(lib, solutions):
    """Promote the subterm that most compresses the current solution corpus.
    gain(c) = (#occurrences across solutions) * (size(c) - 1). Returns new name or None."""
    counts = {}
    for t in solutions.values():
        seen = set()
        for st in subterms(t):
            if st[0] in ('x', 'c') or size(st) < 2:
                continue
            key = st
            counts.setdefault(key, [0, st])
            counts[key][0] += 1
    best_c, best_gain = None, 0
    for st, (n, term) in counts.items():
        gain = n * (size(term) - 1)
        if n >= 2 and gain > best_gain:
            best_gain, best_c = gain, term
    if best_c is None:
        return None
    name = f"a{len(lib)}"
    lib[name] = best_c
    return name, best_c, best_gain


def run(use_abstraction, budget=7, rounds=5, verbose=False):
    lib = {}
    hist = []
    for r in range(rounds):
        best = enumerate_terms(lib, budget)
        sols = {}
        for name, fn in TASKS.items():
            t = solve(fn, best)
            if t is not None:
                sols[name] = t
        mdl = sum(size(t) for t in sols.values())    # total description length (in current lib)
        hist.append((len(sols), mdl, len(lib)))
        if verbose:
            print(f"    round {r}: solved {len(sols):2d}/{len(TASKS)}  MDL={mdl:3d}  lib={len(lib)}")
        if use_abstraction:
            res = abstract(lib, sols)
            if verbose and res:
                print(f"             + abstraction {res[0]} := {show(res[1])}  (gain {res[2]})")
    return hist, lib


def show(t):
    h = t[0]
    if h == 'x': return 'x'
    if h == 'c': return str(t[1])
    if h == 'lib': return t[1]
    return f"({show(t[1])}{h}{show(t[2])})"


if __name__ == '__main__':
    print("noesis Phase 1 -- program-synthesis substrate (integer functions of x)")
    print(f"  base DSL: x, 0, 1, +, -, *   |   search budget = size 7   |   {len(TASKS)} tasks\n")

    print("WITH abstraction (the seed compresses its own solutions -> frontier grows):")
    hist_on, lib = run(use_abstraction=True, verbose=True)

    print("\nWITHOUT abstraction (ablation -- does the organ earn its place?):")
    hist_off, _ = run(use_abstraction=False, verbose=True)

    s_on, mdl_on, _ = hist_on[-1]
    s_off, mdl_off, _ = hist_off[-1]
    print("\n  --- result ---")
    print(f"  solved:  with={s_on}/{len(TASKS)}   without={s_off}/{len(TASKS)}   "
          f"(frontier advanced by {s_on - s_off} tasks via self-abstraction)")
    print(f"  MDL:     with={mdl_on}   without={mdl_off}   "
          f"({1 - mdl_on / mdl_off:+.2f} shorter)")
    print(f"  library learned: {[f'{k}={show(v)}' for k, v in lib.items()]}")
