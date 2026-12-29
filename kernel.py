"""A tiny proof checker for "if ... then ..." logic.

Starts from two axiom schemas and one rule (modus ponens) and grows a list of theorems. Each theorem keeps
its proof, and check_proof() can check it again. The classic warm-up, p -> p, comes out in five lines.
"""
from itertools import product

# ---- formulas: atom = str ('p'); implication = ('->', A, B); schema var = ('?', name)
def V(name): return ('?', name)
def imp(a, b): return ('->', a, b)
def is_var(f): return isinstance(f, tuple) and f[0] == '?'
def is_imp(f): return isinstance(f, tuple) and f[0] == '->'
def is_atom(f): return isinstance(f, str)

# the two axiom schemas of the implicational fragment
A1 = imp(V('P'), imp(V('Q'), V('P')))
A2 = imp(imp(V('P'), imp(V('Q'), V('R'))),
         imp(imp(V('P'), V('Q')), imp(V('P'), V('R'))))
SCHEMAS = {'A1': A1, 'A2': A2}


def size(f):
    if is_atom(f) or is_var(f): return 1
    return 1 + size(f[1]) + size(f[2])


def subformulas(f, acc=None):
    if acc is None: acc = set()
    acc.add(f)
    if is_imp(f):
        subformulas(f[1], acc); subformulas(f[2], acc)
    return acc


def match(pat, f, subst):
    """First-order match: pat may contain ?vars; f is ground. -> updated subst or None."""
    if is_var(pat):
        name = pat[1]
        if name in subst:
            return subst if subst[name] == f else None
        s = dict(subst); s[name] = f; return s
    if is_atom(pat):
        return subst if pat == f else None
    if is_imp(pat) and is_imp(f):
        s = match(pat[1], f[1], subst)
        return match(pat[2], f[2], s) if s is not None else None
    return None


def instantiate(pat, subst):
    if is_var(pat): return subst[pat[1]]
    if is_atom(pat): return pat
    return imp(instantiate(pat[1], subst), instantiate(pat[2], subst))


def axiom_schema_of(f):
    """Return (schema_id, subst) if f is an instance of an axiom schema, else None."""
    for sid, sch in SCHEMAS.items():
        s = match(sch, f, {})
        if s is not None:
            return sid, s
    return None


# ---- proof checker: proof = list of (formula, justification)
#      justification = ('ax', schema_id) | ('mp', i, j)  (line j is A->B, line i is A)
def check_proof(proof):
    for k, (f, just) in enumerate(proof):
        if just[0] == 'ax':
            got = axiom_schema_of(f)
            if got is None or got[0] != just[1]:
                return False, k
        elif just[0] == 'mp':
            i, j = just[1], just[2]
            if not (0 <= i < k and 0 <= j < k):
                return False, k
            A, imp_f = proof[i][0], proof[j][0]
            if not (is_imp(imp_f) and imp_f[1] == A and imp_f[2] == f):
                return False, k
        else:
            return False, k
    return True, len(proof)


# ---- Phase 0: forward knowledge growth from the axioms
ATOMS = ['p', 'q']
MAX_SIZE = 20      # cap formula node-count (keeps the space finite)
MAX_TERMS = 8      # substitution terms per round (smallest first) -- the search budget


def grow(rounds=4, verbose=True):
    """Bootstrap a checked library. known: formula -> justification
       ('ax', sid) | ('mp', A_formula, imp_formula)."""
    known, terms, history = {}, set(ATOMS), []

    def add(f, just):
        if size(f) <= MAX_SIZE and f not in known:
            known[f] = just
            return True
        return False

    for r in range(rounds):
        tl = sorted(terms, key=size)[:MAX_TERMS]
        # 1. axiom instances over current terms (bounded generative step)
        for a, b in product(tl, tl):
            add(instantiate(A1, {'P': a, 'Q': b}), ('ax', 'A1'))
        for a, b, c in product(tl, tl, tl):
            add(instantiate(A2, {'P': a, 'Q': b, 'R': c}), ('ax', 'A2'))
        # 2. modus ponens closure (only fires when the antecedent is itself proven)
        changed = True
        while changed:
            changed = False
            for imp_f in [f for f in list(known) if is_imp(f)]:
                A, B = imp_f[1], imp_f[2]
                if A in known and B not in known and size(B) <= MAX_SIZE:
                    if add(B, ('mp', A, imp_f)):
                        changed = True
        # 3. grow the term set with subformulas of what we now know (bootstrapping)
        for f in list(known):
            terms |= {s for s in subformulas(f) if size(s) <= MAX_SIZE}
        history.append(len(known))
        if verbose:
            print(f"  round {r}: library = {len(known):4d} theorems, terms = {len(terms)}")
    return known, history


def reconstruct(known, target):
    """Linearise a kernel-checkable proof of target from provenance."""
    order, seen = [], set()

    def visit(f):
        if f in seen: return
        just = known[f]
        if just[0] == 'mp':
            visit(just[1]); visit(just[2])
        seen.add(f); order.append(f)

    visit(target)
    idx = {f: i for i, f in enumerate(order)}
    proof = []
    for f in order:
        just = known[f]
        proof.append((f, ('ax', just[1]) if just[0] == 'ax'
                       else ('mp', idx[just[1]], idx[just[2]])))
    return proof


def fmt(f):
    if is_atom(f): return f
    if is_var(f): return f[1]
    return f"({fmt(f[1])} -> {fmt(f[2])})"


def mdl_meter(known):
    """Crude compression meter: bits to store the library RAW
    (as formulas) vs GENERATIVELY (as its proof/provenance)."""
    raw = sum(size(f) for f in known)
    def cost(f):
        j = known[f]
        if j[0] == 'mp':
            return 3                                   # tag + 2 back-pointers
        _, s = axiom_schema_of(f)                       # tag + substituted terms
        return 1 + sum(size(v) for v in s.values())
    gen = sum(cost(f) for f in known)
    return raw, gen


if __name__ == '__main__':
    print("noesis Phase 0 -- verified propositional Hilbert kernel")
    print("  axiom A1 =", fmt(A1))
    print("  axiom A2 =", fmt(A2))
    print("  rule     = modus ponens\n")
    print("bootstrapping a machine-checked library from 2 axioms + MP:")
    known, history = grow(rounds=4)

    target = imp('p', 'p')
    print(f"\n  growth over rounds: {history}")
    if target in known:
        proof = reconstruct(known, target)
        ok, _ = check_proof(proof)
        assert ok, "kernel check FAILED"
        print(f"\n  DERIVED  p -> p   ({len(proof)}-line proof, kernel-checked = {ok}):")
        for i, (f, j) in enumerate(proof):
            jd = j[1] if j[0] == 'ax' else f"MP({j[1]},{j[2]})"
            print(f"    {i:2d}. {fmt(f):44s} [{jd}]")
    else:
        print("\n  (p -> p not reached at these caps)")

    n_mp = sum(1 for f in known if known[f][0] == 'mp')
    n_ax = len(known) - n_mp
    raw, gen = mdl_meter(known)
    print(f"\n  library: {len(known)} theorems  ({n_ax} axiom-instances, {n_mp} derived via MP)")
    print(f"  MDL meter: raw={raw} bits, generative={gen} bits, "
          f"compression={1 - gen / raw:+.2f}  (shorter is tidier)")
