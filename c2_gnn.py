"""A small graph network picks which piece to name.

It is trained to guess how often a piece will be reused later in the same run. Compared with the simple rule
(most frequent times size) and with a random pick. Needs torch.
"""
import random
from collections import Counter
import torch
import torch.nn as nn
import phase1 as p1
import phase1b as pb   # BENCH, competence, sample_candidates, nontrivial_subterms, rewrite, B,E,K

torch.manual_seed(0)
OPS_ORDER = ['x', 'c', '+', '-', '*', 'lib']


# ---------- graph over a corpus (list of terms) ----------
def node_feat(t, freq):
    op = t[0] if t[0] in ('x', 'c', '+', '-', '*') else 'lib'
    oneh = [1.0 if op == o else 0.0 for o in OPS_ORDER]
    return oneh + [p1.size(t) / 8.0, min(freq, 20) / 20.0]


def build_graph(terms):
    freq = Counter(s for t in terms for s in p1.subterms(t))
    nodes = list(freq)
    idx = {n: i for i, n in enumerate(nodes)}
    edges = []
    for n in nodes:
        if n[0] in ('+', '-', '*'):
            for c in (n[1], n[2]):
                if c in idx:
                    edges += [(idx[c], idx[n]), (idx[n], idx[c])]   # bidirectional
    feats = torch.tensor([node_feat(n, freq[n]) for n in nodes], dtype=torch.float32)
    ei = (torch.tensor(edges, dtype=torch.long).t() if edges
          else torch.zeros((2, 0), dtype=torch.long))
    return nodes, idx, feats, ei, freq


class GNN(nn.Module):
    def __init__(self, din=len(OPS_ORDER) + 2, dh=32, layers=2):
        super().__init__()
        self.enc = nn.Linear(din, dh)
        self.msg = nn.ModuleList([nn.Linear(dh, dh) for _ in range(layers)])
        self.val = nn.Sequential(nn.Linear(dh, dh), nn.ReLU(), nn.Linear(dh, 1))

    def forward(self, feats, ei):
        h = torch.relu(self.enc(feats))
        for lin in self.msg:
            agg = torch.zeros_like(h)
            if ei.shape[1] > 0:
                agg.index_add_(0, ei[1], lin(h)[ei[0]])
            h = torch.relu(h + agg)                     # residual message passing
        return self.val(h).squeeze(-1)


# ---------- abstraction candidates + the three policies ----------
def abstraction_candidates(acc):
    """repeated non-trivial subterms (something to compress)."""
    freq = Counter(s for t in acc.values() for s in pb.nontrivial_subterms(t))
    return [(s, n) for s, n in freq.items() if n >= 2]


def choose_greedy(acc, lib, gnn, rng):
    cands = abstraction_candidates(acc)
    return max(cands, key=lambda sn: sn[1] * (p1.size(sn[0]) - 1))[0] if cands else None


def choose_random(acc, lib, gnn, rng):
    cands = abstraction_candidates(acc)
    return rng.choice(cands)[0] if cands else None


def choose_gnn(acc, lib, gnn, rng):
    cands = abstraction_candidates(acc)
    if not cands:
        return None
    nodes, idx, feats, ei, _ = build_graph(list(acc.values()))
    with torch.no_grad():
        val = gnn(feats, ei)
    scored = [(s, val[idx[s]].item()) for s, _ in cands if s in idx]
    return max(scored, key=lambda x: x[1])[0] if scored else cands[0][0]


# ---------- one episode (goal-selection FIXED to lp; abstraction policy varies) ----------
def episode(choose_abs, seed, gnn=None, rounds=pb.ROUNDS, log=None):
    rng = random.Random(seed)
    lib, pool, acc = {}, Counter(), {}
    for r in range(rounds):
        cands = pb.sample_candidates(lib, rng)
        if cands:
            batch = Counter(st for _, t in cands for st in pb.nontrivial_subterms(t))
            chosen = sorted(cands, key=lambda bt: -sum(pool[st] + batch[st]
                            for st in pb.nontrivial_subterms(bt[1])))[:pb.K]
            for _, term in chosen:
                acc[len(acc)] = term
                for st in pb.nontrivial_subterms(term):
                    pool[st] += 1
        if log is not None:
            log.append(dict(acc))                        # snapshot BEFORE abstraction
        sub = choose_abs(acc, lib, gnn, rng)
        if sub is not None:
            name = f"a{len(lib)}"
            lib[name] = sub
            acc = {i: pb.rewrite(t, sub, name) for i, t in acc.items()}
            pool = Counter(st for t in acc.values() for st in pb.nontrivial_subterms(t))
    return pb.competence(lib), (log[-1] if log else acc)


# ---------- self-supervised training data: predict FUTURE generativity ----------
def collect(n_seeds=40):
    """From greedy+random rollouts, gather (graph snapshot, subterm -> final generativity)."""
    X = []   # (feats, ei, node_idx_list, labels)
    for policy in (choose_greedy, choose_random):
        for s in range(n_seeds):
            log = []
            _, final_acc = episode(policy, seed=s, log=log)
            final_freq = Counter(st for t in final_acc.values() for st in pb.nontrivial_subterms(t))
            for snap in log:
                terms = list(snap.values())
                if not terms:
                    continue
                nodes, idx, feats, ei, _ = build_graph(terms)
                targ_i = [i for i, n in enumerate(nodes) if p1.size(n) >= 2]
                if not targ_i:
                    continue
                labels = torch.tensor([float(final_freq.get(nodes[i], 0)) for i in targ_i])
                X.append((feats, ei, torch.tensor(targ_i), labels))
    return X


def train(gnn, data, epochs=40):
    opt = torch.optim.Adam(gnn.parameters(), lr=1e-2)
    for ep in range(epochs):
        tot = 0.0
        random.Random(ep).shuffle(data)
        for feats, ei, ti, labels in data:
            opt.zero_grad()
            pred = gnn(feats, ei)[ti]
            loss = ((pred - labels) ** 2).mean()
            loss.backward(); opt.step(); tot += loss.item()
    return tot / max(1, len(data))


if __name__ == '__main__':
    print("noesis -- a graph network picks which piece to name")
    print("  collecting self-supervised trajectories (future-generativity labels)...")
    data = collect(n_seeds=40)
    gnn = GNN()
    final_loss = train(gnn, data, epochs=40)
    print(f"  trained GNN value head on {len(data)} graph snapshots (final MSE {final_loss:.3f})\n")

    SEEDS = 12
    g, gr, rn, diffs = [], [], [], []
    for s in range(SEEDS):
        cg, _ = episode(choose_gnn, seed=s, gnn=gnn)
        cgr, _ = episode(choose_greedy, seed=s)
        crn, _ = episode(choose_random, seed=s)
        g.append(cg); gr.append(cgr); rn.append(crn); diffs.append(cg - cgr)
    import statistics
    md, sd = statistics.mean(diffs), statistics.pstdev(diffs)
    se = sd / SEEDS ** 0.5
    print(f"  held-out competence (of {len(pb.BENCH)}), paired over {SEEDS} seeds:")
    print(f"    GNN    : {g}  mean {statistics.mean(g):.2f}")
    print(f"    greedy : {gr}  mean {statistics.mean(gr):.2f}")
    print(f"    random : {rn}  mean {statistics.mean(rn):.2f}")
    print(f"\n  GNN - greedy paired: mean {md:+.2f} (se {se:.2f}, ~z {md/se if se else 0:+.1f}), "
          f"GNN wins {sum(1 for d in diffs if d>0)}/{SEEDS}")
    print("  a difference within about two standard errors is no difference here")
