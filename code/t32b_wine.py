"""T32b: Wine re-scoring for T32 (Wine labels are quality scores, not odd code distances).

Tries three rounding rules for the mean vote and keeps only the one whose greedy-QUBO accuracy
reproduces Table 10 (five-fold mean 61.66%). Then scores the Gurobi-certified optimum per fold and,
with --pool, the accuracy range of all subsets within 1e-4 / 1e-3 of the optimum.
Data folder is verified as in T32 (stored optimum energy must be reproduced).

Run:  ~/venv_grb/bin/python t32b_wine.py --pool 2>&1 | tee t32b_out.txt
"""
import argparse, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pool', action='store_true')
ap.add_argument('--tl', type=float, default=900)
a = ap.parse_args()
K, TABLE10_GREEDY = 8, 61.66


def energy(C, b, S):
    return float(C[np.ix_(S, S)].sum() - 2 * b[S].sum())


def greedy(C, b, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) - 2 * b + 2 * cross
        d[S] = np.inf
        i = int(np.argmin(d)); S.append(i); cross += C[:, i]
    return sorted(S)


jp = os.path.expanduser("~/qboost_release/code/t18_wine.json")
rows = sorted(json.load(open(jp)), key=lambda r: r['fold'])
cands = sorted({os.path.dirname(p) for p in glob.glob(os.path.expanduser("~/**/H_test_fold0.npy"), recursive=True)})
folder = None
for d in cands:
    try:
        if all(abs(energy((lambda C: (C + C.T) / 2)(np.load(f"{d}/C_fold{r['fold']}.npy")), np.load(f"{d}/b_fold{r['fold']}.npy"),
                          r['opt_subset']) - r['opt_energy']) < 1e-6 for r in rows):
            folder = d; break
    except Exception:
        continue
print("Wine data folder:", folder)
if folder is None: sys.exit("no folder reproduces the Wine optimum energies")

data = []
for r in rows:
    f = r['fold']; C = np.load(f"{folder}/C_fold{f}.npy"); C = (C + C.T) / 2
    data.append((f, C, np.load(f"{folder}/b_fold{f}.npy"), np.load(f"{folder}/H_test_fold{f}.npy"),
                 np.load(f"{folder}/y_test_fold{f}.npy").astype(int), r))
labels = np.unique(np.concatenate([d[4] for d in data]))
print("labels seen in test folds:", labels.tolist())
rules = {
    'rint_clip': lambda m: np.clip(np.rint(m), labels.min(), labels.max()).astype(int),
    'half_up_clip': lambda m: np.clip(np.floor(m + 0.5), labels.min(), labels.max()).astype(int),
    'nearest_label': lambda m: labels[np.abs(m[:, None] - labels[None, :]).argmin(1)],
}
chosen = None
for name, fn in rules.items():
    g = [100.0 * np.mean(fn(H[:, greedy(C, b, K)].mean(1)) == y) for f, C, b, H, y, r in data]
    ok = abs(np.mean(g) - TABLE10_GREEDY) < 0.01
    print(f"rule {name}: greedy per fold {[round(x, 2) for x in g]}, mean {np.mean(g):.2f} vs Table 10 {TABLE10_GREEDY} -> {'MATCH' if ok else 'no'}")
    if ok and chosen is None: chosen = name
if chosen is None: sys.exit("no rounding rule reproduces Table 10 -> send this output")
fn = rules[chosen]; print("using rule:", chosen)

out = []
for f, C, b, H, y, r in data:
    Sg = greedy(C, b, K); S = r['opt_subset']
    o = dict(fold=f, opt_energy=r['opt_energy'], greedy_energy=energy(C, b, Sg),
             greedy_acc=100.0 * np.mean(fn(H[:, Sg].mean(1)) == y), opt_acc=100.0 * np.mean(fn(H[:, S].mean(1)) == y),
             opt_eq_greedy=sorted(S) == Sg, overlap_greedy=len(set(S) & set(Sg)))
    out.append(o); print("  " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items()}))
print(f"  mean opt_acc {np.mean([o['opt_acc'] for o in out]):.2f}, mean greedy_acc {np.mean([o['greedy_acc'] for o in out]):.2f}")

if a.pool:
    import gurobipy as gp
    from gurobipy import GRB
    for (f, C, b, H, y, r), o in zip(data, out):
        m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1; m.Params.TimeLimit = a.tl
        m.Params.MIPGap = 0; m.Params.MIPGapAbs = 0
        m.Params.PoolSearchMode = 2; m.Params.PoolSolutions = 5000; m.Params.PoolGapAbs = 1e-3
        x = m.addMVar(len(b), vtype=GRB.BINARY)
        m.setObjective(x @ C @ x - 2 * b @ x, GRB.MINIMIZE); m.addConstr(x.sum() == K); m.optimize()
        pool = {}
        for s in range(m.SolCount):
            m.Params.SolutionNumber = s
            S = tuple(sorted(int(i) for i in np.flatnonzero(np.round(x.Xn) > 0.5)))
            if len(S) == K: pool[S] = energy(C, b, list(S))
        best = min(pool.values())
        for eps in (1e-4, 1e-3):
            acc = np.array([100.0 * np.mean(fn(H[:, list(S)].mean(1)) == y) for S, e in pool.items() if e - best <= eps])
            o[f'pool_{eps:g}'] = dict(n=int(len(acc)), acc_min=float(acc.min()), acc_median=float(np.median(acc)),
                                      acc_max=float(acc.max()), acc_sd=float(acc.std(ddof=1)) if len(acc) > 1 else 0.0)
        print(f"  [wine fold {f}] status {m.Status}, 1e-4: {o['pool_0.0001']}, 1e-3: {o['pool_0.001']}", flush=True)

json.dump(dict(rule=chosen, folder=folder, folds=out), open("t32b_wine.json", "w"), indent=1, default=float)
print("wrote t32b_wine.json")
