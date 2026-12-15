"""T18: certify optimum of min w'Cw - 2b'w s.t. sum(w)=k (QUBO without lambda); Gurobi pool within 1e-3.
Phase 1: plain solve (time to certified optimum). Phase 2: fresh model, pool search."""
import argparse, json, time
import numpy as np, gurobipy as gp
from gurobipy import GRB

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--c', required=True)
ap.add_argument('--b', required=True)
ap.add_argument('--k', type=int, default=8)
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--tl', type=float, default=1800)
ap.add_argument('--pool_gap', type=float, default=1e-3)
ap.add_argument('--pool_max', type=int, default=5000)
a = ap.parse_args()

energy = lambda C, b, S: float(C[np.ix_(S, S)].sum() - 2 * b[S].sum())

def greedy(C, b, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) - 2 * b + 2 * cross
        d[S] = np.inf
        i = int(np.argmin(d)); S.append(i); cross += C[:, i]
    return sorted(S)

def build(C, b, k):
    m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1
    m.Params.TimeLimit = a.tl; m.Params.MIPGap = 0; m.Params.MIPGapAbs = 0
    x = m.addMVar(len(b), vtype=GRB.BINARY)
    m.setObjective(x @ C @ x - 2 * b @ x, GRB.MINIMIZE)
    m.addConstr(x.sum() == k)
    return m, x

out = []
for f in range(a.folds):
    C = np.load(a.c.format(f=f)); b = np.load(a.b.format(f=f)); C = (C + C.T) / 2
    eg = energy(C, b, greedy(C, b, a.k))
    m, x = build(C, b, a.k)
    t0 = time.time(); m.optimize(); t_opt = time.time() - t0
    st1, obj1, bnd1 = m.Status, m.ObjVal, m.ObjBound
    m, x = build(C, b, a.k)
    m.Params.PoolSearchMode = 2; m.Params.PoolSolutions = a.pool_max; m.Params.PoolGapAbs = a.pool_gap
    t0 = time.time(); m.optimize(); t_pool = time.time() - t0
    best = m.ObjVal
    pool = []
    for s in range(m.SolCount):
        m.Params.SolutionNumber = s
        S = sorted(int(i) for i in np.flatnonzero(np.round(x.Xn) > 0.5))
        pool.append((energy(C, b, S), S))
    e = np.array([p[0] for p in pool])
    sets = [set(p[1]) for p in pool if p[0] - best <= a.pool_gap]
    jac = [len(u & v) / len(u | v) for i, u in enumerate(sets) for v in sets[i + 1:]]
    r = dict(tag=a.tag, fold=f, M=len(b), k=a.k,
             status_opt=st1, optimal=(st1 == GRB.OPTIMAL), time_to_opt_s=round(t_opt, 2),
             opt_energy=obj1, bound=bnd1, abs_gap=obj1 - bnd1,
             status_pool=m.Status, time_pool_s=round(t_pool, 2), pool_opt_energy=best,
             n_within_1e4=int((e - best <= 1e-4).sum()), n_within_1e3=int((e - best <= 1e-3).sum()),
             pool_capped=(m.SolCount >= a.pool_max),
             jaccard_within_1e3=float(np.mean(jac)) if jac else None,
             greedy_energy=eg, greedy_gap=eg - obj1, opt_subset=pool[int(np.argmin(e))][1])
    out.append(r); print(json.dumps(r), flush=True)

json.dump(out, open(f"t18_{a.tag}.json", "w"), indent=1)
print("mean greedy energy:", np.mean([r['greedy_energy'] for r in out]))
