"""T4: certify optimum of min w'Cw - 2b'w s.t. sum w = k (QUBO without lambda),
and enumerate all subsets within 1e-3 of it (Gurobi solution pool)."""
import json, sys, time
import numpy as np, gurobipy as gp
from gurobipy import GRB

import os
QD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qubo_out_v2")
K, TL, POOL_GAP, POOL_MAX = 8, 1800, 1e-3, 5000
energy = lambda C, b, S: float(C[np.ix_(S, S)].sum() - 2 * b[S].sum())

def greedy(C, b, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) - 2 * b + 2 * cross
        d[S] = np.inf
        i = int(np.argmin(d)); S.append(i); cross += C[:, i]
    return sorted(S)

out = []
for f in range(5):
    C, b = np.load(f"{QD}/C_fold{f}.npy"), np.load(f"{QD}/b_fold{f}.npy")
    C = (C + C.T) / 2
    M = len(b)
    eg = energy(C, b, greedy(C, b, K))
    m = gp.Model(); m.Params.OutputFlag = 0
    m.Params.TimeLimit = TL; m.Params.MIPGap = 0; m.Params.MIPGapAbs = 0
    m.Params.PoolSearchMode = 2; m.Params.PoolSolutions = POOL_MAX; m.Params.PoolGapAbs = POOL_GAP
    x = m.addMVar(M, vtype=GRB.BINARY)
    m.setObjective(x @ C @ x - 2 * b @ x, GRB.MINIMIZE)
    m.addConstr(x.sum() == K)
    t0 = time.time(); m.optimize(); dt = time.time() - t0
    best = m.ObjVal
    pool = []
    for s in range(m.SolCount):
        m.Params.SolutionNumber = s
        S = sorted(int(i) for i in np.flatnonzero(np.round(x.Xn) > 0.5))
        pool.append((energy(C, b, S), S))
    e = np.array([p[0] for p in pool])
    sets = [set(p[1]) for p in pool if p[0] - best <= 1e-3]
    jac = [len(a & c) / len(a | c) for i, a in enumerate(sets) for c in sets[i + 1:]]
    r = dict(fold=f, status=m.Status, optimal=(m.Status == GRB.OPTIMAL), time_s=round(dt, 1),
             opt_energy=best, bound=m.ObjBound, greedy_energy=eg, greedy_gap=eg - best,
             n_within_1e4=int((e - best <= 1e-4).sum()), n_within_1e3=int((e - best <= 1e-3).sum()),
             pool_capped=(m.SolCount >= POOL_MAX), jaccard_within_1e3=float(np.mean(jac)) if jac else None,
             opt_subset=pool[int(np.argmin(e))][1])
    out.append(r); print(json.dumps(r), flush=True)

print("\nmean greedy energy:", np.mean([r["greedy_energy"] for r in out]), "(paper Table 8: -114.4668)")
json.dump(out, open("t4_gurobi_pool.json", "w"), indent=1)
