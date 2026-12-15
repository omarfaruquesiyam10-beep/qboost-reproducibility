"""T32: predictive accuracy of the Gurobi-certified optimum (reviewer request), per fold, on every
instance for which a t18_<tag>.json exists.

For each t18 JSON it finds the data folder (C_fold{f}.npy, b_fold{f}.npy, H_test_fold{f}.npy,
y_test_fold{f}.npy) by VERIFYING energies: a folder is accepted only if the stored optimal
subset reproduces the stored certified optimum energy (|dE| < 1e-6) on every fold that has one.
Scoring is the paper's: unweighted mean of the 8 trees' test predictions, rounded to the nearest
valid distance {3,5,...,19}.

Reports per fold: optimum accuracy, under-selection, within-one-class, greedy accuracy/energy in
the same folder, overlap optimum vs greedy.
Self-check: greedy accuracy on the main MITS folder must equal Table 4 (74.11 76.24 76.95 73.40 76.87).

Optional (--pool): re-run the Gurobi solution pool (PoolGapAbs 1e-3, cap 5000, time limit per fold)
and report the accuracy range of all distinct subsets within 1e-4 and 1e-3 of the optimum.

Run:   ~/venv_grb/bin/python t32_gurobi_opt_acc.py            (scoring only, seconds)
       ~/venv_grb/bin/python t32_gurobi_opt_acc.py --pool     (adds pool search, minutes)
Writes t32_gurobi_opt_acc.json
"""
import argparse, glob, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pool', action='store_true')
ap.add_argument('--tl', type=float, default=900)
ap.add_argument('--roots', default='~')
a = ap.parse_args()

K = 8
VALID = np.arange(3, 20, 2)
TABLE4_GREEDY = [74.11, 76.24, 76.95, 73.40, 76.87]


def to_dist(m):
    return VALID[np.abs(m[:, None] - VALID[None, :]).argmin(1)]


def score(H, y, S):
    p = to_dist(H[:, S].mean(1))
    ci = lambda d: (d - 3) // 2
    return dict(acc=100.0 * np.mean(p == y), under=100.0 * np.mean(p < y),
                within1=100.0 * np.mean(np.abs(ci(p) - ci(y)) <= 1))


def energy(C, b, S):
    return float(C[np.ix_(S, S)].sum() - 2 * b[S].sum())


def greedy(C, b, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) - 2 * b + 2 * cross
        d[S] = np.inf
        i = int(np.argmin(d)); S.append(i); cross += C[:, i]
    return sorted(S)


def load(d, f):
    C = np.load(f"{d}/C_fold{f}.npy"); C = (C + C.T) / 2
    return C, np.load(f"{d}/b_fold{f}.npy"), np.load(f"{d}/H_test_fold{f}.npy"), np.load(f"{d}/y_test_fold{f}.npy").astype(int)


root = os.path.expanduser(a.roots)
jsons = sorted(set(glob.glob(f"{root}/**/t18_*.json", recursive=True)))
dirs = sorted({os.path.dirname(p) for p in glob.glob(f"{root}/**/H_test_fold0.npy", recursive=True)
               if os.path.exists(os.path.join(os.path.dirname(p), "C_fold0.npy"))})
print("t18 JSONs found:", jsons)
print("candidate data folders:", dirs)
if not jsons or not dirs:
    sys.exit("missing t18 JSONs or data folders -> send this output")

results = {}
for jp in jsons:
    rows = json.load(open(jp))
    if isinstance(rows, dict): rows = rows.get('folds', rows.get('per_fold', []))
    tag = os.path.basename(jp)[4:-5]
    have = [r for r in rows if r.get('opt_subset')]
    match = None
    for d in dirs:
        ok = True
        for r in have:
            f = r['fold']
            if not os.path.exists(f"{d}/C_fold{f}.npy"): ok = False; break
            C, b, H, y = load(d, f)
            if len(b) != r.get('M', len(b)) or abs(energy(C, b, r['opt_subset']) - r['opt_energy']) > 1e-6:
                ok = False; break
        if ok and have: match = d; break
    print(f"\n=== {tag}: {len(rows)} fold records, {len(have)} with opt_subset; data folder: {match}")
    if match is None:
        print("  no folder reproduces the stored optimum energies -> not scored"); continue
    out = []
    for r in sorted(rows, key=lambda r: r['fold']):
        f = r['fold']; C, b, H, y = load(match, f)
        Sg = greedy(C, b, K); g = score(H, y, Sg)
        row = dict(fold=f, opt_energy=r.get('opt_energy'), greedy_energy=energy(C, b, Sg),
                   greedy_acc=g['acc'], greedy_under=g['under'], greedy_within1=g['within1'])
        if r.get('opt_subset'):
            S = r['opt_subset']; s = score(H, y, S)
            row.update(opt_acc=s['acc'], opt_under=s['under'], opt_within1=s['within1'],
                       opt_eq_greedy=(sorted(S) == Sg), overlap_greedy=len(set(S) & set(Sg)),
                       energy_check=abs(energy(C, b, S) - r['opt_energy']))
        out.append(row)
        print("  " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}))
    results[tag] = dict(folder=match, folds=out)
    if os.path.realpath(match).endswith("qubo_out_v2"):
        ga = [round(o['greedy_acc'], 2) for o in out]
        print("  SELF-CHECK greedy vs Table 4:", ga, TABLE4_GREEDY,
              "MATCH" if np.allclose(ga, TABLE4_GREEDY, atol=0.01) else "MISMATCH -> do not use")
    for key in ['opt_acc', 'opt_under', 'opt_within1', 'greedy_acc']:
        v = [o[key] for o in out if key in o]
        if v: print(f"  mean {key} over {len(v)} folds: {np.mean(v):.2f}")

if a.pool:
    import gurobipy as gp
    from gurobipy import GRB
    for tag, R in results.items():
        for o in R['folds']:
            f = o['fold']; C, b, H, y = load(R['folder'], f)
            m = gp.Model(); m.Params.OutputFlag = 0; m.Params.Threads = 1; m.Params.TimeLimit = a.tl
            m.Params.MIPGap = 0; m.Params.MIPGapAbs = 0
            m.Params.PoolSearchMode = 2; m.Params.PoolSolutions = 5000; m.Params.PoolGapAbs = 1e-3
            x = m.addMVar(len(b), vtype=GRB.BINARY)
            m.setObjective(x @ C @ x - 2 * b @ x, GRB.MINIMIZE); m.addConstr(x.sum() == K)
            m.optimize()
            pool = {}
            for s in range(m.SolCount):
                m.Params.SolutionNumber = s
                S = tuple(sorted(int(i) for i in np.flatnonzero(np.round(x.Xn) > 0.5)))
                if len(S) == K: pool[S] = energy(C, b, list(S))
            best = min(pool.values())
            for eps in (1e-4, 1e-3):
                acc = np.array([score(H, y, list(S))['acc'] for S, e in pool.items() if e - best <= eps])
                o[f'pool_{eps:g}'] = dict(n=int(len(acc)), acc_min=float(acc.min()), acc_median=float(np.median(acc)),
                                          acc_max=float(acc.max()), acc_sd=float(acc.std(ddof=1)) if len(acc) > 1 else 0.0)
            o['pool_status'] = int(m.Status); o['pool_capped'] = m.SolCount >= 5000
            o['pool_best_minus_stored_opt'] = best - (o['opt_energy'] if o['opt_energy'] is not None else best)
            print(f"  [{tag} fold {f}] status {m.Status}, capped {o['pool_capped']}, "
                  f"1e-4: {o['pool_0.0001']}, 1e-3: {o['pool_0.001']}", flush=True)

json.dump(results, open("t32_gurobi_opt_acc.json", "w"), indent=1, default=float)
print("\nwrote t32_gurobi_opt_acc.json")
