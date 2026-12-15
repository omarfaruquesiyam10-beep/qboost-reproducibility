"""T25: classical sparse-selection baselines on the main MITS QUBO folds (qubo_out_v2).

OMP and Lasso (LARS path) select exactly k=8 trees from the SAME C, b that every QUBO solver
used (C = Hs'Hs/N, b = Hs'y/N), so they are direct, deterministic competitors (J = 1 by
construction). Each subset is scored like the paper: unweighted mean of the 8 trees' test
predictions, rounded to the nearest valid distance. Self-check: greedy-QUBO must reproduce
Table 4 (74.11, 76.24, 76.95, 73.40, 76.87).
Part 2: an 8-tree random forest (same outer folds), accuracy over 30 seeds, single-sample
latency (median of 200 calls after 10 warm-ups, 1 thread) and pickled size.
Run from ~/qboost_release/code:  ~/venv_grb/bin/python t25_baselines.py
"""
import warnings; warnings.filterwarnings('ignore')
import glob, json, os, pickle, sys, time, importlib.util
import numpy as np

QD = os.path.expanduser("~/qboost_release/results/qubo_out_v2")
K = 8
VALID = np.arange(3, 20, 2)
TABLE4_GREEDY = [74.11, 76.24, 76.95, 73.40, 76.87]


def to_dist(m):
    return VALID[np.abs(m[:, None] - VALID[None, :]).argmin(1)]


def acc(H, y, S, w=None):
    m = H[:, S].mean(1) if w is None else H[:, S] @ w / K
    return 100.0 * np.mean(to_dist(m) == y)


def energy(C, b, S):
    return float(C[np.ix_(S, S)].sum() - 2 * b[S].sum())


def greedy(C, b, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) - 2 * b + 2 * cross
        d[S] = np.inf
        i = int(np.argmin(d)); S.append(i); cross += C[:, i]
    return sorted(S)


def omp_gram(C, b, k):
    """Orthogonal matching pursuit on the Gram form (X'X = C, X'y = b)."""
    S, r = [], b.copy()
    for _ in range(k):
        c = r.copy(); c[S] = 0
        S.append(int(np.argmax(np.abs(c))))
        coef = np.linalg.solve(C[np.ix_(S, S)], b[S])
        r = b - C[:, S] @ coef
    return sorted(S), coef[np.argsort(S)]


def _cd_lasso(C, b, alpha, nonneg, w0=None, iters=3000, tol=1e-10):
    """Coordinate descent for 1/2 w'Cw - b'w + alpha*|w|_1 (Gram form)."""
    n = len(b); w = np.zeros(n) if w0 is None else w0.copy(); d = np.diag(C).copy()
    g = C @ w
    for _ in range(iters):
        mx = 0.0
        for i in range(n):
            if d[i] <= 0: continue
            rho = b[i] - (g[i] - d[i] * w[i])
            z = np.sign(rho) * max(abs(rho) - alpha, 0.0) / d[i]
            if nonneg: z = max(z, 0.0)
            if z != w[i]:
                g += C[:, i] * (z - w[i]); mx = max(mx, abs(z - w[i])); w[i] = z
        if mx < tol: break
    return w


def lasso_k(C, b, k, nonneg=False):
    """Bisection on alpha until exactly k nonzero weights (else nearest above k, top-k by |w|)."""
    C = C + 1e-10 * np.eye(len(b))
    hi = float(np.max(np.abs(b))); lo = 0.0; best = None; w = None
    for _ in range(60):
        a = 0.5 * (lo + hi); w = _cd_lasso(C, b, a, nonneg, w)
        nz = int((np.abs(w) > 1e-12).sum())
        if nz == k: best = (w.copy(), "exact"); break
        if nz > k: lo = a; best = (w.copy(), f"top-{k} of {nz}") if best is None or "top" in best[1] else best
        else: hi = a
    if best is None: best = (w.copy(), "fallback")
    w, note = best
    S = sorted(int(i) for i in np.argsort(-np.abs(w))[:k])
    return S, w[S], note


rows = []
for f in range(5):
    C = np.load(f"{QD}/C_fold{f}.npy"); C = (C + C.T) / 2
    b = np.load(f"{QD}/b_fold{f}.npy")
    H = np.load(f"{QD}/H_test_fold{f}.npy"); y = np.load(f"{QD}/y_test_fold{f}.npy").astype(int)
    Sg = greedy(C, b, K); So, wo = omp_gram(C, b, K)
    Sl, wl, note = lasso_k(C, b, K); Sn, wn, noten = lasso_k(C, b, K, nonneg=True)
    r = dict(fold=f, n_test=len(y), M=H.shape[1],
             greedy_acc=acc(H, y, Sg), greedy_E=energy(C, b, Sg),
             omp_acc=acc(H, y, So), omp_acc_weighted=acc(H, y, So, wo),
             omp_E=energy(C, b, So), omp_overlap_greedy=len(set(So) & set(Sg)),
             lasso_acc=acc(H, y, Sl), lasso_acc_weighted=acc(H, y, Sl, wl), lasso_E=energy(C, b, Sl), lasso_note=note,
             nnlasso_acc=acc(H, y, Sn), nnlasso_acc_weighted=acc(H, y, Sn, wn), nnlasso_E=energy(C, b, Sn), nnlasso_note=noten,
             lasso_overlap_greedy=len(set(Sl) & set(Sg)),
             unpruned_acc=acc(H, y, list(range(H.shape[1]))),
             greedy_S=Sg, omp_S=So, lasso_S=Sl, nnlasso_S=Sn)
    rows.append(r)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith('_S')}), flush=True)

g = [r["greedy_acc"] for r in rows]
print("\nSELF-CHECK greedy acc per fold:", [round(x, 2) for x in g], "paper Table 4:", TABLE4_GREEDY,
      "MATCH" if np.allclose(g, TABLE4_GREEDY, atol=0.01) else "MISMATCH -> scoring differs, do not use")
for k in ["greedy_acc", "omp_acc", "omp_acc_weighted", "lasso_acc", "lasso_acc_weighted", "nnlasso_acc", "nnlasso_acc_weighted", "unpruned_acc"]:
    print(f"mean {k}: {np.mean([r[k] for r in rows]):.2f}")

# ---------- part 2: 8-tree random forest ----------
rf = {}
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import StratifiedKFold
    here = os.path.dirname(os.path.abspath(__file__))
    cand = glob.glob(os.path.join(here, "03b_build_qboost_qubo_v2.py")) + glob.glob(os.path.expanduser("~/mits_qboost_20260724/03b_build_qboost_qubo_v2.py"))
    csv = (glob.glob(os.path.expanduser("~/qboost_release/results/mits_features_v2.csv")) + glob.glob(os.path.expanduser("~/mits_qboost_20260724/mits_features_v2.csv")))[0]
    spec = importlib.util.spec_from_file_location("m", cand[0]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    X, yy = m.load(csv); X = np.asarray(X, float); yy = np.asarray(yy).astype(int)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    accs, lat, size = [], [], []
    for f, (tr, te) in enumerate(skf.split(X, yy)):
        yt = np.load(f"{QD}/y_test_fold{f}.npy").astype(int)
        if len(te) != len(yt) or not np.array_equal(yy[te], yt):
            print(f"fold {f}: split does not match qubo_out_v2 y_test -> RF numbers not comparable"); continue
        fa = []
        for s in range(30):
            mdl = RandomForestRegressor(n_estimators=8, random_state=s, n_jobs=1).fit(X[tr], yy[tr])
            fa.append(100.0 * np.mean(to_dist(mdl.predict(X[te])) == yy[te]))
        accs.append(fa)
        if f == 0:
            mdl = RandomForestRegressor(n_estimators=8, random_state=0, n_jobs=1).fit(X[tr], yy[tr])
            x1 = X[te[:1]]
            for _ in range(10): mdl.predict(x1)
            ts = []
            for _ in range(200):
                t0 = time.perf_counter(); mdl.predict(x1); ts.append(time.perf_counter() - t0)
            lat = float(np.median(ts) * 1e6); size = len(pickle.dumps(mdl, protocol=pickle.HIGHEST_PROTOCOL)) / 1024
    accs = np.array(accs)
    rf = dict(folds=int(accs.shape[0]), acc_mean=float(accs.mean()), acc_sd_over_folds=float(accs.mean(1).std(ddof=1)),
              acc_per_fold=[round(float(x), 2) for x in accs.mean(1)], latency_us_fold0=lat, size_kb_fold0=size)
    print("\nRF-8:", json.dumps(rf))
except Exception as e:
    print("RF part failed:", repr(e))

json.dump(dict(per_fold=rows, rf8=rf), open("t25_baselines.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print("wrote t25_baselines.json")
