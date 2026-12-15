"""
r9_degeneracy_diversity.py  --  run in ~/mits_qboost_20260724 (no D-Wave calls, ~5-15 min)

#1 Near-degeneracy: pool every distinct subset found by any solver in a fold, score it with
   the QUBO energy without lambda (E = w'Cw - 2b'w), and count distinct subsets within
   eps of the best found (eps = 1e-4, 1e-3, 1e-2); report how dissimilar they are.
#6 Scale: express each solver's mean gap to the best in units of the s.d. of the energy of
   20,000 random subsets of the same size (and the random median's distance to the best).
#10 Diversity: mean pairwise correlation of tree test predictions and the effective number of
   independent trees M_eff = M / (1 + (M-1) rho), for every pool; for the current MITS pool
   also root-split features, after verifying a rebuild against the stored predictions.

Usage:  python3 r9_degeneracy_diversity.py > r9_log.txt 2>&1 ; tail -n 70 r9_log.txt
"""
import glob, importlib.util, itertools, json, os, re
import numpy as np

HOME = os.path.expanduser("~")
rng = np.random.default_rng(2026)
EPS = (1e-4, 1e-3, 1e-2)

def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / len(a | b) if (a | b) else 1.0

def find_runs(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items(): yield from find_runs(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) >= 2:
        subs = []
        for el in obj:
            if isinstance(el, dict):
                s = el.get("subset", el.get("selected", el.get("selection")))
                if isinstance(s, list) and all(isinstance(i, int) for i in s): subs.append(s)
            elif isinstance(el, list) and el and all(isinstance(i, int) for i in el) and len(el) <= 64:
                subs.append(el)
        if len(subs) == len(obj): yield path, subs
        else:
            for i, el in enumerate(obj):
                if isinstance(el, (dict, list)): yield from find_runs(el, path + (str(i),))

def fold_of(path, fname=""):
    for p in path:
        if re.fullmatch(r"[0-4]", p): return int(p)
        m = re.fullmatch(r"fold_?([0-4])", p)
        if m: return int(m.group(1))
    m = re.search(r"fold_?([0-4])", fname)
    return int(m.group(1)) if m else None

def label_of(fp, path):
    base = re.sub(r"_?fold_?[0-9]", "", os.path.basename(fp).split(".")[0])
    rest = "/".join(p for p in path if not re.fullmatch(r"[0-9]+|fold_?[0-9]", p) and p not in ("runs", "arms"))
    return f"{base}:{rest or 'runs'}"

def energy_many(C, b, S):
    S = np.asarray(S); return C[S[:, :, None], S[:, None, :]].sum((1, 2)) - 2 * b[S].sum(1)

DATA = {  # dataset -> (qubo dir, run files, extra loader)
    "MITS-current": ("qubo_out_v2", ["r5p_sa_mits_v2.json", "r5t_tabu_mits_v2.json", "scip_repeat_v2/*.json"]),
    "Wine":         ("qubo_wine_t11", ["r5w2_wine_pool.json"]),
    "MITS-earlier": ("qubo_out", ["full_stability_all_folds/all_folds_results.json", "scip_repeat/*.json"]),
}
runs = {}  # (dataset, fold) -> {solver: [subsets]}
for ds, (qdir, pats) in DATA.items():
    for pat in pats:
        for fp in sorted(glob.glob(pat)):
            try: obj = json.load(open(fp))
            except Exception as e: print(f"[unreadable] {fp}: {e}"); continue
            for p, subs in find_runs(obj):
                f = fold_of(p, fp)
                if f is not None: runs.setdefault((ds, f), {})[label_of(fp, p)] = subs
wl = os.path.join(HOME, "qec_p1", "wine_pilot_runs.jsonl")
if os.path.exists(wl):
    for r in (json.loads(l) for l in open(wl) if l.strip()):
        runs.setdefault(("Wine", r["fold"]), {}).setdefault(f"dwave_{r['formulation']}", []).append(r["selected"])

print("=== #1 near-degeneracy and #6 scale, per fold ===")
summary = {}
for (ds, f) in sorted(runs):
    qdir = DATA[ds][0]
    cp, bp = f"{qdir}/C_fold{f}.npy", f"{qdir}/b_fold{f}.npy"
    if not (os.path.exists(cp) and os.path.exists(bp)): print(f"[no C/b] {ds} fold {f}"); continue
    C, b = np.load(cp), np.load(bp); M = len(b)
    solv = runs[(ds, f)]
    allsubs = {tuple(sorted(s)) for ss in solv.values() for s in ss}
    allsubs = sorted(allsubs); E = energy_many(C, b, allsubs) if allsubs else np.array([])
    k = int(np.median([len(s) for s in allsubs]))
    eq = [s for s in allsubs if len(s) == k]; Eq = energy_many(C, b, eq)
    Ebest = Eq.min(); best_by = [n for n, ss in solv.items() if any(abs(energy_many(C, b, [s])[0] - Ebest) < 1e-12 for s in ss if len(s) == k)]
    R = np.array([rng.choice(M, k, replace=False) for _ in range(20000)]); Er = energy_many(C, b, R)
    sd_r, med_r = Er.std(), np.median(Er)
    row = dict(dataset=ds, fold=f, k=k, n_distinct=len(eq), E_best=float(Ebest), best_found_by=best_by,
               rand_sd=float(sd_r), rand_median_gap_in_sd=float((med_r - Ebest) / sd_r), within={}, solver_gap_sd={})
    for e in EPS:
        near = [s for s, x in zip(eq, Eq) if x - Ebest <= e]
        Jn = np.mean([jac(a, c) for a, c in itertools.combinations(near, 2)]) if len(near) > 1 else float("nan")
        row["within"][str(e)] = dict(n=len(near), meanJ=float(Jn))
    for n, ss in solv.items():
        ss = [s for s in ss if len(s) == k]
        if ss: row["solver_gap_sd"][n] = float((energy_many(C, b, ss).mean() - Ebest) / sd_r)
    summary.setdefault(ds, []).append(row)
    w = row["within"]
    print(f"{ds:12s} f{f}: distinct={len(eq):4d}  within 1e-4: {w['1e-4']['n'] if '1e-4' in w else w[str(1e-4)]['n']:3d}  "
          f"1e-3: {w[str(1e-3)]['n']:3d} (J {w[str(1e-3)]['meanJ']:.2f})  1e-2: {w[str(1e-2)]['n']:4d} (J {w[str(1e-2)]['meanJ']:.2f})  "
          f"| random sd {sd_r:.4f}, random median {row['rand_median_gap_in_sd']:.1f} sd above best | best by {best_by}")

print("\n=== #6 mean gap to best-found, in s.d. of random-subset energy (five-fold mean) ===")
for ds, rows in summary.items():
    names = sorted({n for r in rows for n in r["solver_gap_sd"]})
    for n in names:
        g = [r["solver_gap_sd"][n] for r in rows if n in r["solver_gap_sd"]]
        print(f"{ds:12s} {n:50s} gap {np.mean(g):.4f} sd  (folds={len(g)})")
    print(f"{ds:12s} {'random subsets (median)':50s} gap {np.mean([r['rand_median_gap_in_sd'] for r in rows]):.2f} sd")

print("\n=== #10 pool diversity (test predictions) ===")
div = {}
for ds, (qdir, _) in DATA.items():
    rhos = []
    for f in range(5):
        hp = f"{qdir}/H_test_fold{f}.npy"
        if not os.path.exists(hp): continue
        H = np.load(hp); Cr = np.corrcoef(H.T); M = H.shape[1]
        rhos.append(np.nanmean(Cr[np.triu_indices(M, 1)]))
    if rhos:
        rho = float(np.mean(rhos)); M = 128
        div[ds] = dict(rho=rho, rho_range=[float(min(rhos)), float(max(rhos))], M_eff=float(M / (1 + (M - 1) * rho)))
        print(f"{ds:12s} mean pairwise correlation {rho:.3f} (folds {min(rhos):.3f}-{max(rhos):.3f}), M_eff = {div[ds]['M_eff']:.2f}")

print("\n=== #10 root-split features, current MITS pool (rebuild verified against stored predictions) ===")
try:
    from sklearn.model_selection import StratifiedKFold
    spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    X, y = m.load("mits_features_v2.csv")
    import pandas as pd
    cols = [c for c in pd.read_csv("mits_features_v2.csv").columns if c not in ("d", "group")]
    counts, verified = {}, 0
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        pool = m.build_stump_pool(X[tr], y[tr], 128, np.random.default_rng(42 + f), 4, [None])
        Hte = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
        Hs = np.load(f"qubo_out_v2/H_test_fold{f}.npy")
        ok = Hte.shape == Hs.shape and np.allclose(Hte, Hs)
        print(f"fold {f}: rebuild matches stored H_test: {ok}")
        if not ok: continue
        verified += 1
        for s in pool:
            name = cols[s["feat_idx"][s["model"].tree_.feature[0]]] if len(cols) > max(s["feat_idx"]) else str(s["model"].tree_.feature[0])
            counts[name] = counts.get(name, 0) + 1
    if verified:
        tot = sum(counts.values())
        print("root-split shares over verified folds: " + ", ".join(f"{k} {100*v/tot:.1f}%" for k, v in sorted(counts.items(), key=lambda x: -x[1])))
        div["MITS-current"]["root_split_shares"] = {k: v / tot for k, v in counts.items()}
    else:
        print("rebuild not verified on any fold -> root-split shares not reported")
except Exception as e:
    print(f"[root-split step skipped: {e}]")

json.dump({"degeneracy": summary, "diversity": div}, open("r9_degeneracy_diversity.json", "w"), indent=1)
print("\nSaved r9_degeneracy_diversity.json")
