"""
r8_functional_agreement.py  --  run in ~/mits_qboost_20260724 (no D-Wave calls, ~1-5 min)

For every stored set of repeated runs (solver x fold), computes:
  J      mean pairwise Jaccard of the selected subsets (check vs the paper)
  AGREE  mean pairwise functional agreement: fraction of test samples on which two
         runs' subsets give the SAME rounded mean-vote prediction
  RAND   the same agreement for random 8-tree subsets of the same pool (baseline)
Also (V-B on all folds): Spearman correlation between each run's mean Jaccard to the
other runs of its formulation/fold and that run's test accuracy (earlier-input D-Wave).

Usage:  python3 r8_functional_agreement.py > r8_log.txt 2>&1 ; tail -n 60 r8_log.txt
"""
import glob, itertools, json, os, re
import numpy as np
from scipy import stats

HOME = os.path.expanduser("~")
MITS_CL = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19], float)
WINE_CL = np.array([3, 4, 5, 6, 7, 8], float)
rng = np.random.default_rng(2026)

def rnd(p, cl): return cl[np.abs(np.atleast_1d(p)[:, None] - cl[None, :]).argmin(1)]
def pred(H, S, cl): return rnd(H[:, list(S)].mean(1), cl)
def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / len(a | b) if (a | b) else 1.0

def find_runs(obj, path=()):
    """Yield (path, [subsets]) for every list that looks like a list of runs."""
    if isinstance(obj, dict):
        for k, v in obj.items(): yield from find_runs(v, path + (str(k),))
    elif isinstance(obj, list) and len(obj) >= 3:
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

def label_of(path):
    return "/".join(p for p in path if not re.fullmatch(r"[0-9]+|fold_?[0-9]", p) and p not in ("runs",)) or "runs"

def analyse(name, H, y, cl, subsets):
    J = np.mean([jac(a, b) for a, b in itertools.combinations(subsets, 2)])
    P = [pred(H, S, cl) for S in subsets]
    AG = np.mean([(p == q).mean() for p, q in itertools.combinations(P, 2)])
    k = int(round(np.median([len(S) for S in subsets])))
    R = [pred(H, rng.choice(H.shape[1], k, replace=False), cl) for _ in range(200)]
    RA = np.mean([(R[i] == R[j]).mean() for i, j in rng.integers(0, 200, (1000, 2)) if i != j])
    acc = np.mean([(p == y).mean() * 100 for p in P])
    return dict(J=float(J), agree=float(AG), rand=float(RA), acc=float(acc), n=len(subsets), k=k)

def load_H(qdir, f):
    hp, yp = f"{qdir}/H_test_fold{f}.npy", f"{qdir}/y_test_fold{f}.npy"
    return (np.load(hp), np.load(yp)) if os.path.exists(hp) and os.path.exists(yp) else (None, None)

SOURCES = [  # dataset tag, json glob, H/y dir, classes
    ("MITS-current", "r5p_sa_mits_v2.json", "qubo_out_v2", MITS_CL),
    ("MITS-current", "r5t_tabu_mits_v2.json", "qubo_out_v2", MITS_CL),
    ("MITS-current", "scip_repeat_v2/*.json", "qubo_out_v2", MITS_CL),
    ("Wine", "r5w2_wine_pool.json", "qubo_wine_t11", WINE_CL),
    ("MITS-earlier", "full_stability_all_folds/all_folds_results.json", "qubo_out", MITS_CL),
    ("MITS-earlier", "scip_repeat/*.json", "qubo_out", MITS_CL),
]
results, earlier_runs = [], {}
print("=== discovery ===")
for ds, pattern, qdir, cl in SOURCES:
    files = sorted(glob.glob(pattern))
    if not files: print(f"[missing] {pattern}"); continue
    for fp in files:
        try: obj = json.load(open(fp))
        except Exception as e: print(f"[unreadable] {fp}: {e}"); continue
        found = list(find_runs(obj))
        print(f"{fp}: {len(found)} run-lists -> " + ", ".join(f"{label_of(p)}@f{fold_of(p, fp)}(n={len(s)})" for p, s in found[:12]))
        for p, subs in found:
            f = fold_of(p, fp)
            if f is None: continue
            H, y = load_H(qdir, f)
            if H is None: print(f"   [no H_test for {qdir} fold {f}]"); continue
            lab = f"{re.sub(r'_?fold_?[0-9]', '', os.path.basename(fp).split('.')[0])}:{label_of(p)}"
            r = analyse(lab, H, y, cl, subs); r.update(dataset=ds, solver=lab, fold=f); results.append(r)
            if ds == "MITS-earlier" and "full_stability" in fp: earlier_runs[(label_of(p), f)] = (subs, H, y)

# Wine D-Wave calls (4 per formulation per fold)
wl = os.path.join(HOME, "qec_p1", "wine_pilot_runs.jsonl")
if os.path.exists(wl):
    log = [json.loads(l) for l in open(wl) if l.strip()]
    for fm in sorted({r["formulation"] for r in log}):
        for f in range(5):
            subs = [r["selected"] for r in log if r["formulation"] == fm and r["fold"] == f]
            H, y = load_H("qubo_wine_t11", f)
            if len(subs) >= 2 and H is not None:
                r = analyse(f"dwave_{fm}", H, y, WINE_CL, subs); r.update(dataset="Wine", solver=f"dwave_{fm}", fold=f); results.append(r)
else:
    print(f"[missing] {wl}")

print("\n=== per solver: five-fold means (J | functional agreement | random-subset agreement | acc) ===")
groups = {}
for r in results: groups.setdefault((r["dataset"], r["solver"]), []).append(r)
for (ds, s), rs in sorted(groups.items()):
    m = lambda k: np.mean([x[k] for x in rs])
    print(f"{ds:13s} {s:55s} folds={len(rs)} n={rs[0]['n']:3d} k={rs[0]['k']:2d} | J {m('J'):.3f} | AGREE {m('agree'):.3f} | RAND {m('rand'):.3f} | acc {m('acc'):.2f}")

print("\n=== V-B on all folds: run's mean Jaccard to its peers vs its accuracy (earlier-input D-Wave) ===")
for (lab, f), (subs, H, y) in sorted(earlier_runs.items()):
    typ = [np.mean([jac(subs[i], subs[j]) for j in range(len(subs)) if j != i]) for i in range(len(subs))]
    acc = [(pred(H, S, MITS_CL) == y).mean() * 100 for S in subs]
    rho, p = stats.spearmanr(typ, acc)
    print(f"{lab:40s} fold {f}: n={len(subs)} Spearman rho={rho:+.3f} p={p:.3f}")

json.dump({"results": results}, open("r8_functional_agreement.json", "w"), indent=1)
print("\nSaved r8_functional_agreement.json")
