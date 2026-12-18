"""R6 final: every statistic for the revised paper. Safe to rerun; skips missing inputs.
Run from anywhere: input files are looked up in the working directory, results/, code/, wine_dwave/
and mits_dwave_earlier_inputs/ of this repository. MITS label arrays (y_*.npy) are not redistributed;
rebuild them as described in README.md before rerunning the MITS sections."""
import json, glob, itertools, os, numpy as np
from scipy import stats
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
_DIRS = [os.getcwd(), os.path.join(_ROOT, "results"), _HERE, os.path.join(_ROOT, "wine_dwave"),
         os.path.join(_ROOT, "mits_dwave_earlier_inputs"), os.path.join(_ROOT, "results", "dwave_mits")]
def P(name):
    for d_ in _DIRS:
        q = os.path.join(d_, name)
        if os.path.exists(q): return q
    return name
def PG(pattern):
    for d_ in _DIRS:
        hits = sorted(glob.glob(os.path.join(d_, pattern)))
        if hits: return hits
    return []
np.random.seed(0)
Jf = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b)) if (a or b) else 1.0
mj = lambda runs: float(np.mean([Jf(a, b) for a, b in itertools.combinations(runs, 2)])) if len(runs) > 1 else float("nan")
def boot(runs, B=3000):
    n, v = len(runs), []
    for _ in range(B):
        ix = np.random.randint(0, n, n); js = [Jf(runs[i], runs[j]) for a, i in enumerate(ix) for j in ix[a+1:] if i != j]
        if js: v.append(np.mean(js))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
def paired(a, b, margin=3.0):
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d); m, sd = d.mean(), d.std(ddof=1); o = {"diff": round(m, 3), "pos_folds": int((d > 0).sum())}
    for tag, se in (("naive", sd/np.sqrt(n)), ("corr", sd/np.sqrt(n)*1.5)):
        t = m/se if se > 0 else np.inf; h = stats.t.ppf(.95, n-1)*se
        o[tag] = {"t": round(float(t), 2), "p": round(float(2*stats.t.sf(abs(t), n-1)), 4),
                  "tost_p": round(float(max(stats.t.sf((m+margin)/se, n-1), stats.t.sf((margin-m)/se, n-1))), 4),
                  "ci90": [round(float(m-h), 2), round(float(m+h), 2)]}
    return o
def holm(ps):
    o, adj, run = np.argsort(ps), [0]*len(ps), 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps)-r)*ps[i])); adj[i] = round(float(run), 4)
    return adj
def Qnl(C, b):  # QUBO without lambda
    M = len(b); Q = {(i, i): C[i, i]-2*b[i] for i in range(M)}; Q.update({(i, j): 2*C[i, j] for i in range(M) for j in range(i+1, M)}); return Q
E = lambda Q, S: float(sum(v for (i, j), v in Q.items() if i in set(S) and j in set(S)))
VAL = np.array([3,5,7,9,11,13,15,17,19]); rd = lambda p: VAL[np.abs(np.atleast_1d(p)[:,None]-VAL[None,:]).argmin(1)]
accd = lambda H, y, S: float((rd(H[:, S].mean(1)) == y).mean()*100)
R = {}

# ---------- MITS classical (current inputs) ----------
r3 = json.load(open(P("r3a_classical_v2.json")))["per_fold"]; sa = json.load(open(P("r5p_sa_mits_v2.json"))); tb = json.load(open(P("r5t_tabu_mits_v2.json")))
arms = {k: {"J": [], "acc": [], "E": []} for k in ("greedy", "sa_soft", "tabu_soft", "tabu_quadpen", "scip_hard_29", "scip_hard_42", "scip_soft_42")}
scip21, ci29 = [], []
for f in range(5):
    Q = Qnl(np.load(P(f"qubo_out_v2/C_fold{f}.npy")), np.load(P(f"qubo_out_v2/b_fold{f}.npy")))
    H = np.load(P(f"qubo_out_v2/H_test_fold{f}.npy")); y = np.load(P(f"qubo_out_v2/y_test_fold{f}.npy"))
    g = sa[str(f)]["greedy_subset"]; arms["greedy"]["J"].append(1.0); arms["greedy"]["acc"].append(accd(H, y, g)); arms["greedy"]["E"].append(E(Q, g))
    for nm, runs in (("sa_soft", [x["subset"] for x in sa[str(f)]["sa_runs"]]), ("tabu_soft", [x["subset"] for x in tb[str(f)]["tabu_soft"]["runs"]]),
                     ("tabu_quadpen", [x["subset"] for x in tb[str(f)]["tabu_quadpen"]["runs"]])):
        arms[nm]["J"].append(mj(runs)); arms[nm]["acc"].append(float(np.mean([accd(H, y, S) for S in runs]))); arms[nm]["E"].append(float(np.mean([E(Q, S) for S in runs])))
    p = f"scip_repeat_v2/scip_repeat_fold{f}.json"
    if os.path.exists(P(p)):
        d = json.load(open(P(p))); runs = d.get("selections") or d.get("runs") or d.get("subsets") or d.get("selected")
        arms["scip_hard_29"]["J"].append(mj(runs)); ci29.append(boot(runs)); arms["scip_hard_29"]["acc"].append(float(np.mean([accd(H, y, S) for S in runs]))); arms["scip_hard_29"]["E"].append(float(np.mean([E(Q, S) for S in runs])))
    p = f"scip_hvs_v2_fold{f}.json"
    if os.path.exists(P(p)):
        d = json.load(open(P(p)))
        for arm, key in (("hard", "scip_hard_42"), ("soft", "scip_soft_42")):
            runs = d[arm].get("selections") or d[arm].get("runs") or d[arm].get("subsets") or d[arm].get("selected")
            if runs: arms[key]["J"].append(mj(runs)); arms[key]["acc"].append(float(np.mean([accd(H, y, S) for S in runs]))); arms[key]["E"].append(float(np.mean([E(Q, S) for S in runs])))
            else: arms[key]["J"].append(d[arm]["jaccard_mean"])
    fs = PG(f"exact_solver_v2/fold{f}/*.json")
    if fs: scip21.append({k: v for k, v in json.load(open(fs[0])).items() if not isinstance(v, (list, dict))})
R["mits_classical"] = {k: {kk: [round(x, 4) for x in vv] for kk, vv in v.items()} for k, v in arms.items()}
R["mits_classical_means"] = {k: {kk: (round(float(np.mean(vv)), 4) if vv else None) for kk, vv in v.items()} for k, v in arms.items()}
R["mits_scip29_ci95"] = ci29; R["mits_scip21_single"] = scip21
R["mits_unpruned"] = round(float(np.mean([r["unpruned"] for r in r3])), 2); R["mits_topk"] = {k: round(float(np.mean([r[f"topk_{k}"] for r in r3])), 2) for k in (1, 2, 4, 8, 16, 32)}
T = {}
for nm in ("sa_soft", "tabu_soft", "scip_hard_29"):
    if len(arms[nm]["acc"]) == 5: T[f"acc {nm} vs greedy"] = paired(arms[nm]["acc"], arms["greedy"]["acc"])
if len(arms["scip_hard_42"]["J"]) == 5: T["J scip hard vs soft (42)"] = paired(arms["scip_hard_42"]["J"], arms["scip_soft_42"]["J"], 0)
for tag in ("naive", "corr"):
    ks = [k for k in T if k.startswith("acc")]; adj = holm([T[k][tag]["p"] for k in ks])
    for k, a in zip(ks, adj): T[k][tag]["holm"] = a
R["mits_classical_tests"] = T

# ---------- MITS D-Wave (earlier input set) ----------
p = "full_stability_all_folds/all_folds_results.json"
if os.path.exists(P(p)):
    d = json.load(open(P(p))); dw = {"plain_J": [], "cqm_J": [], "plain_acc": [], "cqm_acc": [], "plain_E": [], "cqm_E": [], "plain_std": [], "cqm_std": []}
    for f in sorted(d, key=int):
        Qo = Qnl(np.load(P(f"qubo_out/C_fold{f}.npy")), np.load(P(f"qubo_out/b_fold{f}.npy")))
        for fm, k in (("plain_qubo", "plain"), ("cqm", "cqm")):
            runs = d[f][fm]["runs"]; dw[f"{k}_J"].append(mj(runs)); dw[f"{k}_acc"].append(d[f][fm]["mean"]); dw[f"{k}_std"].append(d[f][fm]["std"])
            dw[f"{k}_E"].append(float(np.mean([E(Qo, S) for S in runs])))
    R["mits_dwave_earlier"] = {k: [round(x, 4) for x in v] for k, v in dw.items()}
    R["mits_dwave_tests"] = {"J cqm-plain": paired(dw["cqm_J"], dw["plain_J"], 0), "acc cqm-plain": paired(dw["cqm_acc"], dw["plain_acc"]),
                             "E cqm-plain (neg=cqm better)": paired(dw["cqm_E"], dw["plain_E"], 0)}
    old = [f"scip_repeat/scip_repeat_fold{f}.json" for f in range(5)]
    if all(os.path.exists(P(x)) for x in old):
        sj = [json.load(open(P(x)))["jaccard_mean"] for x in old]
        share = [(s - p_)/(c - p_) for s, p_, c in zip(sj, dw["plain_J"], dw["cqm_J"])]
        R["mits_dwave_threeway"] = {"scip_J": [round(x, 3) for x in sj], "constraint_share": [round(x, 3) for x in share],
                                    "share_of_means": round((np.mean(sj)-np.mean(dw["plain_J"]))/(np.mean(dw["cqm_J"])-np.mean(dw["plain_J"])), 3),
                                    "residual_cqm_minus_scip": paired(dw["cqm_J"], sj, 0)}

# ---------- Wine, identical instance ----------
w = json.load(open(P("r5w2_wine_pool.json"))); log = [json.loads(l) for l in open(P("wine_pilot_runs.jsonl"))]
wine = {k: {"J": [], "acc": [], "E": []} for k in ("dwave_plain", "dwave_cqm", "tabu_soft", "tabu_quadpen", "sa_soft", "greedy", "scip_hard", "scip_soft")}
for f in range(5):
    fw = w[str(f)]
    for fm, k in (("plain_qubo", "dwave_plain"), ("cqm", "dwave_cqm")):
        rs = [r for r in log if r["fold"] == f and r["formulation"] == fm]
        wine[k]["J"].append(mj([r["selected"] for r in rs])); wine[k]["acc"].append(float(np.mean([r["accuracy"] for r in rs]))); wine[k]["E"].append(float(np.mean(fw["dwave_E_noλ"][fm])))
    for k in ("tabu_soft", "tabu_quadpen", "sa_soft"):
        rs = fw["arms"][k]; wine[k]["J"].append(mj([x["subset"] for x in rs])); wine[k]["acc"].append(float(np.mean([x["acc"] for x in rs]))); wine[k]["E"].append(float(np.mean([x["E"] for x in rs])))
    wine["greedy"]["J"].append(1.0); wine["greedy"]["acc"].append(fw["greedy"]["acc"]); wine["greedy"]["E"].append(fw["greedy"]["E"])
    p = f"scip_hvs_wine_t11_fold{f}.json"
    if os.path.exists(P(p)):
        d = json.load(open(P(p))); Qw = Qnl(np.load(P(f"qubo_wine_t11/C_fold{f}.npy")), np.load(P(f"qubo_wine_t11/b_fold{f}.npy")))
        for arm, k in (("hard", "scip_hard"), ("soft", "scip_soft")):
            runs = d[arm].get("selections") or d[arm].get("runs") or d[arm].get("subsets") or d[arm].get("selected")
            wine[k]["J"].append(mj(runs) if runs else d[arm]["jaccard_mean"])
            if runs:
                wine[k]["E"].append(float(np.mean([E(Qw, S) for S in runs])))
                # Wine labels are quality scores 3-8: snap to the Wine class grid, not the MITS distance grid (VAL)
                Hw = np.load(P(f"qubo_wine_t11/H_test_fold{f}.npy")); yw = np.load(P(f"qubo_wine_t11/y_test_fold{f}.npy"))
                CLw = np.sort(np.unique(yw)); rw = lambda v: CLw[np.abs(np.atleast_1d(v)[:, None]-CLw[None, :]).argmin(1)]
                wine[k]["acc"].append(float(np.mean([(rw(Hw[:, S].mean(1)) == yw).mean()*100 for S in runs])))
R["wine_same_pool"] = {k: {kk: [round(x, 4) for x in vv] for kk, vv in v.items()} for k, v in wine.items()}
R["wine_tests"] = {"J cqm-plain": paired(wine["dwave_cqm"]["J"], wine["dwave_plain"]["J"], 0), "acc cqm-plain": paired(wine["dwave_cqm"]["acc"], wine["dwave_plain"]["acc"]),
                   "E cqm-plain (neg=cqm better)": paired(wine["dwave_cqm"]["E"], wine["dwave_plain"]["E"], 0)}
if len(wine["scip_hard"]["J"]) == 5: R["wine_tests"]["J scip hard-soft"] = paired(wine["scip_hard"]["J"], wine["scip_soft"]["J"], 0)

# ---------- energy gap vs reproducibility (mechanism) ----------
pts = []
for block, src in (("mits", arms), ("wine", wine)):
    for f in range(5):
        # main solver runs only; the 20 x 60 s SCIP hard-vs-soft control runs are excluded (as in the paper).
        # Energies rounded to 1e-9 so that floating-point summation noise does not break ties between identical subsets.
        es = {k: round(v["E"][f], 9) for k, v in src.items() if len(v["E"]) == 5 and k not in ("greedy", "scip_hard_42", "scip_soft_42", "scip_hard", "scip_soft")}
        if not es: continue
        best = min(es.values())
        for k, e in es.items(): pts.append((block, k, f, e - best, src[k]["J"][f]))
if pts:
    for b in ("mits", "wine"):
        q = [p_ for p_ in pts if p_[0] == b]
        if q:
            r_ = stats.spearmanr([p_[3] for p_ in q], [p_[4] for p_ in q])
            R[f"spearman_{b}"] = {"n_points": len(q), "rho": round(float(r_.statistic), 3), "p": round(float(r_.pvalue), 5)}
    rho = stats.spearmanr([p_[3] for p_ in pts], [p_[4] for p_ in pts])
    R["mechanism_energy_gap_vs_J"] = {"n_points": len(pts), "spearman_rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 5),
                                      "per_solver_mean_gap_and_J": {f"{b}:{k}": (round(float(np.mean([p_[3] for p_ in pts if p_[0]==b and p_[1]==k])), 5),
                                                                                  round(float(np.mean([p_[4] for p_ in pts if p_[0]==b and p_[1]==k])), 3))
                                                                     for b, k in sorted(set((p_[0], p_[1]) for p_ in pts))}}

# ---------- Table 10 ----------
t10 = {}
for nm, fp in (("wine", "wine_result.json"), ("synthetic", "synth_result.json")):
    fp = P(fp)
    if os.path.exists(fp): b_ = json.load(open(fp))["pools"]["baseline"]; t10[nm] = {k: b_[k] for k in ("gap_mean", "gap_std", "folds_positive")}
if "J scip hard vs soft (42)" in T: t10["mits_current_inputs"] = T["J scip hard vs soft (42)"]
fp = P("diverse_pool_result.json")
if os.path.exists(fp): b_ = json.load(open(fp))["pools"]["baseline"]; t10["mits_earlier_inputs"] = {k: b_[k] for k in ("gap_mean", "gap_std", "folds_positive")}
R["table10"] = t10

json.dump(R, open(os.path.join(_ROOT, "results", "r6_final.json"), "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4)))
