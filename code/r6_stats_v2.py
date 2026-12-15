"""R6: all statistics for the revised paper. Run after R4 finishes."""
import json, glob, itertools, os, numpy as np
from scipy import stats
np.random.seed(0)
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b)) if (a or b) else 1.0
def mean_j(runs): return float(np.mean([J(a, b) for a, b in itertools.combinations(runs, 2)]))
def boot_j(runs, B=5000):
    n, vals = len(runs), []
    for _ in range(B):
        idx = np.random.randint(0, n, n)
        js = [J(runs[i], runs[j]) for a, i in enumerate(idx) for j in idx[a+1:] if i != j]
        if js: vals.append(np.mean(js))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
def paired(a, b, margin=3.0):
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d); m, sd = d.mean(), d.std(ddof=1)
    out = {"diff": round(float(m), 3), "cohen_d": round(float(m / sd), 2) if sd > 0 else None}
    for tag, se in (("naive", sd / np.sqrt(n)), ("corrected", sd / np.sqrt(n) * 1.5)):
        t = m / se if se > 0 else np.inf
        p = float(2 * stats.t.sf(abs(t), n - 1))
        tost = float(max(stats.t.sf((m + margin) / se, n - 1), stats.t.sf((margin - m) / se, n - 1)))
        h = stats.t.ppf(0.95, n - 1) * se
        out[tag] = {"t": round(float(t), 3), "p": round(p, 4), "tost_p": round(tost, 4),
                    "ci90": [round(float(m - h), 2), round(float(m + h), 2)]}
    return out
def holm(ps):
    order = np.argsort(ps); adj = np.zeros(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return [round(float(x), 4) for x in adj]
def find(d, names):
    for n in names:
        if isinstance(d, dict) and n in d: return d[n]
    return None
def energy(Q, S):
    s = set(S); return float(sum(v for (i, j), v in Q.items() if i in s and j in s))

R = {}
r3 = json.load(open("r3a_classical_v2.json"))["per_fold"]
sa = json.load(open("r5p_sa_mits_v2.json"))
greedy = [r["greedy_qubo_k8"] for r in r3]
sa_acc = [sa[str(f)]["sa_acc_mean"] for f in range(5)]
scip_acc, scip_J, scip_ci, scip_E, hvs = [], [], [], [], []
for f in range(5):
    Q = {tuple(map(int, k.split(","))): v for k, v in json.load(open(f"qubo_out_v2/qubo_fold{f}.json")).items()}
    p = f"scip_repeat_v2/scip_repeat_fold{f}.json"
    if os.path.exists(p):
        d = json.load(open(p)); runs = find(d, ["runs", "subsets", "selected"]); accs = find(d, ["accs", "accuracies", "acc"])
        scip_J.append(mean_j(runs)); scip_ci.append(boot_j(runs)); scip_acc.append(float(np.mean(accs)))
        scip_E.append(float(np.mean([energy(Q, S) for S in runs])))
    h = f"scip_hvs_v2_fold{f}.json"
    if os.path.exists(h):
        d = json.load(open(h)); hvs.append({"hardJ": d["hard"]["jaccard_mean"], "softJ": d["soft"]["jaccard_mean"],
                                            "gap": d["gap"], "soft_size_median": float(np.median(d["soft"]["cardinality"]))})
R["mits_accuracy_means"] = {"unpruned": np.mean([r["unpruned"] for r in r3]), "greedy_qubo_k8": np.mean(greedy),
                            "sa_soft": np.mean(sa_acc), "scip_hard": np.mean(scip_acc) if scip_acc else None,
                            "topk": {k: np.mean([r[f"topk_{k}"] for r in r3]) for k in (1, 2, 4, 8, 16, 32)}}
tests = {"SA vs greedy": paired(sa_acc, greedy)}
if len(scip_acc) == 5:
    tests["SCIP vs greedy"] = paired(scip_acc, greedy); tests["SCIP vs SA"] = paired(scip_acc, sa_acc)
    sa_J = [sa[str(f)]["sa_jaccard"] for f in range(5)]
    tests["Jaccard SCIP(hard) vs SA(soft)"] = paired(scip_J, sa_J, margin=0)
for tag in ("naive", "corrected"):
    names = list(tests); adj = holm([tests[n][tag]["p"] for n in names])
    for n, a in zip(names, adj): tests[n][tag]["holm_p"] = a
R["mits_tests"] = tests
R["mits_reproducibility"] = {"sa_soft_J": [sa[str(f)]["sa_jaccard"] for f in range(5)], "scip_hard_J": scip_J,
                             "scip_hard_J_ci95": scip_ci, "scip_hard_vs_soft": hvs,
                             "hvs_gap_mean": float(np.mean([x["gap"] for x in hvs])) if hvs else None}
R["mits_energy"] = {"greedy": [sa[str(f)]["greedy_energy"] for f in range(5)],
                    "sa_mean": [sa[str(f)]["sa_energy_mean"] for f in range(5)],
                    "sa_best": [sa[str(f)]["sa_energy_best"] for f in range(5)], "scip_mean": scip_E}

w = [json.loads(l) for l in open(os.path.expanduser("~/qec_p1/wine_pilot_runs.jsonl"))]
wJ = {fm: [mean_j([r["selected"] for r in w if r["fold"] == f and r["formulation"] == fm]) for f in range(5)] for fm in ("plain_qubo", "cqm")}
wA = {fm: [float(np.mean([r["accuracy"] for r in w if r["fold"] == f and r["formulation"] == fm])) for f in range(5)] for fm in ("plain_qubo", "cqm")}
R["wine_dwave"] = {"J": wJ, "acc": wA, "jaccard_test": paired(wJ["cqm"], wJ["plain_qubo"], margin=0),
                   "acc_test": paired(wA["cqm"], wA["plain_qubo"])}
for ds in ("wine", "synth"):
    per = []
    for f in range(5):
        p = os.path.expanduser(f"~/qec_v2/s8_{ds}_f{f}.json")
        if not os.path.exists(p): continue
        d = json.load(open(p)); arm = lambda a: [r["S"] for r in d if r["arm"] == a]
        per.append({"scip_hard": mean_j(arm("SCIP_hard")), "scip_soft": mean_j(arm("SCIP_soft")),
                    "tabu_soft": mean_j(arm("tabu_soft")), "tabu_quadpen": mean_j(arm("tabu_quadpen"))})
    if per: R[f"{ds}_classical_hvs"] = {"per_fold": per, "scip_gap_mean": float(np.mean([x["scip_hard"] - x["scip_soft"] for x in per]))}

json.dump(R, open("r6_stats_v2.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4)))
