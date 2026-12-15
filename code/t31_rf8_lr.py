"""T31: 8-tree random forest (RF8) under the paper's 5x5 repeated CV and grouped folds, paired with
greedy-QUBO (Nadeau-Bengio corrected test, as in r10b), plus logistic regression alone on grouped folds.
Splits are rebuilt exactly as in r10b_repeated_cv.py; greedy-QUBO per-fold results are read from r10_out.
SELF-CHECKS (must pass before any number is used):
  repeated-CV greedy-QUBO k=8 mean = 75.41 (Table 3); grouped greedy-QUBO k=8 = 35.05 (Table S3);
  RF8 on repetition 42 reproduces t25 (72.75, 77.88, 77.20, 78.98, 78.65); n_test per fold matches r10_out.
Run:  cd ~/qboost_release/code && ~/venv_grb/bin/python t31_rf8_lr.py | tee t31.log
"""
import glob, importlib.util, json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import stats

HOME = os.path.expanduser("~")
OUT = f"{HOME}/qboost_release/results/r10_out"
REPS, KFOLD, SEEDS = [42, 43, 44, 45, 46], 5, range(30)
T25 = [72.75, 77.88, 77.20, 78.98, 78.65]

# locate module and data exactly as the original scripts do (relative names)
for d in [f"{HOME}/qboost_release/code", f"{HOME}/mits_qboost_20260724", f"{HOME}/qboost_release/results"]:
    if os.path.exists(f"{d}/03b_build_qboost_qubo_v2.py"):
        MODDIR = d; break
CSV = next(p for p in [f"{MODDIR}/mits_features_v2.csv", f"{HOME}/qboost_release/results/mits_features_v2.csv",
                       f"{HOME}/mits_qboost_20260724/mits_features_v2.csv"] if os.path.exists(p))
os.chdir(MODDIR)
spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rnd = m.round_to_valid_distance
X, y = m.load(CSV); X = np.asarray(X, float); y = np.asarray(y)
g = pd.read_csv(CSV)["group"].values
print("module dir:", MODDIR, "| csv:", CSV, "| n =", len(y), "| groups =", len(set(g)))


def metrics(pred, t):
    p = rnd(np.asarray(pred, float))
    return {"acc": float((p == t).mean() * 100), "mae": float(np.abs(p - t).mean()),
            "within1": float((np.abs(p - t) <= 2).mean() * 100), "under": float((p < t).mean() * 100)}


def avg(ms):
    return {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}


def nb_test(d, n_tr, n_te, margin=3.0):  # copied from r10b_repeated_cv.py
    d = np.asarray(d, float); n = len(d); mu, s2 = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / n + n_te / n_tr) * s2)
    t = mu / se; p = 2 * stats.t.sf(abs(t), n - 1)
    tost = max(stats.t.sf((mu + margin) / se, n - 1), stats.t.sf((margin - mu) / se, n - 1))
    h = stats.t.ppf(0.95, n - 1) * se
    return {"diff": round(float(mu), 3), "t": round(float(t), 2), "p": round(float(p), 4), "tost_p": round(float(tost), 4),
            "ci90": [round(float(mu - h), 2), round(float(mu + h), 2)], "pos": int((d > 0).sum()), "n": n}


def rf8(tr, te):
    return avg([metrics(RandomForestRegressor(n_estimators=8, random_state=s, n_jobs=1).fit(X[tr], y[tr]).predict(X[te]), y[te])
                for s in SEEDS])


ok = True
# ---------------- 5x5 repeated CV ----------------
R = []
for rep in REPS:
    for f, (tr, te) in enumerate(StratifiedKFold(KFOLD, shuffle=True, random_state=rep).split(X, y)):
        c = json.load(open(f"{OUT}/r{rep}_f{f}.json"))
        if c["n_test"] != len(te): print(f"SPLIT MISMATCH r{rep}_f{f}"); ok = False
        R.append({"rep": rep, "fold": f, "n_tr": len(tr), "n_te": len(te),
                  "greedy": c["k"]["8"]["greedy_qubo"]["acc"], "rf8": rf8(tr, te)})
gq = np.mean([r["greedy"] for r in R]); rep42 = [round(r["rf8"]["acc"], 2) for r in R if r["rep"] == 42]
print(f"\nSELF-CHECK repeated-CV greedy-QUBO k=8 mean {gq:.2f} (Table 3: 75.41)", "OK" if abs(gq - 75.41) < 0.01 else "FAIL")
print(f"SELF-CHECK RF8 rep 42 per fold {rep42} (t25: {T25})", "OK" if np.allclose(rep42, T25, atol=0.01) else "FAIL")
ok &= abs(gq - 75.41) < 0.01 and np.allclose(rep42, T25, atol=0.01)
d = [r["rf8"]["acc"] - r["greedy"] for r in R]
n_tr, n_te = np.mean([r["n_tr"] for r in R]), np.mean([r["n_te"] for r in R])
rcv = {"rf8": avg([r["rf8"] for r in R]), "rf8_acc_sd": float(np.std([r["rf8"]["acc"] for r in R], ddof=1)),
       "greedy_acc": float(gq), "test_rf8_minus_greedy": nb_test(d, n_tr, n_te)}
print("\n5x5 repeated CV (25 folds): RF8", {k: round(v, 2) for k, v in rcv["rf8"].items()}, "s.d.", round(rcv["rf8_acc_sd"], 2))
print("RF8 - greedy-QUBO:", rcv["test_rf8_minus_greedy"])

# ---------------- grouped folds ----------------
le = LabelEncoder().fit(y)
Gr = []
for f, (tr, te) in enumerate(GroupKFold(KFOLD).split(X, y, g)):
    c = json.load(open(f"{OUT}/g42_f{f}.json"))
    if c["n_test"] != len(te): print(f"SPLIT MISMATCH g42_f{f}"); ok = False
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], le.transform(y[tr]))
    Gr.append({"fold": f, "n_tr": len(tr), "n_te": len(te), "greedy": c["k"]["8"]["greedy_qubo"],
               "rf8": rf8(tr, te), "lr": metrics(le.inverse_transform(lr.predict(X[te])), y[te])})
gg = np.mean([r["greedy"]["acc"] for r in Gr])
print(f"\nSELF-CHECK grouped greedy-QUBO k=8 {gg:.2f} (Table S3: 35.05)", "OK" if abs(gg - 35.05) < 0.01 else "FAIL")
ok &= abs(gg - 35.05) < 0.01
n_tr, n_te = np.mean([r["n_tr"] for r in Gr]), np.mean([r["n_te"] for r in Gr])
grp = {}
for k in ("rf8", "lr"):
    grp[k] = avg([r[k] for r in Gr]); grp[k + "_acc_sd"] = float(np.std([r[k]["acc"] for r in Gr], ddof=1))
    grp[k + "_acc_per_fold"] = [round(r[k]["acc"], 2) for r in Gr]
    grp["test_" + k + "_minus_greedy"] = nb_test([r[k]["acc"] - r["greedy"]["acc"] for r in Gr], n_tr, n_te)
    print(f"grouped {k}:", {kk: round(v, 2) for kk, v in grp[k].items()}, "s.d.", round(grp[k + '_acc_sd'], 2),
          "per fold", grp[k + "_acc_per_fold"])
    print(f"  {k} - greedy-QUBO:", grp["test_" + k + "_minus_greedy"])
grp["greedy_per_fold"] = [round(r["greedy"]["acc"], 2) for r in Gr]
try:
    s3 = json.load(open(f"{HOME}/qboost_release/results/r3b_grouped_v2.json"))
    grp["stacking_per_fold"] = [round(x["stacking"], 2) for x in s3["per_fold"]]
    print("stacking per fold (r3b):", grp["stacking_per_fold"], "| greedy per fold:", grp["greedy_per_fold"])
except Exception as e:
    print("r3b read failed:", e)

print("\nALL SELF-CHECKS PASSED" if ok else "\nSELF-CHECK FAILED -> do not use these numbers")
json.dump({"ok": bool(ok), "repeated_cv": rcv, "grouped": grp, "per_fold_rcv": R, "per_fold_grouped": Gr},
          open("t31_rf8_lr.json", "w"), indent=1, default=float)
print("wrote", os.path.abspath("t31_rf8_lr.json"))
