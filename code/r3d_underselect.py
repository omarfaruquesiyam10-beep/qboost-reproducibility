"""R3b: grouped-by-noise-configuration outer CV (disclosure), config F, seed 42."""
import importlib.util, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier

spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SEED, M, K = 42, 128, 8
X, y = m.load("mits_features_v2.csv")
g = pd.read_csv("mits_features_v2.csv")["group"].values
rnd = m.round_to_valid_distance
acc = lambda p, t: float((rnd(p) == t).mean() * 100)
D_VALID = np.arange(3, 20, 2)
def rup(p):
    return D_VALID[np.clip(np.searchsorted(D_VALID, np.asarray(p), side="left"), 0, len(D_VALID) - 1)]
def met(dhat, t):
    dhat = np.asarray(dhat); t = np.asarray(t)
    return {"acc": float((dhat == t).mean() * 100),
            "under": float((dhat < t).mean() * 100),
            "within1": float((np.abs(dhat - t) <= 2).mean() * 100)}
le = LabelEncoder().fit(y)

def greedy_qubo(C, b, lam, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        dlt = np.diag(C) + 2 * cross - 2 * b + lam; dlt[S] = np.inf
        i = int(np.argmin(dlt)); S.append(i); cross += C[:, i]
    return S

try:
    from xgboost import XGBClassifier
    xgb = [("xgb", XGBClassifier(n_estimators=300, random_state=SEED, eval_metric="mlogloss", verbosity=0))]
except Exception:
    xgb = []

rows = []
for f, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
    rng = np.random.default_rng(SEED + f)
    pool = m.build_stump_pool(X[tr], y[tr], M, rng, 4, [None])
    Htr = m.get_oof_predictions(pool, X[tr], y[tr], SEED)
    Hte = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
    _, C, b = m.build_qubo(Htr, y[tr], 0.01, K)
    order = np.argsort([-acc(Htr[:, j], y[tr]) for j in range(M)], kind="stable")
    yi_tr, yi_te = le.transform(y[tr]), le.transform(y[te])
    est = [("rf", RandomForestClassifier(300, random_state=SEED)),
           ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
           ("gb", GradientBoostingClassifier(random_state=SEED)),
           ("et", ExtraTreesClassifier(300, random_state=SEED))] + xgb
    st = StackingClassifier(est, final_estimator=LogisticRegression(max_iter=5000),
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    r = {"fold": f,
         "majority_floor": float(pd.Series(y[te]).value_counts(normalize=True).max() * 100),
         "unpruned": acc(Hte.mean(1), y[te]),
         "greedy_qubo_k8": acc(Hte[:, greedy_qubo(C, b, 0.01, K)].mean(1), y[te]),
         "topk_8": acc(Hte[:, order[:K]].mean(1), y[te]),
         "cart": float((DecisionTreeClassifier(random_state=SEED).fit(X[tr], yi_tr).predict(X[te]) == yi_te).mean() * 100),
         "rf": float((RandomForestClassifier(300, random_state=SEED).fit(X[tr], yi_tr).predict(X[te]) == yi_te).mean() * 100),
         "stacking": float((st.fit(X[tr], yi_tr).predict(X[te]) == yi_te).mean() * 100)}
    sel = greedy_qubo(C, b, 0.01, K)
    for name, cols in [("greedy", sel), ("topk", order[:K]), ("unpruned", slice(None))]:
        pm = Hte[:, cols].mean(1)
        for rule, f in [("near", rnd), ("up", rup)]:
            for mk, mv in met(f(pm), y[te]).items():
                r[f"{name}_{rule}_{mk}"] = mv
    ps = st.predict(X[te])
    r["stack_under"] = float((ps < yi_te).mean() * 100)
    r["stack_within1"] = float((np.abs(ps - yi_te) <= 1).mean() * 100)
    rows.append(r); print({k: round(v, 1) for k, v in r.items()}, flush=True)

summ = {k: (round(float(np.mean([r[k] for r in rows])), 2), round(float(np.std([r[k] for r in rows], ddof=1)), 2))
        for k in rows[0] if k != "fold"}
print("\nGROUPED MEAN (SD)")
for k, (mu, sd) in summ.items(): print(f"  {k:16s} {mu:6.2f} ({sd:.2f})")
json.dump({"per_fold": rows, "summary": summ, "stacking_members": [e[0] for e in est]},
          open("r3d_underselect.json", "w"), indent=1)
