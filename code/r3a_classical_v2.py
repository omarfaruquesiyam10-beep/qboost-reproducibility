"""R3a: classical results on the v2 (no-r) pool, config F, seed 42, 5 outer folds."""
import importlib.util, json
import numpy as np
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold

spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SEED, K, D = 42, 8, "qubo_out_v2"
KS = [1, 2, 4, 8, 16, 32]
X, y = m.load("mits_features_v2.csv")
rnd = m.round_to_valid_distance
acc = lambda p, t: float((rnd(p) == t).mean() * 100)

def greedy_qubo(C, b, lam, k):
    S, M = [], len(b); cross = np.zeros(M)
    for _ in range(k):
        delta = np.diag(C) + 2 * cross - 2 * b + lam
        delta[S] = np.inf
        i = int(np.argmin(delta)); S.append(i); cross += C[:, i]
    return S

def greedy_acc(Htr, ytr, k):
    S = []
    for _ in range(k):
        best, bi = -1, None
        for i in range(Htr.shape[1]):
            if i in S: continue
            a = acc(Htr[:, S + [i]].mean(1), ytr)
            if a > best: best, bi = a, i
        S.append(bi)
    return S

try:
    from xgboost import XGBClassifier
    xgb = ("xgb", XGBClassifier(n_estimators=300, random_state=SEED, eval_metric="mlogloss", verbosity=0))
except Exception:
    xgb = None

rows = []
for f in range(5):
    tr, te = m.outer_split(X, y, f, SEED)
    Htr = np.load(f"{D}/H_train_oof_fold{f}.npy"); Hte = np.load(f"{D}/H_test_fold{f}.npy")
    ytr = np.load(f"{D}/y_train_fold{f}.npy"); yte = np.load(f"{D}/y_test_fold{f}.npy")
    assert np.array_equal(yte, y[te]) and np.array_equal(ytr, y[tr]), "fold mismatch"
    C = np.load(f"{D}/C_fold{f}.npy"); b = np.load(f"{D}/b_fold{f}.npy")
    lam = json.load(open(f"{D}/config_fold{f}.json"))["lam"]

    r = {"fold": f, "unpruned": acc(Hte.mean(1), yte)}
    r["greedy_qubo_k8"] = acc(Hte[:, greedy_qubo(C, b, lam, K)].mean(1), yte)
    r["greedy_acc_k8"] = acc(Hte[:, greedy_acc(Htr, ytr, K)].mean(1), yte)
    order = np.argsort([-acc(Htr[:, j], ytr) for j in range(Htr.shape[1])], kind="stable")
    for k in KS:
        r[f"topk_{k}"] = acc(Hte[:, order[:k]].mean(1), yte)

    le = LabelEncoder().fit(y); ytr_i, yte_i = le.transform(y[tr]), le.transform(y[te])
    r["cart"] = float((DecisionTreeClassifier(random_state=SEED).fit(X[tr], ytr_i).predict(X[te]) == yte_i).mean() * 100)
    r["rf"] = float((RandomForestClassifier(300, random_state=SEED).fit(X[tr], ytr_i).predict(X[te]) == yte_i).mean() * 100)
    est = [("rf", RandomForestClassifier(300, random_state=SEED)),
           ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
           ("gb", GradientBoostingClassifier(random_state=SEED)),
           ("et", ExtraTreesClassifier(300, random_state=SEED))] + ([xgb] if xgb else [])
    st = StackingClassifier(est, final_estimator=LogisticRegression(max_iter=5000), cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    r["stacking"] = float((st.fit(X[tr], ytr_i).predict(X[te]) == yte_i).mean() * 100)
    rows.append(r); print(r, flush=True)

keys = [k for k in rows[0] if k != "fold"]
summary = {k: (round(float(np.mean([r[k] for r in rows])), 2), round(float(np.std([r[k] for r in rows], ddof=1)), 2)) for k in keys}
print("\nMEAN (SD) over 5 folds")
for k, (mu, sd) in summary.items(): print(f"  {k:16s} {mu:6.2f} ({sd:.2f})")
print("stacking members:", [e[0] for e in est])
json.dump({"per_fold": rows, "summary": summary, "stacking_members": [e[0] for e in est]},
          open("r3a_classical_v2.json", "w"), indent=1)
