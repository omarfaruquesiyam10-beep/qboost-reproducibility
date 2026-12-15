"""R3c: single-sample latency (median of 200) and pickle size, fold 0, config F."""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import importlib.util, json, pickle, time, platform
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SEED, M, K, F, REP = 42, 128, 8, 0, 200
X, y = m.load("mits_features_v2.csv")
tr, te = m.outer_split(X, y, F, SEED)
rng = np.random.default_rng(SEED + F)
pool = m.build_stump_pool(X[tr], y[tr], M, rng, 4, [None])
Htr = np.load("qubo_out_v2/H_train_oof_fold0.npy")
Hte_chk = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
assert np.allclose(Hte_chk, np.load("qubo_out_v2/H_test_fold0.npy")), "pool not reproduced"
C = np.load("qubo_out_v2/C_fold0.npy"); b = np.load("qubo_out_v2/b_fold0.npy")
rnd = m.round_to_valid_distance
acc = lambda p, t: float((rnd(p) == t).mean() * 100)

def greedy_qubo(C, b, lam, k):
    S, cross = [], np.zeros(len(b))
    for _ in range(k):
        dlt = np.diag(C) + 2 * cross - 2 * b + lam; dlt[S] = np.inf
        i = int(np.argmin(dlt)); S.append(i); cross += C[:, i]
    return S

class Squad:
    def __init__(self, members): self.members = [(p["model"], p["feat_idx"]) for p in members]
    def predict(self, x): return rnd(np.mean([mdl.predict(x[:, fi]) for mdl, fi in self.members], axis=0))

order = np.argsort([-acc(Htr[:, j], y[tr]) for j in range(M)], kind="stable")
le = LabelEncoder().fit(y); yi_tr = le.transform(y[tr])
est = [("rf", RandomForestClassifier(300, random_state=SEED)),
       ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
       ("gb", GradientBoostingClassifier(random_state=SEED)),
       ("et", ExtraTreesClassifier(300, random_state=SEED)),
       ("xgb", XGBClassifier(n_estimators=300, random_state=SEED, eval_metric="mlogloss", verbosity=0, n_jobs=1))]
models = {"stacking": StackingClassifier(est, final_estimator=LogisticRegression(max_iter=5000),
                                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(X[tr], yi_tr),
          "rf": RandomForestClassifier(300, random_state=SEED).fit(X[tr], yi_tr),
          "cart": DecisionTreeClassifier(random_state=SEED).fit(X[tr], yi_tr),
          "unpruned_128": Squad(pool),
          "greedy_qubo_k8": Squad([pool[i] for i in greedy_qubo(C, b, 0.01, K)])}
for k in [32, 16, 8, 4, 2, 1]:
    models[f"topk_{k}"] = Squad([pool[i] for i in order[:k]])

x1 = X[te][:1]
res = {}
for name, mdl in models.items():
    for _ in range(10): mdl.predict(x1)
    ts = []
    for _ in range(REP):
        t0 = time.perf_counter(); mdl.predict(x1); ts.append(time.perf_counter() - t0)
    size = len(pickle.dumps(mdl, protocol=pickle.HIGHEST_PROTOCOL))
    pred = mdl.predict(X[te])
    a = float((le.inverse_transform(pred) == y[te]).mean() * 100) if name in ("stacking", "rf", "cart") else float((pred == y[te]).mean() * 100)
    res[name] = {"median_us": float(np.median(ts) * 1e6), "size_kb": size / 1024, "acc_fold0": a}
ref = res["stacking"]
print(f"{'model':16s} {'lat_us':>10s} {'speedup':>8s} {'size_KB':>10s} {'smaller':>9s} {'acc_f0':>7s}")
for n, r in res.items():
    r["speedup"] = ref["median_us"] / r["median_us"]; r["smaller"] = ref["size_kb"] / r["size_kb"]
    print(f"{n:16s} {r['median_us']:10.1f} {r['speedup']:8.1f} {r['size_kb']:10.1f} {r['smaller']:9.1f} {r['acc_fold0']:7.2f}")
info = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(), "threads": 1}
print(info)
json.dump({"results": res, "env": info}, open("r3c_latency_size_v2.json", "w"), indent=1)
