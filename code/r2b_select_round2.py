"""Round-2 pool-config selection (declared before running): training-fold OOF only."""
import importlib.util, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_predict
spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

X, y = m.load("mits_features_v2.csv")
SEED, M = 42, 128
ROUND2 = {"E": {"sub_lo": 4, "depths": [8, 9, 10, 11, 12]},
          "F": {"sub_lo": 4, "depths": [None]}}

def pool_oof(Xtr, ytr, cfg, fold):
    rng = np.random.default_rng(SEED + fold)
    n_feat = Xtr.shape[1]; H = np.zeros((len(Xtr), M))
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
    from sklearn.tree import DecisionTreeRegressor
    for j in range(M):
        k = rng.integers(cfg["sub_lo"], n_feat + 1)
        idx = rng.choice(n_feat, size=k, replace=False)
        dep = rng.choice(np.array(cfg["depths"], dtype=object))
        rng.choice(len(Xtr), size=len(Xtr), replace=True)  # keep rng stream parallel to 03b
        rng.integers(0, 1_000_000)
        H[:, j] = cross_val_predict(DecisionTreeRegressor(max_depth=dep, random_state=SEED),
                                    Xtr[:, idx], ytr, cv=skf.split(Xtr, ytr))
    return H

res = {}
for name, cfg in ROUND2.items():
    accs = []
    for fold in range(5):
        tr, _ = m.outer_split(X, y, fold, SEED)
        H = pool_oof(X[tr], y[tr], cfg, fold)
        accs.append((m.round_to_valid_distance(H.mean(axis=1)) == y[tr]).mean() * 100)
    res[name] = {"per_fold": [round(float(a), 2) for a in accs], "mean": round(float(np.mean(accs)), 2)}
    print(name, cfg, res[name])

diag = []
for fold in range(5):
    tr, _ = m.outer_split(X, y, fold, SEED)
    p = cross_val_predict(RandomForestRegressor(300, random_state=SEED), X[tr], y[tr],
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED).split(X[tr], y[tr]))
    diag.append((m.round_to_valid_distance(p) == y[tr]).mean() * 100)
print("DIAG RF-regressor mean-vote rounded, training OOF:", round(float(np.mean(diag)), 2), [round(float(d), 1) for d in diag])

prev = json.load(open("r2_pool_selection.json"))["results"]
allres = {**prev, **res}
order = ["A", "B", "C", "D", "E", "F"]
best = max(order, key=lambda k: (allres[k]["mean"], -order.index(k)))
print("SELECTED (all six, ties to shallower):", best)
json.dump({"round1": prev, "round2": res, "rf_regressor_diag": diag, "selected": best},
          open("r2b_pool_selection.json", "w"), indent=1)
