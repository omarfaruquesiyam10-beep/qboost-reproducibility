"""Pre-declared pool-config selection: training-fold OOF ceiling only."""
import importlib.util, json
import numpy as np
spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

X, y = m.load("mits_features_v2.csv")
SEED, M = 42, 128
res = {}
for name, cfg in m.CONFIGS.items():
    accs = []
    for fold in range(5):
        tr, _ = m.outer_split(X, y, fold, SEED)
        rng = np.random.default_rng(SEED + fold)
        pool = m.build_stump_pool(X[tr], y[tr], M, rng, cfg["sub_lo"], cfg["depths"])
        H = m.get_oof_predictions(pool, X[tr], y[tr], SEED)
        accs.append((m.round_to_valid_distance(H.mean(axis=1)) == y[tr]).mean() * 100)
    res[name] = {"per_fold": [round(a, 2) for a in accs], "mean": round(float(np.mean(accs)), 2)}
    print(name, cfg, res[name])
order = ["A", "B", "C", "D"]  # tie-break: shallower first (A,B before C,D)
best = max(order, key=lambda k: (res[k]["mean"], -order.index(k)))
print("SELECTED:", best)
json.dump({"results": res, "selected": best, "rule": "max mean training-fold OOF unpruned accuracy; ties to shallower"},
          open("r2_pool_selection.json", "w"), indent=1)
