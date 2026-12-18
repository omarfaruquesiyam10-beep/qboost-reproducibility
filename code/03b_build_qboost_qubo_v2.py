"""
03b_build_qboost_qubo_v2.py
Candidate pool and QBoost QUBO on the five-feature set (no r).
H is scaled by 1/k_target before forming C and b so that the implicit sum
objective matches the mean-vote evaluation at the intended sparsity.
C and b use 3-fold out-of-fold predictions, on the training fold, of a tree
with each candidate's depth and feature subset.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

VALID_DISTANCES = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19])
NON_FEATURES = ["d", "group"]

def round_to_valid_distance(pred):
    pred = np.atleast_1d(pred)
    idx = np.abs(pred[:, None] - VALID_DISTANCES[None, :]).argmin(axis=1)
    return VALID_DISTANCES[idx]

def load(infile):
    df = pd.read_csv(infile)
    X = df.drop(columns=[c for c in NON_FEATURES if c in df.columns]).values
    y = df["d"].values.astype(float)
    return X, y

def outer_split(X, y, fold, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(X, y))[fold]

def build_stump_pool(X, y, M, rng, sub_lo, depths):
    n_features = X.shape[1]
    stumps = []
    for _ in range(M):
        k = rng.integers(sub_lo, n_features + 1)
        feat_idx = rng.choice(n_features, size=k, replace=False)
        depth = rng.choice(np.array(depths, dtype=object)); depth = None if depth is None else int(depth)
        boot = rng.choice(len(X), size=len(X), replace=True)
        t = DecisionTreeRegressor(max_depth=depth, random_state=int(rng.integers(0, 1_000_000)))
        t.fit(X[boot][:, feat_idx], y[boot])
        stumps.append({"model": t, "feat_idx": feat_idx, "depth": depth})
    return stumps

def get_oof_predictions(stumps, X, y, seed, n_splits=3):
    H = np.zeros((len(X), len(stumps)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for m, s in enumerate(stumps):
        H[:, m] = cross_val_predict(
            DecisionTreeRegressor(max_depth=s["depth"], random_state=seed),
            X[:, s["feat_idx"]], y, cv=skf.split(X, y))
    return H

def build_qubo(H, y, lam, k_target):
    N, M = H.shape
    Hs = H / k_target
    C = (Hs.T @ Hs) / N
    b = (Hs.T @ y) / N
    Q = {}
    for i in range(M):
        Q[(i, i)] = float(C[i, i] - 2 * b[i] + lam)
        for j in range(i + 1, M):
            Q[(i, j)] = float(2 * C[i, j])
    return Q, C, b

CONFIGS = {
    "A": {"sub_lo": 3, "depths": [3, 4, 5, 6]},
    "B": {"sub_lo": 4, "depths": [3, 4, 5, 6]},
    "C": {"sub_lo": 3, "depths": [4, 5, 6, 7, 8]},
    "D": {"sub_lo": 4, "depths": [4, 5, 6, 7, 8]},
    "E": {"sub_lo": 4, "depths": [8, 9, 10, 11, 12]},
    "F": {"sub_lo": 4, "depths": [None]},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", default="mits_features_v2.csv")
    ap.add_argument("--out_dir", default="qubo_out_v2")
    ap.add_argument("--config", default="F", choices=list(CONFIGS))  # F: selected on training folds (r2b), used in the paper
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--k_target", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42, help="outer-fold seed, same in every script")
    a = ap.parse_args()

    cfg = CONFIGS[a.config]
    os.makedirs(a.out_dir, exist_ok=True)
    X, y = load(a.infile)
    tr, te = outer_split(X, y, a.fold, a.seed)
    rng = np.random.default_rng(a.seed + a.fold)
    stumps = build_stump_pool(X[tr], y[tr], a.M, rng, cfg["sub_lo"], cfg["depths"])
    H_tr = get_oof_predictions(stumps, X[tr], y[tr], a.seed)
    Q, C, b = build_qubo(H_tr, y[tr], a.lam, a.k_target)

    acc_tr = (round_to_valid_distance(H_tr.mean(axis=1)) == y[tr]).mean()
    print(f"config {a.config} fold {a.fold}: training-fold OOF unpruned accuracy {acc_tr*100:.2f}%")

    H_te = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in stumps])
    np.save(f"{a.out_dir}/H_train_oof_fold{a.fold}.npy", H_tr)
    np.save(f"{a.out_dir}/y_train_fold{a.fold}.npy", y[tr])
    np.save(f"{a.out_dir}/H_test_fold{a.fold}.npy", H_te)
    np.save(f"{a.out_dir}/y_test_fold{a.fold}.npy", y[te])
    np.save(f"{a.out_dir}/C_fold{a.fold}.npy", C)
    np.save(f"{a.out_dir}/b_fold{a.fold}.npy", b)
    with open(f"{a.out_dir}/qubo_fold{a.fold}.json", "w") as f:
        json.dump({f"{i},{j}": v for (i, j), v in Q.items()}, f)
    with open(f"{a.out_dir}/config_fold{a.fold}.json", "w") as f:
        json.dump({"config": a.config, **cfg, "M": a.M, "lam": a.lam,
                   "k_target": a.k_target, "seed": a.seed,
                   "train_oof_unpruned_acc": acc_tr}, f, indent=1)

if __name__ == "__main__":
    main()
