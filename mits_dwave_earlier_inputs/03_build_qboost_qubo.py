"""
03_build_qboost_qubo.py  (v3 - fix sum-vs-mean objective mismatch)
KEY FIX: QUBO minimizes SUM of selected stump predictions vs y, but
evaluation uses MEAN. Scale H by 1/k_target before building C,b so
SUM(selected)/k_target-worth ~= MEAN(selected) when ~k_target stumps
get picked. This aligns train objective with eval metric.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42  # seed of the D-Wave MITS instance (Table 9); override with --seed
VALID_DISTANCES = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19])


def round_to_valid_distance(pred):
    pred = np.atleast_1d(pred)
    idx = np.abs(pred[:, None] - VALID_DISTANCES[None, :]).argmin(axis=1)
    return VALID_DISTANCES[idx]


def build_stump_pool(X, y, M, rng):
    n_features = X.shape[1]
    stumps = []
    for m in range(M):
        n_feat_sub = rng.integers(4, n_features + 1)
        feat_idx = rng.choice(n_features, size=n_feat_sub, replace=False)
        depth = rng.choice([3, 4, 5, 6])
        boot_idx = rng.choice(len(X), size=len(X), replace=True)
        stump = DecisionTreeRegressor(max_depth=int(depth),
                                       random_state=int(rng.integers(0, 1_000_000)))
        stump.fit(X[boot_idx][:, feat_idx], y[boot_idx])
        stumps.append({"model": stump, "feat_idx": feat_idx})
    return stumps


def get_oof_predictions(stumps, X, y, n_splits=3):
    n = len(X); M = len(stumps)
    H = np.zeros((n, M))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    y_bins = pd.qcut(y, q=min(9, len(np.unique(y))), labels=False, duplicates="drop")
    for m, s in enumerate(stumps):
        feat_idx = s["feat_idx"]
        preds = cross_val_predict(
            DecisionTreeRegressor(max_depth=s["model"].get_depth(), random_state=RANDOM_STATE),
            X[:, feat_idx], y, cv=skf.split(X, y_bins)
        )
        H[:, m] = preds
    return H


def build_qubo(H, y, lam, k_target):
    """FIX: scale H by 1/k_target so QUBO's implicit SUM objective matches
    the MEAN-based evaluation metric when ~k_target stumps are selected."""
    N = len(y)
    H_scaled = H / k_target
    C = (H_scaled.T @ H_scaled) / N
    b = (H_scaled.T @ y) / N
    M = H.shape[1]
    Q = {}
    for i in range(M):
        Q[(i, i)] = float(C[i, i] - 2 * b[i] + lam)
        for j in range(i + 1, M):
            Q[(i, j)] = float(2 * C[i, j])
    return Q, C, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out_dir", default="qubo_out")
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="42 = D-Wave MITS instance (Table 9); 123 = cross-seed pool")
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--k_target", type=int, default=8,
                     help="intended ensemble sparsity, used to scale QUBO objective")
    args = ap.parse_args()
    global RANDOM_STATE
    RANDOM_STATE = args.seed

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.infile)
    X = df.drop(columns=["d"]).values
    y = df["d"].values.astype(float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X, y))
    tr_idx, te_idx = splits[args.fold]
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    rng = np.random.default_rng(RANDOM_STATE + args.fold)
    stumps = build_stump_pool(X_tr, y_tr, args.M, rng)
    H_tr = get_oof_predictions(stumps, X_tr, y_tr)
    Q, C, b = build_qubo(H_tr, y_tr, args.lam, args.k_target)

    unpruned_pred_tr = round_to_valid_distance(H_tr.mean(axis=1))
    unpruned_acc_tr = (unpruned_pred_tr == y_tr).mean()
    print(f"Unpruned pool (M={args.M}) mean-vote train-fold accuracy: {unpruned_acc_tr*100:.2f}%")
    print(f"QUBO built with k_target={args.k_target} scaling fix applied.")

    np.save(os.path.join(args.out_dir, f"H_test_fold{args.fold}.npy"),
            np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in stumps]))
    np.save(os.path.join(args.out_dir, f"y_test_fold{args.fold}.npy"), y_te)
    np.save(os.path.join(args.out_dir, f"C_fold{args.fold}.npy"), C)
    np.save(os.path.join(args.out_dir, f"b_fold{args.fold}.npy"), b)
    with open(os.path.join(args.out_dir, f"qubo_fold{args.fold}.json"), "w") as f:
        json.dump({f"{k[0]},{k[1]}": v for k, v in Q.items()}, f)
    print(f"Saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
