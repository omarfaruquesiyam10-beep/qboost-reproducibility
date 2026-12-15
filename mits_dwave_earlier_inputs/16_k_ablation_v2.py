"""
16_k_ablation_v2.py

Strengthened version of 12_k_ablation.py: 3 D-Wave repeats per k value
instead of 1. Fold 0, M=128 (same pool used throughout this paper).

Usage:
    python 16_k_ablation_v2.py --in mits_features.csv --fold 0 --M 128 \\
        --k_values 4,8,16,32 --n_repeats 3 --out_dir k_ablation_v2
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import dimod
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
VALID_DISTANCES = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19])


def round_to_valid_distance(pred):
    pred = np.atleast_1d(pred)
    idx = np.abs(pred[:, None] - VALID_DISTANCES[None, :]).argmin(axis=1)
    return VALID_DISTANCES[idx]


def evaluate_subset(H_test, y_test, subset):
    if len(subset) == 0:
        return 0.0
    pred = round_to_valid_distance(H_test[:, subset].mean(axis=1))
    return (pred == y_test).mean()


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
    return Q


def greedy_forward_selection(Q, M, k):
    selected = []
    remaining = set(range(M))
    w = np.zeros(M)
    for _ in range(k):
        best_gain, best_idx = None, None
        for cand in remaining:
            w_try = w.copy()
            w_try[cand] = 1
            e = sum(val * w_try[i] if i == j else val * w_try[i] * w_try[j]
                    for (i, j), val in Q.items())
            if best_gain is None or e < best_gain:
                best_gain, best_idx = e, cand
        w[best_idx] = 1
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def run_cqm(Q, M, k, cqm_sampler):
    cqm = dimod.ConstrainedQuadraticModel()
    x = [dimod.Binary(f"x{i}") for i in range(M)]
    objective = dimod.QuadraticModel()
    for (i, j), val in Q.items():
        if i == j:
            objective += val * x[i]
        else:
            objective += val * x[i] * x[j]
    cqm.set_objective(objective)
    cqm.add_constraint(sum(x) == k, label="cardinality")
    sampleset = cqm_sampler.sample_cqm(cqm)
    feasible = sampleset.filter(lambda row: row.is_feasible)
    if len(feasible) == 0:
        return None
    best = feasible.first.sample
    return sorted([i for i in range(M) if best[f"x{i}"] == 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--k_values", type=str, default="4,8,16,32")
    ap.add_argument("--n_repeats", type=int, default=3)
    ap.add_argument("--out_dir", default="k_ablation_v2")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    k_values = [int(k) for k in args.k_values.split(",")]

    df = pd.read_csv(args.infile)
    X = df.drop(columns=["d"]).values
    y = df["d"].values.astype(float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, te_idx = list(skf.split(X, y))[args.fold]
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    print(f"Rebuilding M={args.M} pool (deterministic, same seed as prior scripts)...")
    rng = np.random.default_rng(RANDOM_STATE + args.fold)
    stumps = build_stump_pool(X_tr, y_tr, args.M, rng)
    H_tr = get_oof_predictions(stumps, X_tr, y_tr)
    H_te = np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in stumps])
    unpruned_acc = evaluate_subset(H_te, y_te, list(range(args.M))) * 100
    print(f"Unpruned pool (M={args.M}) test acc: {unpruned_acc:.2f}% (sanity check -- "
          f"should match 59.93% for fold 0)")

    from dwave.system import LeapHybridCQMSampler
    cqm_sampler = LeapHybridCQMSampler()

    results = []
    for k in k_values:
        print(f"\n=== k={k} ===")
        Q = build_qubo(H_tr, y_tr, args.lam, k)

        t0 = time.perf_counter()
        greedy_sel = greedy_forward_selection(Q, args.M, k)
        t_greedy = time.perf_counter() - t0
        greedy_acc = evaluate_subset(H_te, y_te, greedy_sel) * 100
        print(f"Greedy: {t_greedy:.2f}s, acc={greedy_acc:.2f}%")

        cqm_accs, cqm_times = [], []
        for r in range(args.n_repeats):
            t0 = time.perf_counter()
            cqm_sel = run_cqm(Q, args.M, k, cqm_sampler)
            t_cqm = time.perf_counter() - t0
            cqm_acc = evaluate_subset(H_te, y_te, cqm_sel) * 100 if cqm_sel else 0.0
            cqm_accs.append(cqm_acc); cqm_times.append(t_cqm)
            print(f"  CQM repeat {r+1}/{args.n_repeats}: {t_cqm:.2f}s, acc={cqm_acc:.2f}%")

        cqm_mean = float(np.mean(cqm_accs))
        cqm_std = float(np.std(cqm_accs, ddof=1)) if len(cqm_accs) > 1 else 0.0
        print(f"CQM summary (n={args.n_repeats}): mean={cqm_mean:.2f}%  std={cqm_std:.2f}%")

        results.append({
            "k": k, "sparsity_pct": k / args.M * 100,
            "greedy_acc": greedy_acc, "greedy_time_s": t_greedy,
            "cqm_accs": cqm_accs, "cqm_mean": cqm_mean, "cqm_std": cqm_std,
            "cqm_times_s": cqm_times,
        })

    with open(os.path.join(args.out_dir, "k_ablation_results_v2.json"), "w") as f:
        json.dump({"unpruned_acc": unpruned_acc, "results": results}, f, indent=2)

    print("\n=== SUMMARY: Accuracy vs Sparsity (fold 0, n=3 D-Wave repeats per k) ===")
    print(f"Unpruned pool (M={args.M}): {unpruned_acc:.2f}%\n")
    print(f"{'k':>4} {'Sparsity%':>10} {'Greedy%':>9} {'CQM mean%':>10} {'CQM std':>8} {'Gap':>8}")
    for r in results:
        gap = r["cqm_mean"] - r["greedy_acc"]
        print(f"{r['k']:>4} {r['sparsity_pct']:>10.1f} {r['greedy_acc']:>9.2f} "
              f"{r['cqm_mean']:>10.2f} {r['cqm_std']:>8.2f} {gap:>+8.2f}")
    print(f"\nSaved to {args.out_dir}/k_ablation_results_v2.json")


if __name__ == "__main__":
    main()
