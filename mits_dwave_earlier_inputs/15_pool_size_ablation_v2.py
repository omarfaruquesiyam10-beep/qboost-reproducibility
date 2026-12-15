"""
15_pool_size_ablation_v2.py

Strengthened version of 11_pool_size_ablation.py: 3 D-Wave repeats per M
value instead of 1, so the CQM accuracy at each M has an actual std
attached instead of being a single noisy point estimate. Still fold 0
only (cost-scoped), still single greedy call per M (greedy is
deterministic, no repeats needed for it).

Usage:
    python 15_pool_size_ablation_v2.py --in mits_features.csv --fold 0 --k 8 \\
        --M_values 32,64,128,256 --n_repeats 3 --out_dir pool_ablation_v2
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
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--M_values", type=str, default="32,64,128,256")
    ap.add_argument("--n_repeats", type=int, default=3)
    ap.add_argument("--out_dir", default="pool_ablation_v2")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    M_values = [int(m) for m in args.M_values.split(",")]

    df = pd.read_csv(args.infile)
    X = df.drop(columns=["d"]).values
    y = df["d"].values.astype(float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, te_idx = list(skf.split(X, y))[args.fold]
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    from dwave.system import LeapHybridCQMSampler
    cqm_sampler = LeapHybridCQMSampler()

    results = []
    for M in M_values:
        print(f"\n=== M={M} ===")
        rng = np.random.default_rng(RANDOM_STATE + args.fold)

        t0 = time.perf_counter()
        stumps = build_stump_pool(X_tr, y_tr, M, rng)
        t_pool = time.perf_counter() - t0

        H_tr = get_oof_predictions(stumps, X_tr, y_tr)
        H_te = np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in stumps])
        Q = build_qubo(H_tr, y_tr, args.lam, args.k)

        unpruned_acc = evaluate_subset(H_te, y_te, list(range(M))) * 100

        t0 = time.perf_counter()
        greedy_sel = greedy_forward_selection(Q, M, args.k)
        t_greedy = time.perf_counter() - t0
        greedy_acc = evaluate_subset(H_te, y_te, greedy_sel) * 100
        print(f"Pool build: {t_pool:.2f}s | Unpruned: {unpruned_acc:.2f}% | "
              f"Greedy: {t_greedy:.2f}s, acc={greedy_acc:.2f}%")

        cqm_accs, cqm_times = [], []
        for r in range(args.n_repeats):
            t0 = time.perf_counter()
            cqm_sel = run_cqm(Q, M, args.k, cqm_sampler)
            t_cqm = time.perf_counter() - t0
            cqm_acc = evaluate_subset(H_te, y_te, cqm_sel) * 100 if cqm_sel else 0.0
            cqm_accs.append(cqm_acc); cqm_times.append(t_cqm)
            print(f"  CQM repeat {r+1}/{args.n_repeats}: {t_cqm:.2f}s, acc={cqm_acc:.2f}%")

        cqm_mean = float(np.mean(cqm_accs))
        cqm_std = float(np.std(cqm_accs, ddof=1)) if len(cqm_accs) > 1 else 0.0
        print(f"CQM summary (n={args.n_repeats}): mean={cqm_mean:.2f}%  std={cqm_std:.2f}%")

        results.append({
            "M": M, "unpruned_acc": unpruned_acc, "greedy_acc": greedy_acc,
            "cqm_accs": cqm_accs, "cqm_mean": cqm_mean, "cqm_std": cqm_std,
            "pool_build_time_s": t_pool, "greedy_time_s": t_greedy,
            "cqm_times_s": cqm_times,
        })

    with open(os.path.join(args.out_dir, "ablation_results_v2.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== SUMMARY (fold 0, n=3 D-Wave repeats per M) ===")
    print(f"{'M':>5} {'Unpruned%':>10} {'Greedy%':>9} {'CQM mean%':>10} {'CQM std':>8} "
          f"{'Gap(CQM-Greedy)':>16}")
    for r in results:
        gap = r["cqm_mean"] - r["greedy_acc"]
        print(f"{r['M']:>5} {r['unpruned_acc']:>10.2f} {r['greedy_acc']:>9.2f} "
              f"{r['cqm_mean']:>10.2f} {r['cqm_std']:>8.2f} {gap:>+16.2f}")
    print(f"\nSaved to {args.out_dir}/ablation_results_v2.json")
    print("\nWith n=3 repeats, gap +/- cqm_std gives a (rough) sense of whether the gap")
    print("exceeds solver noise. Still underpowered for a firm significance claim,")
    print("but a real improvement over the single-call version.")


if __name__ == "__main__":
    main()
