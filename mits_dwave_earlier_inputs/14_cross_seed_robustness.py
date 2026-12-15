"""
14_cross_seed_robustness.py

Final capstone (scoped down from the original "full 30-repeat per seed"
suggestion, which would have been 240 D-Wave calls -- not lightweight).
This version: 5 repeats per formulation per seed, 4 NEW seeds (in
addition to the existing seed=42 result from Step 2), fold 0 only.
Total: 4 seeds x 2 formulations x 5 repeats = 40 D-Wave calls.

Goal: check whether the seed=42 findings (CQM lower accuracy variance,
CQM higher Jaccard rule-set reproducibility) hold across different random
stump pools, or were specific to one lucky/unlucky pool.

NOTE: 5 repeats is NOT enough to get a precise std/Jaccard estimate per
seed on its own (Step 2 needed n=30 for that). This check instead asks a
coarser, appropriately-scoped question: does the DIRECTION of the effect
(CQM std < Plain-QUBO std; CQM Jaccard > Plain-QUBO Jaccard) replicate
across seeds, not whether the exact magnitudes match. Report it that way
-- do not claim precise per-seed variance estimates from n=5.

Usage:
    python 14_cross_seed_robustness.py --in mits_features.csv --fold 0 \\
        --seeds 123,456,789,2026 --n_repeats 5 --k 8 --M 128 \\
        --out_dir cross_seed
"""
import argparse
import itertools
import json
import os
import numpy as np
import pandas as pd
import dimod
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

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


def get_oof_predictions(stumps, X, y, split_seed, n_splits=3):
    n = len(X); M = len(stumps)
    H = np.zeros((n, M))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    y_bins = pd.qcut(y, q=min(9, len(np.unique(y))), labels=False, duplicates="drop")
    for m, s in enumerate(stumps):
        feat_idx = s["feat_idx"]
        preds = cross_val_predict(
            DecisionTreeRegressor(max_depth=s["model"].get_depth(), random_state=split_seed),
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


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def run_plain_qubo(Q, M, sampler):
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    sampleset = sampler.sample(bqm)
    best = sampleset.first.sample
    return sorted([i for i in range(M) if best.get(i, 0) == 1])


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
    ap.add_argument("--seeds", type=str, default="123,456,789,2026")
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--out_dir", default="cross_seed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    df = pd.read_csv(args.infile)
    X = df.drop(columns=["d"]).values
    y = df["d"].values.astype(float)

    from dwave.system import LeapHybridSampler, LeapHybridCQMSampler
    plain_sampler = LeapHybridSampler()
    cqm_sampler = LeapHybridCQMSampler()

    all_results = {}

    for seed in seeds:
        print(f"\n{'='*20} SEED {seed} {'='*20}")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        tr_idx, te_idx = list(skf.split(X, y))[args.fold]
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        rng = np.random.default_rng(seed + args.fold)
        stumps = build_stump_pool(X_tr, y_tr, args.M, rng)
        H_tr = get_oof_predictions(stumps, X_tr, y_tr, split_seed=seed)
        H_te = np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in stumps])
        Q = build_qubo(H_tr, y_tr, args.lam, args.k)

        unpruned_acc = evaluate_subset(H_te, y_te, list(range(args.M))) * 100
        print(f"Unpruned pool acc (seed {seed}): {unpruned_acc:.2f}%")

        plain_runs, plain_accs = [], []
        for i in range(args.n_repeats):
            r = run_plain_qubo(Q, args.M, plain_sampler)
            a = evaluate_subset(H_te, y_te, r) * 100
            plain_runs.append(r); plain_accs.append(a)
            print(f"  plain-QUBO run {i+1}/{args.n_repeats}: acc={a:.2f}%")

        cqm_runs, cqm_accs = [], []
        for i in range(args.n_repeats):
            r = run_cqm(Q, args.M, args.k, cqm_sampler)
            if r is None:
                continue
            a = evaluate_subset(H_te, y_te, r) * 100
            cqm_runs.append(r); cqm_accs.append(a)
            print(f"  CQM run {i+1}/{args.n_repeats}: acc={a:.2f}%")

        plain_jacc = [jaccard(a, b) for a, b in itertools.combinations(plain_runs, 2)]
        cqm_jacc = [jaccard(a, b) for a, b in itertools.combinations(cqm_runs, 2)]

        seed_result = {
            "unpruned_acc": unpruned_acc,
            "plain_qubo": {"accs": plain_accs, "std": float(np.std(plain_accs, ddof=1)),
                           "mean": float(np.mean(plain_accs)),
                           "jaccard_mean": float(np.mean(plain_jacc)) if plain_jacc else None},
            "cqm": {"accs": cqm_accs, "std": float(np.std(cqm_accs, ddof=1)) if len(cqm_accs) > 1 else None,
                    "mean": float(np.mean(cqm_accs)) if cqm_accs else None,
                    "jaccard_mean": float(np.mean(cqm_jacc)) if cqm_jacc else None},
        }
        all_results[seed] = seed_result
        print(f"Seed {seed} summary: plain std={seed_result['plain_qubo']['std']:.2f}, "
              f"plain Jaccard={seed_result['plain_qubo']['jaccard_mean']:.3f}  |  "
              f"CQM std={seed_result['cqm']['std']:.2f}, "
              f"CQM Jaccard={seed_result['cqm']['jaccard_mean']:.3f}")

    with open(os.path.join(args.out_dir, "cross_seed_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("CROSS-SEED SUMMARY (direction check, n=5/formulation/seed -- coarse)")
    print("=" * 70)
    print(f"{'Seed':>8} {'PlainStd':>10} {'CQMStd':>8} {'StdWins?':>10} "
          f"{'PlainJacc':>10} {'CQMJacc':>9} {'JaccWins?':>10}")
    cqm_std_wins, cqm_jacc_wins = 0, 0
    for seed, r in all_results.items():
        ps, cs = r["plain_qubo"]["std"], r["cqm"]["std"]
        pj, cj = r["plain_qubo"]["jaccard_mean"], r["cqm"]["jaccard_mean"]
        std_win = "CQM" if (cs is not None and cs < ps) else "Plain"
        jacc_win = "CQM" if (cj is not None and cj > pj) else "Plain"
        if std_win == "CQM": cqm_std_wins += 1
        if jacc_win == "CQM": cqm_jacc_wins += 1
        print(f"{seed:>8} {ps:>10.2f} {cs:>8.2f} {std_win:>10} "
              f"{pj:>10.3f} {cj:>9.3f} {jacc_win:>10}")
    n_seeds = len(all_results)
    print(f"\nCQM had lower std in {cqm_std_wins}/{n_seeds} new seeds "
          f"(plus seed=42 from Step 2: CQM std=1.03 < Plain std=1.40, also a CQM win)")
    print(f"CQM had higher Jaccard in {cqm_jacc_wins}/{n_seeds} new seeds "
          f"(plus seed=42 from Step 2: CQM Jaccard=0.400 > Plain Jaccard=0.163, also a CQM win)")
    print(f"\nSaved to {args.out_dir}/cross_seed_results.json")


if __name__ == "__main__":
    main()
