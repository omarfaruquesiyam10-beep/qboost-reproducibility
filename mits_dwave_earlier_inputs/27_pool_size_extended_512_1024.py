"""
27_pool_size_extended_512_1024.py

Item #5: extends the M-ablation (Sections IV-H/I used M up to 256; this
script adds M=512, 1024) AND tracks Jaccard reproducibility ratio at
each M, continuing the curve from Item #4 (26_constraint_hardness_ablation.py,
which covered M=16..128) to see whether the ~2.2-2.5x plateau observed
there holds, grows, or shrinks at larger M.

IMPORTANT METHODOLOGY NOTE (flag this explicitly in the manuscript):
The greedy forward selection used in every earlier script (03, 11, 12,
15, 16, 26) recomputes the FULL QUBO energy from every entry in Q at
every candidate evaluation -- O(k * M * |Q|) = effectively O(k*M^3).
This is fine up to M=256 (~67M operations, seconds) but becomes
impractical at M=512/1024 (~540M and ~4.3 BILLION operations respectively
-- realistically hours, not the smooth few-times-slower pattern smaller
M suggested). This script uses a VECTORIZED greedy (dense M x M numpy
matrix, incremental energy updates via matrix-vector products) that
computes the IDENTICAL greedy selection, just efficiently. Runtime
numbers from this script are NOT directly comparable to the naive
implementation's timings reported for M<=256 in Sections IV-H/I -- if
reporting a runtime-scaling story that spans both, note the
implementation change explicitly, or re-time M<=256 with this same
vectorized version for a fair single comparison.

Usage:
    python 27_pool_size_extended_512_1024.py --in mits_features.csv --fold 0 \\
        --k 8 --M_values 256,512,1024 --n_repeats 5 --out_dir pool_extended
"""
import argparse
import itertools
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


def build_qubo_dense_and_dict(H, y, lam, k_target):
    """Returns BOTH a dense M x M numpy matrix (for fast greedy) and the
    dict form (for dimod submission), built from the same C, b."""
    N = len(y)
    H_scaled = H / k_target
    C = (H_scaled.T @ H_scaled) / N
    b = (H_scaled.T @ y) / N
    M = H.shape[1]

    Q_dict = {}
    for i in range(M):
        Q_dict[(i, i)] = float(C[i, i] - 2 * b[i] + lam)
        for j in range(i + 1, M):
            Q_dict[(i, j)] = float(2 * C[i, j])

    # Qfull such that w^T Qfull w == energy(w) as defined by Q_dict
    # (Q_ii on diagonal, Q_ij split symmetrically off-diagonal so the
    # quadratic form double-counts correctly)
    Qfull = np.diag(C.diagonal() - 2 * b + lam)
    off_diag = C - np.diag(np.diag(C))  # C with zero diagonal (already symmetric)
    Qfull += off_diag  # do NOT add off_diag.T again -- C is already symmetric;
    # w^T Qfull w naturally double-counts each i!=j pair once via the sum over
    # both (i,j) and (j,i), which already reproduces dict's 2*C_ij per pair.
    # Adding off_diag.T on top of an already-symmetric off_diag double-counts
    # AGAIN, inflating off-diagonal energy 2x -- this was the bug.

    return Qfull, Q_dict, M


def greedy_forward_selection_fast(Qfull, M, k):
    """Vectorized greedy: identical selection to the naive dict-based
    version, computed via incremental matrix-vector products instead of
    re-summing the full energy from scratch at each step."""
    w = np.zeros(M)
    selected = []
    remaining = np.ones(M, dtype=bool)
    for _ in range(k):
        contrib = Qfull.diagonal() + 2 * (Qfull @ w)
        contrib_masked = np.where(remaining, contrib, np.inf)
        best_idx = int(np.argmin(contrib_masked))
        selected.append(best_idx)
        w[best_idx] = 1
        remaining[best_idx] = False
    return sorted(selected)


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def run_plain_qubo(Q_dict, M, sampler):
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q_dict)
    sampleset = sampler.sample(bqm)
    best = sampleset.first.sample
    return sorted([i for i in range(M) if best.get(i, 0) == 1])


def run_cqm(Q_dict, M, k, cqm_sampler):
    cqm = dimod.ConstrainedQuadraticModel()
    x = [dimod.Binary(f"x{i}") for i in range(M)]
    objective = dimod.QuadraticModel()
    for (i, j), val in Q_dict.items():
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


def analyze(runs, H_test, y_test):
    accs = np.array([evaluate_subset(H_test, y_test, r) * 100 for r in runs])
    jaccards = [jaccard(a, b) for a, b in itertools.combinations(runs, 2)]
    return {
        "mean_acc": float(accs.mean()), "std_acc": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "jaccard_mean": float(np.mean(jaccards)) if jaccards else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--M_values", type=str, default="256,512,1024")
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--out_dir", default="pool_extended")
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

    from dwave.system import LeapHybridSampler, LeapHybridCQMSampler
    plain_sampler = LeapHybridSampler()
    cqm_sampler = LeapHybridCQMSampler()

    all_results = {}

    for M in M_values:
        print(f"\n{'='*20} M={M} {'='*20}")

        t0 = time.perf_counter()
        rng = np.random.default_rng(RANDOM_STATE + args.fold)
        stumps = build_stump_pool(X_tr, y_tr, M, rng)
        t_pool = time.perf_counter() - t0

        t0 = time.perf_counter()
        H_tr = get_oof_predictions(stumps, X_tr, y_tr)
        t_oof = time.perf_counter() - t0
        H_te = np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in stumps])

        t0 = time.perf_counter()
        Qfull, Q_dict, _ = build_qubo_dense_and_dict(H_tr, y_tr, args.lam, args.k)
        t_qubo = time.perf_counter() - t0

        unpruned_acc = evaluate_subset(H_te, y_te, list(range(M))) * 100
        print(f"Pool build: {t_pool:.2f}s | OOF: {t_oof:.2f}s | QUBO assembly: {t_qubo:.2f}s")
        print(f"Unpruned pool acc: {unpruned_acc:.2f}%")

        t0 = time.perf_counter()
        greedy_sel = greedy_forward_selection_fast(Qfull, M, args.k)
        t_greedy = time.perf_counter() - t0
        greedy_acc = evaluate_subset(H_te, y_te, greedy_sel) * 100
        print(f"Greedy (vectorized): {t_greedy:.3f}s, acc={greedy_acc:.2f}%")

        print(f"Running {args.n_repeats} plain-QUBO submissions...")
        plain_runs, plain_times = [], []
        for i in range(args.n_repeats):
            t0 = time.perf_counter()
            r = run_plain_qubo(Q_dict, M, plain_sampler)
            plain_times.append(time.perf_counter() - t0)
            plain_runs.append(r)
        plain_result = analyze(plain_runs, H_te, y_te)
        print(f"  Plain-QUBO: acc={plain_result['mean_acc']:.2f}%+/-{plain_result['std_acc']:.2f}%  "
              f"Jaccard={plain_result['jaccard_mean']:.3f}  "
              f"time/call={np.mean(plain_times):.2f}s")

        print(f"Running {args.n_repeats} CQM submissions...")
        cqm_runs, cqm_times = [], []
        for i in range(args.n_repeats):
            t0 = time.perf_counter()
            r = run_cqm(Q_dict, M, args.k, cqm_sampler)
            cqm_times.append(time.perf_counter() - t0)
            if r is not None:
                cqm_runs.append(r)
        cqm_result = analyze(cqm_runs, H_te, y_te)
        print(f"  CQM:        acc={cqm_result['mean_acc']:.2f}%+/-{cqm_result['std_acc']:.2f}%  "
              f"Jaccard={cqm_result['jaccard_mean']:.3f}  "
              f"time/call={np.mean(cqm_times):.2f}s")

        jaccard_ratio = (cqm_result['jaccard_mean'] / plain_result['jaccard_mean']
                          if plain_result['jaccard_mean'] else None)
        print(f"  Jaccard ratio (CQM/Plain): {jaccard_ratio:.2f}x" if jaccard_ratio else "n/a")

        all_results[M] = {
            "pool_build_s": t_pool, "oof_s": t_oof, "qubo_assembly_s": t_qubo,
            "unpruned_acc": unpruned_acc,
            "greedy_time_s": t_greedy, "greedy_acc": greedy_acc,
            "plain_qubo": plain_result, "plain_time_per_call_s": float(np.mean(plain_times)),
            "cqm": cqm_result, "cqm_time_per_call_s": float(np.mean(cqm_times)),
            "jaccard_ratio": jaccard_ratio,
        }
        with open(os.path.join(args.out_dir, "extended_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    print("\n" + "=" * 90)
    print("SUMMARY (vectorized greedy -- NOT directly comparable to naive-greedy timings "
          "reported for M<=256 elsewhere in the manuscript)")
    print("=" * 90)
    print(f"{'M':>6} {'Greedy(s)':>10} {'CQM(s/call)':>12} {'GreedyAcc':>10} {'CQMAcc':>8} "
          f"{'PlainJacc':>10} {'CQMJacc':>9} {'Ratio':>7}")
    for M, r in all_results.items():
        print(f"{M:>6} {r['greedy_time_s']:>10.3f} {r['cqm_time_per_call_s']:>12.2f} "
              f"{r['greedy_acc']:>10.2f} {r['cqm']['mean_acc']:>8.2f} "
              f"{r['plain_qubo']['jaccard_mean']:>10.3f} {r['cqm']['jaccard_mean']:>9.3f} "
              f"{r['jaccard_ratio']:>6.2f}x")
    print(f"\nSaved to {args.out_dir}/extended_results.json")


if __name__ == "__main__":
    main()
