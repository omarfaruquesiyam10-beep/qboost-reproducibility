"""
17_full_stability_all_folds.py

Fix #2: extends the Step 2 deep-dive (30 repeats, Jaccard overlap) from
fold 0 only to ALL 5 folds. Reuses the QUBO matrices already saved in
qubo_out/qubo_fold{0..4}.json (from the original 5-fold build) -- no
pool rebuild needed, keeps this consistent with every prior result that
used that same pool.

Budget: no constraint per instruction -- runs the full n=30 per
formulation per fold (not a scoped-down repeat count like the earlier
cross-seed check). Total: 30 x 2 x 5 = 300 D-Wave calls.

Usage:
    python 17_full_stability_all_folds.py --qubo_dir qubo_out --n_repeats 30 \\
        --out_dir full_stability_all_folds
"""
import argparse
import itertools
import json
import os
import numpy as np
import dimod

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


def analyze(name, fold, runs, M, H_test, y_test):
    accs = np.array([evaluate_subset(H_test, y_test, r) * 100 for r in runs])
    n = len(accs)
    mean, std = accs.mean(), accs.std(ddof=1)
    se = std / np.sqrt(n)
    ci95 = (mean - 1.96 * se, mean + 1.96 * se)

    jaccards = [jaccard(a, b) for a, b in itertools.combinations(runs, 2)]
    jacc_mean, jacc_std = np.mean(jaccards), np.std(jaccards)

    freq = np.zeros(M, dtype=int)
    for r in runs:
        for i in r:
            freq[i] += 1
    top5 = np.argsort(freq)[::-1][:5]

    print(f"  [{name} fold {fold}] n={n}  mean={mean:.2f}%  std={std:.2f}%  "
          f"95%CI=[{ci95[0]:.2f},{ci95[1]:.2f}]  Jaccard={jacc_mean:.3f}+/-{jacc_std:.3f}  "
          f"top5={[(int(i), int(freq[i])) for i in top5]}")

    return {
        "fold": fold, "n": n, "mean": float(mean), "std": float(std),
        "ci95": [float(ci95[0]), float(ci95[1])],
        "jaccard_mean": float(jacc_mean), "jaccard_std": float(jacc_std),
        "accs": accs.tolist(), "runs": [list(r) for r in runs], "freq": freq.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", default="qubo_out")
    ap.add_argument("--n_repeats", type=int, default=30)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out_dir", default="full_stability_all_folds")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    from dwave.system import LeapHybridSampler, LeapHybridCQMSampler
    plain_sampler = LeapHybridSampler()
    cqm_sampler = LeapHybridCQMSampler()

    all_results = {}

    for fold in range(5):
        print(f"\n{'='*20} FOLD {fold} {'='*20}")
        with open(f"{args.qubo_dir}/qubo_fold{fold}.json") as f:
            Q_raw = json.load(f)
        Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
        M = max(max(k) for k in Q.keys()) + 1

        H_test = np.load(f"{args.qubo_dir}/H_test_fold{fold}.npy")
        y_test = np.load(f"{args.qubo_dir}/y_test_fold{fold}.npy")

        print(f"Running {args.n_repeats} plain-QUBO submissions...")
        plain_runs = []
        for i in range(args.n_repeats):
            r = run_plain_qubo(Q, M, plain_sampler)
            plain_runs.append(r)
            if (i + 1) % 10 == 0:
                print(f"  ...{i+1}/{args.n_repeats} plain-QUBO done")
        plain_result = analyze("Plain-QUBO", fold, plain_runs, M, H_test, y_test)

        print(f"Running {args.n_repeats} CQM submissions...")
        cqm_runs = []
        for i in range(args.n_repeats):
            r = run_cqm(Q, M, args.k, cqm_sampler)
            if r is None:
                continue
            cqm_runs.append(r)
            if (i + 1) % 10 == 0:
                print(f"  ...{i+1}/{args.n_repeats} CQM done")
        cqm_result = analyze("CQM", fold, cqm_runs, M, H_test, y_test)

        all_results[fold] = {"plain_qubo": plain_result, "cqm": cqm_result}

        with open(os.path.join(args.out_dir, "all_folds_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"(checkpoint saved after fold {fold})")

    print("\n" + "=" * 80)
    print("FULL 5-FOLD SUMMARY (n=30 per formulation per fold)")
    print("=" * 80)
    print(f"{'Fold':>5} {'PlainMean':>10} {'PlainStd':>9} {'PlainJacc':>10} "
          f"{'CQMMean':>9} {'CQMStd':>8} {'CQMJacc':>8}")
    plain_means, cqm_means, plain_stds, cqm_stds, plain_jaccs, cqm_jaccs = [], [], [], [], [], []
    for fold, r in all_results.items():
        p, c = r["plain_qubo"], r["cqm"]
        plain_means.append(p["mean"]); cqm_means.append(c["mean"])
        plain_stds.append(p["std"]); cqm_stds.append(c["std"])
        plain_jaccs.append(p["jaccard_mean"]); cqm_jaccs.append(c["jaccard_mean"])
        print(f"{fold:>5} {p['mean']:>10.2f} {p['std']:>9.2f} {p['jaccard_mean']:>10.3f} "
              f"{c['mean']:>9.2f} {c['std']:>8.2f} {c['jaccard_mean']:>8.3f}")

    print(f"\nAcross all 5 folds (mean of per-fold means):")
    print(f"  Plain-QUBO: acc={np.mean(plain_means):.2f}% (std of fold-means={np.std(plain_means, ddof=1):.2f}), "
          f"mean within-fold std={np.mean(plain_stds):.2f}, mean Jaccard={np.mean(plain_jaccs):.3f}")
    print(f"  CQM:        acc={np.mean(cqm_means):.2f}% (std of fold-means={np.std(cqm_means, ddof=1):.2f}), "
          f"mean within-fold std={np.mean(cqm_stds):.2f}, mean Jaccard={np.mean(cqm_jaccs):.3f}")

    cqm_std_wins = sum(1 for p, c in zip(plain_stds, cqm_stds) if c < p)
    cqm_jacc_wins = sum(1 for p, c in zip(plain_jaccs, cqm_jaccs) if c > p)
    print(f"\nCQM had lower within-fold std in {cqm_std_wins}/5 folds")
    print(f"CQM had higher Jaccard in {cqm_jacc_wins}/5 folds")
    print(f"\nFull results saved to {args.out_dir}/all_folds_results.json")


if __name__ == "__main__":
    main()
