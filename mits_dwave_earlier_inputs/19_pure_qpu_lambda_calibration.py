"""
19_pure_qpu_lambda_calibration.py

The first rejection-sampling attempt (18_pure_qpu_rejection_sampling.py,
lambda=0.01) found the raw QPU's natural sparsity distribution centers at
~26, nowhere near k=8, with zero hits in 2000 reads -- rejection sampling
at that lambda is impractical. This script instead calibrates lambda
SPECIFICALLY for raw QPU: sweeps several lambda values (reusing the
already-saved C_fold0.npy / b_fold0.npy -- no pool rebuild needed),
submits each to the raw QPU with a moderate num_reads, and reports the
natural sparsity distribution at each lambda. Goal: find a lambda where
the raw annealer's natural distribution has non-trivial mass at exactly
k=8, making genuine rejection sampling feasible.

Usage:
    python 19_pure_qpu_lambda_calibration.py --qubo_dir qubo_out --fold 0 \\
        --k 8 --lambdas 1,5,10,15,20,25,30 --num_reads 500 --out_dir pure_qpu_calib
"""
import argparse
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


def build_qubo_from_Cb(C, b, lam):
    M = C.shape[0]
    Q = {}
    for i in range(M):
        Q[(i, i)] = float(C[i, i] - 2 * b[i] + lam)
        for j in range(i + 1, M):
            Q[(i, j)] = float(2 * C[i, j])
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", default="qubo_out")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lambdas", type=str, default="1,5,10,15,20,25,30")
    ap.add_argument("--num_reads", type=int, default=500)
    ap.add_argument("--out_dir", default="pure_qpu_calib")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lambdas = [float(l) for l in args.lambdas.split(",")]

    C = np.load(f"{args.qubo_dir}/C_fold{args.fold}.npy")
    b = np.load(f"{args.qubo_dir}/b_fold{args.fold}.npy")
    M = C.shape[0]
    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")

    from dwave.system import DWaveSampler, EmbeddingComposite
    sampler = EmbeddingComposite(DWaveSampler())

    all_results = {}
    best_lambda_for_k = None
    best_feasible_pct = 0.0

    for lam in lambdas:
        print(f"\n=== lambda={lam} ===")
        Q = build_qubo_from_Cb(C, b, lam)
        bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
        sampleset = sampler.sample(bqm, num_reads=args.num_reads)

        all_sparsities = []
        feasible_samples = []
        for datum in sampleset.data(fields=["sample", "energy", "num_occurrences"]):
            w = np.array([datum.sample.get(i, 0) for i in range(M)])
            sparsity = int(w.sum())
            all_sparsities.extend([sparsity] * datum.num_occurrences)
            if sparsity == args.k:
                feasible_samples.append((datum.energy, datum.sample, datum.num_occurrences))

        all_sparsities = np.array(all_sparsities)
        n_total = len(all_sparsities)
        n_feasible = sum(occ for _, _, occ in feasible_samples)
        feasible_pct = n_feasible / n_total * 100

        median_sparsity = np.median(all_sparsities)
        print(f"  median |w|_0 = {median_sparsity:.1f}, range [{all_sparsities.min()}, {all_sparsities.max()}]")
        print(f"  feasible (|w|_0==k={args.k}): {n_feasible}/{n_total} ({feasible_pct:.2f}%)")

        best_acc = None
        if n_feasible > 0:
            feasible_samples.sort(key=lambda x: x[0])
            best_energy, best_sample, _ = feasible_samples[0]
            best_selected = sorted([i for i in range(M) if best_sample.get(i, 0) == 1])
            best_acc = evaluate_subset(H_test, y_test, best_selected) * 100
            print(f"  best feasible read accuracy: {best_acc:.2f}%")

        all_results[lam] = {
            "median_sparsity": float(median_sparsity),
            "sparsity_min": int(all_sparsities.min()), "sparsity_max": int(all_sparsities.max()),
            "n_feasible": int(n_feasible), "n_total": n_total, "feasible_pct": float(feasible_pct),
            "best_acc": best_acc,
        }

        if feasible_pct > best_feasible_pct:
            best_feasible_pct = feasible_pct
            best_lambda_for_k = lam

        with open(os.path.join(args.out_dir, "lambda_calibration.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("CALIBRATION SUMMARY")
    print("=" * 70)
    print(f"{'lambda':>8} {'median|w|0':>11} {'range':>12} {'feasible%':>10} {'best_acc':>9}")
    for lam, r in all_results.items():
        rng = f"[{r['sparsity_min']},{r['sparsity_max']}]"
        acc_str = f"{r['best_acc']:.2f}%" if r['best_acc'] is not None else "n/a"
        print(f"{lam:>8} {r['median_sparsity']:>11.1f} {rng:>12} {r['feasible_pct']:>9.2f}% {acc_str:>9}")

    if best_lambda_for_k is not None and best_feasible_pct > 0:
        print(f"\nBest lambda for hitting k={args.k}: lambda={best_lambda_for_k} "
              f"({best_feasible_pct:.2f}% of reads feasible)")
        print(f"Recommend re-running 18_pure_qpu_rejection_sampling.py-style collection "
              f"at this lambda with a larger num_reads for a solid pure-QPU sample.")
    else:
        print(f"\nNo lambda in the tested range produced any feasible (|w|_0==k) reads.")
        print(f"The raw QPU's natural sparsity may simply not overlap k={args.k} in this")
        print(f"lambda range -- worth reporting as a finding in itself (pure annealing")
        print(f"hardware cannot easily reach this cardinality without hybrid assistance).")


if __name__ == "__main__":
    main()
