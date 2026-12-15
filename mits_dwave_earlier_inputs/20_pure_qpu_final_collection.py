"""
20_pure_qpu_final_collection.py

Uses the lambda=25 calibration point found in 19_pure_qpu_lambda_calibration.py
(11.2% natural feasibility rate at k=8) to collect a properly-sized pure-QPU
sample: submit with larger num_reads, gather ALL feasible (|w|_0==k) reads,
report their accuracy distribution (not just the single best-energy read).
This is the final, genuine pure-QPU (zero hybrid solver) data point,
directly comparable to CQM and greedy for the same fold.

Usage:
    python 20_pure_qpu_final_collection.py --qubo_dir qubo_out --fold 0 --k 8 \\
        --lam 25 --num_reads 3000 --out_dir pure_qpu_final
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
    ap.add_argument("--lam", type=float, default=25)
    ap.add_argument("--num_reads", type=int, default=3000)
    ap.add_argument("--out_dir", default="pure_qpu_final")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    C = np.load(f"{args.qubo_dir}/C_fold{args.fold}.npy")
    b = np.load(f"{args.qubo_dir}/b_fold{args.fold}.npy")
    M = C.shape[0]
    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")

    Q = build_qubo_from_Cb(C, b, args.lam)
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    print(f"Submitting to RAW QPU (no hybrid solver), lambda={args.lam}, "
          f"num_reads={args.num_reads}...")
    from dwave.system import DWaveSampler, EmbeddingComposite
    sampler = EmbeddingComposite(DWaveSampler())
    sampleset = sampler.sample(bqm, num_reads=args.num_reads)

    feasible_samples = []
    n_total = 0
    for datum in sampleset.data(fields=["sample", "energy", "num_occurrences"]):
        n_total += datum.num_occurrences
        w = np.array([datum.sample.get(i, 0) for i in range(M)])
        if int(w.sum()) == args.k:
            feasible_samples.append((datum.energy, datum.sample, datum.num_occurrences))

    n_feasible = sum(occ for _, _, occ in feasible_samples)
    print(f"\nFeasible reads: {n_feasible}/{n_total} ({n_feasible/n_total*100:.2f}%)")

    if n_feasible == 0:
        print("No feasible reads -- try more num_reads or a different lambda.")
        return

    feasible_samples.sort(key=lambda x: x[0])
    all_accs = []
    all_selected = []
    for energy, sample, occ in feasible_samples:
        sel = sorted([i for i in range(M) if sample.get(i, 0) == 1])
        acc = evaluate_subset(H_test, y_test, sel) * 100
        all_accs.extend([acc] * occ)
        all_selected.append(sel)
    all_accs = np.array(all_accs)

    best_energy, best_sample, _ = feasible_samples[0]
    best_selected = sorted([i for i in range(M) if best_sample.get(i, 0) == 1])
    best_acc = evaluate_subset(H_test, y_test, best_selected) * 100

    print(f"\nPure-QPU (raw annealing, k={args.k}, lambda={args.lam}) results:")
    print(f"  Best-energy feasible read: acc={best_acc:.2f}%  selected={best_selected}")
    print(f"  Across all {n_feasible} feasible reads: mean={all_accs.mean():.2f}%  "
          f"std={all_accs.std(ddof=1):.2f}%  min={all_accs.min():.2f}%  max={all_accs.max():.2f}%")

    print(f"\nDirect comparison (fold 0, k=8):")
    print(f"  Classical Greedy:        61.35%")
    print(f"  CQM (hybrid, n=30 mean): 60.00%  (std=1.01%)")
    print(f"  Plain-QUBO (hybrid, n=30 mean): 60.13%  (std=1.71%)")
    print(f"  Pure QPU (this run, best-energy): {best_acc:.2f}%")
    print(f"  Pure QPU (this run, mean of {n_feasible} feasible reads): {all_accs.mean():.2f}%")

    result = {
        "lambda": args.lam, "n_total": n_total, "n_feasible": int(n_feasible),
        "feasible_pct": float(n_feasible / n_total * 100),
        "best_acc": float(best_acc), "best_selected": best_selected,
        "all_feasible_accs_mean": float(all_accs.mean()),
        "all_feasible_accs_std": float(all_accs.std(ddof=1)),
        "all_feasible_accs_min": float(all_accs.min()),
        "all_feasible_accs_max": float(all_accs.max()),
    }
    with open(os.path.join(args.out_dir, f"pure_qpu_final_fold{args.fold}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {args.out_dir}/pure_qpu_final_fold{args.fold}.json")
    print("\nNOTE: this result is at lambda=25, NOT lambda=0.01 used elsewhere in the")
    print("paper for plain-QUBO/CQM. It is not a same-lambda comparison -- report it as")
    print("'pure QPU at its own calibrated operating point' rather than implying it used")
    print("the same QUBO instance as the hybrid-solver results.")


if __name__ == "__main__":
    main()
