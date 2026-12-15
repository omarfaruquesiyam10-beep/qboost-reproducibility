"""
18_pure_qpu_rejection_sampling.py

Fix #4: D-Wave's CQM solver is hybrid-only (Section III-D already states
this plainly). This script gets an actual PURE-QPU data point at matched
cardinality (k=8) via rejection sampling: submit the plain QUBO directly
to the raw QPU (DWaveSampler + EmbeddingComposite, NO hybrid solver
involved) with a large num_reads, then filter the full returned sample
set for the subset of reads that happen to land on exactly |w|_0 == k.
Among those feasible reads, take the lowest-energy one as the "pure QPU
at k=8" result.

This is standard practice for using unconstrained QPU annealing on a
problem with a cardinality constraint the raw hardware can't natively
enforce. It is NOT a hybrid solver in any part of this pipeline -- only
DWaveSampler + EmbeddingComposite, i.e. genuine physical annealing.

Reports:
  - the natural (uncontrolled) sparsity distribution across all reads
    (bonus: shows what the "unconstrained" annealer actually prefers)
  - what fraction of reads happened to be feasible (|w|_0==k)
  - the best feasible read's accuracy, compared directly to CQM and greedy

Usage:
    python 18_pure_qpu_rejection_sampling.py --qubo_dir qubo_out --fold 0 \\
        --k 8 --num_reads 2000 --out_dir pure_qpu_rejection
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", default="qubo_out")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--num_reads", type=int, default=2000)
    ap.add_argument("--out_dir", default="pure_qpu_rejection")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(f"{args.qubo_dir}/qubo_fold{args.fold}.json") as f:
        Q_raw = json.load(f)
    Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
    M = max(max(k) for k in Q.keys()) + 1
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    print(f"Submitting to RAW QPU (DWaveSampler + EmbeddingComposite, NO hybrid "
          f"solver) with num_reads={args.num_reads}...")
    from dwave.system import DWaveSampler, EmbeddingComposite
    sampler = EmbeddingComposite(DWaveSampler())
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

    print(f"\nTotal reads: {n_total}")
    print(f"Natural (uncontrolled) sparsity distribution:")
    vals, counts = np.unique(all_sparsities, return_counts=True)
    for v, c in zip(vals, counts):
        bar = "#" * int(50 * c / n_total)
        print(f"  |w|_0={v:3d}: {c:5d} reads ({c/n_total*100:5.1f}%)  {bar}")

    print(f"\nFeasible reads (|w|_0 == k={args.k}): {n_feasible} / {n_total} "
          f"({n_feasible/n_total*100:.2f}%)")

    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")

    if n_feasible == 0:
        print("\nNo feasible reads found at this num_reads. Try increasing --num_reads.")
        result = {"n_total": n_total, "n_feasible": 0,
                   "sparsity_dist": {int(v): int(c) for v, c in zip(vals, counts)}}
    else:
        feasible_samples.sort(key=lambda x: x[0])
        best_energy, best_sample, best_occ = feasible_samples[0]
        best_selected = sorted([i for i in range(M) if best_sample.get(i, 0) == 1])
        best_acc = evaluate_subset(H_test, y_test, best_selected) * 100

        feasible_accs = []
        for energy, sample, occ in feasible_samples:
            sel = sorted([i for i in range(M) if sample.get(i, 0) == 1])
            acc = evaluate_subset(H_test, y_test, sel) * 100
            feasible_accs.extend([acc] * occ)
        feasible_accs = np.array(feasible_accs)

        print(f"\nBest-energy feasible read: selected={best_selected}")
        print(f"Pure-QPU (rejection-sampled, k={args.k}) accuracy: {best_acc:.2f}%")
        print(f"Accuracy across ALL {n_feasible} feasible reads: "
              f"mean={feasible_accs.mean():.2f}%  "
              f"std={feasible_accs.std(ddof=1) if len(feasible_accs) > 1 else 0:.2f}%  "
              f"min={feasible_accs.min():.2f}%  max={feasible_accs.max():.2f}%")

        result = {
            "n_total": n_total, "n_feasible": int(n_feasible),
            "feasible_pct": float(n_feasible / n_total * 100),
            "sparsity_dist": {int(v): int(c) for v, c in zip(vals, counts)},
            "best_selected": best_selected, "best_acc": float(best_acc),
            "feasible_accs_mean": float(feasible_accs.mean()),
            "feasible_accs_std": float(feasible_accs.std(ddof=1)) if len(feasible_accs) > 1 else 0.0,
        }

    with open(os.path.join(args.out_dir, f"pure_qpu_fold{args.fold}.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved to {args.out_dir}/pure_qpu_fold{args.fold}.json")
    print("\nIMPORTANT: this result used ZERO hybrid-solver assistance -- pure physical")
    print("annealing hardware only (DWaveSampler + EmbeddingComposite). Compare directly")
    print("against CQM (hybrid) and greedy (classical) for this same fold to see whether")
    print("removing the hybrid solver's classical assistance changes the picture.")


if __name__ == "__main__":
    main()
