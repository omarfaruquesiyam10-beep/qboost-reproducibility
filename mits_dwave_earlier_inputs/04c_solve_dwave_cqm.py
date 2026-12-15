"""
04c_solve_dwave_cqm.py

Fixes the uncontrolled-sparsity problem seen with plain QUBO on the QPU
sampler (which selected 22 or 15 stumps instead of the target k=8 -- QUBO
only SOFT-penalizes size via lambda, doesn't guarantee it).

Uses D-Wave's Constrained Quadratic Model (CQM) with an explicit equality
constraint sum(x) == k. This ALWAYS runs on LeapHybridCQMSolver -- there is
no raw/pure-QPU path for CQM. Report it as such: "hybrid-with-guaranteed-
cardinality," not "pure QPU."

This gives a fair, same-k comparison against greedy forward selection
(which also always returns exactly k).

Requires: pip install dwave-ocean-sdk dimod

Usage:
    python 04c_solve_dwave_cqm.py --qubo_dir qubo_out --fold 0 --k 8
    # repeat a few times to check run-to-run variance, same as 04b
"""
import argparse
import json
import numpy as np
import dimod
from dwave.system import LeapHybridCQMSampler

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
    ap.add_argument("--k", type=int, default=8, help="EXACT number of stumps to select")
    ap.add_argument("--time_limit", type=float, default=None,
                     help="optional seconds limit for hybrid CQM solver (default: solver auto)")
    args = ap.parse_args()

    with open(f"{args.qubo_dir}/qubo_fold{args.fold}.json") as f:
        Q_raw = json.load(f)
    Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
    M = max(max(k) for k in Q.keys()) + 1

    # Build CQM: binary vars x_0..x_{M-1}, same quadratic objective as the
    # QUBO (linear terms from Q[i,i], quadratic from Q[i,j], i<j), PLUS a
    # hard equality constraint forcing exactly k selected.
    cqm = dimod.ConstrainedQuadraticModel()
    x = [dimod.Binary(f"x{i}") for i in range(M)]

    objective = dimod.QuadraticModel()
    for (i, j), val in Q.items():
        if i == j:
            objective += val * x[i]
        else:
            objective += val * x[i] * x[j]
    cqm.set_objective(objective)

    cqm.add_constraint(sum(x) == args.k, label="cardinality")

    sampler = LeapHybridCQMSampler()
    kwargs = {}
    if args.time_limit is not None:
        kwargs["time_limit"] = args.time_limit
    sampleset = sampler.sample_cqm(cqm, **kwargs)

    feasible = sampleset.filter(lambda row: row.is_feasible)
    if len(feasible) == 0:
        print("WARNING: no feasible solution returned (constraint not satisfied by any sample).")
        print("Try a larger --time_limit, or check the cardinality constraint is achievable.")
        return

    best = feasible.first.sample
    selected = [i for i in range(M) if best[f"x{i}"] == 1]
    print(f"CQM selected {len(selected)} / {M} stumps (target k={args.k}): {sorted(selected)}")
    assert len(selected) == args.k, "cardinality constraint violated -- should not happen if feasible"

    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")
    acc = evaluate_subset(H_test, y_test, selected)
    print(f"D-Wave CQM (hybrid, guaranteed k={args.k}) test accuracy: {acc*100:.2f}%")
    print("\nCompare directly to greedy (04a) and plain-QUBO hybrid (04b) for this same fold.")
    print("This is the FAIR comparison -- all three methods now return exactly k stumps.")


if __name__ == "__main__":
    main()
