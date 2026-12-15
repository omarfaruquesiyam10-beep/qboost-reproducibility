"""
29_scip_repeat_jaccard.py

Tests the strongest scientific criticism raised in review: does the
reproducibility advantage of CQM (hard cardinality constraint) over
plain-QUBO (soft penalty) reflect a property of QUANTUM annealing, or
simply of "hard constraint" formulations generally, regardless of
solver? SCIP is a classical solver already using the identical hard
constraint (sum(x)==k) as CQM -- if SCIP is ALSO highly reproducible
across repeated runs, that undermines attributing the effect to the
quantum-hybrid solver specifically.

SCIP exposes genuine randomization controls (confirmed via
documentation, not assumed): randomization/randomseedshift shifts all
internal random seeds (LP solver, heuristics, branching), and
randomization/permutevars + permutationseed randomly permute variable
order before branching. Both are used here to give each repeat a
genuinely different search path, not a trivially deterministic rerun.

Runs SCIP n_repeats times, each with a different randomseedshift and
permutationseed, records the best-found selected subset (not
necessarily optimal -- same "best found within budget" framing as the
original single SCIP run, Section IV-O), and computes Jaccard
similarity across repeats, directly comparable to Table 4/9's CQM and
plain-QUBO Jaccard metrics.

Usage:
    python 29_scip_repeat_jaccard.py --qubo_dir qubo_out --fold 0 --k 8 \\
        --n_repeats 5 --time_limit 120 --out_dir scip_repeat
"""
import argparse
import itertools
import json
import os
import time
import numpy as np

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


def solve_scip_once(Q, M, k, time_limit, seed):
    from pyscipopt import Model, quicksum
    from pyscipopt.recipes.nonlinear import set_nonlinear_objective

    m = Model("exact_qubo_repeat")
    m.hideOutput()
    m.setParam("limits/time", time_limit)

    m.setIntParam("randomization/randomseedshift", seed)
    m.setBoolParam("randomization/permutevars", True)
    m.setIntParam("randomization/permutationseed", seed)

    x = {i: m.addVar(vtype="B", name=f"x{i}") for i in range(M)}
    obj = quicksum(
        val * x[i] if i == j else val * x[i] * x[j]
        for (i, j), val in Q.items()
    )
    set_nonlinear_objective(m, obj, sense="minimize")
    m.addCons(quicksum(x[i] for i in range(M)) == k)

    t0 = time.perf_counter()
    m.optimize()
    t1 = time.perf_counter()

    status = m.getStatus()
    if status not in ("optimal", "timelimit", "gaplimit"):
        return None, status, t1 - t0

    sol = m.getBestSol()
    selected = sorted([i for i in range(M) if m.getSolVal(sol, x[i]) > 0.5])
    return selected, status, t1 - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", default="qubo_out")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n_repeats", type=int, default=30,
                     help="30 to match the CQM/plain-QUBO n=30 protocol for a fair "
                          "statistical comparison")
    ap.add_argument("--time_limit", type=float, default=120)
    ap.add_argument("--out_dir", default="scip_repeat")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(f"{args.qubo_dir}/qubo_fold{args.fold}.json") as f:
        Q_raw = json.load(f)
    Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
    M = max(max(k) for k in Q.keys()) + 1

    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")

    print(f"Running SCIP {args.n_repeats} times, M={M}, k={args.k}, "
          f"time_limit={args.time_limit}s per run, each with a different "
          f"random seed shift (genuine randomization, not a no-op rerun)...")
    print(f"Total estimated time: up to {args.n_repeats * args.time_limit:.0f}s "
          f"({args.n_repeats * args.time_limit / 60:.1f} min)\n")

    runs = []
    accs = []
    for i in range(args.n_repeats):
        seed = 1000 + i * 137
        print(f"Run {i+1}/{args.n_repeats} (seed={seed})...")
        selected, status, t = solve_scip_once(Q, M, args.k, args.time_limit, seed)
        if selected is None:
            print(f"  No solution found (status={status}), skipping")
            continue
        acc = evaluate_subset(H_test, y_test, selected) * 100
        runs.append(selected)
        accs.append(acc)
        print(f"  status={status}, time={t:.1f}s, acc={acc:.2f}%, selected={selected}")

    if len(runs) < 2:
        print("\nFewer than 2 successful runs -- cannot compute Jaccard.")
        return

    jaccards = [jaccard(a, b) for a, b in itertools.combinations(runs, 2)]
    accs = np.array(accs)

    print(f"\n=== SCIP repeat-reproducibility summary (n={len(runs)}) ===")
    print(f"Accuracy: mean={accs.mean():.2f}%  std={accs.std(ddof=1):.2f}%  "
          f"min={accs.min():.2f}%  max={accs.max():.2f}%")
    print(f"Jaccard similarity across repeats: mean={np.mean(jaccards):.3f}  "
          f"std={np.std(jaccards):.3f}")

    print(f"\nDirect comparison (fold {args.fold}, k={args.k}):")
    print(f"  Plain-QUBO (D-Wave hybrid) Jaccard: 0.146  (n=30)")
    print(f"  CQM (D-Wave hybrid) Jaccard:        0.396  (n=30)")
    print(f"  SCIP (classical, hard constraint) Jaccard: {np.mean(jaccards):.3f}  (n={len(runs)})")

    if np.mean(jaccards) > 0.3:
        print("\n  INTERPRETATION: SCIP's classical search with the identical hard")
        print("  constraint is ALSO substantially reproducible -- this weakens any")
        print("  claim that CQM's reproducibility is specific to quantum annealing;")
        print("  it may instead be a general property of hard-cardinality-constrained")
        print("  search regardless of solver.")
    else:
        print("\n  INTERPRETATION: SCIP's classical search with the identical hard")
        print("  constraint is NOT substantially reproducible (low Jaccard) -- this")
        print("  is evidence CQM's reproducibility is not simply explained by the")
        print("  hard constraint alone, strengthening (though not proving) a role")
        print("  for the quantum-hybrid solver specifically.")

    result = {
        "n_repeats_successful": len(runs), "runs": runs, "accs": accs.tolist(),
        "jaccard_mean": float(np.mean(jaccards)), "jaccard_std": float(np.std(jaccards)),
    }
    with open(os.path.join(args.out_dir, f"scip_repeat_fold{args.fold}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {args.out_dir}/scip_repeat_fold{args.fold}.json")


if __name__ == "__main__":
    main()
