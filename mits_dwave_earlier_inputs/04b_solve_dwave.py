"""
04b_solve_dwave.py

Submits the saved QUBO to D-Wave and evaluates the selected subset on the
held-out test fold. Two solver options:

  --solver hybrid  -> LeapHybridSampler (safe default, counts against your
                       Leap quota as a hybrid solve, NOT raw QPU seconds --
                       cheap, recommended for iterating on lambda)
  --solver qpu     -> DWaveSampler + EmbeddingComposite (direct QPU, uses
                       your actual QPU seconds -- M=64 is a small dense
                       problem so this should be fast, but don't loop this
                       in a big lambda sweep without checking usage first)

Requires: pip install dwave-ocean-sdk
Requires: dwave setup  (or set DWAVE_API_TOKEN env var) once, before running.

Usage:
    python 04b_solve_dwave.py --qubo_dir qubo_out --fold 0 --solver hybrid
    python 04b_solve_dwave.py --qubo_dir qubo_out --fold 0 --solver qpu --num_reads 1000
"""
import argparse
import json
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
    ap.add_argument("--solver", choices=["hybrid", "qpu"], default="hybrid")
    ap.add_argument("--num_reads", type=int, default=1000, help="only used for --solver qpu")
    args = ap.parse_args()

    with open(f"{args.qubo_dir}/qubo_fold{args.fold}.json") as f:
        Q_raw = json.load(f)
    Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    if args.solver == "hybrid":
        from dwave.system import LeapHybridSampler
        sampler = LeapHybridSampler()
        sampleset = sampler.sample(bqm)
    else:
        from dwave.system import DWaveSampler, EmbeddingComposite
        sampler = EmbeddingComposite(DWaveSampler())
        sampleset = sampler.sample(bqm, num_reads=args.num_reads)

    best = sampleset.first.sample
    M = max(max(k) for k in Q.keys()) + 1
    selected = [i for i in range(M) if best.get(i, 0) == 1]
    print(f"Selected {len(selected)} / {M} stumps: {sorted(selected)}")

    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")
    acc = evaluate_subset(H_test, y_test, selected)
    print(f"D-Wave ({args.solver}) selected-subset test accuracy: {acc*100:.2f}%")
    print(f"Sparsity: {len(selected)}/{M} = {len(selected)/M*100:.1f}% of pool kept")
    print("\nCompare directly to 04a_classical_baselines.py output for this same fold.")


if __name__ == "__main__":
    main()
