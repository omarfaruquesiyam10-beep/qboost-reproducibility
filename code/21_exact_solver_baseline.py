"""
21_exact_solver_baseline.py

Fix/Item #1: exact classical MIQP baseline on the SAME k=8 cardinality-
constrained BQP that CQM solves (Section III-D's formulation):
    minimize  x^T Q x   subject to  sum(x) = k,  x in {0,1}^M

Answers the sharpest reviewer critique: "how does D-Wave compare to a
solver that GUARANTEES optimality, not just a greedy heuristic?"

Tries solvers in this order (first available wins):
  1. Gurobi (gurobipy) -- native quadratic binary support, cleanest
  2. SCIP (pyscipopt) -- native quadratic binary support, free/open-source
  3. OR-Tools CP-SAT -- linearized via McCormick envelope (x_i*x_j -> y_ij),
     free/open-source, no license needed anywhere

Reports: optimal objective value, optimal selected subset, downstream
test accuracy, wall-clock solve time, and proof of optimality (or best
bound + gap if a time limit was hit).

Usage:
    python 21_exact_solver_baseline.py --qubo_dir qubo_out --fold 0 --k 8 \\
        --time_limit 300 --out_dir exact_solver_baseline
"""
import argparse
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


def try_gurobi(Q, M, k, time_limit):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        return None
    try:
        m = gp.Model("exact_qubo")
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = time_limit
        x = m.addVars(M, vtype=GRB.BINARY, name="x")
        obj = gp.QuadExpr()
        for (i, j), val in Q.items():
            if i == j:
                obj += val * x[i]
            else:
                obj += val * x[i] * x[j]
        m.setObjective(obj, GRB.MINIMIZE)
        m.addConstr(gp.quicksum(x[i] for i in range(M)) == k)
        t0 = time.perf_counter()
        m.optimize()
        t1 = time.perf_counter()
        if m.SolCount == 0:
            return {"solver": "gurobi", "status": "no_solution", "time_s": t1 - t0}
        selected = sorted([i for i in range(M) if x[i].X > 0.5])
        return {
            "solver": "gurobi", "selected": selected, "objective": float(m.ObjVal),
            "time_s": t1 - t0, "optimal": m.Status == GRB.OPTIMAL,
            "mip_gap": float(m.MIPGap) if m.Status != GRB.OPTIMAL else 0.0,
            "status_code": int(m.Status),
        }
    except Exception as e:
        print(f"Gurobi attempt failed: {e}")
        return None


def try_scip(Q, M, k, time_limit):
    try:
        from pyscipopt import Model, quicksum
        from pyscipopt.recipes.nonlinear import set_nonlinear_objective
    except ImportError:
        return None
    try:
        m = Model("exact_qubo")
        m.hideOutput()
        m.setParam("limits/time", time_limit)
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
            return {"solver": "scip", "status": status, "time_s": t1 - t0}
        sol = m.getBestSol()
        selected = sorted([i for i in range(M) if m.getSolVal(sol, x[i]) > 0.5])
        return {
            "solver": "scip", "selected": selected, "objective": float(m.getObjVal()),
            "time_s": t1 - t0, "optimal": status == "optimal",
            "mip_gap": float(m.getGap()) if status != "optimal" else 0.0,
            "status_code": status,
        }
    except Exception as e:
        print(f"SCIP attempt failed: {e}")
        return None


def try_cpsat(Q, M, k, time_limit):
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    try:
        SCALE = 1_000_000
        model = cp_model.CpModel()
        x = [model.NewBoolVar(f"x{i}") for i in range(M)]

        linear_terms = []
        for (i, j), val in Q.items():
            coef = int(round(val * SCALE))
            if i == j:
                linear_terms.append((coef, x[i]))
            else:
                y = model.NewBoolVar(f"y_{i}_{j}")
                model.Add(y <= x[i])
                model.Add(y <= x[j])
                model.Add(y >= x[i] + x[j] - 1)
                linear_terms.append((coef, y))

        model.Minimize(sum(coef * var for coef, var in linear_terms))
        model.Add(sum(x) == k)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_search_workers = 8

        t0 = time.perf_counter()
        status = solver.Solve(model)
        t1 = time.perf_counter()

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {"solver": "cpsat", "status": solver.StatusName(status), "time_s": t1 - t0}

        selected = sorted([i for i in range(M) if solver.Value(x[i]) == 1])
        obj_val = solver.ObjectiveValue() / SCALE
        best_bound = solver.BestObjectiveBound() / SCALE
        gap = abs(obj_val - best_bound) / (abs(obj_val) + 1e-9)
        return {
            "solver": "cpsat", "selected": selected, "objective": float(obj_val),
            "time_s": t1 - t0, "optimal": status == cp_model.OPTIMAL,
            "mip_gap": float(gap), "status_code": solver.StatusName(status),
        }
    except Exception as e:
        print(f"CP-SAT attempt failed: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", default="qubo_out")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--time_limit", type=float, default=300,
                     help="seconds; exact solvers can be slow to PROVE optimality "
                          "even if they find the optimum quickly")
    ap.add_argument("--out_dir", default="exact_solver_baseline")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(f"{args.qubo_dir}/qubo_fold{args.fold}.json") as f:
        Q_raw = json.load(f)
    Q = {tuple(map(int, k.split(","))): v for k, v in Q_raw.items()}
    M = max(max(k) for k in Q.keys()) + 1

    H_test = np.load(f"{args.qubo_dir}/H_test_fold{args.fold}.npy")
    y_test = np.load(f"{args.qubo_dir}/y_test_fold{args.fold}.npy")

    print(f"Solving exact k={args.k} cardinality-constrained BQP, M={M}, "
          f"time_limit={args.time_limit}s...")
    print("Trying solvers in order: Gurobi -> SCIP -> OR-Tools CP-SAT\n")

    result = try_gurobi(Q, M, args.k, args.time_limit)
    if result is None:
        print("Gurobi not available (gurobipy not installed or no license). Trying SCIP...")
        result = try_scip(Q, M, args.k, args.time_limit)
    if result is None:
        print("SCIP not available (pyscipopt not installed). Trying OR-Tools CP-SAT...")
        result = try_cpsat(Q, M, args.k, args.time_limit)
    if result is None:
        print("\nNo exact solver available. Install one of:")
        print("  pip install gurobipy --break-system-packages   (needs free academic license)")
        print("  pip install pyscipopt --break-system-packages  (fully free, no license)")
        print("  pip install ortools --break-system-packages    (fully free, no license)")
        return

    print(f"\nSolver used: {result['solver']}")
    if "selected" not in result:
        print(f"No solution found: status={result.get('status')}, time={result['time_s']:.2f}s")
        return

    acc = evaluate_subset(H_test, y_test, result["selected"]) * 100
    result["accuracy"] = acc

    print(f"Selected {len(result['selected'])} stumps: {result['selected']}")
    print(f"Objective value: {result['objective']:.6f}")
    if result['optimal']:
        print(f"Provably optimal: True")
    else:
        gap = result['mip_gap']
        gap_str = "inf (no bound established yet)" if gap > 1e6 or gap != gap else f"{gap*100:.2f}%"
        print(f"Provably optimal: False  (MIP gap: {gap_str})")
    print(f"Solve time: {result['time_s']:.2f}s")
    print(f"Test accuracy: {acc:.2f}%")

    print(f"\nDirect comparison (fold {args.fold}, k={args.k}):")
    print(f"  Classical Greedy (heuristic):     61.35%")
    print(f"  CQM (D-Wave hybrid, n=30 mean):   60.00%")
    print(f"  Plain-QUBO (D-Wave hybrid, n=30): 60.13%")
    print(f"  Exact solver ({result['solver']}, "
          f"{'optimal' if result['optimal'] else 'best found'}): {acc:.2f}%")

    with open(os.path.join(args.out_dir, f"exact_solver_fold{args.fold}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {args.out_dir}/exact_solver_fold{args.fold}.json")


if __name__ == "__main__":
    main()
