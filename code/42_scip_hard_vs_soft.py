"""
42_scip_hard_vs_soft.py

The constraint-type experiment, with the solver held fixed. No D-Wave quota.

WHY THIS IS BETTER CONTROLLED THAN THE EXISTING EVIDENCE
    Section IV-N/O currently establishes constraint type as follows:
        plain-QUBO (soft penalty, D-Wave hybrid)   Jaccard 0.163
        SCIP       (hard constraint, classical)    Jaccard 0.327
        CQM        (hard constraint, D-Wave hybrid) Jaccard 0.400
    Every hard-versus-soft contrast in that table also changes the solver, so
    the attribution to constraint type is observational -- as Section IV-O now
    concedes.

    This script runs SCIP against BOTH formulations of the same instance, with
    the same randomization mechanism and the same seed sequence. The only thing
    that differs between the two arms is whether the cardinality requirement is
    an equality constraint or a quadratic penalty. That isolates constraint type
    experimentally rather than observationally, which is what the paper has been
    unable to claim.

    Run it on the baseline pool and, if a usable stratified pool exists, on that
    too. Comparing the hard/soft gap across the two pools answers the
    redundancy question as well.

CALIBRATION
    A soft penalty does not fix cardinality, so the two arms would otherwise be
    solving for different k. The script first sweeps the penalty weight mu and
    picks the value whose median selected cardinality is closest to k, then runs
    the repeats at that mu. The achieved cardinality distribution is reported;
    if it is wide, say so, because a soft arm that wanders in k is not
    comparable on Jaccard.

Usage:
    python 42_scip_hard_vs_soft.py --qubo_dir qubo_out --fold 0 --k 8 \
        --n_repeats 20 --time_limit 60 --out scip_hard_vs_soft_baseline.json

    python 42_scip_hard_vs_soft.py --qubo_dir qubo_strat --fold 0 --k 8 \
        --n_repeats 20 --time_limit 60 --out scip_hard_vs_soft_strat.json
"""
import argparse, itertools, json, os
import numpy as np

VALID_D = np.array([3,5,7,9,11,13,15,17,19])
rnd = lambda p: VALID_D[np.abs(np.asarray(p)[:,None]-VALID_D[None,:]).argmin(axis=1)]
jac = lambda a,b: (len(set(a)&set(b))/len(set(a)|set(b))) if (set(a)|set(b)) else 1.0


def solve(C, b, k, seed, time_limit, hard, mu=0.0):
    """One SCIP run. hard=True -> equality constraint; else quadratic penalty."""
    from pyscipopt import Model
    M = len(b)
    m = Model(); m.hideOutput()
    m.setParam("limits/time", time_limit)
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))
    w = [m.addVar(vtype="B", name=f"w{i}") for i in range(M)]
    obj = sum(float(C[i][i])*w[i] for i in range(M)) \
        + sum(2*float(C[i][j])*w[i]*w[j] for i in range(M) for j in range(i+1,M)) \
        - sum(2*float(b[i])*w[i] for i in range(M))
    if hard:
        m.addCons(sum(w) == k)
    else:
        s = sum(w)
        obj = obj + mu*(s*s - 2*k*s)      # mu*(sum-k)^2 up to a constant

    # SCIP does not accept a nonlinear OBJECTIVE, but it does accept nonlinear
    # CONSTRAINTS. The standard epigraph reformulation is therefore used:
    # minimise an auxiliary continuous variable t subject to obj <= t. This is
    # exactly equivalent and avoids depending on pyscipopt.recipe.nonlinear,
    # which is not present in every install.
    try:
        m.setObjective(obj, "minimize")
    except ValueError:
        t = m.addVar(vtype="C", lb=None, ub=None, name="t_obj")
        m.addCons(obj - t <= 0)
        m.setObjective(t, "minimize")
    m.optimize()
    sol = m.getBestSol()
    return sorted(i for i in range(M) if m.getSolVal(sol, w[i]) > 0.5)


def summarize(sels, H_te, y_te, label):
    js = [jac(a,b) for a,b in itertools.combinations(sels,2)]
    accs = [float((rnd(H_te[:,s].mean(axis=1))==y_te).mean()) if s else np.nan for s in sels]
    card = [len(s) for s in sels]
    print(f"  {label:26s} Jaccard {np.mean(js):.3f} +/- {np.std(js,ddof=1):.3f}   "
          f"acc {np.nanmean(accs)*100:.2f}%   |selected| {np.mean(card):.1f} "
          f"(min {min(card)}, max {max(card)})")
    return {"jaccard_mean":float(np.mean(js)),"jaccard_std":float(np.std(js,ddof=1)),
            "acc_mean":float(np.nanmean(accs)),"cardinality":card,
            "selections":[list(map(int,s)) for s in sels]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubo_dir", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n_repeats", type=int, default=20)
    ap.add_argument("--time_limit", type=float, default=60)
    ap.add_argument("--mu_grid", default="0.002,0.005,0.01,0.02,0.05,0.1")
    ap.add_argument("--out", default="scip_hard_vs_soft.json")
    args = ap.parse_args()

    try:
        import pyscipopt  # noqa
    except ImportError:
        raise SystemExit("STOP: pyscipopt not installed in this environment.")

    f = args.fold
    C = np.load(f"{args.qubo_dir}/C_fold{f}.npy")
    b = np.load(f"{args.qubo_dir}/b_fold{f}.npy")
    H_te = np.load(f"{args.qubo_dir}/H_test_fold{f}.npy")
    y_te = np.load(f"{args.qubo_dir}/y_test_fold{f}.npy")
    print(f"Loaded {args.qubo_dir}: M={len(b)}, test n={len(y_te)}, k={args.k}")

    print("\nCalibrating the soft-penalty weight so median |selected| ~= k ...")
    best=(None,None)
    for mu in [float(x) for x in args.mu_grid.split(",")]:
        cards=[len(solve(C,b,args.k,1000+37*r,min(args.time_limit,20),False,mu)) for r in range(3)]
        med=float(np.median(cards)); print(f"  mu={mu:<7} median |selected| = {med:.1f}  {cards}")
        if best[0] is None or abs(med-args.k) < abs(best[1]-args.k): best=(mu,med)
    mu = best[0]
    print(f"  -> using mu={mu} (median cardinality {best[1]:.1f} against target {args.k})")
    if abs(best[1]-args.k) > 2:
        print("  WARNING: soft arm does not reach the target cardinality. The two arms")
        print("  are then solving for different sparsity and the Jaccard comparison is")
        print("  not like-for-like. Widen --mu_grid before reporting.")

    print(f"\nRunning {args.n_repeats} repeats per arm, identical seed sequence, "
          f"{args.time_limit}s each ...")
    seeds=[1000+137*r for r in range(args.n_repeats)]
    hard=[solve(C,b,args.k,s,args.time_limit,True) for s in seeds]
    soft=[solve(C,b,args.k,s,args.time_limit,False,mu) for s in seeds]

    print("\n" + "="*74)
    print("SCIP, same solver and seeds, only the constraint formulation differs")
    print("="*74)
    rh=summarize(hard,H_te,y_te,"hard  (sum w == k)")
    rs=summarize(soft,H_te,y_te,f"soft  (penalty mu={mu})")
    gap=rh["jaccard_mean"]-rs["jaccard_mean"]
    print(f"\n  hard minus soft Jaccard: {gap:+.3f}")
    print("\n  Paper's observational contrast for reference:")
    print("    plain-QUBO (soft, D-Wave)  0.163      SCIP (hard, classical) 0.327")
    print("    CQM        (hard, D-Wave)  0.400")
    if gap > 0.05:
        print("\n  READ: the hard formulation is more reproducible than the soft one with")
        print("  the SOLVER HELD FIXED. This converts the paper's observational")
        print("  attribution into a controlled one and is a strict strengthening of")
        print("  Section IV-O. Report it as the primary constraint-type evidence.")
    elif gap < -0.05:
        print("\n  READ: the effect REVERSES under a fixed solver. The paper's")
        print("  attribution to constraint type does not survive this control and must")
        print("  be withdrawn; the observed gap is then a solver effect.")
    else:
        print("\n  READ: no material difference with the solver held fixed. Constraint")
        print("  type alone does not explain the gap; the earlier attribution was")
        print("  confounded with solver identity and must be rescoped.")

    json.dump({"qubo_dir":args.qubo_dir,"k":args.k,"mu":mu,"n_repeats":args.n_repeats,
               "time_limit":args.time_limit,"hard":rh,"soft":rs,"gap":gap},
              open(args.out,"w"), indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
