#!/usr/bin/env python3
"""
P1 step 0 -- charge-time calibration.

Submits a small, guard-wrapped batch at the paper's exact configuration
(fold 0, M=128, k=8) and records the REAL billed time per call, so the
October P1 budget is measured rather than estimated.

Why it is needed: neither 17_full_stability_all_folds.py nor 04b/04c sets a
time_limit, so Leap charges its default minimum for the problem size. That
minimum differs between the BQM and CQM hybrid solvers, and the 7.394 s figure
from the Leap dashboard is an average over a whole month of mixed problem sizes.

Dry run first (no submissions, no quota):
    python p1_calibrate.py --dry-run

Real run (12 calls, ~90 s of billed time):
    python p1_calibrate.py --n 6

Reads the pipeline from 03_build_qboost_qubo.py as it actually exists.
Writes calib_charge_times.csv and prints the October projection.
"""

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_guard import guard, record, status, BudgetExceeded, remaining_s


def load_pipeline(pipeline_dir):
    """03_build_qboost_qubo is not a valid identifier; load it by path."""
    p = Path(pipeline_dir) / "03_build_qboost_qubo.py"
    if not p.exists():
        sys.exit(f"not found: {p}")
    spec = importlib.util.spec_from_file_location("qboost_pipeline", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("build_stump_pool", "get_oof_predictions", "build_qubo"):
        if not hasattr(mod, fn):
            sys.exit(f"{p} has no {fn}() -- signatures changed, tell me and I'll rewire")
    return mod


def billed_seconds(info):
    """Prefer charge_time (what Leap bills); fall back in a documented order."""
    for key in ("charge_time", "run_time", "qpu_access_time"):
        if key in info and info[key]:
            return info[key] / 1e6, key
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-dir", default=str(Path.home() / "mits_qboost_20260724"))
    ap.add_argument("--features", default=str(Path.home() / "mits_qboost_20260724" / "mits_features.csv"))
    ap.add_argument("--n", type=int, default=6, help="submissions per formulation")
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01, help="plain-QUBO soft penalty")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="calib_charge_times.csv")
    ap.add_argument("--dry-run", action="store_true", help="build everything, submit nothing")
    a = ap.parse_args()

    print("=== budget before ===")
    status()
    need = 2 * a.n * 7.4
    if not a.dry_run and need > remaining_s():
        sys.exit(f"\nSTOP: this run needs ~{need:.0f} s, only {remaining_s():.0f} s left "
                 f"under the cap. Lower --n.")

    # ---- data and fold 0, exactly as the paper ----
    mod = load_pipeline(a.pipeline_dir)
    df = pd.read_csv(a.features)
    X = df.drop(columns="d").to_numpy(float)
    y = df["d"].to_numpy(float)
    tr, te = next(iter(StratifiedKFold(5, shuffle=True,
                                       random_state=a.seed).split(X, y)))
    print(f"\nfold 0: {len(tr)} train / {len(te)} test   M={a.M}  k={a.k}")

    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    stumps = mod.build_stump_pool(X[tr], y[tr], a.M, rng)
    H_tr = mod.get_oof_predictions(stumps, X[tr], y[tr])
    Q_soft, C, b = mod.build_qubo(H_tr, y[tr], a.lam, a.k)
    Q_hard, _, _ = mod.build_qubo(H_tr, y[tr], 0.0, a.k)   # CQM: no soft penalty
    print(f"pool + C,b built in {time.time()-t0:.1f} s   "
          f"|Q| = {len(Q_soft)} terms")

    if a.dry_run:
        print("\n--- dry run: nothing submitted, no quota spent ---")
        print(f"a real run at --n {a.n} would submit {2*a.n} calls "
              f"(~{need:.0f} s estimated)")
        return

    import dimod
    from dwave.system import LeapHybridSampler, LeapHybridCQMSampler
    bqm_sampler = LeapHybridSampler()
    cqm_sampler = LeapHybridCQMSampler()
    print(f"\nsolvers: {bqm_sampler.solver.id} | {cqm_sampler.solver.id}")

    rows = []
    try:
        for rep in range(a.n):
            for form in ("plain_qubo", "cqm"):
                guard(est_s=7.4)
                wall = time.time()
                if form == "plain_qubo":
                    bqm = dimod.BinaryQuadraticModel.from_qubo(Q_soft)
                    ss = bqm_sampler.sample(bqm, label=f"calib-plain-{rep}")
                    sel = [i for i, v in ss.first.sample.items() if v == 1]
                else:
                    cqm = dimod.ConstrainedQuadraticModel()
                    x = [dimod.Binary(f"x{i}") for i in range(a.M)]
                    obj = dimod.QuadraticModel()
                    for (i, j), c in Q_hard.items():
                        obj += c * x[i] * x[j] if i != j else c * x[i]
                    cqm.set_objective(obj)
                    cqm.add_constraint(sum(x) == a.k, label="cardinality")
                    ss = cqm_sampler.sample_cqm(cqm, label=f"calib-cqm-{rep}")
                    feas = ss.filter(lambda d: d.is_feasible)
                    best = (feas if len(feas) else ss).first.sample
                    sel = [i for i in range(a.M) if best[f"x{i}"] == 1]
                wall = time.time() - wall
                billed, src = billed_seconds(ss.info)
                charged = record(ss)
                rows.append(dict(rep=rep, formulation=form,
                                 billed_s=round(billed, 4) if billed else "",
                                 billed_field=src or "MISSING",
                                 wall_s=round(wall, 2), k_selected=len(sel),
                                 energy=float(ss.first.energy),
                                 solver=(bqm_sampler if form == "plain_qubo"
                                         else cqm_sampler).solver.id))
                print(f"  {form:11s} rep{rep}  billed {charged:6.3f} s ({src})  "
                      f"wall {wall:5.1f} s  |w|={len(sel)}")
    except BudgetExceeded as e:
        print(f"\n{e}")
    finally:
        if rows:
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            print(f"\nwrote {a.out} ({len(rows)} rows)")

    if not rows:
        return
    d = pd.DataFrame(rows)
    if (d.billed_field == "MISSING").any():
        print("\nWARNING: some calls returned no timing field; those were booked "
              "at the 7.4 s estimate. Treat the projection below as approximate.")
    print("\n=== measured billed time per call ===")
    per = d.groupby("formulation").billed_s.agg(["mean", "std", "min", "max"])
    print(per.round(3).to_string())

    pair = per["mean"].sum()          # one plain + one cqm
    print(f"\none plain + one CQM = {pair:.2f} s")
    for calls, label in ((240, "P1: 10-fold x 6 reps x 2 repeats"),
                         (100, "C1: Wine, 5 folds x 10 repeats")):
        est = calls / 2 * pair
        print(f"  {label:38s} {calls:4d} calls -> {est:7.1f} s "
              f"({100*est/3306.9:5.1f}% of a monthly allowance)")

    print("\n=== budget after ===")
    status()


if __name__ == "__main__":
    main()
