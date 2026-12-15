#!/usr/bin/env python3
"""
C1 pilot -- CQM vs plain-QUBO on UCI Wine Quality (Red).

Closes the one external-validity hole the paper names itself: Section IV-Q
generalizes the constraint-type effect to Wine and a synthetic control, but
SCIP-only. The CQM-versus-plain-QUBO contrast has never been run outside MITS.

Primary outcome:  mean pairwise Jaccard, CQM vs plain-QUBO, per fold.
                  On MITS this is 0.16 -> 0.40. Four repeats resolves a gap
                  that size; it will not resolve a small one.
Secondary:        accuracy, selected cardinality, billed time.

Same pipeline as the paper: build_stump_pool / get_oof_predictions / build_qubo
from 03_build_qboost_qubo.py, including the H_tr/H_test asymmetry, so the Wine
numbers are comparable to the MITS ones rather than to a cleaned-up variant.

    python p1_wine_pilot.py --dry-run
    python p1_wine_pilot.py --repeats 4

Resumable: re-running skips (fold, formulation, repeat) keys already in the
jsonl, so a dropped connection costs one submission.
"""

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_guard import guard, record, status, BudgetExceeded, remaining_s

EST = {"plain_qubo": 2.994, "cqm": 5.000}          # measured, p1_calibrate.py


def load_pipeline(d):
    p = Path(d) / "03_build_qboost_qubo.py"
    spec = importlib.util.spec_from_file_location("qboost_pipeline", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_wine(path):
    """UCI ships this semicolon-delimited; some copies are comma-delimited."""
    df = pd.read_csv(path, sep=None, engine="python")
    if "quality" not in df.columns:
        sys.exit(f"no 'quality' column in {path}; columns are {list(df.columns)}")
    return df


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def mean_pairwise_jaccard(runs):
    pairs = list(itertools.combinations(runs, 2))
    return float(np.mean([jaccard(*p) for p in pairs])) if pairs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-dir", default=str(Path.home() / "mits_qboost_20260724"))
    ap.add_argument("--wine", default=str(Path.home() / "winequality-red.csv"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=4, help="submissions per formulation per fold")
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="wine_pilot_runs.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    n_calls = a.folds * a.repeats * 2
    cost = a.folds * a.repeats * (EST["plain_qubo"] + EST["cqm"])
    print("=== budget before ===")
    status()
    print(f"\nplanned: {a.folds} folds x {a.repeats} repeats x 2 formulations "
          f"= {n_calls} calls, ~{cost:.0f} s billed")
    if not a.dry_run and cost > remaining_s():
        sys.exit(f"STOP: needs ~{cost:.0f} s, only {remaining_s():.0f} s under the cap. "
                 f"Try --repeats {max(1, int(remaining_s() / (a.folds * 7.994)))}")

    mod = load_pipeline(a.pipeline_dir)
    df = read_wine(a.wine)
    X = df.drop(columns="quality").to_numpy(float)
    y = df["quality"].to_numpy(float)
    CLASSES = np.sort(np.unique(y))
    print(f"\nwine: {X.shape[0]} samples, {X.shape[1]} features, "
          f"classes {CLASSES.astype(int).tolist()}")

    def rnd(v):
        return CLASSES[np.abs(np.asarray(v)[:, None] - CLASSES[None, :]).argmin(1)]

    done = set()
    out = Path(a.out)
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done.add((r["fold"], r["formulation"], r["repeat"]))
        print(f"resuming: {len(done)} runs already on disk")

    import dimod
    from dwave.system import LeapHybridSampler, LeapHybridCQMSampler
    if not a.dry_run:
        bqm_sampler, cqm_sampler = LeapHybridSampler(), LeapHybridCQMSampler()

    fh = out.open("a")
    skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
    try:
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            rng = np.random.default_rng(a.seed + fold)
            t0 = time.time()
            stumps = mod.build_stump_pool(X[tr], y[tr], a.M, rng)
            H_tr = mod.get_oof_predictions(stumps, X[tr], y[tr])
            H_te = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]])
                                    for s in stumps])
            Q_soft, C, b = mod.build_qubo(H_tr, y[tr], a.lam, a.k)
            Q_hard, _, _ = mod.build_qubo(H_tr, y[tr], 0.0, a.k)
            ceil = float((rnd(H_te.mean(1)) == y[te]).mean())
            print(f"\nfold {fold}: {len(tr)}/{len(te)}  pool built in "
                  f"{time.time()-t0:.1f}s  unpruned ceiling {100*ceil:.2f}%")
            if a.dry_run:
                continue

            for rep in range(a.repeats):
                for form in ("plain_qubo", "cqm"):
                    if (fold, form, rep) in done:
                        continue
                    guard(est_s=EST[form])
                    if form == "plain_qubo":
                        bqm = dimod.BinaryQuadraticModel.from_qubo(Q_soft)
                        ss = bqm_sampler.sample(bqm, label=f"wine-plain-f{fold}-r{rep}")
                        sel = sorted(i for i, v in ss.first.sample.items() if v == 1)
                    else:
                        cqm = dimod.ConstrainedQuadraticModel()
                        x = [dimod.Binary(f"x{i}") for i in range(a.M)]
                        obj = dimod.QuadraticModel()
                        for (i, j), c in Q_hard.items():
                            obj += c * x[i] * x[j] if i != j else c * x[i]
                        cqm.set_objective(obj)
                        cqm.add_constraint(sum(x) == a.k, label="cardinality")
                        ss = cqm_sampler.sample_cqm(cqm, label=f"wine-cqm-f{fold}-r{rep}")
                        feas = ss.filter(lambda d: d.is_feasible)
                        best = (feas if len(feas) else ss).first.sample
                        sel = sorted(i for i in range(a.M) if best[f"x{i}"] == 1)
                    billed = record(ss)
                    acc = float((rnd(H_te[:, sel].mean(1)) == y[te]).mean()) if sel else 0.0
                    fh.write(json.dumps(dict(fold=fold, formulation=form, repeat=rep,
                                             selected=sel, k_selected=len(sel),
                                             accuracy=100 * acc, ceiling=100 * ceil,
                                             billed_s=round(billed, 4),
                                             energy=float(ss.first.energy))) + "\n")
                    fh.flush()
                    print(f"  {form:11s} rep{rep}  acc {100*acc:5.2f}%  "
                          f"|w|={len(sel)}  billed {billed:.3f}s")
    except BudgetExceeded as e:
        print(f"\n{e}\n(partial results are on disk; rerun to resume next month)")
    finally:
        fh.close()

    if a.dry_run or not out.exists():
        return

    rows = [json.loads(l) for l in out.open()]
    d = pd.DataFrame(rows)
    print("\n=== Wine: mean pairwise Jaccard per fold ===")
    print(f"{'fold':>4} {'plain':>8} {'cqm':>8} {'cqm-plain':>10} "
          f"{'acc plain':>10} {'acc cqm':>8}")
    diffs = []
    for fold in sorted(d.fold.unique()):
        f = d[d.fold == fold]
        jp = mean_pairwise_jaccard([tuple(r) for r in f[f.formulation == "plain_qubo"].selected])
        jc = mean_pairwise_jaccard([tuple(r) for r in f[f.formulation == "cqm"].selected])
        ap_ = f[f.formulation == "plain_qubo"].accuracy.mean()
        ac = f[f.formulation == "cqm"].accuracy.mean()
        diffs.append(jc - jp)
        print(f"{fold:>4} {jp:8.3f} {jc:8.3f} {jc-jp:+10.3f} {ap_:10.2f} {ac:8.2f}")
    diffs = np.array(diffs)
    print(f"\nmean CQM-minus-plain Jaccard {diffs.mean():+.3f} "
          f"(s.d. {diffs.std(ddof=1):.3f}), positive in {int((diffs>0).sum())}/{len(diffs)} folds")
    print(f"MITS reference (Table 4, 5-fold means): plain 0.160, CQM 0.511, "
          f"difference +0.351")
    print("\n=== budget after ===")
    status()


if __name__ == "__main__":
    main()
