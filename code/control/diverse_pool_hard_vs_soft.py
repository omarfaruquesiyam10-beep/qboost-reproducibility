#!/usr/bin/env python3
"""
diverse_pool_hard_vs_soft.py
============================================================================
CLASSICAL controlled test of the paper's flagship claim:

        hard cardinality constraint  ->  higher rule-set reproducibility

on a MORE DIVERSE candidate pool than the correlated one the paper studied.
No D-Wave. Solver held fixed (SCIP). Only the constraint formulation changes
between the two arms. This converts the paper's observational attribution
(Section IV-O) into a controlled one, and extends it past the correlated pool
that is the paper's #1 stated open question.

WHAT IT DOES, per fold (default all 5), per pool (baseline + decorrelated):
    1. builds the candidate pool with the paper's WIDENED config
       (feats 4-9, depth 3-6, M=128) -- NOT stale 03's weak 2-3/2-5 config.
    2. forms leakage-safe out-of-fold C and b, scaled by k_target (Sec III-C).
    3. calibrates the soft-penalty weight mu so median |selected| ~= k.
    4. runs N repeats of SCIP HARD (sum w == k) and SCIP SOFT (quadratic
       penalty), identical seed sequence, only the constraint differs.
    5. reports mean pairwise Jaccard (reproducibility), accuracy, achieved
       cardinality, and the hard-minus-soft gap, per pool and per fold.
    6. reports pool diagnostics (mean pairwise correlation, effective
       independent rules, unpruned ceiling, rounds-root share) so the
       strength confound is visible, never hidden.

PRE-REGISTERED READING (decide wording BEFORE you look at the numbers):
    baseline hard-soft gap POSITIVE   -> reproduces Sec IV-O's controlled result.
    decorrelated gap STILL POSITIVE   -> effect is NOT an artifact of pool
                                          redundancy. Strongest possible result;
                                          drop "for the correlated pool" caveat.
    decorrelated gap SHRINKS/VANISHES -> reproducibility partly depends on
                                          candidate redundancy. Still publishable,
                                          arguably more interesting; rescope
                                          Abstract / Contribution 3 / IV-O / Concl.
    If decorrelated pool's ceiling can't be held near baseline's, pool STRENGTH
    is a competing explanation -- the script warns, and you report both ceilings.

Only classical dependencies: numpy, pandas, scikit-learn, pyscipopt.

    pip install numpy pandas scikit-learn pyscipopt

------------------------------------------------------------------------------
QUICK SMOKE TEST (minutes, proves it runs end to end on your box):
    python3 diverse_pool_hard_vs_soft.py --in optimal_dataset.csv --smoke

FULL RUN (all 5 folds, both pools, 20 repeats/arm, 60s/solve), parallel:
    python3 diverse_pool_hard_vs_soft.py --in optimal_dataset.csv \
        --n_repeats 20 --time_limit 60 --match_ceiling \
        --workers $(nproc) --out diverse_pool_result.json
------------------------------------------------------------------------------
"""
import argparse, itertools, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
GRID = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19])  # ordinal label grid; reset per --dataset


def set_grid(y):
    """Rounding grid = the sorted unique labels of whatever dataset is loaded."""
    global GRID
    GRID = np.array(sorted(np.unique(np.asarray(y))))


rnd = lambda p: GRID[np.abs(np.asarray(p)[:, None] - GRID[None, :]).argmin(axis=1)]
acc = lambda p, y: float((rnd(p) == y).mean())
jac = lambda a, b: (len(set(a) & set(b)) / len(set(a) | set(b))) if (set(a) | set(b)) else 1.0


# --------------------------------------------------------------------------
# Feature reconstruction (identical to 01_build_features.py)
# --------------------------------------------------------------------------
def build_features(df):
    p_data = df[["p_dep", "p_gate", "p_res"]].mean(axis=1)
    p_meas = df["p_read"]
    rounds = df["r"]
    eps = 1e-12
    p_eff = (p_data + p_meas) / 2
    out = pd.DataFrame({
        "p_data": p_data,
        "p_meas": p_meas,
        "rounds": rounds,
        "p_eff": p_eff,
        "threshold_dist": (p_eff - 0.01).abs(),
        "p_int": p_data * np.log(rounds + 1),
        "sub_threshold": (p_eff < 0.01).astype(int),
        "p_ratio": p_meas / (p_data + eps),
        "rounds_normalized": np.log(rounds + 1),
        "d": df["d"],
    })
    return out


def make_synthetic(n=1400, n_classes=5, n_features=9, noise=0.2, seed=RANDOM_STATE):
    """Distributed-signal ordinal dataset -- the positive control MITS cannot be.

    Signal is a SUM of per-feature threshold steps (a_j * 1[x_j > tau_j]) plus a
    small linear term. Two properties matter:
      (1) DISTRIBUTED: every feature carries comparable, independent signal, so
          random-subspace stumps on different feature subsets are genuinely
          decorrelated -> effective independent-rule count M_eff rises well above
          the ~1.1 that MITS is pinned at.
      (2) NON-DEGENERATE: step signal is exactly what shallow stumps capture, so
          the pool ceiling sits clearly above the base rate -- the C/b landscape
          has real structure, and the Jaccard comparison measures the constraint
          mechanism rather than numerical ties in a flat landscape.
    Defaults (9 features, 5 classes, low noise) give ceiling ~41% at a 20% base
    rate with M_eff ~1.85 -- diverse AND non-degenerate. Verify both in the
    per-fold diagnostics before trusting the reproducibility numbers."""
    rng = np.random.default_rng(seed)
    Xf = rng.normal(size=(n, n_features))
    taus = rng.normal(0, 0.4, size=n_features)
    amps = rng.uniform(0.7, 1.0, size=n_features) * 1.6 * rng.choice([-1, 1], size=n_features)
    lin = rng.uniform(0.8, 1.2, size=n_features)
    score = ((Xf > taus).astype(float) * amps).sum(1) + 0.3 * (Xf @ lin) + noise * rng.normal(size=n)
    q = np.quantile(score, np.linspace(0, 1, n_classes + 1))
    q[0] -= 1e-9; q[-1] += 1e-9
    cls = np.digitize(score, q[1:-1])
    labels = np.arange(3, 3 + 2 * n_classes, 2)          # odd labels, MITS-style grid
    df = pd.DataFrame(Xf, columns=[f"f{i}" for i in range(n_features)])
    df["d"] = labels[cls]
    return df


def load_generic(path, target):
    """Real-data loader (e.g. UCI winequality-red.csv). Auto-detects ',' vs ';'
    separator, renames the target column to 'd', keeps all other numeric columns
    as features. Target must be ordinal/integer-like (e.g. wine 'quality' 3-8)."""
    df = pd.read_csv(path)
    if df.shape[1] == 1:                                  # UCI wine is ';'-separated
        df = pd.read_csv(path, sep=";")
    if target not in df.columns:
        raise SystemExit(f"STOP: target column '{target}' not in {list(df.columns)}")
    df = df.rename(columns={target: "d"})
    feats = [c for c in df.columns if c != "d"]
    df = df[feats + ["d"]].apply(pd.to_numeric, errors="coerce").dropna()
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Candidate pool -- paper's WIDENED config (feats 4-9, depth 3-6), matches
# 22_leakage_forensic_check.py / 05 / 09 / 11 etc, NOT stale 03.
# --------------------------------------------------------------------------
def build_stump_pool(X, y, M, rng):
    n_features = X.shape[1]
    stumps = []
    for _ in range(M):
        n_feat_sub = rng.integers(4, n_features + 1)          # 4..9 features
        feat_idx = rng.choice(n_features, size=n_feat_sub, replace=False)
        depth = rng.choice([3, 4, 5, 6])                      # depth 3..6
        boot_idx = rng.choice(len(X), size=len(X), replace=True)
        stump = DecisionTreeRegressor(max_depth=int(depth),
                                      random_state=int(rng.integers(0, 1_000_000)))
        stump.fit(X[boot_idx][:, feat_idx], y[boot_idx])
        stumps.append({"model": stump, "feat_idx": feat_idx})
    return stumps


def oof_predictions(stumps, X, y, n_splits=3):
    """Leakage-safe out-of-fold predictions on the training fold (as in 03)."""
    n, M = len(X), len(stumps)
    H = np.zeros((n, M))
    y_bins = pd.qcut(y, q=min(9, len(np.unique(y))), labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for m, s in enumerate(stumps):
        H[:, m] = cross_val_predict(
            DecisionTreeRegressor(max_depth=s["model"].get_depth(), random_state=RANDOM_STATE),
            X[:, s["feat_idx"]], y, cv=skf.split(X, y_bins))
    return H


def diversity(P):
    """Mean pairwise prediction correlation and effective independent-rule count."""
    Cm = np.corrcoef(P.T)
    iu = np.triu_indices(P.shape[1], 1)
    rho = float(np.nanmean(Cm[iu]))
    M = P.shape[1]
    m_eff = M / (1 + (M - 1) * rho) if rho > -1 / (M - 1) else float("inf")
    return rho, m_eff


def root_feats(stumps, names):
    out = []
    for s in stumps:
        f = s["model"].tree_.feature[0]
        out.append(names[s["feat_idx"][f]] if f >= 0 else "(leaf)")
    return out


def decorrelate(cands, P_tr, y_tr, M, min_pct, root_cap, names):
    """Quality-filter then greedy min-max-correlation selection (as in 40)."""
    a = np.array([acc(P_tr[:, i], y_tr) for i in range(P_tr.shape[1])])
    thresh = np.percentile(a, min_pct)
    pool = [i for i in range(len(cands)) if a[i] >= thresh]
    if len(pool) < M:
        pool = list(np.argsort(-a)[:max(M * 2, len(pool))])
    Z = P_tr[:, pool]
    Z = (Z - Z.mean(0)) / np.clip(Z.std(0), 1e-12, None)
    Cm = np.abs((Z.T @ Z) / len(Z))
    rf = root_feats([cands[i] for i in pool], names)
    cap = int(np.ceil(root_cap * M)) if root_cap else None

    chosen = [int(np.argmax([a[i] for i in pool]))]
    used = {rf[chosen[0]]: 1}
    maxcorr = Cm[chosen[0]].copy()
    while len(chosen) < M and len(chosen) < len(pool):
        order = np.argsort(maxcorr)
        pick = None
        for c in order:
            if c in chosen:
                continue
            if cap and used.get(rf[c], 0) >= cap:
                continue
            pick = int(c)
            break
        if pick is None:                       # cap unsatisfiable -> relax
            for c in order:
                if c not in chosen:
                    pick = int(c)
                    break
            if pick is None:
                break
        chosen.append(pick)
        used[rf[pick]] = used.get(rf[pick], 0) + 1
        maxcorr = np.maximum(maxcorr, Cm[pick])
    return [pool[c] for c in chosen]


def build_CB(H, y, k_target):
    """Scaled QBoost correlation/alignment (Section III-C, eqs 1-3)."""
    Hs = H / k_target
    C = (Hs.T @ Hs) / len(y)
    b = (Hs.T @ y) / len(y)
    return C, b


# --------------------------------------------------------------------------
# SCIP solve. hard=True -> equality constraint; else quadratic penalty.
# Objective is quadratic in BOTH arms, so we always use the exact epigraph
# reformulation (min t s.t. obj <= t) -- robust across pyscipopt versions,
# none of which accept a nonlinear objective directly.
# --------------------------------------------------------------------------
def scip_solve(C, b, k, seed, time_limit, hard, mu=0.0):
    from pyscipopt import Model
    M = len(b)
    m = Model()
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("randomization/randomseedshift", int(seed))
    m.setParam("randomization/permutevars", True)
    m.setParam("randomization/permutationseed", int(seed))
    w = [m.addVar(vtype="B", name=f"w{i}") for i in range(M)]

    obj = (sum(float(C[i][i]) * w[i] for i in range(M))
           + sum(2 * float(C[i][j]) * w[i] * w[j] for i in range(M) for j in range(i + 1, M))
           - sum(2 * float(b[i]) * w[i] for i in range(M)))
    if hard:
        m.addCons(sum(w) == k)
    else:
        s = sum(w)
        obj = obj + mu * (s * s - 2 * k * s)   # mu*(sum-k)^2 up to a constant

    t = m.addVar(vtype="C", lb=None, ub=None, name="t_obj")
    m.addCons(obj - t <= 0)
    m.setObjective(t, "minimize")
    m.optimize()
    sol = m.getBestSol()
    if sol is None:
        return []
    return sorted(i for i in range(M) if m.getSolVal(sol, w[i]) > 0.5)


# --------------------------------------------------------------------------
# Parallel worker: loads prebuilt matrices from the work dir (cached per
# process) and runs one SCIP solve.
# --------------------------------------------------------------------------
_WORKDIR = None


def _init_worker(workdir):
    global _WORKDIR
    _WORKDIR = workdir


@lru_cache(maxsize=None)
def _load_matrices(pool, fold):
    d = _WORKDIR
    C = np.load(f"{d}/{pool}_C_fold{fold}.npy")
    b = np.load(f"{d}/{pool}_b_fold{fold}.npy")
    Hte = np.load(f"{d}/{pool}_Hte_fold{fold}.npy")
    yte = np.load(f"{d}/{pool}_yte_fold{fold}.npy")
    return C, b, Hte, yte


def run_job(job):
    C, b, _, _ = _load_matrices(job["pool"], job["fold"])
    sel = scip_solve(C, b, job["k"], job["seed"], job["time_limit"],
                     job["hard"], job.get("mu", 0.0))
    return job["tag"], sel


# --------------------------------------------------------------------------
def summarize(sels, Hte, yte):
    js = [jac(a, b) for a, b in itertools.combinations(sels, 2)]
    accs = [acc(Hte[:, s].mean(axis=1), yte) if s else float("nan") for s in sels]
    card = [len(s) for s in sels]
    return {
        "jaccard_mean": float(np.mean(js)) if js else float("nan"),
        "jaccard_std": float(np.std(js, ddof=1)) if len(js) > 1 else 0.0,
        "acc_mean": float(np.nanmean(accs)),
        "card_mean": float(np.mean(card)),
        "card_min": int(min(card)), "card_max": int(max(card)),
        "selections": [list(map(int, s)) for s in sels],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default=None,
                    help="input CSV (MITS raw or wine); not needed for --dataset synthetic")
    ap.add_argument("--dataset", choices=["mits", "wine", "synthetic"], default="mits",
                    help="mits: paper's data (one dominant feature, cannot decorrelate). "
                         "synthetic: distributed-signal positive control (M_eff can rise). "
                         "wine: real-data external check (needs --in winequality-red.csv).")
    ap.add_argument("--target", default="quality", help="target column for --dataset wine")
    ap.add_argument("--syn_n", type=int, default=1400, help="synthetic: rows")
    ap.add_argument("--syn_features", type=int, default=9, help="synthetic: informative features")
    ap.add_argument("--syn_classes", type=int, default=5, help="synthetic: ordinal classes")
    ap.add_argument("--syn_noise", type=float, default=0.2, help="synthetic: label noise")
    ap.add_argument("--out", default="diverse_pool_result.json")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--pools", default="baseline,decorrelated")
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--k_target", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)  # kept for parity; unused by SCIP arms
    ap.add_argument("--n_repeats", type=int, default=20)
    ap.add_argument("--time_limit", type=float, default=60)
    ap.add_argument("--mu_grid", default="0.002,0.005,0.01,0.02,0.05,0.1")
    ap.add_argument("--overgen", type=int, default=8, help="decorr: candidate over-generation factor")
    ap.add_argument("--min_pct", type=float, default=40, help="decorr: quality percentile floor")
    ap.add_argument("--root_cap", type=float, default=0.35, help="decorr: max share rooting on one feature")
    ap.add_argument("--match_ceiling", action="store_true", help="decorr: sweep min_pct to match baseline ceiling")
    ap.add_argument("--tol", type=float, default=1.5, help="ceiling-match tolerance, pp")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--smoke", action="store_true", help="tiny run: fold 0, 4 repeats, 15s, both pools")
    args = ap.parse_args()

    if args.smoke:
        args.folds, args.n_repeats, args.time_limit = "0", 4, 15
        print("[smoke] fold 0 only, 4 repeats/arm, 15s/solve\n")

    folds = [int(x) for x in args.folds.split(",")]
    pools = args.pools.split(",")
    mu_grid = [float(x) for x in args.mu_grid.split(",")]
    workdir = os.path.abspath("_dvp_work")
    os.makedirs(workdir, exist_ok=True)

    try:
        import pyscipopt  # noqa
    except ImportError:
        raise SystemExit("STOP: pyscipopt not installed. pip install pyscipopt")

    if args.dataset == "mits":
        if not args.inp:
            raise SystemExit("STOP: --dataset mits needs --in optimal_dataset.csv")
        raw = pd.read_csv(args.inp)
        assert raw.shape[0] == 1409, f"expected 1409 rows, got {raw.shape[0]}"
        feat = build_features(raw)
    elif args.dataset == "wine":
        if not args.inp:
            raise SystemExit("STOP: --dataset wine needs --in winequality-red.csv")
        feat = load_generic(args.inp, args.target)
    else:  # synthetic
        feat = make_synthetic(args.syn_n, n_classes=args.syn_classes,
                              n_features=args.syn_features, noise=args.syn_noise,
                              seed=RANDOM_STATE)
    names = [c for c in feat.columns if c != "d"]
    X = feat.drop(columns=["d"]).values.astype(float)
    y = feat["d"].values.astype(float)
    set_grid(y)                                  # rounding grid = this dataset's labels
    print(f"Dataset: {args.dataset}  n={len(y)}  features={len(names)}  "
          f"classes={len(GRID)} {list(map(int, GRID))}")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X, y))

    # ---------------- Phase 1: build pools + matrices (fast, serial) --------
    pool_diag = {}    # (pool,fold) -> diagnostics
    print("Building pools and matrices ...")
    for f in folds:
        tr, te = splits[f]
        X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

        # baseline pool (paper's exact recipe: rng seeded RANDOM_STATE+fold)
        base = build_stump_pool(X_tr, y_tr, args.M, np.random.default_rng(RANDOM_STATE + f))
        Pb = np.column_stack([s["model"].predict(X_tr[:, s["feat_idx"]]) for s in base])
        rho_b, meff_b = diversity(Pb)
        ceil_b = acc(Pb.mean(axis=1), y_tr)
        rounds_b = sum("round" in rf.lower() for rf in root_feats(base, names)) / args.M

        if "baseline" in pools:
            H = oof_predictions(base, X_tr, y_tr)
            C, b = build_CB(H, y_tr, args.k_target)
            np.save(f"{workdir}/baseline_C_fold{f}.npy", C)
            np.save(f"{workdir}/baseline_b_fold{f}.npy", b)
            np.save(f"{workdir}/baseline_Hte_fold{f}.npy",
                    np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in base]))
            np.save(f"{workdir}/baseline_yte_fold{f}.npy", y_te)
            pool_diag[("baseline", f)] = dict(rho=rho_b, m_eff=meff_b, ceiling=ceil_b,
                                              rounds_share=rounds_b, min_pct=None, ceiling_gap=0.0)

        # decorrelated pool
        if "decorrelated" in pools:
            best = None
            trials = [args.min_pct] if not args.match_ceiling else [args.min_pct, 55, 65, 25, 75, 10]
            cands = build_stump_pool(X_tr, y_tr, args.M * args.overgen,
                                     np.random.default_rng(RANDOM_STATE + 9000 + f))
            Pc = np.column_stack([s["model"].predict(X_tr[:, s["feat_idx"]]) for s in cands])
            for mp in trials:
                idx = decorrelate(cands, Pc, y_tr, args.M, mp, args.root_cap, names)
                sel = [cands[i] for i in idx]
                Pd = Pc[:, idx]
                gap = abs(acc(Pd.mean(axis=1), y_tr) - ceil_b) * 100
                if best is None or gap < best[0]:
                    best = (gap, mp, sel, idx)
                if gap <= args.tol:
                    break
            gap, mp, sel, idx = best
            Pd = Pc[:, idx]
            rho_d, meff_d = diversity(Pd)
            ceil_d = acc(Pd.mean(axis=1), y_tr)
            rounds_d = sum("round" in rf.lower() for rf in root_feats(sel, names)) / args.M

            H = oof_predictions(sel, X_tr, y_tr)
            C, b = build_CB(H, y_tr, args.k_target)
            np.save(f"{workdir}/decorrelated_C_fold{f}.npy", C)
            np.save(f"{workdir}/decorrelated_b_fold{f}.npy", b)
            np.save(f"{workdir}/decorrelated_Hte_fold{f}.npy",
                    np.column_stack([s["model"].predict(X_te[:, s["feat_idx"]]) for s in sel]))
            np.save(f"{workdir}/decorrelated_yte_fold{f}.npy", y_te)
            pool_diag[("decorrelated", f)] = dict(rho=rho_d, m_eff=meff_d, ceiling=ceil_d,
                                                  rounds_share=rounds_d, min_pct=mp, ceiling_gap=gap)
        print(f"  fold {f}: baseline M_eff={meff_b:.2f} ceiling={ceil_b*100:.2f}% "
              f"rounds={rounds_b*100:.0f}%"
              + (f" | decorr M_eff={meff_d:.2f} ceiling={ceil_d*100:.2f}% "
                 f"rounds={rounds_d*100:.0f}% (gap {gap:.2f}pp, min_pct={mp})"
                 if "decorrelated" in pools else ""))

    # ---------------- Phase 2: calibrate mu per (pool,fold) -----------------
    # small parallel batch of quick soft solves
    print("\nCalibrating soft-penalty mu per (pool,fold) ...")
    cal_jobs = []
    for pool in pools:
        for f in folds:
            for mu in mu_grid:
                for r in range(3):
                    cal_jobs.append(dict(tag=("cal", pool, f, mu, r), pool=pool, fold=f,
                                         k=args.k, seed=1000 + 37 * r,
                                         time_limit=min(args.time_limit, 20), hard=False, mu=mu))
    cal_card = {}
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker, initargs=(workdir,)) as ex:
        for tag, sel in ex.map(run_job, cal_jobs):
            cal_card.setdefault(tag[1:4], []).append(len(sel))  # (pool,f,mu) -> cards
    mu_choice = {}
    for pool in pools:
        for f in folds:
            best = None
            for mu in mu_grid:
                med = float(np.median(cal_card[(pool, f, mu)]))
                if best is None or abs(med - args.k) < abs(best[1] - args.k):
                    best = (mu, med)
            mu_choice[(pool, f)] = best
            flag = "  <-- WARN: soft arm off-target k" if abs(best[1] - args.k) > 2 else ""
            print(f"  {pool:12s} fold {f}: mu={best[0]:<7} median|sel|={best[1]:.1f}{flag}")

    # ---------------- Phase 3: main repeats (parallel) ----------------------
    print(f"\nRunning main repeats: {args.n_repeats}/arm, {args.time_limit}s/solve, "
          f"{args.workers} workers ...")
    seeds = [1000 + 137 * r for r in range(args.n_repeats)]
    main_jobs = []
    for pool in pools:
        for f in folds:
            mu = mu_choice[(pool, f)][0]
            for s in seeds:
                main_jobs.append(dict(tag=("hard", pool, f, s), pool=pool, fold=f,
                                      k=args.k, seed=s, time_limit=args.time_limit, hard=True))
                main_jobs.append(dict(tag=("soft", pool, f, s), pool=pool, fold=f,
                                      k=args.k, seed=s, time_limit=args.time_limit, hard=False, mu=mu))
    t0 = time.time()
    collected = {}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker, initargs=(workdir,)) as ex:
        futs = {ex.submit(run_job, j): j for j in main_jobs}
        for fut in as_completed(futs):
            tag, sel = fut.result()
            collected.setdefault(tag[:3], {})[tag[3]] = sel  # (arm,pool,f) -> {seed: sel}
            done += 1
            if done % 50 == 0 or done == len(main_jobs):
                print(f"  {done}/{len(main_jobs)} solves  ({time.time()-t0:.0f}s)")

    # ---------------- Phase 4: aggregate + report --------------------------
    results = {"config": vars(args), "pools": {}}
    print("\n" + "=" * 78)
    print("RESULT  (SCIP, solver+seeds fixed, only constraint formulation differs)")
    print("=" * 78)
    for pool in pools:
        results["pools"][pool] = {"folds": {}, "diagnostics": {}}
        per_fold_gap = []
        print(f"\n--- {pool.upper()} POOL ---")
        print(f"  {'fold':4s} {'hardJac':>8s} {'softJac':>8s} {'gap':>7s} "
              f"{'hardAcc':>8s} {'softAcc':>8s}  {'ceiling':>8s} {'M_eff':>6s}")
        for f in folds:
            _, _, Hte, yte = None, None, np.load(f"{workdir}/{pool}_Hte_fold{f}.npy"), \
                np.load(f"{workdir}/{pool}_yte_fold{f}.npy")
            hard = [collected[("hard", pool, f)][s] for s in seeds]
            soft = [collected[("soft", pool, f)][s] for s in seeds]
            rh, rs = summarize(hard, Hte, yte), summarize(soft, Hte, yte)
            gap = rh["jaccard_mean"] - rs["jaccard_mean"]
            per_fold_gap.append(gap)
            d = pool_diag[(pool, f)]
            results["pools"][pool]["folds"][f] = {"hard": rh, "soft": rs, "gap": gap,
                                                  "mu": mu_choice[(pool, f)][0]}
            results["pools"][pool]["diagnostics"][f] = d
            print(f"  {f:<4d} {rh['jaccard_mean']:8.3f} {rs['jaccard_mean']:8.3f} "
                  f"{gap:+7.3f} {rh['acc_mean']*100:7.2f}% {rs['acc_mean']*100:7.2f}%  "
                  f"{d['ceiling']*100:7.2f}% {d['m_eff']:6.2f}")
        mg = float(np.mean(per_fold_gap))
        sg = float(np.std(per_fold_gap, ddof=1)) if len(per_fold_gap) > 1 else 0.0
        pos = sum(g > 0 for g in per_fold_gap)
        results["pools"][pool]["gap_mean"] = mg
        results["pools"][pool]["gap_std"] = sg
        results["pools"][pool]["folds_positive"] = f"{pos}/{len(folds)}"
        print(f"  MEAN hard-minus-soft gap: {mg:+.3f} (sd {sg:.3f}), positive in "
              f"{pos}/{len(folds)} folds")

    # interpretation
    print("\n" + "-" * 78)
    print("Paper's observational reference (fold 0): plain-QUBO 0.163 | SCIP 0.327 | CQM 0.400")
    if "baseline" in pools:
        bg = results["pools"]["baseline"]["gap_mean"]
        print(f"Baseline controlled hard-soft gap: {bg:+.3f}  "
              f"(paper's solver-fixed value was +0.257)")
    if "decorrelated" in pools:
        dg = results["pools"]["decorrelated"]["gap_mean"]
        worst_ceilgap = max(pool_diag[("decorrelated", f)]["ceiling_gap"] for f in folds)
        worst_meff = min(pool_diag[("decorrelated", f)]["m_eff"] for f in folds)
        best_meff = max(pool_diag[("decorrelated", f)]["m_eff"] for f in folds)
        base_meff = (min(pool_diag[("baseline", f)]["m_eff"] for f in folds)
                     if "baseline" in pools else float("nan"))
        print(f"Decorrelated controlled hard-soft gap: {dg:+.3f}")
        # The claim is about ABSOLUTE diversity of the pool actually tested, not
        # the within-dataset decorrelation delta. A pool with M_eff clearly above
        # MITS's ~1.1 is "diverse enough" to test generalization; the decorr arm
        # is where we push for that.
        DIVERSE_BAR = 1.5
        diverse = worst_meff >= DIVERSE_BAR
        if not diverse:
            print(f"READ: no fold's decorrelated pool reached M_eff {DIVERSE_BAR} "
                  f"(worst {worst_meff:.2f}).")
            print("      This run is MITS-like in redundancy, so its hard-soft gap is NOT")
            print("      evidence of generalization to a diverse pool, whatever its sign.")
            if args.dataset == "mits":
                print("      MITS cannot be decorrelated (one feature carries the signal).")
                print("      Run --dataset synthetic (self-contained) or --dataset wine.")
            else:
                print("      Push diversity: raise --overgen, lower --root_cap, or (synthetic)")
                print("      raise --syn_features / --syn_classes.")
        elif dg > 0.05:
            print(f"READ: hard-constraint reproducibility HOLDS on a genuinely diverse pool")
            print(f"      (M_eff {worst_meff:.2f}-{best_meff:.2f}, well above MITS's ~1.1). The")
            print("      effect is therefore not an artifact of MITS-style redundancy. This is")
            print("      the generalization evidence; report it alongside the MITS baseline.")
        elif dg < -0.05:
            print(f"READ: effect REVERSES on a diverse pool (M_eff {worst_meff:.2f}) -> the")
            print("      constraint-type attribution does not generalize; withdraw/ rescope it.")
        else:
            print(f"READ: effect VANISHES on a diverse pool (M_eff {worst_meff:.2f}) ->")
            print("      reproducibility is partly a property of redundant pools. Rescope the")
            print("      claim (Abstract / Contribution 3 / IV-O / Conclusion). Still publishable.")
        if diverse and worst_ceilgap > args.tol:
            print(f"  CONFOUND WARNING: decorrelated ceiling differs from baseline by up to "
                  f"{worst_ceilgap:.1f}pp (> {args.tol}). Pool STRENGTH is a competing")
            print("  explanation for the gap. Report both ceilings; do not attribute to")
            print("  diversity alone.")

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}   (raw matrices cached in {workdir}/)")


if __name__ == "__main__":
    main()
