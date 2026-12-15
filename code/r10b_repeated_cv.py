"""
r10b_repeated_cv.py (r10 + grouped folds with pool seed 42 + majority-class baseline)

r10_repeated_cv.py  --  run in ~/mits_qboost_20260724 (no D-Wave calls)

Step 2 of the final revision:
  #5  5x5 repeated stratified CV (repetition seeds 42..46; repetition 0 = the paper's folds)
      for greedy-QUBO, top-k, greedy-accuracy, simulated annealing (soft) and Tabu (soft).
  #7  sparsity k in {4, 8, 16} (QUBO rebuilt with k_target = k for each k).
  ord Ordinal metrics: exact accuracy, mean absolute error in distance units, accuracy
      within one class (|pred - d| <= 2), and under-selection rate (pred < d),
      on the row-level folds and on folds grouped by noise configuration.
Statistics: Nadeau-Bengio corrected repeated-CV t-test (variance factor 1/(r*K) + n_test/n_train),
TOST with +-3 pp margin, Holm over the accuracy contrasts.

Usage (10 fast cores):
    nohup taskset -c 5-9,15-19 python3 r10_repeated_cv.py --workers 10 > r10_log.txt 2>&1 &
    tail -n 3 r10_log.txt                       # progress
    grep -A 80 "SUMMARY" r10_log.txt           # when finished
Resumable: per-fold results are cached in r10_out/; rerunning skips finished folds.
"""
import argparse, importlib.util, itertools, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

REPS, KFOLD, KS, N_RUNS, LAM, M = [42, 43, 44, 45, 46], 5, [4, 8, 16], 30, 0.01, 128
OUT = "r10_out"


def load_mod():
    spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def metrics(pred, y):
    return {"acc": float((pred == y).mean() * 100), "mae": float(np.abs(pred - y).mean()),
            "within1": float((np.abs(pred - y) <= 2).mean() * 100), "under": float((pred < y).mean() * 100)}


def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / len(a | b) if (a | b) else 1.0


def greedy_qubo(C, b, k):
    S, cr = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) + 2 * cr - 2 * b + LAM; d[S] = np.inf; i = int(np.argmin(d)); S.append(i); cr += C[:, i]
    return sorted(S)


def greedy_acc(Htr, ytr, k, rnd):
    S = []
    for _ in range(k):
        best, bi = -1.0, None
        for i in range(Htr.shape[1]):
            if i in S: continue
            a = (rnd(Htr[:, S + [i]].mean(1)) == ytr).mean()
            if a > best: best, bi = a, i
        S.append(bi)
    return sorted(S)


def run_task(task):
    rep, fold, grouped = task
    tag = f"{'g' if grouped else 'r'}{rep}_f{fold}"
    path = f"{OUT}/{tag}.json"
    if os.path.exists(path): return tag, "cached"
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler, TabuSampler
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, GroupKFold
    m = load_mod(); rnd = m.round_to_valid_distance
    X, y = m.load("mits_features_v2.csv")
    if grouped:
        g = pd.read_csv("mits_features_v2.csv")["group"].values
        tr, te = list(GroupKFold(KFOLD).split(X, y, g))[fold]
    else:
        tr, te = list(StratifiedKFold(KFOLD, shuffle=True, random_state=rep).split(X, y))[fold]
    pool = m.build_stump_pool(X[tr], y[tr], M, np.random.default_rng(rep + fold), 4, [None])
    Htr = m.get_oof_predictions(pool, X[tr], y[tr], rep)
    Hte = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
    yte = y[te]
    sa, tb = SimulatedAnnealingSampler(), TabuSampler()
    res = {"rep": rep, "fold": fold, "grouped": grouped, "n_train": int(len(tr)), "n_test": int(len(te)),
           "unpruned": metrics(rnd(Hte.mean(1)), yte), "k": {}}
    order = np.argsort([-(rnd(Htr[:, j]) == y[tr]).mean() for j in range(M)], kind="stable")
    for k in KS:
        _, C, b = m.build_qubo(Htr, y[tr], LAM, k)
        Qlam = {(i, i): C[i, i] - 2 * b[i] + LAM for i in range(M)}
        Qlam.update({(i, j): 2 * C[i, j] for i in range(M) for j in range(i + 1, M)})
        Qsoft = dict(Qlam); [Qsoft.__setitem__((i, i), Qsoft[(i, i)] - LAM) for i in range(M)]
        r = {"greedy_qubo": metrics(rnd(Hte[:, greedy_qubo(C, b, k)].mean(1)), yte),
             "topk": metrics(rnd(Hte[:, order[:k]].mean(1)), yte)}
        if k == 8 and not grouped:
            r["greedy_acc"] = metrics(rnd(Hte[:, greedy_acc(Htr, y[tr], k, rnd)].mean(1)), yte)
        for name, fn in (("sa_soft", lambda i: sa.sample(dimod.BinaryQuadraticModel.from_qubo(Qlam), num_reads=100,
                                                         num_sweeps=1000, seed=1000 + i)),
                         ("tabu_soft", lambda i: tb.sample(dimod.BinaryQuadraticModel.from_qubo(Qsoft), num_reads=1,
                                                           timeout=100, seed=100 + i))):
            subs = []
            for i in range(N_RUNS):
                s = fn(i).first.sample; subs.append(sorted(j for j in s if s[j] == 1))
            ms = [metrics(rnd(Hte[:, S].mean(1)), yte) if S else metrics(np.full(len(yte), 0.0), yte) for S in subs]
            r[name] = {key: float(np.mean([x[key] for x in ms])) for key in ms[0]}
            r[name]["J"] = float(np.mean([jac(a, c) for a, c in itertools.combinations(subs, 2)]))
            r[name]["sizes"] = sorted({len(S) for S in subs})
        res["k"][str(k)] = r
    json.dump(res, open(path, "w"), indent=1)
    return tag, "done"


def nb_test(d, n_tr, n_te, margin=3.0):
    from scipy import stats
    d = np.asarray(d, float); n = len(d); mu, s2 = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / n + n_te / n_tr) * s2)
    if se == 0:  # identical results in every fold
        t, p = (0.0, 1.0) if mu == 0 else (np.inf, 0.0)
        tost = 0.0 if abs(mu) < margin else 1.0
    else:
        t = mu / se; p = 2 * stats.t.sf(abs(t), n - 1)
        tost = max(stats.t.sf((mu + margin) / se, n - 1), stats.t.sf((margin - mu) / se, n - 1))
    h = stats.t.ppf(0.95, n - 1) * se
    return {"diff": round(float(mu), 3), "t": round(float(t), 2), "p": round(float(p), 4),
            "tost_p": round(float(tost), 4), "ci90": [round(float(mu - h), 2), round(float(mu + h), 2)],
            "pos": int((d > 0).sum()), "n": n}


def holm(ps):
    o, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = round(float(run), 4)
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(rep, f, False) for rep in REPS for f in range(KFOLD)] + [(42, f, True) for f in range(KFOLD)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            tag, st = fu.result(); print(f"[{i}/{len(tasks)}] {tag} {st} ({time.time() - t0:.0f}s)", flush=True)

    R = [json.load(open(f"{OUT}/r{rep}_f{f}.json")) for rep in REPS for f in range(KFOLD)]
    G = [json.load(open(f"{OUT}/g42_f{f}.json")) for f in range(KFOLD)]
    n_tr, n_te = np.mean([r["n_train"] for r in R]), np.mean([r["n_test"] for r in R])
    print("\n===== SUMMARY (paste this back) =====")
    rep0 = [r for r in R if r["rep"] == 42]
    print(f"consistency, repetition seed 42 = paper folds: greedy-QUBO k=8 acc "
          f"{np.mean([r['k']['8']['greedy_qubo']['acc'] for r in rep0]):.2f} (paper 75.52), "
          f"unpruned {np.mean([r['unpruned']['acc'] for r in rep0]):.2f} (paper 67.50)")
    print(f"\n-- 5x5 repeated CV, row-level (25 folds): mean (s.d.) --")
    print(f"{'k':>3} {'method':12s} {'acc':>13s} {'MAE':>6s} {'within1':>8s} {'under':>6s} {'J':>6s} sizes")
    u = [r["unpruned"] for r in R]
    print(f"{'-':>3} {'unpruned':12s} {np.mean([x['acc'] for x in u]):6.2f} ({np.std([x['acc'] for x in u], ddof=1):4.2f}) "
          f"{np.mean([x['mae'] for x in u]):6.2f} {np.mean([x['within1'] for x in u]):8.2f} {np.mean([x['under'] for x in u]):6.2f}")
    for k in KS:
        for meth in ("greedy_qubo", "topk", "greedy_acc", "sa_soft", "tabu_soft"):
            xs = [r["k"][str(k)][meth] for r in R if meth in r["k"][str(k)]]
            if not xs: continue
            acc = [x["acc"] for x in xs]; J = np.mean([x["J"] for x in xs]) if "J" in xs[0] else float("nan")
            sz = sorted({s for x in xs for s in x.get("sizes", [])})
            print(f"{k:>3} {meth:12s} {np.mean(acc):6.2f} ({np.std(acc, ddof=1):4.2f}) {np.mean([x['mae'] for x in xs]):6.2f} "
                  f"{np.mean([x['within1'] for x in xs]):8.2f} {np.mean([x['under'] for x in xs]):6.2f} {J:6.3f} {sz if sz else ''}")
    print(f"\n-- corrected repeated-CV tests vs greedy-QUBO (accuracy, pp; Nadeau-Bengio, df=24; TOST +-3 pp) --")
    tests, names = [], []
    for k in KS:
        g = np.array([r["k"][str(k)]["greedy_qubo"]["acc"] for r in R])
        for meth in ("sa_soft", "tabu_soft", "topk") + (("greedy_acc",) if k == 8 else ()):
            d = np.array([r["k"][str(k)][meth]["acc"] for r in R]) - g
            tests.append(nb_test(d, n_tr, n_te)); names.append(f"k={k} {meth} - greedy_qubo")
        d = g - np.array([r["unpruned"]["acc"] for r in R])
        tests.append(nb_test(d, n_tr, n_te)); names.append(f"k={k} greedy_qubo - unpruned")
    hp = holm([t["p"] for t in tests])
    for nm, t, h in zip(names, tests, hp):
        print(f"{nm:32s} diff {t['diff']:+6.2f}  t {t['t']:6.2f}  p {t['p']:.4f}  Holm {h:.4f}  TOST {t['tost_p']:.4f}  "
              f"CI90 {t['ci90']}  pos {t['pos']}/{t['n']}")
    print(f"\n-- reproducibility ranking by k (mean Jaccard over 25 folds) --")
    for k in KS:
        print(f"k={k:>2}: SA {np.mean([r['k'][str(k)]['sa_soft']['J'] for r in R]):.3f}   "
              f"Tabu {np.mean([r['k'][str(k)]['tabu_soft']['J'] for r in R]):.3f}")
    print(f"\n-- grouped by noise configuration (5 folds): accuracy / MAE / within-one-class / under-selection --")
    u = [r["unpruned"] for r in G]
    print(f"unpruned        {np.mean([x['acc'] for x in u]):6.2f} {np.mean([x['mae'] for x in u]):6.2f} "
          f"{np.mean([x['within1'] for x in u]):6.2f} {np.mean([x['under'] for x in u]):6.2f}")
    for meth in ("greedy_qubo", "topk", "sa_soft", "tabu_soft"):
        xs = [r["k"]["8"][meth] for r in G]
        print(f"k=8 {meth:11s} {np.mean([x['acc'] for x in xs]):6.2f} {np.mean([x['mae'] for x in xs]):6.2f} "
              f"{np.mean([x['within1'] for x in xs]):6.2f} {np.mean([x['under'] for x in xs]):6.2f}")
    # ---- majority-class baseline (training-fold majority, predicted for every test row) ----
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, GroupKFold
    m = load_mod(); X, y = m.load("mits_features_v2.csv"); g = pd.read_csv("mits_features_v2.csv")["group"].values
    def maj(tr, te):
        vals, cnt = np.unique(y[tr], return_counts=True); return metrics(np.full(len(te), vals[cnt.argmax()]), y[te])
    def mid(tr, te):  # median training distance, rounded to a valid distance
        return metrics(m.round_to_valid_distance(np.full(len(te), np.median(y[tr]))), y[te])
    rows = [(maj(tr, te), mid(tr, te)) for rep in REPS for tr, te in StratifiedKFold(KFOLD, shuffle=True, random_state=rep).split(X, y)]
    grows = [(maj(tr, te), mid(tr, te)) for tr, te in GroupKFold(KFOLD).split(X, y, g)]
    print(f"\n-- baselines: accuracy / MAE / within-one-class / under-selection --")
    for tag, rr in (("row-level 25 folds", rows), ("grouped 5 folds   ", grows)):
        for j, nm in ((0, "majority class"), (1, "median distance")):
            xs = [r[j] for r in rr]
            print(f"{tag} {nm:16s} {np.mean([x['acc'] for x in xs]):6.2f} {np.mean([x['mae'] for x in xs]):6.2f} "
                  f"{np.mean([x['within1'] for x in xs]):6.2f} {np.mean([x['under'] for x in xs]):6.2f}")
    print("class distribution (d: share %):", {int(v): float(round(100 * c / len(y), 1)) for v, c in zip(*np.unique(y, return_counts=True))})
    print(f"consistency, grouped pool seed 42: greedy-QUBO k=8 acc {np.mean([r['k']['8']['greedy_qubo']['acc'] for r in G]):.2f} (Table S3: 35.05)")
    json.dump({"tests": dict(zip(names, tests)), "holm": dict(zip(names, hp))}, open("r10_repeated_cv.json", "w"), indent=1)
    print(f"\nSaved r10_repeated_cv.json; per-fold results in {OUT}/  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
