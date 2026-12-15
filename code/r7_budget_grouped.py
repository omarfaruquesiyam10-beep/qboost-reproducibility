"""
r7_budget_grouped.py  --  run in ~/mits_qboost_20260724 (no D-Wave calls)

D1  Budget sweep: does each solver's reproducibility depend on its budget?
    Tabu (soft) timeout 10 / 100 / 1000 ms; SA (soft) sweeps 100 / 1000 / 10000.
    MITS current inputs (qubo_out_v2) and Wine (qubo_wine_t11), 5 folds, 30 runs.
D2  Grouped CV: solver comparison under outer folds grouped by noise configuration
    (config F pool rebuilt per grouped fold): greedy, SA, Tabu, 30 runs each.

Usage (pin to one fast core, e.g. 15):
    nohup taskset -c 15 python3 r7_budget_grouped.py > r7_log.txt 2>&1 &
Outputs: r7_budget_grouped.json and a printed summary (paste the summary back).
"""
import importlib.util, itertools, json, time
import numpy as np, pandas as pd, dimod
from sklearn.model_selection import GroupKFold
from dwave.samplers import TabuSampler, SimulatedAnnealingSampler

spec = importlib.util.spec_from_file_location("m", "03b_build_qboost_qubo_v2.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
tb, sa = TabuSampler(), SimulatedAnnealingSampler()
N, K, LAM = 30, 8, 0.01
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b)) if (a or b) else 1.0
mj = lambda runs: float(np.mean([J(a, b) for a, b in itertools.combinations(runs, 2)]))

def qubo_nl(C, b):
    M = len(b); Q = {(i, i): C[i, i] - 2 * b[i] for i in range(M)}
    Q.update({(i, j): 2 * C[i, j] for i in range(M) for j in range(i + 1, M)}); return Q
def energy(Q, S):
    s = set(S); return float(sum(v for (i, j), v in Q.items() if i in s and j in s))
def make_acc(classes):
    cl = np.asarray(classes, float)
    rnd = lambda p: cl[np.abs(np.atleast_1d(p)[:, None] - cl[None, :]).argmin(1)]
    return lambda H, y, S: float((rnd(H[:, S].mean(1)) == y).mean() * 100) if S else 0.0
def greedy(C, b, k):
    S, cr = [], np.zeros(len(b))
    for _ in range(k):
        d = np.diag(C) + 2 * cr - 2 * b + LAM; d[S] = np.inf; i = int(np.argmin(d)); S.append(i); cr += C[:, i]
    return sorted(S)
def run_tabu(Q, ms, r):
    s = tb.sample(dimod.BinaryQuadraticModel.from_qubo(Q), num_reads=1, timeout=ms, seed=100 + r).first.sample
    return sorted(i for i in s if s[i] == 1)
def run_sa(Qlam, sweeps, r):
    s = sa.sample(dimod.BinaryQuadraticModel.from_qubo(Qlam), num_reads=100, num_sweeps=sweeps, seed=1000 + r).first.sample
    return sorted(i for i in s if s[i] == 1)
def summarize(runs, H, y, Q, acc):
    return {"J": mj(runs), "acc": float(np.mean([acc(H, y, S) for S in runs])),
            "E": float(np.mean([energy(Q, S) for S in runs])), "sizes": sorted(set(len(S) for S in runs))}

OUT = {"D1": {}, "D2": {}}
t0 = time.time()
# ---------------- D1: budget sweep ----------------
for ds, qdir, classes in (("mits", "qubo_out_v2", [3, 5, 7, 9, 11, 13, 15, 17, 19]),
                          ("wine", "qubo_wine_t11", [3, 4, 5, 6, 7, 8])):
    acc = make_acc(classes); OUT["D1"][ds] = {}
    for f in range(5):
        C = np.load(f"{qdir}/C_fold{f}.npy"); b = np.load(f"{qdir}/b_fold{f}.npy")
        H = np.load(f"{qdir}/H_test_fold{f}.npy"); y = np.load(f"{qdir}/y_test_fold{f}.npy")
        Q = qubo_nl(C, b); Qlam = dict(Q); [Qlam.__setitem__((i, i), Qlam[(i, i)] + LAM) for i in range(len(b))]
        res = {}
        for ms in (10, 100, 1000):
            res[f"tabu_{ms}ms"] = summarize([run_tabu(Q, ms, r) for r in range(N)], H, y, Q, acc)
        for sw in (100, 1000, 10000):
            res[f"sa_{sw}"] = summarize([run_sa(Qlam, sw, r) for r in range(N)], H, y, Q, acc)
        OUT["D1"][ds][f] = res
        print(f"[D1 {ds} fold {f}] " + "  ".join(f"{k}: J={v['J']:.3f} E={v['E']:.4f}" for k, v in res.items()),
              f"({time.time()-t0:.0f}s)", flush=True)

# ---------------- D2: grouped CV ----------------
X, yall = m.load("mits_features_v2.csv"); g = pd.read_csv("mits_features_v2.csv")["group"].values
accm = make_acc([3, 5, 7, 9, 11, 13, 15, 17, 19])
for f, (tr, te) in enumerate(GroupKFold(5).split(X, yall, g)):
    rng = np.random.default_rng(42 + f)
    pool = m.build_stump_pool(X[tr], yall[tr], 128, rng, 4, [None])
    Htr = m.get_oof_predictions(pool, X[tr], yall[tr], 42)
    Hte = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
    _, C, b = m.build_qubo(Htr, yall[tr], LAM, K)
    Q = qubo_nl(C, b); Qlam = dict(Q); [Qlam.__setitem__((i, i), Qlam[(i, i)] + LAM) for i in range(len(b))]
    G = greedy(C, b, K)
    OUT["D2"][f] = {"greedy": {"acc": accm(Hte, yall[te], G), "E": energy(Q, G)},
                    "sa_soft": summarize([run_sa(Qlam, 1000, r) for r in range(N)], Hte, yall[te], Q, accm),
                    "tabu_soft": summarize([run_tabu(Q, 100, r) for r in range(N)], Hte, yall[te], Q, accm)}
    d = OUT["D2"][f]
    print(f"[D2 fold {f}] greedy acc={d['greedy']['acc']:.2f} | SA acc={d['sa_soft']['acc']:.2f} J={d['sa_soft']['J']:.3f}"
          f" | Tabu acc={d['tabu_soft']['acc']:.2f} J={d['tabu_soft']['J']:.3f} ({time.time()-t0:.0f}s)", flush=True)

json.dump(OUT, open("r7_budget_grouped.json", "w"), indent=1)
print("\n===== SUMMARY (paste this back) =====")
for ds in ("mits", "wine"):
    for k in OUT["D1"][ds][0]:
        Js = [OUT["D1"][ds][f][k]["J"] for f in range(5)]; Es = [OUT["D1"][ds][f][k]["E"] for f in range(5)]
        print(f"D1 {ds:4s} {k:12s} J mean {np.mean(Js):.3f} (folds {min(Js):.3f}-{max(Js):.3f})  E mean {np.mean(Es):.5f}")
for k in ("greedy", "sa_soft", "tabu_soft"):
    a = [OUT["D2"][f][k]["acc"] for f in range(5)]
    jj = [OUT["D2"][f][k]["J"] for f in range(5)] if k != "greedy" else [1.0]
    print(f"D2 grouped {k:10s} acc {np.mean(a):.2f} (s.d. {np.std(a, ddof=1):.2f})  J {np.mean(jj):.3f}")
print(f"total {time.time()-t0:.0f}s")
