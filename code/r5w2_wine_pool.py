"""R5w2: rebuild the Table-11 Wine pool exactly as p1_wine_pilot.py, verify against logged
D-Wave subsets, save QUBOs, run Tabu/SA/greedy on the same instance."""
import importlib.util, json, itertools, os, numpy as np, pandas as pd, dimod
from sklearn.model_selection import StratifiedKFold
from dwave.samplers import TabuSampler, SimulatedAnnealingSampler
spec = importlib.util.spec_from_file_location("v1", "03_build_qboost_qubo.py")
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
df = pd.read_csv(os.path.expanduser("~/winequality-red.csv"), sep=None, engine="python")
X = df.drop(columns="quality").to_numpy(float); y = df["quality"].to_numpy(float)
CL = np.sort(np.unique(y)); rnd = lambda v: CL[np.abs(np.asarray(v)[:,None]-CL[None,:]).argmin(1)]
acc = lambda H,t,S: float((rnd(H[:,S].mean(1))==t).mean()*100) if S else 0.0
J = lambda a,b: len(set(a)&set(b))/len(set(a)|set(b)) if (a or b) else 1.0
log = [json.loads(l) for l in open(os.path.expanduser("~/qec_p1/wine_pilot_runs.jsonl"))]
OUT, M, K, SEED = "qubo_wine_t11", 128, 8, 42; os.makedirs(OUT, exist_ok=True)
tb, sa = TabuSampler(), SimulatedAnnealingSampler(); res = {}
for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    rng = np.random.default_rng(SEED + f)
    pool = v1.build_stump_pool(X[tr], y[tr], M, rng)
    Htr = v1.get_oof_predictions(pool, X[tr], y[tr])
    Hte = np.column_stack([s["model"].predict(X[te][:, s["feat_idx"]]) for s in pool])
    Qs, C, b = v1.build_qubo(Htr, y[tr], 0.01, K); Qh, _, _ = v1.build_qubo(Htr, y[tr], 0.0, K)
    # verification against the D-Wave log
    bad = [(r["formulation"], r["repeat"], r["accuracy"], acc(Hte, y[te], r["selected"]))
           for r in log if r["fold"] == f and abs(acc(Hte, y[te], r["selected"]) - r["accuracy"]) > 1e-6]
    if bad: raise SystemExit(f"fold {f}: pool NOT reproduced, mismatches {bad[:3]}")
    print(f"fold {f}: pool verified against {sum(r['fold']==f for r in log)} logged D-Wave calls", flush=True)
    np.save(f"{OUT}/C_fold{f}.npy", C); np.save(f"{OUT}/b_fold{f}.npy", b)
    np.save(f"{OUT}/H_test_fold{f}.npy", Hte); np.save(f"{OUT}/y_test_fold{f}.npy", y[te])
    json.dump({f"{i},{j}": v for (i,j), v in Qs.items()}, open(f"{OUT}/qubo_fold{f}.json", "w"))
    E = lambda S: float(sum(v for (i,j), v in Qh.items() if i in set(S) and j in set(S)))  # energy without λ
    soft = dimod.BinaryQuadraticModel.from_qubo(Qh)
    A = 10*(np.abs(list(soft.quadratic.values())).max()+np.abs(list(soft.linear.values())).max())
    qp = soft.copy(); qp.update(dimod.generators.combinations(M, K, strength=A))
    arms = {}
    for nm, bq, fn in (("tabu_soft", soft, lambda r: tb.sample(soft, num_reads=1, timeout=100, seed=100+r)),
                       ("tabu_quadpen", qp, lambda r: tb.sample(qp, num_reads=1, timeout=100, seed=100+r)),
                       ("sa_soft", None, lambda r: sa.sample(dimod.BinaryQuadraticModel.from_qubo(Qs), num_reads=100, num_sweeps=1000, seed=1000+r))):
        runs = []
        for r in range(30):
            s = fn(r).first.sample; S = sorted(i for i in s if s[i]==1)
            runs.append({"subset": S, "size": len(S), "acc": acc(Hte, y[te], S), "E": E(S)})
        arms[nm] = runs
    S_g, cr = [], np.zeros(M)
    for _ in range(K):
        d = np.diag(C)+2*cr-2*b+0.01; d[S_g] = np.inf; i = int(np.argmin(d)); S_g.append(i); cr += C[:, i]
    dw = {fm: [r for r in log if r["fold"]==f and r["formulation"]==fm] for fm in ("plain_qubo","cqm")}
    res[f] = {"arms": arms, "greedy": {"subset": sorted(S_g), "acc": acc(Hte, y[te], S_g), "E": E(S_g)},
              "dwave_E_noλ": {fm: [E(r["selected"]) for r in rs] for fm, rs in dw.items()}}
    summ = {nm: (round(float(np.mean([J(a["subset"],c["subset"]) for a,c in itertools.combinations(v,2)])),3),
                 round(float(np.mean([x["acc"] for x in v])),2), sorted(set(x["size"] for x in v)),
                 round(float(np.mean([x["E"] for x in v])),5)) for nm, v in arms.items()}
    print(f"   J/acc/sizes/E: {summ} | greedy acc {res[f]['greedy']['acc']:.2f} E {res[f]['greedy']['E']:.5f} | "
          f"D-Wave E(noλ) plain {np.mean(res[f]['dwave_E_noλ']['plain_qubo']):.5f} cqm {np.mean(res[f]['dwave_E_noλ']['cqm']):.5f}", flush=True)
json.dump(res, open("r5w2_wine_pool.json", "w"), indent=1)
