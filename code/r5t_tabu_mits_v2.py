"""R5t: Tabu on MITS v2 QUBOs, same settings as s8 (1 read, 100 ms, seeds 100+r, 30 runs),
soft (no lambda) and quadratic-penalty (strength A) formulations."""
import json, itertools, numpy as np, dimod
from dwave.samplers import TabuSampler
VALID = np.array([3,5,7,9,11,13,15,17,19])
rnd = lambda p: VALID[np.abs(np.atleast_1d(p)[:,None]-VALID[None,:]).argmin(1)]
acc = lambda H,y,S: float((rnd(H[:,S].mean(1))==y).mean()*100) if S else 0.0
J = lambda a,b: len(set(a)&set(b))/len(set(a)|set(b)) if (a or b) else 1.0
D, K, N = "qubo_out_v2", 8, 30
tb = TabuSampler(); out = {}
for f in range(5):
    C = np.load(f"{D}/C_fold{f}.npy"); b = np.load(f"{D}/b_fold{f}.npy"); M = len(b)
    H = np.load(f"{D}/H_test_fold{f}.npy"); y = np.load(f"{D}/y_test_fold{f}.npy")
    Q = {(i,i): C[i,i]-2*b[i] for i in range(M)}; Q.update({(i,j): 2*C[i,j] for i in range(M) for j in range(i+1,M)})
    soft = dimod.BinaryQuadraticModel.from_qubo(Q)
    A = 10*(np.abs(list(soft.quadratic.values())).max()+np.abs(list(soft.linear.values())).max())
    qp = soft.copy(); qp.update(dimod.generators.combinations(M, K, strength=A))
    E = lambda S: float(sum(v for (i,j),v in Q.items() if i in set(S) and j in set(S)))
    res = {}
    for nm, bq in (("tabu_soft", soft), ("tabu_quadpen", qp)):
        runs = []
        for r in range(N):
            s = tb.sample(bq, num_reads=1, timeout=100, seed=100+r).first.sample
            S = sorted(i for i in s if s[i]==1); runs.append({"subset":S,"size":len(S),"acc":acc(H,y,S),"energy_noλ":E(S)})
        res[nm] = {"runs":runs, "J":float(np.mean([J(a["subset"],c["subset"]) for a,c in itertools.combinations(runs,2)])),
                   "acc_mean":float(np.mean([x["acc"] for x in runs])), "sizes":sorted(set(x["size"] for x in runs)),
                   "E_mean":float(np.mean([x["energy_noλ"] for x in runs]))}
    out[f] = res
    print(f"fold {f}: " + " | ".join(f"{k} J={v['J']:.3f} acc={v['acc_mean']:.2f} sizes={v['sizes']} E={v['E_mean']:.5f}" for k,v in res.items()), flush=True)
json.dump(out, open("r5t_tabu_mits_v2.json","w"), indent=1)
