"""R5': simulated annealing on the MITS v2 plain QUBO (soft penalty), 30 seeded runs
per fold; plus greedy-QUBO energy. Local, no D-Wave. Energies use the identical Q."""
import json, itertools, numpy as np, dimod
from dwave.samplers import SimulatedAnnealingSampler
VALID = np.array([3,5,7,9,11,13,15,17,19])
rnd = lambda p: VALID[np.abs(np.atleast_1d(p)[:,None]-VALID[None,:]).argmin(1)]
acc = lambda H,y,S: float((rnd(H[:,S].mean(1))==y).mean()*100) if S else 0.0
def energy(Q,S):
    s=set(S); return float(sum(v for (i,j),v in Q.items() if i in s and j in s))
def greedy(C,b,lam,k):
    S,cr=[],np.zeros(len(b))
    for _ in range(k):
        d=np.diag(C)+2*cr-2*b+lam; d[S]=np.inf; i=int(np.argmin(d)); S.append(i); cr+=C[:,i]
    return sorted(S)
J=lambda a,b: len(set(a)&set(b))/len(set(a)|set(b)) if (a or b) else 1.0
D, N, K = "qubo_out_v2", 30, 8
sa = SimulatedAnnealingSampler(); out = {}
for f in range(5):
    Q={tuple(map(int,k.split(","))):v for k,v in json.load(open(f"{D}/qubo_fold{f}.json")).items()}
    M=max(max(k) for k in Q)+1; bqm=dimod.BinaryQuadraticModel.from_qubo(Q)
    H=np.load(f"{D}/H_test_fold{f}.npy"); y=np.load(f"{D}/y_test_fold{f}.npy")
    C=np.load(f"{D}/C_fold{f}.npy"); b=np.load(f"{D}/b_fold{f}.npy")
    runs=[]
    for r in range(N):
        s=sa.sample(bqm, num_reads=100, num_sweeps=1000, seed=1000+r).first.sample
        S=sorted(i for i in range(M) if s.get(i,0)==1)
        runs.append({"repeat":r,"subset":S,"size":len(S),"acc":acc(H,y,S),"energy":energy(Q,S)})
    G=greedy(C,b,0.01,K)
    js=[J(a["subset"],c["subset"]) for a,c in itertools.combinations(runs,2)]
    out[f]={"sa_runs":runs,"sa_jaccard":float(np.mean(js)),"sa_acc_mean":float(np.mean([x["acc"] for x in runs])),
            "sa_acc_std":float(np.std([x["acc"] for x in runs],ddof=1)),"sa_sizes":sorted(set(x["size"] for x in runs)),
            "sa_energy_mean":float(np.mean([x["energy"] for x in runs])),"sa_energy_best":float(min(x["energy"] for x in runs)),
            "greedy_subset":G,"greedy_energy":energy(Q,G),"greedy_acc":acc(H,y,G)}
    o=out[f]; print(f"fold {f}: SA J={o['sa_jaccard']:.3f} acc={o['sa_acc_mean']:.2f}±{o['sa_acc_std']:.2f} sizes={o['sa_sizes']} "
                    f"E_mean={o['sa_energy_mean']:.5f} E_best={o['sa_energy_best']:.5f} | greedy E={o['greedy_energy']:.5f} acc={o['greedy_acc']:.2f}", flush=True)
json.dump(out, open("r5p_sa_mits_v2.json","w"), indent=1)
print("mean SA Jaccard:", round(np.mean([out[f]["sa_jaccard"] for f in out]),3))
