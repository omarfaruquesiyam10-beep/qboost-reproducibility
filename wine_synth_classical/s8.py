import numpy as np, pandas as pd, sys, json, itertools, warnings; warnings.filterwarnings('ignore')
import dimod
from dwave.samplers import TabuSampler
from pyscipopt import Model, quicksum
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
ds,fold=sys.argv[1],int(sys.argv[2]); M=128; K=8
if ds=='wine':
    w=pd.read_csv('wine.csv'); X=w.drop(columns='quality').values; y=w.quality.values
    g=pd.factorize(pd.Series([tuple(r) for r in X]))[0]
else:
    rng=np.random.default_rng(7); X=rng.normal(size=(1400,9)); th=np.quantile(X,[.5],axis=0)[0]
    y=(X>th).sum(1); y=np.clip(y,2,7); g=np.arange(len(y))
cls=np.unique(y); snap=lambda v: cls[np.abs(v[:,None]-cls[None,:]).argmin(1)]
tr,te=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,g))[fold]
gk=list(GroupKFold(3).split(X[tr],y[tr],g[tr])); rng=np.random.default_rng(1000+fold); nf=X.shape[1]
Htr=np.zeros((len(tr),M)); Hte=np.zeros((len(te),M))
for m in range(M):
    fs=np.sort(rng.choice(nf,rng.integers(3,nf+1),replace=False)); dep=int(rng.integers(3,7)); rs=int(rng.integers(1e9))
    for a,b in gk:
        bs=np.random.default_rng(rs).choice(a,len(a)); Htr[b,m]=DecisionTreeRegressor(max_depth=dep,random_state=rs).fit(X[tr][bs][:,fs],y[tr][bs]).predict(X[tr][b][:,fs])
    bs=np.random.default_rng(rs).choice(len(tr),len(tr)); Hte[:,m]=DecisionTreeRegressor(max_depth=dep,random_state=rs).fit(X[tr][bs][:,fs],y[tr][bs]).predict(X[te][:,fs])
ytr,yte=y[tr],y[te]; N=len(tr); Hs=Htr/K; C=Hs.T@Hs/N; b=Hs.T@ytr/N
mse=lambda S: float(np.mean((Htr[:,S].sum(1)/K-ytr)**2)); tacc=lambda S: float((snap(Hte[:,S].mean(1))==yte).mean())
rho=np.corrcoef(Htr.T)[np.triu_indices(M,1)].mean()
Q={(i,i):C[i,i]-2*b[i] for i in range(M)}; Q.update({(i,j):2*C[i,j] for i in range(M) for j in range(i+1,M)})
soft=dimod.BinaryQuadraticModel.from_qubo(Q); A=10*(np.abs(list(soft.quadratic.values())).max()+np.abs(list(soft.linear.values())).max())
qp=soft.copy(); qp.update(dimod.generators.combinations(M,K,strength=A))
runs=[]; tb=TabuSampler()
for r in range(30):
    for nm,bq in [('tabu_soft',soft),('tabu_quadpen',qp)]:
        s=tb.sample(bq,num_reads=1,timeout=100,seed=100+r).first.sample; S=[i for i in s if s[i]==1]; runs.append(dict(arm=nm,S=S,size=len(S),mse=mse(S),acc=tacc(S)))
Aq=10*(np.abs(C).max()+np.abs(b).max())*M
for arm in ['hard','soft']:
  for r in range(20):
    m=Model(); m.hideOutput(); m.setParam('limits/time',60); m.setParam('randomization/randomseedshift',r); m.setParam('randomization/permutationseed',r); m.setParam('randomization/permutevars',True)
    wv=[m.addVar(vtype='B') for _ in range(M)]; t=m.addVar(lb=-1e6)
    q=quicksum(C[i,j]*wv[i]*wv[j] for i in range(M) for j in range(M))-2*quicksum(b[i]*wv[i] for i in range(M))
    if arm=='hard': m.addCons(quicksum(wv)==K); m.addCons(t>=q)
    else: s_=quicksum(wv); m.addCons(t>=q+Aq*(s_-K)*(s_-K))
    m.setObjective(t,'minimize'); m.optimize(); S=[i for i in range(M) if m.getVal(wv[i])>.5]
    runs.append(dict(arm='SCIP_'+arm,S=S,size=len(S),mse=mse(S),acc=tacc(S)))
def nog(sets):
    Z=np.zeros((len(sets),M))
    for i,S in enumerate(sets): Z[i,S]=1
    n=len(sets); p=Z.mean(0); kb=Z.sum(1).mean(); return 1-(n/(n-1)*p*(1-p)).mean()/((kb/M)*(1-kb/M))
D=pd.DataFrame(runs); json.dump(runs,open(f's8_{ds}_f{fold}.json','w'))
print(f'{ds} fold{fold} rho={rho:.3f} Meff={M/(1+(M-1)*rho):.2f} unpruned={tacc(list(range(M)))*100:.1f}')
for a,d in D.groupby('arm'): print(f'  {a:13s} mse {d.mse.mean():.4f}±{d.mse.std():.4f} nog {nog(list(d.S)):.3f} acc {d.acc.mean()*100:.1f} sizes {sorted(set(d["size"]))}')
