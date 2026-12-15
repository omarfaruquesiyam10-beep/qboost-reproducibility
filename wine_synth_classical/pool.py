import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
exec(open('g1d.py').read().split('out=[];ch=[]')[0])
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_predict, KFold
M=128; K=8; seed=0
cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(P,y,g))
fold=int(sys.argv[1]); tr,te=cv[fold]
s,w,pth=choose(tr,seed); lam=np.log10(P@w/pth); ab=fwd_fit(lam[tr],y[tr],L[tr]); dh=inv(ab,lam,L)
X=np.c_[dh,L/lam,1/lam,L,np.log10(P)]; nf=X.shape[1]
Htr=np.zeros((len(tr),M)); Hte=np.zeros((len(te),M))
from sklearn.model_selection import GroupKFold
gk=list(GroupKFold(3).split(X[tr],y[tr],g[tr]))
rng=np.random.default_rng(1000+fold)
for m in range(M):
    fs=np.sort(rng.choice(nf,rng.integers(3,nf+1),replace=False)); dep=int(rng.integers(3,7)); rs=int(rng.integers(1e9))
    oof=np.zeros(len(tr))
    for a,b in gk:
        bs=np.random.default_rng(rs).choice(a,len(a),replace=True)
        oof[b]=DecisionTreeRegressor(max_depth=dep,random_state=rs).fit(X[tr][bs][:,fs],y[tr][bs]).predict(X[tr][b][:,fs])
    bs=np.random.default_rng(rs).choice(len(tr),len(tr),replace=True)
    t=DecisionTreeRegressor(max_depth=dep,random_state=rs).fit(X[tr][bs][:,fs],y[tr][bs])
    Htr[:,m]=oof; Hte[:,m]=t.predict(X[te][:,fs])
np.savez(f'pool_f{fold}.npz',Htr=Htr,Hte=Hte,ytr=y[tr],yte=y[te],gtr=g[tr])
acc=lambda H,yy: (snap(H.mean(1))==yy).mean()*100
ind=[(snap(Hte[:,m])==y[te]).mean()*100 for m in range(M)]
C=np.corrcoef(Htr.T); rho=C[np.triu_indices(M,1)].mean()
print(f'fold {fold}: w={w.round(2)} pth={pth} unpruned test {acc(Hte,y[te]):.1f}  member mean {np.mean(ind):.1f} max {np.max(ind):.1f}  rho {rho:.3f}  Meff {M/(1+(M-1)*rho):.2f}',flush=True)
