"""Fig. 5: energy gap to the lowest solver-mean energy of each fold vs mean pairwise Jaccard (main solver runs).
Run from anywhere: python3 code/revision/fig5_mechanism.py  -> fig5.pdf, fig5.png and results/fig5_points.csv"""
import os; os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import json,numpy as np,itertools,csv
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Jf=lambda a,b: len(set(a)&set(b))/len(set(a)|set(b))
mj=lambda R: float(np.mean([Jf(a,b) for a,b in itertools.combinations(R,2)]))
w=json.load(open('code/r5w2_wine_pool.json')); log=[json.loads(l) for l in open('wine_dwave/wine_pilot_runs.jsonl')]
sa=json.load(open('results/r5p_sa_mits_v2.json')); tb=json.load(open('code/r5t_tabu_mits_v2.json'))
rows=[]
for f in range(5):
    C=np.load(f'results/qubo_wine_t11/C_fold{f}.npy'); b=np.load(f'results/qubo_wine_t11/b_fold{f}.npy')
    E=lambda S: float(C[np.ix_(S,S)].sum()-2*b[S].sum())
    arms={}
    for fm,k in (('cqm','dwave_cqm'),('plain_qubo','dwave_plain')):
        arms[k]=[r['selected'] for r in log if r['fold']==f and r['formulation']==fm]
    for k in ('sa_soft','tabu_soft','tabu_quadpen'): arms[k]=[x['subset'] for x in w[str(f)]['arms'][k]]
    es={k:round(float(np.mean([E(s) for s in R])),9) for k,R in arms.items()}; ref=min(es.values())
    for k,R in arms.items(): rows.append(('wine',k,f,es[k]-ref,mj(R)))
    C=np.load(f'results/qubo_out_v2/C_fold{f}.npy'); b=np.load(f'results/qubo_out_v2/b_fold{f}.npy')
    E=lambda S: float(C[np.ix_(S,S)].sum()-2*b[S].sum())
    d=json.load(open(f'results/scip_repeat_v2/scip_repeat_fold{f}.json'))
    arms={'sa_soft':[x['subset'] for x in sa[str(f)]['sa_runs']],'tabu_soft':[x['subset'] for x in tb[str(f)]['tabu_soft']['runs']],'tabu_quadpen':[x['subset'] for x in tb[str(f)]['tabu_quadpen']['runs']],'scip_hard':d.get('runs') or d.get('subsets') or d.get('selected') or d.get('selections')}
    es={k:round(float(np.mean([E(s) for s in R])),9) for k,R in arms.items()}; ref=min(es.values())
    for k,R in arms.items(): rows.append(('mits',k,f,es[k]-ref,mj(R)))
rho={}
for ds in ('wine','mits'):
    q=[r for r in rows if r[0]==ds]; r=stats.spearmanr([x[3] for x in q],[x[4] for x in q]); rho[ds]=(r.statistic,r.pvalue,len(q))
print(rho)
with open('results/fig5_points.csv','w',newline='') as fh:
    wr=csv.writer(fh); wr.writerow(['dataset','solver','fold','energy_gap_to_lowest_solver_mean','mean_pairwise_jaccard']); wr.writerows(rows)
plt.rcParams.update({'font.family':'serif','font.size':8})
fig,ax=plt.subplots(figsize=(254/72,218/72))
blue='#2b5c8a'; red='#c0504d'
sty={'sa_soft':('v',blue,'SA (soft)'),'tabu_soft':('o',blue,'Tabu (soft)'),'tabu_quadpen':('D',blue,'Tabu (quad.)'),'scip_hard':('s',blue,'SCIP (hard)'),'dwave_cqm':('^',red,'D-Wave CQM'),'dwave_plain':('P',red,'D-Wave plain')}
for k,(m,c,lab) in sty.items():
    for ds in ('mits','wine'):
        q=[r for r in rows if r[0]==ds and r[1]==k]
        if not q: continue
        x=[r[3]+1e-5 for r in q]; y=[r[4] for r in q]
        ax.scatter(x,y,marker=m,s=18,facecolors=(c if ds=='wine' else 'none'),edgecolors=c,linewidths=0.9,label=lab if not any(h.get_label()==lab for h in ax.collections) else None)
ax.set_xscale('log'); ax.set_xlabel(r'Energy gap to lowest solver-mean energy (log; $+10^{-5}$)'); ax.set_ylabel('Mean pairwise Jaccard')
ax.legend(fontsize=6.5,frameon=False,loc='upper right')
ax.text(0.30,0.40,f"Spearman $\\rho$: Wine {rho['wine'][0]:.2f}, MITS {rho['mits'][0]:.2f}\n(descriptive; points share pools)\nopen: MITS   filled: Wine",transform=ax.transAxes,fontsize=6.5)
fig.tight_layout(); fig.savefig('fig5.pdf'); fig.savefig('fig5.png',dpi=110)
