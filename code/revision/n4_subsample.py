import json, itertools, os, numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(_ROOT, 'results/dwave_mits/full_stability_all_folds/all_folds_results.json')))
def mpj(S):
    S = [set(s) for s in S]
    return np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)])
rng = np.random.default_rng(2026); B = 5000; n = 4
res = {}
for f in map(str, range(5)):
    for form in ('plain_qubo', 'cqm'):
        R = d[f][form]['runs']
        full = mpj(R)
        sub = np.array([mpj([R[i] for i in rng.choice(len(R), n, replace=False)]) for _ in range(B)])
        res[f, form] = sub
        print(f"F{f} {form:10s} n30={full:.3f} stored={d[f][form]['jaccard_mean']:.3f} | n4 mean={sub.mean():.3f} 95%=[{np.percentile(sub,2.5):.3f},{np.percentile(sub,97.5):.3f}]")
    diff = res[f, 'cqm'] - res[f, 'plain_qubo']
    print(f"F{f} P(CQM>plain at n=4)={np.mean(diff>0):.4f}  diff 95%=[{np.percentile(diff,2.5):+.3f},{np.percentile(diff,97.5):+.3f}]")
md = np.mean([res[f, 'cqm'] - res[f, 'plain_qubo'] for f in map(str, range(5))], axis=0)
print(f"5-fold mean diff at n=4: mean={md.mean():+.3f} 95%=[{np.percentile(md,2.5):+.3f},{np.percentile(md,97.5):+.3f}] P(>0)={np.mean(md>0):.4f}")
print(f"P(all 5 folds positive at n=4)={np.mean(np.all([res[f,'cqm']>res[f,'plain_qubo'] for f in map(str,range(5))],axis=0)):.4f}")
