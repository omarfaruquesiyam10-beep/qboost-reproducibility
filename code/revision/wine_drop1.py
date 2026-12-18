import json, itertools, sys
path = sys.argv[1] if len(sys.argv) > 1 else 'wine_dwave/wine_pilot_runs.jsonl'
R = [json.loads(l) for l in open(path)]
def J(sets):
    p = list(itertools.combinations(sets, 2))
    return sum(len(a & b) / len(a | b) for a, b in p) / len(p)
lo, hi, pos, n = [], [], 0, 0
for f in range(5):
    P = [set(r['selected']) for r in R if r['fold'] == f and r['formulation'] == 'plain_qubo']
    C = [set(r['selected']) for r in R if r['fold'] == f and r['formulation'] == 'cqm']
    d = [J(C[:j] + C[j+1:]) - J(P[:i] + P[i+1:]) for i in range(4) for j in range(4)]
    print(f"F{f}: full {J(C)-J(P):+.3f}; drop-1 [{min(d):+.3f}, {max(d):+.3f}]; positive {sum(x>0 for x in d)}/16")
    lo.append(min(d)); hi.append(max(d)); pos += sum(x > 0 for x in d); n += 16
print(f"positive {pos}/{n}; smallest {min(lo):+.3f}; five-fold mean range [{sum(lo)/5:+.3f}, {sum(hi)/5:+.3f}]")
