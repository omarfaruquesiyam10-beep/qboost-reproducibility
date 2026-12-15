#!/usr/bin/env bash
# R4: SCIP on v2 (no-r) QUBOs, all 5 folds, each run pinned to one fast core.
set -uo pipefail
Q=qubo_out_v2; K=8; MU="0.002,0.005,0.01,0.02,0.05,0.1"
mkdir -p logs_r4 scip_repeat_v2 exact_solver_v2
mapfile -t FAST < <(lscpu -e=CPU,MAXMHZ | awk 'NR>1 && $2>=3800 {print $1}')
echo "fast cores (${#FAST[@]}): ${FAST[*]}"

run29() { taskset -c "$2" python3 29_scip_repeat_jaccard.py --qubo_dir $Q --fold "$1" --k $K \
            --n_repeats 30 --time_limit 120 --out_dir scip_repeat_v2 > logs_r4/29_f$1.log 2>&1; }
run42() { taskset -c "$2" python3 42_scip_hard_vs_soft.py --qubo_dir $Q --fold "$1" --k $K \
            --n_repeats 20 --time_limit 60 --mu_grid "$MU" --out scip_hvs_v2_fold$1.json > logs_r4/42_f$1.log 2>&1; }
run21() { mkdir -p exact_solver_v2/fold$1; taskset -c "$2" python3 21_exact_solver_baseline.py --qubo_dir $Q --fold "$1" --k $K \
            --time_limit 300 --out_dir exact_solver_v2/fold$1 > logs_r4/21_f$1.log 2>&1; }

date; echo ">> phase A: 29 and 42"
if [ ${#FAST[@]} -ge 10 ]; then
  for f in 0 1 2 3 4; do run29 $f ${FAST[$f]} & done
  for f in 0 1 2 3 4; do run42 $f ${FAST[$((f+5))]} & done
  wait
else
  for f in 0 1 2 3 4; do run29 $f ${FAST[$((f % ${#FAST[@]}))]} & done; wait
  for f in 0 1 2 3 4; do run42 $f ${FAST[$((f % ${#FAST[@]}))]} & done; wait
fi
date; echo ">> phase B: 21"
for f in 0 1 2 3 4; do run21 $f ${FAST[$((f % ${#FAST[@]}))]} & done; wait
date; echo ">> done"

python3 - <<'PY'
import json, glob, os, numpy as np
print("\n[42] SCIP hard vs soft (v2):")
g=[]
for f in range(5):
    p=f"scip_hvs_v2_fold{f}.json"
    if not os.path.exists(p): print(f"  fold {f}: MISSING"); continue
    d=json.load(open(p)); med=np.median(d["soft"]["cardinality"])
    print(f"  fold {f}: hardJ={d['hard']['jaccard_mean']:.3f} softJ={d['soft']['jaccard_mean']:.3f} gap={d['gap']:+.3f} soft|sel|~{med:.0f}")
    g.append(d["gap"])
if g: print(f"  mean gap {np.mean(g):+.3f} sd {np.std(g,ddof=1):.3f}")
print("\n[29] SCIP 30-run Jaccard (v2):")
j=[]
for f in range(5):
    p=f"scip_repeat_v2/scip_repeat_fold{f}.json"
    if not os.path.exists(p): print(f"  fold {f}: MISSING"); continue
    d=json.load(open(p)); print(f"  fold {f}: J={d['jaccard_mean']:.3f}  keys={list(d)[:8]}"); j.append(d["jaccard_mean"])
if j: print(f"  mean J {np.mean(j):.3f} sd {np.std(j,ddof=1):.3f}")
print("\n[21] SCIP single 300 s run (v2):")
for f in range(5):
    fs=glob.glob(f"exact_solver_v2/fold{f}/*.json")
    if not fs: print(f"  fold {f}: MISSING"); continue
    d=json.load(open(fs[0])); print(f"  fold {f}:", {k:v for k,v in d.items() if not isinstance(v,(list,dict))})
PY
