# QBoost ensemble pruning: constraint type and solver comparison

Outer folds: StratifiedKFold(5, shuffle=True, seed 42) throughout.
Environment: requirements.txt (Python 3.12.3).

## MITS (code/, results/)
| Script | Purpose | Paper |
|---|---|---|
| 01b_build_features_nor.py | Inputs: log10 of four physical error rates and of the logical error rate | III-A |
| r2_select_pool_config.py, r2b_select_round2.py | Pool configuration chosen on training folds only | III-B |
| 03b_build_qboost_qubo_v2.py | Candidate pool (config F, the default), scaled C, b, Q; run with `--fold 0..4` | III-B, III-C |
| r3a_classical_v2.py | Unpruned, greedy-QUBO, top-k | IV-A |
| r3b_grouped_v2.py | Folds grouped by noise configuration | IV-A, Table S3 |
| r3c_latency_size_v2.py | Latency and serialized size (pinned Cortex-X925 core) | IV-H, Table 14 |
| run_r4_scip_v2.sh (21, 29, 42) | SCIP: single 300 s run (Table S4), 30 x 120 s reproducibility (Table 8), 20 x 60 s hard vs soft (Tables 8, 12) | III-E |
| r5p_sa_mits_v2.py, r5t_tabu_mits_v2.py | SA and Tabu on the main pool | IV-B, IV-C |
| r6_final.py | All tests, intervals, Holm/TOST and Spearman correlations of the paper; writes `results/r6_final.json`; runs from any directory | IV, V |
| r6_stats_v2.py | Earlier version of r6_final.py (superseded) | -- |

## Wine, D-Wave hybrid (wine_dwave/)
`python p1_wine_pilot.py --pipeline-dir . --repeats 4` (uses Leap solver time).
`wine_pilot_runs.jsonl`: one record per call (fold, formulation, repeat, subset, accuracy, billed seconds, energy).
`calib_charge_times.csv`: billed-time calibration. Pool builder: 03_build_qboost_qubo.py.

## Solver-fixed control, synthetic and D-Wave MITS rows of Table 12 (code/control/)
`diverse_pool_hard_vs_soft.py`: SCIP hard vs soft, 20 x 60 s per arm, identical seeds.
- Synthetic row: `--dataset synthetic` (1,400 rows, 9 features, 5 quintile classes of a noisy sum of threshold steps; self-contained)
  -> `results/synth_result.json` (pool `baseline`).
- D-Wave MITS row: `--in optimal_dataset.csv` -> `results/diverse_pool_result.json` (pool `baseline`; MITS input not
  redistributed, see Data).
- The full argument list of each run is stored under `config` in its result file.
- Wine row: `results/scip_hvs_wine_t11_fold*.json` (same instance as the Wine D-Wave runs, `results/qubo_wine_t11/`).
  Main MITS row: `results/scip_hvs_v2_fold*.json`. Per-run selected subsets are stored under `selections`.

## Wine and synthetic pilot (wine_synth_classical/)
`s8.py`: an earlier pilot (SCIP hard vs soft and Tabu arms; outputs `s8_{wine,synth}_f*.json`). **Not used in the paper.**
Its synthetic generator differs from the paper's (six classes from a count of above-median features) and its Wine pool is not the
D-Wave instance; the paper's control rows come from `code/control/` and `results/scip_hvs_wine_t11_*`.

UCI Wine Quality (Red) is not redistributed here; download it from the UCI Machine Learning Repository.

## Revision notes (IEEE Access resubmission, Dec 2026)

### Seeds
- D-Wave MITS instance (Table 9, Sec. III-A.1): **seed 42** for outer folds, tree pool and OOF split.
  `mits_dwave_earlier_inputs/03_build_qboost_qubo.py --seed 42` (default) rebuilds
  `mits_dwave_earlier_inputs/qubo_out/qubo_fold{0-4}.json` byte for byte.
  (Earlier copies of this script hard-coded 123; that value built a different pool.)
- Cross-seed pools (Sec. V-C): seeds 123, 456, 789, 2026, built inside `14_cross_seed_robustness.py`.
- Main MITS pool and Wine: outer seed 42.

### D-Wave scripts and results
| Paper | Script | Result |
|---|---|---|
| Table 9 (30 submissions x 2 forms x 5 folds) | `mits_dwave_earlier_inputs/17_full_stability_all_folds.py` | `results/dwave_mits/full_stability_all_folds/all_folds_results.json` |
| Sec. V-C cross-seed | `mits_dwave_earlier_inputs/14_cross_seed_robustness.py` | `results/dwave_mits/cross_seed/cross_seed_results.json` |
| Sec. VI n=4 subsample | `code/revision/n4_subsample.py` | printed output |
| Fig. 5 (energy gap vs Jaccard, Spearman) | `code/revision/fig5_mechanism.py` | `fig5.pdf`, `results/fig5_points.csv` |
| Wine drop-one check (Sec. VI) | `code/revision/wine_drop1.py` | printed output |
| Tables 10-11 Wine | `wine_dwave/` | `wine_dwave/wine_pilot_runs.jsonl` |
| Raw Wine Leap answers (40) | `wine_dwave/leap_raw/fetch_verify.py` | `wine_dwave/leap_raw/*.json`, `wine_problem_ids.tsv` |

Raw samplesets for the 300 MITS D-Wave submissions were not retained; per-run selected subsets and
accuracies are in `all_folds_results.json`, and plain-QUBO energies can be recomputed exactly from `qubo_out/`.
D-Wave runs need a Leap account (`dwave setup` or `DWAVE_API_TOKEN`); all other results reproduce offline.

### Paths and optional dependencies
Scripts were run on the authors' server; several older scripts contain home-directory paths in their headers or
defaults (`~/mits_qboost_20260724`, `~/qboost_release`). The corresponding files are in this repository under
`results/`, `code/`, `wine_dwave/` and `mits_dwave_earlier_inputs/`; `r6_final.py` resolves them automatically.
Gurobi certification scripts (`21_exact_solver_baseline.py`, `t4_gurobi_pool.py`, `t18_gurobi_pool.py`,
`t32_gurobi_opt_acc.py`, `t32b_wine.py`) need `gurobipy` and a Gurobi license; they are not in requirements.txt.

### Revision fixes (Dec 2026)
- `r6_final.py` now reads per-run subsets stored under `selections` (previously skipped, so SCIP 20 x 60 s accuracy
  and energy were not computed) and scores Wine on the Wine class grid {3,...,8} (previously the MITS distance grid,
  giving about 49.5%). Wine SCIP: hard 61.07%, soft 60.42% accuracy.
- Spearman correlations are computed per dataset at full precision (Wine -0.688, MITS -0.435).

### Data
- **MITS** (Chatterjee et al., Entropy 2025): not redistributed here because the upstream repository has no license.
  Download `dataset/` from https://github.com/Avimita-amc8313/MITS-A-Quantum-Sorcerer-s-Stone-For-Designing-Surface-Codes
  and run `mits_dwave_earlier_inputs/01_build_features.py` (D-Wave instance) or `code/01b_build_features_nor.py` (main pool)
  to produce `mits_features.csv` / `mits_features_v2.csv`.
- **Wine Quality (Red)**: UCI Machine Learning Repository (Cortez et al., 2009).
- Verified: MITS commit `89d8ff0e3f54ced9cdd4699d758904e4328b6d7f` (2024-03-04), `dataset/optimal_dataset.csv`, rebuilds
  `mits_features.csv` (md5 `8102b6d9235585da165de53b2c45df81`, D-Wave instance) and
  `mits_features_v2.csv` (md5 `2f9eef3b9d4a064dd2e924982ba99091`, main pool) byte for byte.
- MITS label arrays (`y_*.npy` in `qubo_out/` and `qubo_out_v2/`) are also not redistributed; rerun
  `03_build_qboost_qubo.py` / `03b_build_qboost_qubo_v2.py` on the rebuilt feature files to regenerate them.
