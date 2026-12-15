# QBoost ensemble pruning: constraint type and solver comparison

Outer folds: StratifiedKFold(5, shuffle=True, seed 42) throughout.
Environment: requirements.txt (Python 3.12.3).

## MITS (code/, results/)
| Script | Purpose | Paper |
|---|---|---|
| 01b_build_features_nor.py | Inputs: log10 of four physical error rates and of the logical error rate | III-A |
| r2_select_pool_config.py, r2b_select_round2.py | Pool configuration chosen on training folds only | III-B |
| 03b_build_qboost_qubo_v2.py | Candidate pool (config F), scaled C, b, Q | III-B, III-C |
| r3a_classical_v2.py | Unpruned, greedy-QUBO, top-k | IV-A, IV-F |
| r3b_grouped_v2.py | Folds grouped by noise configuration | IV (robustness) |
| r3c_latency_size_v2.py | Latency and serialized size (pinned Cortex-X925 core) | IV-G, IV-L |
| run_r4_scip_v2.sh (21, 29, 42) | SCIP: single 300 s run, 30-run reproducibility, hard vs soft | IV-N, IV-O |
| r5p_sa_mits_v2.py | Simulated annealing on the plain QUBO | IV (soft-penalty arm) |
| r6_stats_v2.py | All tests, intervals and Holm/TOST | IV-B |

## Wine, D-Wave hybrid (wine_dwave/)
`python p1_wine_pilot.py --pipeline-dir . --repeats 4` (uses Leap solver time).
`wine_pilot_runs.jsonl`: one record per call (fold, formulation, repeat, subset, accuracy, billed seconds, energy).
`calib_charge_times.csv`: billed-time calibration. Pool builder: 03_build_qboost_qubo.py.

## Wine and synthetic, classical (wine_synth_classical/)
`s8.py`: SCIP hard vs soft and Tabu arms; outputs `s8_{wine,synth}_f*.json`.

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
| Tables 10-11 Wine | `wine_dwave/` | `wine_dwave/wine_pilot_runs.jsonl` |
| Raw Wine Leap answers (40) | `wine_dwave/leap_raw/fetch_verify.py` | `wine_dwave/leap_raw/*.json`, `wine_problem_ids.tsv` |

Raw samplesets for the 300 MITS D-Wave submissions were not retained; per-run selected subsets and
accuracies are in `all_folds_results.json`, and plain-QUBO energies can be recomputed exactly from `qubo_out/`.
D-Wave runs need a Leap account (`dwave setup` or `DWAVE_API_TOKEN`); all other results reproduce offline.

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
