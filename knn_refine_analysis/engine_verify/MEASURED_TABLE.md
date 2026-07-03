# Real-engine verification — measured recall (perf_inverted_index, 6980 queries, hf=0.70)

Raw numbers straight from the SEISMIC binary (sweep mode, in-binary recall@10 from GT).
These are MEASURED, not coverage-model predictions. Native build, --knn-path RAM refine.

## qc=3 / hf=0.70
| n_knn | approx | nndescent | unpruned | docs/q |
|---|---|---|---|---|
| 0  | 0.9480 | 0.9480 | 0.9480 | 2409.7 |
| 2  | 0.9567 | 0.9575 | 0.9572 | 2412 |
| 4  | 0.9615 | 0.9626 | 0.9622 | 2415 |
| 6  | 0.9646 | 0.9659 | 0.9655 | 2418 |
| 8  | 0.9669 | 0.9687 | 0.9681 | 2422 |
| 10 | 0.9685 | **0.9704** | 0.9699 | 2426 |

## qc=10 / hf=0.70
| n_knn | approx | nndescent | unpruned | docs/q |
|---|---|---|---|---|
| 0  | 0.9786 | 0.9786 | 0.9786 | 3230.9 |
| 2  | 0.9820 | 0.9829 | 0.9824 | 3232.7 |
| 4  | 0.9837 | 0.9849 | 0.9843 | 3235 |
| 6  | 0.9847 | 0.9862 | 0.9855 | 3238 |
| 8  | 0.9854 | 0.9872 | 0.9864 | 3241 |
| 10 | 0.9858 | **0.9878** | 0.9871 | 3244 |

## Key reads
- Ordering at every measured config: **nndescent >= unpruned > approx**.
- docs/query IDENTICAL across graphs at each (qc,n_knn) → iso-cost (strict Pareto).
- Measured tracks offline coverage-model prediction to <=0.001 everywhere (model validated).
- NN-Descent (~39min refine of the cheap shipped graph) >= the 15.34h unpruned build.
