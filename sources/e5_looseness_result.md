# Evidence(5): query-aware summary looseness — L2 vs dot vs wL2 clustering

Harness: `~/idf_precheck.py` Evidence(5) (added this session). Original backed up `backups/idf_precheck_original.py`.
Objective measured = E over (query, block) of  q·summary − max_{d∈block} q·d  (the exact over-estimate SII pays).
Three metrics on the CLUSTERING ASSIGNMENT only; summary construction (component-wise max, energy-0.4 cap) identical.
Sample: LIMIT=1.5M docs, real 6980 queries, 300 posting lists, 826,716 (query,block) evals, centroid_fraction=0.1, 1 seed.

## Result — smoke (1.5M docs) AND full corpus (8.84M docs), both 1 seed, 300 PLs
| metric | inflation 1.5M | % dot | inflation FULL 8.84M | % dot (full) |
|--------|---------------|-------|----------------------|--------------|
| dot (current SII) | 2.211 | 100%  | 1.993 | 100% |
| **L2** | 0.986 | 44.6% | **0.543** | **27.2%** |
| wL2 (×P(c∈query)) | 1.663 | 75.2% | 1.435 | 72.0% |

**L2 clustering cuts max-pool inflation to 27% of dot on FULL corpus — 3.7× reduction (STRONGER at scale; 1.6M query-block evals).** wL2 worse at both scales → query-weighting hurts (over-weights common terms). Winner = simplest uniform squared-L2 kmeans.

## Why credible (not a repeat of cosine/idf failures)
- cosine failed = dropped MAGNITUDE (carries MIPS score). L2 KEEPS magnitude (dot vs L2 differ only by centroid −½‖c‖²). ✓
- idf failed = generic perturbation (flip≈permuted ctrl), didn't tighten (Ev4: 102.9% of raw, worse). L2 tightens on the SAME axis. ✓
- Mechanism (predicted pre-run): L2 minimizes within-block per-component variance = exactly the max-pool inflation (maxes land on same doc not scattered). Single-term query gap=0; looseness is all multi-term scatter.
- SURPRISE: plain L2 BEATS query-weighted wL2 (44.6% < 75.2%). Query prior over-weights common/high-DF terms (low signal) — echoes idf lesson. Winner = SIMPLEST MIPS-faithful change: uniform squared-L2 kmeans, NOT anisotropic/weighted.

## NOT yet a verdict — caveats before rebuild
1. Offline proxy ≠ recall. Must build L2-clustered index + rerun iso-recall coverage bench (fixed-K' docs/q at recall 0.92) to confirm inflation→fewer false-positive blocks→lower corpus coverage.
2. Capped gap still <0 (truncation from energy-0.4 cap; separate lever = ceil rounding / budget, see [[reference_sii_summary_bound]]).
3. 1.5M sample, 1 seed, 300 PLs → need full corpus + multi-seed for stability. L2 kmeans costlier to build than current approx-assign; rebuild must justify.

GATE PASSED: not the 3rd negative. L2 tightens summaries ~2.2× on the exact objective. Relates to [[project_sii_theta_pruning_negative]] (over-coverage = tightness problem), [[project_cosine_clustering_worse_sii]], [[project_idf_clustering_negative]].
