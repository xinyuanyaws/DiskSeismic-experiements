# Iso-recall: fixed-K' vs relative-theta block selection (SII disk path)

Run: tmux `sii_iso`, cold, n_bench=1000, query_cut=3, MS MARCO (8.84M docs), recall@10.
Index: `seismic_bench.index.seismic`. Prototype: `sii_disk_bench.rs --select-mode {kprime|theta}`.
Raw: `iso_kprime.txt`, `iso_theta.txt`. Original code: `backups/sii_disk_bench_original.rs`.

## Fixed-K' (baseline)
| K' | recall | docs/q | blocks/q | avg_us |
|----|--------|--------|----------|--------|
| 15 | 0.8729 | 391  | 15 | 2762 |
| 20 | 0.9003 | 503  | 20 | 3490 |
| 25 | 0.9173 | 611  | 25 | 5069 |
| 30 | 0.9271 | 720  | 30 | 5644 |
| 40 | 0.9393 | 931  | 40 | 7577 |
| 55 | 0.9465 | 1235 | 55 | 8742 |

## Relative-theta (keep blocks with summary >= theta*best_summary)
| theta | recall | docs/q | blocks/q | avg_us |
|-------|--------|--------|----------|--------|
| 0.55 | 0.9467 | 1637 | 83 | 10318 |
| 0.60 | 0.9369 | 1162 | 57 | 7415 |
| 0.65 | 0.9219 | 823  | 38 | 5313 |
| 0.70 | 0.8950 | 588  | 26 | 3850 |
| 0.72 | 0.8831 | 515  | 22 | 3401 |
| 0.75 | 0.8620 | 415  | 17 | 2786 |
| 0.80 | 0.8084 | 285  | 11 | 1973 |

## Iso-recall comparison (interpolated)
| recall | K' docs/q | theta docs/q | Δdocs | K' blk/q | theta blk/q |
|--------|-----------|--------------|-------|----------|-------------|
| 0.900 | 502 | 632  | +26% | 20 | 28 |
| 0.917 | 609 | 780  | +28% | 25 | 36 |
| 0.920 | 641 | 806  | +26% | 26 | 37 |
| 0.930 | 770 | 1006 | +31% | 32 | 48 |

## Verdict
Relative-theta is 26–31% WORSE than fixed-K' at iso-recall. Dynamic pruning does NOT
concentrate the SII working set. Over-coverage is a SUMMARY-TIGHTNESS problem, not a
pruning-rule problem. See memory `project_sii_theta_pruning_negative`.
