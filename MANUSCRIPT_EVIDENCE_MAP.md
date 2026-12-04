# Manuscript data and code map

The manuscript contains 12 tables, 5 figures and Algorithm 1. The following files supply their data and computations.

## Evaluation masks

MPEG-7 run files contain predictions for 700 test objects. Primary aggregators exclude duplicate source object 1279 and report 699-object metrics. Native-shape results report both 700-object and 699-object estimates.

## Tables, figures and algorithm

| Item | Source | Definition |
| --- | --- | --- |
| Table 1 | `outputs/evidence_chain_strict/data_audit.csv`, `input_arrays.json` | Dataset partitions, input arrays and evaluation masks |
| Table 2 | `outputs/modern_baselines_stability/strong_baseline_summary.csv`, controlled-run NPZ files | Matched 9,408-feature configurations, three model seeds |
| Table 3, Fig. 1 | `outputs/evidence_chain_strict/primary_tests.csv`, saved predictions, `work/analyze_submission_chain.py` | Eight paired bootstrap/sign-flip comparisons with Holm correction |
| Table 4, Figs. 2–3 | `outputs/shared_threshold_study/feature_timings.csv`, `feature_speedups.csv`, `end_to_end_timings.csv`, `end_to_end_speedups.csv` | Repeated timings and K32/EI ratios |
| Table 5 | `outputs/eth80_multiview/` | Object-disjoint ETH-80 results, 40 test objects with 41 views each |
| Table 6 | `outputs/modern_baselines_stability/strong_baseline_summary.csv`, standard-run NPZ files | Upstream baseline configurations and their output dimensions |
| Tables 7–8 | `outputs/evidence_chain_strict/summary.csv`, saved predictions | Nine methods at two sampling densities across four sources |
| Table 9 | `outputs/modern_baselines_stability/split_stability_summary.csv`, `split_effects.csv`, split-run NPZ files | Descriptive sensitivity across five overlapping repartitions |
| Table 10, Fig. 4 | `outputs/modern_baselines_stability/high_k_features.csv` | Feature errors and prediction agreement with a fixed EI-trained classifier |
| Table 11 | `outputs/shared_threshold_study/large_budget_accuracy.csv`, `replay/` NPZ files | Separate training-only parameter selection at each budget |
| Fig. 5 | `outputs/shared_threshold_study/synthetic_scaling.csv` | Timings for white-noise and smooth synthetic responses |
| Table 12, Appendix F | `native_silhouette/Results/`, `Protocol/`, `Source/` | Native 2D shape references; 25D primary Zernike and 23D post-hoc diagnostic |
| Algorithm 1, Eqs. 1–5 | `work/batched_pooling.py`, `work/audit_batched_pooling.py`, `work/check_batched_conditioning.py` | Strict exceedance, flat-edge masses, tied events, numerical fallback and conditional average complexity |

The five repartitions share a source dataset and are summarized as sensitivity estimates. Finite-phase agreement uses the fixed-classifier protocol; model refits use the experiment commands in README.md.
