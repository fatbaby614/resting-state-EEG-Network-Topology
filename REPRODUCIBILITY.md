# Reproducing the Neuroinformatics revision

The study starts with 2,471 in-window recordings with audit information. Of these, 1,967 passed processing and 504 did not. Removing ten recordings with a global metric below 10⁻¹² defines the primary cohort of 1,957. The QC comparison in S5b precedes this last exclusion.

## Public checks

Run `python revision/verify.py` from the checkout root. It checks the 27 aggregate CSVs under [results/revision](results/revision/), including the family sizes and BH adjustments of the clustered tests. The audit files include the original p values, an independent check (`check`), and the participant jackknife (`jack` and `jack_q`). The check does not reassess raw signal quality or regenerate features.

## Rerun with authorized inputs

The statistical scripts below were run on Windows with CPython 3.13.9 and the versions in [revision/requirements.txt](revision/requirements.txt). This is the feature-level environment. The earlier signal processing has its own [dependencies](code/requirements.txt). Use a fresh environment. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# On Linux/macOS use: source .venv/bin/activate
python -m pip install -r revision/requirements.txt
python revision/run.py --tables /path/to/private/results/tables --out /path/to/new-run
python revision/verify.py --compare /path/to/new-run
```

Replace both paths before running. Use an empty output directory outside the checkout. The runner leaves source inputs in place, rejects nonempty destinations and does not download data. Keep locally generated files private. Never load pickle checkpoints from untrusted sources. Run without Python optimization so assertions remain enabled. Use `--stage regional`, for example, to rerun only S7, S7b and S18. Each stage requires only its own inputs. The final `--compare` command expects a full run. It compares every value in the 27 public files with the recomputation, allowing small floating-point differences. Clinical outputs stay local. The six ancillary CSVs contain group-level statistics.

### Input layout

All inputs below live in the folder supplied to `--tables` except `sub500_csd.csv`, which sits one directory above. Filenames refer to study extracts, not to the public BIDS directory layout.

| Stage | Inputs | Output in the run directory |
|---|---|---|
| `baseline` | `subjects_features_primary.csv`, `subjects_features_full.csv`, `tae_summary_primary.csv`, `tae_lobe_allometry_primary.csv`, `eyes_closed_audit.csv`, `lobe_features_checkpoint.pkl` | `global_summary.csv`, `model_comparison.csv`, `lobe_summary.csv`, `qc_comparison.csv` (Tables 1, 3, S1–S2, S4 and S5b) |
| `regional` | Both primary and full feature files and both lobe checkpoints | `omnibus.csv`, `pairs.csv`, `audit_omnibus.csv`, `audit_pairs.csv` (S7, S7b) and `matched.csv` (S18) |
| `robustness` | Both primary and full feature files, `tae_summary_primary.csv`, `tae_fit_diagnostics_primary.csv`, `eyes_closed_audit.csv` | `robust_hc3_bootstrap_primary.csv` (S8), `influence_summary.csv` (S9), `robust_ipcw_primary.csv` (S10), `robust_sex_adjusted_primary.csv` (S11). The selection model coefficients stay local. |
| `subsample` | `subjects_features_primary.csv`, `subjects_features_with_release.csv`, `tae_summary_primary.csv`, `subsample500.csv`, `sub500_edge_sigma.csv`, `../sub500_csd.csv` | `robust_edge_r_slope.csv` (S12), `robust_edge_adjusted.csv` (S13), `robust_sigma100.csv` (S14), `csd_sub500_alphas.csv` and `csd_sub500_sensor_matched.csv` (S16) |
| `composition` | `subjects_features_primary.csv`, `subjects_features_with_release.csv`, `lobe_features_checkpoint.pkl` | `robust_cc_composition.csv`, `robust_cc_tests.csv` (S15, S15b, small-worldness only) |
| `ancillary` | `subjects_features_with_release.csv`, `subjects_features_primary.csv`, `tae_lobe_allometry.csv`, `sub500_edge_sigma.csv` | Release adjustment (age, sex and release indicators), ten unadjusted release omissions, pooled inverse age-density weights, descriptive channel-count comparisons, age–edge VIF and five observed-clustering slopes. Tables S13b and S19–S22. |
| `density` | `subjects_features_primary.csv`, `tae_lobe_allometry_primary.csv`, `lobe_features_globalthresh_checkpoint.pkl` | `lobe_gt_vs_primary.csv` (S17) |
| `clinical` | `subjects_features_primary.csv` with sex, age and the four outcome columns | Local aggregate Pearson, rank sensitivity and ROC tables (`clinical_planned.csv`, `clinical_exploratory.csv`, `clinical_roc.csv`) |

### Data contracts

- The full and primary feature files have unique `participant_id`, positive `age` in years and `band__metric` columns for delta, theta, alpha, beta and gamma crossed with `global_efficiency`, `local_efficiency`, `modularity` and `small_worldness`. Sex is F/M. Clinical outcomes are `p_factor`, `attention`, `internalizing` and `externalizing`. The release file maps participant keys to `release`. The audit uses participant keys, age, release and boolean `in_paper_sample`. Preserve the original row order for seeded sampling, bootstrapping and cross-validation.
- Each lobe checkpoint contains a dictionary (optionally under `results`) mapping participant keys to dictionaries keyed by `(band, lobe, metric)`. Lobes are frontal, central, temporal, parietal and occipital. The default file is density-capped. The `globalthresh` file uses direct extraction. Only positive finite values are eligible. Missing cells stay missing.
- The primary summary needs `band, metric, n, alpha, alpha_lo, alpha_hi, k, r2, q_fdr`. Diagnostics need `band, metric, resid_kurtosis`. The lobe summary needs `band, metric, lobe, n, alpha, q_fdr`. These are legacy inputs checked against refitted slopes.
- The stratified sample file contains participant keys and ages. The runner reconstructs its membership from age group, sex and release (seed 20251201). The 499-person edge file uses one row per participant and band with `mean_abs_r_retained`, `mean_abs_r_all` and `band__metric_100` values. The matched CSD file has 488 people × 5 rows, one per band. Only the corresponding `band__metric` columns have values in each row. The CSD comparison uses `alpha_sensor488` and `q_sensor488`. The full-primary sensor columns refer to a different comparison.

## Methods and changes from historical scripts

1. The global slopes use log index versus log age. For model comparison, the natural cubic spline uses Patsy `cr(x_logage, df=4)` with ordinary least squares. Five shuffled folds use seed 42. AIC and BIC are compared only within outcome scale. The `gam` label denotes this fixed spline basis.
2. The revised regional analysis uses five intercepts and five slopes. The covariance clusters on participants, with factor G/(G−1) × (5G−1)/(5G−10) for G complete participants. A Wald F(4, G−1) test and two-sided t(G−1) contrasts use the same covariance. The two sample definitions have independent adjustment families of 10 and 100 tests. `audit_word_v3.py` independently reconstructs slopes and covariance using exact participant deletions. S18 uses a separate shared-eligibility intersection per cell.
3. S8 uses 2,000 pairs bootstrap draws, seed 20251201. In S9 each of ten single deletions is compared with the actual 1,967-person slope. Joint deletion recovers the primary fit. This corrects an earlier reference-column error. No identity or person-specific deletion series is published. S10 uses a logistic model for QC pass and inverse-probability weighted regression. Model-based WLS standard errors use n−2 residual degrees of freedom, conditional on the fitted weights. S11 tests the age coefficient with sex included.
4. The clinical script fits the original residual Pearson associations and a rank-transformed sensitivity analysis, each controlling for age and sex. Partial-correlation tests use n−4 degrees of freedom. BH families are 20 and 80 for each method. The ROC cutoff is the fixed externalizing score >1.0. Stratified bootstrap intervals use 2,000 draws with seed 20261208. These updates supersede labels and approximate intervals in the historical clinical code.

## Recreate the revised figures locally

Install Matplotlib 3.10.6 in the feature-level environment. Run `python revision/figures.py --tables /path/to/private/results/tables --out /path/to/local/figures`. The additional inputs are `age_band_summary_primary.csv`, `iad_primary.csv` and `roc_primary.csv`. The script reads the full-precision published primary slopes and regional estimates, checks the four plotted slopes and the five ROC areas, and draws all 1,957 positive observations in each panel of Fig. 2. Keep the individual-level plots in the manuscript workflow.

The age-density model uses one Gaussian KDE across all 1,967 QC-passed participants. Age-stratified resampling uses 1,000 draws with seed 42. Channel-count correlations summarize 50 dependent coefficient estimates across five montage sizes. The observed-clustering check is exploratory with BH across five bands. The historical feature export lacks observed path length and the two mean null components needed to decompose the small-worldness slope.

## What is needed upstream

Set the data root in [config.yaml](code/config/config.yaml) to folders named `HBN-Release1-ds005505` through release 10 using the accessions in the [README](README.md). Restrict discovery to those releases. The original [pipeline](code/src/pipeline.py) reads BIDS `participants.tsv` files. `cd code` followed by `python run_all.py --smoke` is a legacy input and processing check on a small subset. It is not the statistical reproduction command. Some older scripts use workstation-specific paths and earlier sample definitions.

The historical graph code averages inverse distances over reachable pairs, omits unusable neighborhoods and uses degree-preserving swaps. Node strengths are not constrained. NetworkX rewiring is not fully seeded in the historical implementation, and swap failures can shorten the null ensemble. Recreating the exact cached features from EEG is not guaranteed. Workstation exports for the audit, CSD, direct-extraction graphs and 100-null calculations are not bundled, and the original generation scripts for some of these exports are unavailable here. Recomputing from those private features and verifying the public aggregates are distinct tasks. No patient or participant data are needed for the latter.
