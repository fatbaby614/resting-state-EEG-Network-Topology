# Reproducing the Neuroinformatics revision

The study starts with 2,471 in-window recordings with audit information. Of these, 1,967 passed processing and 504 did not. Removing ten recordings with a global metric below 10⁻¹² defines the primary cohort of 1,957. The QC comparison in S5b precedes this last exclusion.

## Public checks

Run `python revision/verify.py` from the checkout root. It checks the 27 aggregate CSVs under [results/revision](results/revision/), including the family sizes and BH adjustments of the clustered tests. The audit files include the original p values, an independent check (`check`), and the participant jackknife (`jack` and `jack_q`). The check does not reassess raw signal quality or regenerate features.

Run `python revision/v36/verify_v36.py` to check the four additional summaries. Run `python revision/v37/verify_v37.py` to check 17 further files. The three checks cover all 48 nonclinical CSVs. For the latest analyses see [the paired reanalysis](#reproduce-the-v37-paired-reanalysis).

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

Use the outputs for Figs. 2–6. The script’s historical S1 output is superseded. The submitted Fig. S1 uses a separate schematic with editable labels in the Word source. The optional `--legacy-fig1` switch generates an older age-group bar chart. The current Fig. 1 is a separate schematic. Generate the new aggregate plot with `python revision/v36/plot_s2.py --out /path/to/figures`.

Install Matplotlib 3.10.6 in the feature-level environment. Run `python revision/figures.py --tables /path/to/private/results/tables --out /path/to/local/figures`. In addition to `subjects_features_primary.csv`, supply `iad_primary.csv`, `roc_primary.csv`, and `tae_density_sweep_primary.csv` (Table 2, 20 rows with band, metric, density as a fraction, alpha, alpha_lo, alpha_hi and q_fdr). The optional historical plot also needs `age_band_summary_primary.csv`. Fig. 6 reads the 50 slopes and adjusted probabilities in `results/revision/lobe_summary.csv`. Both temporal polygons display the same pooled estimate. The script reads the full-precision published primary slopes and regional estimates, checks the four plotted slopes and the five ROC areas, and draws all 1,957 positive observations in each panel of Fig. 2. Keep the individual-level plots in the manuscript workflow.

The age-density model uses one Gaussian KDE across all 1,967 QC-passed participants. Age-stratified resampling uses 1,000 draws with seed 42. Channel-count correlations summarize 50 dependent coefficient estimates across five montage sizes. The observed-clustering check is exploratory with BH across five bands. The historical feature export lacks observed path length and the two mean null components needed to decompose the small-worldness slope.

## Reproduce the V3.6 extensions

V3.6 uses the same primary sample and original 27 tables. [Four additional nonclinical files](results/v36/) report paired diagonal loading, graph diagnostics, selection weighting and prediction retransformation. `python revision/v36/verify_v36.py` checks these four summaries without individual records. Run both verification commands from the repository root.

### Private inputs and commands

Use the feature environment above with `python -m pip install -r revision/v36/requirements.txt`. For these scripts the private project has a `results/tables` subdirectory holding the authorized feature tables. Specify a separate directory for the ten releases, preserving the names used in the audit. Use a new private results folder for a new run. The optional variable `HBN36_OUT` overrides the default below and must stay under the private project's results folder.

```powershell
$env:HBN36_ROOT = 'X:/private/study'
$env:HBN36_EEG = 'X:/private/releases'
python revision/v36/retransformation.py
python revision/v36/qc_extension.py
python revision/v36/revision36_covariances.py --jobs 4
python revision/v36/revision36_graphs.py --jobs 4 --once
python revision/v36/regularization.py
python revision/v36/verify_v36.py --compare "$env:HBN36_ROOT/results/v36_rerun"
```

Use shell environment exports on Linux or macOS. Start with one or two workers on low-memory machines. The EEG steps need local disk space for approximately 1 GB of private pooled covariance matrices, plus the recordings. Run them in the order shown. A repeated command reuses existing per-record checkpoints. Never reuse those checkpoints after changing the inputs, their row order, code or settings.

| Stage | Required authorized inputs | Outputs |
|---|---|---|
| Prediction | `subjects_features_primary.csv` in its original row order | `retransformation.csv`, S25 |
| Selection | `eyes_closed_audit.csv`, full and primary subject features, and each release's `participants.tsv` | `selection_sex.csv`, S24. S23 comparisons stay private. |
| EEG | `subsample500.csv` in the original order, audit, primary features and resting EEG files in the ten release folders | `diagonal_sensitivity.csv` and `diagonal_edges.csv`, S26–S27 |

For the release listed on each row, the raw relative path is `<release>/<participant_id>/eeg/<participant_id>_task-RestingState_eeg.set` with any referenced data file alongside it. The stored stratified draw uses the same rows as the subsample stage above. These scripts require the authorized audit and study extracts. They cannot derive the original cohort from a public download alone.

**Keep the entire rerun directory private.** In particular, `local_only` contains participant-level arrays, ordered graph checkpoints and QC phenotype comparisons. Never commit it. The four specified CSVs are the only published outputs of these extensions. The clinical result tables, including the CBCL comparison by QC status, are supplied in Online Resource 1 only.

### Analysis details

- **S23–S24.** Match the audit to participant files on release and participant ID and verify ages and all retained phenotypes against the full feature table. Compare available scores with Welch tests and correct the four p values together. Add sex to the inclusion model with log age and release. Fit weighted regressions in the primary sample with model-based uncertainty conditional on the weights.
- **S25.** Use the original shuffled five folds (seed 42). For each log-response model compute the mean of the exponentiated residuals from each training fold. Multiply that fold's back-transformed held-out predictions by this factor and calculate pooled original-scale RMSE. Keep the two original-scale models unchanged.
- **S26.** Reconstruct the 500 stratified recordings using the same windows, Ledoit–Wolf covariance, log-Euclidean pooling and 20% graph density. Compare 10⁻¹⁰, 10⁻¹¹ and zero V² added to each covariance diagonal before pooling. The zero setting retains Ledoit–Wolf shrinkage. The floor of 10⁻¹² V² for converting pooled covariance to correlations is unchanged, as is the separate cohort exclusion rule on global graph indices. The implementation reuses symmetric eigendecompositions. If subtracting the legacy shift loses positive definiteness, it directly estimates the unshifted matrices from the window data.
- **Paired inference.** Regress each participant's alternative-minus-baseline log index on log age with an intercept. A two-sided t test with HC3 standard errors and n − 2 degrees of freedom assesses each shift. Adjust all 40 p values together by Benjamini–Hochberg. Each test compares slopes using participants with positive, finite values at all three settings in that cell. One participant had no usable rewired graphs under omission in all five bands. Thus the matched sample is 499 for small-worldness and 500 for each other index. The lower_q and omit_q columns refer to changes in slope. The common-sample check repeats the same 40 tests in the 499 participants with all indices available and corrects them as a separate family. All 40 decisions agree. The same 499 remain if the study's numerical rule is applied across all three settings. Under omission one participant had both efficiencies below 10⁻¹² in every band and no usable null graphs. S26 keeps all positive finite values per index. Table S26b uses the same 499 participants for every estimate. The CSV includes the three common-sample slopes (base_common, lower_common and omit_common), uncertainties and adjusted tests. Reducing the term changes 3 signs in S26 and 2 in S26b. Omitting it changes 12 and 17 signs, respectively. The counts of paired differences passing BH are 10 and 12 in both analyses. A sign change alone does not establish a statistically significant difference or a nonzero slope at either setting. The agreement diagnostic counts values matching the archived feature at relative tolerance 10⁻⁵. Baseline in S26 uses the rematched sample and new reproducible random streams. The archived comparison in the CSV uses the same participants.
- **S27.** Each condition targets 20 degree-preserving null graphs. Restart the same random stream for the three settings of each participant-band pair, using 20261216 + 5 × zero-based sample row + band position (delta through gamma, 0–4). Different input graphs can yield different swaps. The network routine retains weights on unchanged edges, and new edges default to unit weight. Weighted clustering is evaluated algebraically using cube-root normalized weights. The historical full-cohort nulls were unseeded. Reruns on other platforms may differ due to numerical or graph-library behavior.

## Reproduce the V3.7 paired reanalysis

Read the [revision-stage analysis plan](revision/v37/analysis_plan.md) and the [aggregate tables](results/v37/). The 500 recordings underlying S26–S27 are included in the target cohort. We reprocessed all recordings from the EEG files and kept the original primary analyses in Tables 1–3. This rerun retains Ledoit–Wolf shrinkage in all settings. The extra term is added to each window diagonal before log-Euclidean pooling. B is 100 µV², L is 10 µV² and O is 0 µV². Each setting retains the 1 µV² variance floor at correlation conversion. S32c changes that floor in a separate diagnostic.

### Aggregate checks and figure

Run `python revision/v37/verify_v37.py` without participant data. It verifies counts, test families, contrasts, slope decompositions, sample labels and cross-table agreement. With the plotting dependencies installed, run `python revision/v37/plot_s3.py --out /path/to/figures` for Fig. S3. The script reads the public `slopes.csv`. The pointwise intervals in Fig. S3 are for slopes. Tests of the differences use `contrasts.csv`.

### Inputs and execution

Use CPython 3.13.9 and [the pinned dependencies](revision/v37/requirements.txt) in a new environment. Run without `-O` from the repository root. Set the following paths in your environment.

* `HBN37_ROOT` points to a **private project directory outside the checkout**. In its `results/tables` folder supply `subjects_features_primary.csv` (1,957 rows, original row order for cross-validation), `subjects_features_full.csv` (1,967 rows), `subsample500.csv` (original pilot order) and `eyes_closed_audit.csv` (participant-to-release mapping). The feature files require participant_id, age and sex. The primary file also supplies the archived 20 band__metric columns. The pilot needs participant_id, age and release. See the earlier input descriptions. Public EEG alone cannot reconstruct these exact study extracts.
* `HBN37_EEG` points to the ten release folders' parent. Recordings use `<release>/<participant_id>/eeg/<participant_id>_task-RestingState_eeg.set` with any companion files.
* `HBN37_OUT` defaults to `results/v37_rerun` under the private root. Choose a fresh directory within that root’s results folder and outside the tables folder. Do not share checkpoints or individual results. The optional clinical step requires appropriate access to the four score columns in the primary feature file.

Example in PowerShell, replacing the two input paths with local directories:

```powershell
$env:HBN37_ROOT = "X:/private-project"
$env:HBN37_EEG = "X:/private-eeg"
$env:HBN37_OUT = Join-Path $env:HBN37_ROOT "results/v37_rerun"
python -m pip install -r revision/v37/requirements.txt
python -B revision/v37/covariances.py --jobs 12
python -B revision/v37/graphs.py --jobs 4
python -B revision/v37/validate_null.py --number 12
python -B revision/v37/paired.py
python -B revision/v37/regional_overlap.py --trusted-local-checkpoint
python -B revision/v37/verify_v37.py --compare "$env:HBN37_OUT/nonclinical"
```

The overlap audit (S35b) additionally requires the **trusted local** `lobe_features_checkpoint.pkl` from S7. Only load a pickle you trust. This step was added after discovering that eligibility differed between the historical archive and the new processing. It compares regional efficiency values, counts missing small-worldness entries and tests all seven specifications on the same eligible participants per band. The joint sample can differ by band. The separate family contains 35 equality tests. Without the trusted archive, the first 16 summaries can still be generated with `paired.py`. The comparison command expects all 17.

Check each exit status before proceeding. Lower the worker counts to reduce memory use. To process available covariances while the first stage is running, use `graphs.py --jobs 4 --follow` in a second terminal with the same environment. After an interruption restart the corresponding commands with unchanged inputs. The resume key uses row identity, release, .set size and modification time, and code/configuration digests. It is not a checksum of all source bytes. Use a new output folder for any input, software or companion file changes.

For S38–S39 add `--include-clinical` to the paired command. This reads p_factor, attention, internalizing and externalizing and writes three local summaries under `private_summary/`. The age residuals are recomputed on the common EEG sample before matching to outcomes. Only aggregate results in Online Resource 1 are intended for clinical reporting. No clinical tables, individual records or raw recordings are distributed here.

The first 500 seed positions follow the pilot order. Remaining primary and QC-only positions follow identifier order within each pool. Graphs use 20261216 + 5i + j for participant position i and band position j, both zero based. For regional networks the seed is 20261218 + 25i + 5j + g, where g indexes frontal, central, temporal, parietal and occipital. The two additional weight assignments use NumPy generators seeded with [20261217, i, j, 0] or [20261217, i, j, 1]. The target is 20 random graphs. The validation script compares swap outcomes and component calculations with NetworkX and checks early stopping. Library and floating-point changes can affect edge ordering and community assignment. The comparison command checks text and ordering and allows numerical tolerances of 10⁻⁷ relative or 10⁻¹⁰ absolute.

### Reading the 17 new public tables

| Files under `results/v37/` (CSV) | Content |
|---|---|
| baseline_replay, eligibility, diagnostics | Historical feature comparison, joint inclusion, edge scale, overlap, variance floors and null ensembles (S28) |
| slopes, contrasts | 20 slopes per setting and 40 paired changes per analysis, including positive values by index, the pilot, its complement, the QC pool, sex and release adjustment, and ages below 17 (Table 4, S29–S31) |
| paired_resampling, omit_release | Bootstrap limits, single-person influence and ten release exclusions (S31) |
| density_crossed, variance_floor | Weighted and binary efficiency with two path conventions, plus denominator-floor sensitivity (S32) |
| null_components, null_weights, null_loading | Observed and reference clustering and path length, change of weight rule or of added term (S33–S34) |
| regional_omnibus, regional_paired, regional_density | Clustered equality tests, paired changes and realized density. `independent` selects edges within the unthresholded regional matrix. Missing tests retain their place in BH families (S35–S37) |
| regional_overlap | Post hoc archive check and common eligibility across the original and six recomputed regional small-worldness estimates (S35b). Counts refer to participants. Missing/recovered cell counts and maximum errors are band totals repeated for the seven fits. |
| cv_comparison | Identical five-fold splits for the 20 outcomes under each setting. `ordinary` uses direct exponentiation, `sensitivity` uses training-only retransformation and `logscale` applies to the three log models (S40) |

The strict common analysis requires all 60 global indices to be finite and at least 10⁻¹². The positive-per-index comparison includes positive values below that threshold. See the plan and supplement for separate BH families. The p and q columns for an added-term comparison test a within-participant change in slope. A significant change alone gives no evidence that the new slope differs from zero.

## What is needed upstream

Set the data root in [config.yaml](code/config/config.yaml) to folders named `HBN-Release1-ds005505` through release 10 using the accessions in the [README](README.md). Restrict discovery to those releases. The original [pipeline](code/src/pipeline.py) reads BIDS `participants.tsv` files. `cd code` followed by `python run_all.py --smoke` is a legacy input and processing check on a small subset. It is not the statistical reproduction command. Some older scripts use workstation-specific paths and earlier sample definitions.

The historical graph code averages inverse distances over reachable pairs, omits unusable neighborhoods and uses degree-preserving swaps. Node strengths are not constrained. NetworkX rewiring is not fully seeded in the historical implementation, and swap failures can shorten the null ensemble. Recreating the exact cached features from EEG is not guaranteed. Workstation exports for the audit, CSD, direct-extraction graphs and 100-null calculations are not bundled, and the original generation scripts for some of these exports are unavailable here. Recomputing from those private features and verifying the public aggregates are distinct tasks. No patient or participant data are needed for the latter.
