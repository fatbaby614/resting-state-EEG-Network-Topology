# Developmental scaling of resting-state EEG sensor networks

Analysis repository for *Allometric scaling of resting-state EEG sensor-level network topology across childhood and adolescence: a descriptive power-law analysis* (Neuroinformatics revision). The manuscript describes cross-sectional age associations in Healthy Brain Network (HBN) recordings. This repository does not claim publication or acceptance.

**Start with [the reproduction guide](REPRODUCIBILITY.md).** The current [revision scripts](revision/) and [aggregate results](results/revision/) supersede the historical regional tests in `code/run_a3_lobe_interaction.py` and `code/run_revision_0922.py`. The latter used ordinary omnibus tests without participant clustering. The earlier README's count of four significant interactions referred to that analysis.

## Check the reported numbers without HBN data

From the repository root, run the following with Python 3.10 or later. This check uses only the standard library.

```sh
python revision/verify.py
python revision/v36/verify_v36.py
python revision/v37/verify_v37.py
```

The check reads the group-level CSV files, verifies correction families, compares the clustered and jackknife decisions, and recomputes agreement between graph constructions. It cannot fit individual-level models from summaries. See [private-input reruns](REPRODUCIBILITY.md#rerun-with-authorized-inputs) for the full feature-level commands.

V3.7 includes 48 nonclinical aggregate CSV files. The [original 27 summaries](results/revision/) cover the main fits and earlier sensitivity analyses. The [four pilot and sensitivity summaries](results/v36/) report sex-augmented selection weighting, prediction retransformation, paired changes in age slopes and the corresponding network diagnostics. See the [new scripts](revision/v36/) and [rerun instructions](REPRODUCIBILITY.md#reproduce-the-v36-extensions) for Tables S23–S27. The paired-slope CSV includes the index-specific sample in Table S26 and the common 499-person sample in Table S26b. Clinical tables, including QC comparisons of CBCL scores, are provided only in Online Resource 1.

The [17 paired summaries](results/v37/) cover the full-cohort reprocessing, matching and failure counts, HC3 slopes, within-person changes, weight and density checks, regional contrasts and prediction. See [the revision-stage plan](revision/v37/analysis_plan.md) and [the V3.7 guide](REPRODUCIBILITY.md#reproduce-the-v37-paired-reanalysis) for Tables 4 and S28–S40. Clinical and residual-agreement summaries for S38 and S39 are confined to the supplement.

[The figure script](revision/figures.py) generates Figs. 2–6 and an earlier S1 diagram. The submitted S1 is a separate schematic with three editable labels in the Word source. The optional `--legacy-fig1` flag adds the older cohort visualization. The manuscript uses a separate conceptual illustration for Fig. 1. [plot_s2.py](revision/v36/plot_s2.py) draws Fig. S2 from the public pilot contrasts. [plot_s3.py](revision/v37/plot_s3.py) draws Fig. S3 from the matched global slopes.

## Paired reanalysis of all primary recordings

We reprocessed the raw recordings of all 1,957 primary participants and the ten additional records that passed QC. All settings retained Ledoit–Wolf shrinkage. Three primary participants had an unusable value under omission. The strict comparison therefore uses 1,954 participants throughout.

- Reducing the fixed addition to the covariance diagonal from 100 to 10 µV² changed 17 of 20 age slopes. Omitting that term changed 19 of 20. Both comparisons use one BH family of 40 paired tests. The 1,455 eligible participants outside the pilot gave the same counts. These recordings belong to the same cohort.
- Under the original reference-weight rule the delta small-worldness slopes were −0.883, −0.272 and +0.079 at 100, 10 and 0 µV². At 100 µV², redistributing the original weights over the rewired edges yielded −0.047. Delta global efficiency reached +0.003 at 0 µV² (q = 0.874 for the slope against zero). A large paired change need not imply a positive age association.
- The five regional global efficiency slopes differed in 28 of 30 settings. Switching to independently selected regional edges affected relative slopes in 7 of 15 matched tests. Regional small-worldness eligibility changed from the archived analysis. A further comparison matches both archives by band (S35b). Use caution in interpreting regional rankings.

The fitted exponents summarize cross-sectional differences under specified choices of covariance and graph construction. The study does not identify a unique developmental trajectory.

## Original results and earlier checks

| Analysis | Primary sample | QC-passed sample before numerical exclusions |
|---|---:|---:|
| Participants | 1,957 | 1,967 |
| Global age slopes passing BH correction | 15/20 | 13/20 |
| Regional omnibus tests passing BH correction | 9/10 | 5/10 |
| Pairwise slope contrasts passing BH correction | 46/100 | 11/100 |

- Nineteen primary slopes were negative. Delta small-worldness had the steepest slope (−0.878). Direct exponentiation gave the lowest original-scale prediction error to a linear fit in 11 comparisons and a quadratic fit in nine. With training-fold retransformation the power law ranked first in three comparisons. The exponent is a compact summary of the age association.
- In 500 paired recordings, reducing the extra diagonal term from 10⁻¹⁰ to 10⁻¹¹ V² changed 10 age slopes at q < 0.05. Omitting the term changed 12 at this threshold and reversed the sign of 12. Seven sign reversals also passed correction for a slope difference. The two counts address distinct questions. The tests use a single family of 40 paired contrasts (500 for efficiency and modularity, 499 for small-worldness). All settings retain Ledoit–Wolf shrinkage and the same variance floor.
- Efficiency showed regional heterogeneity in all five bands under both sample definitions. Four small-worldness interactions passed correction only in the primary sample. Each interaction uses participants with usable values in all five lobes for that band and index. Separate BH families cover 10 omnibus and 100 pairwise tests per sample. A participant jackknife gave the same decisions.
- For 488 matched participants, 14 slopes changed sign after a surface Laplacian transform. The five modularity slopes remained negative and beta small-worldness remained positive. Changing the spatial transform does not identify a single underlying mechanism.
- The original primary graph construction caps within-lobe density at approximately 20%. Both earlier variants start from globally thresholded networks. Across 50 matched comparisons, 46 signs agreed and the correlation was 0.961. Residual density differences and selective eligibility remain possible.

## Access and scope

The pipeline reads the HBN-EEG releases on [OpenNeuro](https://openneuro.org/datasets/ds005505) and their BIDS participant metadata. The [release directory](https://github.com/OpenNeuroDatasets/ds005515#other-hbn-eeg-datasets) and [example metadata dictionary](https://github.com/OpenNeuroDatasets/ds005505/blob/main/participants.json) describe those inputs. The study uses ds005505 through ds005512, ds005514 and ds005515. It excludes Release 11 and the separate non-commercial collection. Consult the [HBN phenotypic access instructions](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/Phenotypic.html) for additional restricted phenotypes.

This repository distributes source code and selected aggregate statistical results. Raw recordings, participant identifiers, individual feature matrices, checkpoints, clinical scores and individual residuals are excluded. Clinical analysis code is included. Consult the manuscript's Online Resource 1 for the clinical tables. Some workstation feature-generation steps are unavailable here, as detailed in the guide.

## Code and attribution

- [Revision analyses](revision/) include the final statistical reruns, input checks and sensitivity analyses.
- [Original EEG pipeline](code/) includes the study configuration, graph metrics and earlier analysis scripts. See the guide before attempting to rerun historical code.
- Cite the [original HBN resource](https://doi.org/10.1038/sdata.2017.181) and [HBN-EEG release description](https://doi.org/10.1101/2024.10.03.615261) and follow each release's citation and use conditions. Record the Git commit used for any rerun.

The [MIT license](LICENSE) applies to the code. The source datasets remain governed by their own terms.
