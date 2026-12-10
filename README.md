# Developmental scaling of resting-state EEG sensor networks

Analysis repository for *Allometric scaling of resting-state EEG sensor-level network topology across childhood and adolescence: a descriptive power-law analysis* (Neuroinformatics revision). The manuscript describes cross-sectional age associations in Healthy Brain Network (HBN) recordings. This repository does not claim publication or acceptance.

**Start with [the reproduction guide](REPRODUCIBILITY.md).** The current [revision scripts](revision/) and [aggregate results](results/revision/) supersede the historical regional tests in `code/run_a3_lobe_interaction.py` and `code/run_revision_0922.py`. The latter used ordinary omnibus tests without participant clustering. The earlier README's count of four significant interactions referred to that analysis.

## Check the reported numbers without HBN data

From the repository root, run the following with Python 3.10 or later. This check uses only the standard library.

```sh
python revision/verify.py
```

The check reads the group-level CSV files, verifies correction families, compares the clustered and jackknife decisions, and recomputes agreement between graph constructions. It cannot fit individual-level models from summaries. See [private-input reruns](REPRODUCIBILITY.md#rerun-with-authorized-inputs) for the full feature-level commands.

The revision includes 27 aggregate CSV files. The ancillary stage reproduces the release and age-distribution checks, the descriptive channel-count comparison, the edge-weight diagnostic and the observed clustering slopes. The six new aggregate files correspond to Tables S13b and S19–S22 and the individual release omissions. The clinical tables are available in Online Resource 1. Source for Figures 1–3, 5 and S1 is in [revision/figures.py](revision/figures.py).

## Results and interpretation

| Analysis | Primary sample | QC-passed sample before numerical exclusions |
|---|---:|---:|
| Participants | 1,957 | 1,967 |
| Global age slopes passing BH correction | 15/20 | 13/20 |
| Regional omnibus tests passing BH correction | 9/10 | 5/10 |
| Pairwise slope contrasts passing BH correction | 46/100 | 11/100 |

- Nineteen primary slopes were negative. Delta small-worldness had the steepest slope (−0.878). Raw-scale cross-validation selected a linear fit in 11 cells and a quadratic fit in nine. The exponent is a compact summary of the age association.
- Efficiency showed regional heterogeneity in all five bands under both sample definitions. Four small-worldness interactions passed correction only in the primary sample. Each interaction uses participants with usable values in all five lobes for that band and index. Separate BH families cover 10 omnibus and 100 pairwise tests per sample. A participant jackknife gave the same decisions.
- For 488 matched participants, 14 slopes changed sign after a surface Laplacian transform. The five modularity slopes remained negative and beta small-worldness remained positive. Changing the spatial transform does not identify a single underlying mechanism.
- The primary graph construction caps within-lobe density at approximately 20%. Both variants start from globally thresholded networks. Across 50 matched comparisons, 46 signs agreed and the correlation was 0.961. Residual density differences and selective eligibility remain possible.

## Access and scope

The pipeline reads the HBN-EEG releases on [OpenNeuro](https://openneuro.org/datasets/ds005505) and their BIDS participant metadata. The [release directory](https://github.com/OpenNeuroDatasets/ds005515#other-hbn-eeg-datasets) and [example metadata dictionary](https://github.com/OpenNeuroDatasets/ds005505/blob/main/participants.json) describe those inputs. The study uses ds005505 through ds005512, ds005514 and ds005515. It excludes Release 11 and the separate non-commercial collection. Consult the [HBN phenotypic access instructions](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/Phenotypic.html) for additional restricted phenotypes.

This repository distributes source code and selected aggregate statistical results. Raw recordings, participant identifiers, individual feature matrices, checkpoints, clinical scores and individual residuals are excluded. Clinical analysis code is included. Consult the manuscript's Online Resource 1 for the clinical tables. Some workstation feature-generation steps are unavailable here, as detailed in the guide.

## Code and attribution

- [Revision analyses](revision/) include the final statistical reruns, input checks and sensitivity analyses.
- [Original EEG pipeline](code/) includes the study configuration, graph metrics and earlier analysis scripts. See the guide before attempting to rerun historical code.
- Cite the [original HBN resource](https://doi.org/10.1038/sdata.2017.181) and [HBN-EEG release description](https://doi.org/10.1101/2024.10.03.615261) and follow each release's citation and use conditions. Record the Git commit used for any rerun.

The [MIT license](LICENSE) applies to the code. The source datasets remain governed by their own terms.
