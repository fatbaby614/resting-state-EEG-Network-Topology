# -*- coding: utf-8 -*-
"""Fit the 20 allometric exponents (4 metrics x 5 bands) on the CSD
(surface Laplacian) subsample runs and compare with the primary
sensor-level fits.

Inputs :
  results/sub500_csd.csv          -- wide: one row per subject x band, columns
                                     band__metric (488 subjects x 5 bands;
                                     12 null swaps failed)
  results/tables/subsample500.csv -- participant_id, age
  results/tables/tae_summary_primary.csv -- primary sensor-level alphas (n=1957)
  results/tables/subjects_features_primary.csv -- sensor-level features, used
                                     to refit the SAME 488 subjects so the
                                     CSD/sensor contrast is not confounded by
                                     sample composition
Outputs :
  <out>/csd_sub500_alphas.csv        -- CSD fits + both contrasts
  <out>/csd_sub500_sensor_matched.csv -- sensor fits on the same 488

Model matches the primary analysis:  log(index) = alpha * log(age) + log(k),
OLS slope, two-sided t test on the slope, Benjamini-Hochberg q across the 20
fits within each family.
"""

import numpy as np
import pandas as pd
from scipy import stats

from paths import INPUT as TAB, OUTPUT

CSD = TAB.parent / "sub500_csd.csv"
SUBJ = TAB / "subsample500.csv"
PRIM = TAB / "tae_summary_primary.csv"
FEAT = TAB / "subjects_features_primary.csv"
OUT = OUTPUT / "csd_sub500_alphas.csv"
OUT_M = OUTPUT / "csd_sub500_sensor_matched.csv"

METRICS = ["global_efficiency", "local_efficiency", "modularity", "small_worldness"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

csd = pd.read_csv(CSD)
assert not csd.duplicated(["participant_id", "band"]).any()
subj = pd.read_csv(SUBJ)[["participant_id", "age"]]
prim = pd.read_csv(PRIM)
feat = pd.read_csv(FEAT)

# wide -> long (only the subject's own band row carries values)
long = csd.melt(
    id_vars=["participant_id", "band"],
    value_vars=[f"{b}__{m}" for b in BANDS for m in METRICS],
    var_name="key",
    value_name="value",
)
long = long.dropna(subset=["value"])
long[["band", "metric"]] = long["key"].str.split("__", expand=True)
long = long[["participant_id", "band", "metric", "value"]].merge(
    subj, on="participant_id"
)

# sensor-level features restricted to the SAME 488 subjects
ids488 = set(csd["participant_id"])
feat_m = (
    feat[feat["participant_id"].isin(ids488)]
    .melt(
        id_vars=["participant_id", "age"],
        value_vars=[f"{b}__{m}" for b in BANDS for m in METRICS],
        var_name="key",
        value_name="value",
    )
    .dropna(subset=["value"])
)
feat_m[["band", "metric"]] = feat_m["key"].str.split("__", expand=True)


def fit_family(df):
    rows = []
    for band in BANDS:
        for metric in METRICS:
            d = df[(df.band == band) & (df.metric == metric)]
            x = np.log(d["age"].to_numpy(float))
            y = np.log(d["value"].to_numpy(float))
            n = len(d)
            slope, intercept, r, p, se = stats.linregress(x, y)
            rows.append(
                dict(
                    band=band,
                    metric=metric,
                    n=n,
                    alpha=slope,
                    slope_se=se,
                    p=p,
                    r2=r**2,
                    k=float(np.exp(intercept)),
                )
            )
    res = pd.DataFrame(rows)
    # Benjamini-Hochberg across the 20 p-values of this family
    order = np.argsort(res["p"].to_numpy())
    m = len(res)
    ranked = res["p"].to_numpy()[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.clip(ranked, 0, 1)
    res["q_fdr"] = q
    return res


assert long.groupby(["participant_id", "band", "metric"]).size().eq(1).all()
assert len(ids488) == 488 and len(long) == len(feat_m) == 488 * 20
res = fit_family(long)  # CSD, 488 subjects
res_m = fit_family(feat_m)  # sensor-level, same 488 subjects

# comparison with the primary sensor-level fits (n=1957)
res = res.merge(
    prim[["band", "metric", "alpha", "q_fdr", "n"]].rename(
        columns={"alpha": "alpha_sensor", "q_fdr": "q_sensor", "n": "n_sensor"}
    ),
    on=["band", "metric"],
    how="left",
).merge(
    res_m[["band", "metric", "alpha", "q_fdr"]].rename(
        columns={"alpha": "alpha_sensor488", "q_fdr": "q_sensor488"}
    ),
    on=["band", "metric"],
    how="left",
)
res["delta_alpha"] = res["alpha"] - res["alpha_sensor"]
res["delta_alpha488"] = res["alpha"] - res["alpha_sensor488"]
res["same_sign"] = np.sign(res["alpha"]) == np.sign(res["alpha_sensor"])
res["same_sign488"] = np.sign(res["alpha"]) == np.sign(res["alpha_sensor488"])

res.to_csv(OUT, index=False, float_format="%.6g")
res_m.to_csv(OUT_M, index=False, float_format="%.6g")

with pd.option_context("display.width", 220, "display.max_rows", 30):
    print(
        res[
            [
                "band",
                "metric",
                "n",
                "alpha",
                "q_fdr",
                "alpha_sensor488",
                "q_sensor488",
                "delta_alpha488",
                "same_sign488",
                "alpha_sensor",
                "q_sensor",
                "delta_alpha",
                "same_sign",
            ]
        ].to_string(index=False)
    )
print(
    "\nvs matched sensor-488 : same sign %d/20 ; CSD q<0.05 %d/20 ; sensor488 q<0.05 %d/20"
    % (
        res["same_sign488"].sum(),
        (res["q_fdr"] < 0.05).sum(),
        (res["q_sensor488"] < 0.05).sum(),
    )
)
print(
    "vs primary n=1957     : same sign %d/20 ; sensor q<0.05 %d/20"
    % (res["same_sign"].sum(), (res["q_sensor"] < 0.05).sum())
)
print("written:", OUT)
print("written:", OUT_M)
