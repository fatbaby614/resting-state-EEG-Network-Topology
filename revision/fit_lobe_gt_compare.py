# Fit all 50 lobe-level models on the global-threshold (plain-extraction) features
# and compare with the primary (density-capped) fits.
# Input: results/tables/lobe_features_globalthresh_checkpoint.pkl fetched from the
# workstation after run_lobe_globalthresh.py finishes (same structure as the
# primary lobe_features_checkpoint.pkl: {"results": {pid: {(band,lobe,metric): val}}}).
import pickle


import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, linregress

from paths import INPUT as TAB, OUTPUT

GT_PKL = TAB / "lobe_features_globalthresh_checkpoint.pkl"

prim_ids = pd.read_csv(TAB / "subjects_features_primary.csv")
ids_p = set(prim_ids["participant_id"])
age_map = prim_ids.set_index("participant_id")["age"]
print("primary n:", len(ids_p))

with open(GT_PKL, "rb") as f:
    ckpt = pickle.load(f)
if isinstance(ckpt, dict) and isinstance(ckpt.get("results"), dict):
    ckpt = ckpt["results"]
print("GT subjects:", len(ckpt))

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
LOBES = ["frontal", "central", "parietal", "temporal", "occipital"]
METRICS = {
    "global_efficiency": "global_efficiency",
    "small_worldness": "small_worldness",
}

rows = []
for pid, d in ckpt.items():
    if pid not in ids_p:
        continue
    age = age_map[pid]
    if not np.isfinite(age) or age <= 0:
        continue
    la = np.log(age)
    for metric, mkey in METRICS.items():
        for band in BANDS:
            for lobe in LOBES:
                v = d.get((band, lobe, metric))
                if v is None or not np.isfinite(v) or v <= 0:
                    continue
                rows.append((band, lobe, mkey, la, np.log(v)))

long = pd.DataFrame(rows, columns=["band", "lobe", "metric_key", "log_age", "log_val"])
print("long rows:", len(long))

fits = []
for (band, lobe, metric), g in long.groupby(["band", "lobe", "metric_key"]):
    r = linregress(g["log_age"], g["log_val"])
    fits.append(
        dict(
            band=band,
            lobe=lobe,
            metric_key=metric,
            n=len(g),
            alpha_gt=r.slope,
            slope_se=r.stderr,
            p=r.pvalue,
            r2=r.rvalue**2,
        )
    )
res = pd.DataFrame(fits)
print("fits:", len(res))

# BH-FDR within the family of 50
res["q_gt"] = false_discovery_control(res["p"], method="bh")

# primary published fits
pub = pd.read_csv(TAB / "tae_lobe_allometry_primary.csv")
print("pub metric values:", sorted(pub["metric"].unique()))
pub["metric_key"] = pub["metric"]  # values already global_efficiency / small_worldness

cmp = res.merge(
    pub.rename(columns={"alpha": "alpha_prim", "q_fdr": "q_prim", "n": "n_prim"})[
        ["band", "lobe", "metric_key", "alpha_prim", "q_prim", "n_prim"]
    ],
    on=["band", "lobe", "metric_key"],
    how="left",
)
if cmp["alpha_prim"].isna().any():
    print(
        "WARNING: unmatched cells:",
        cmp[cmp["alpha_prim"].isna()][["band", "lobe", "metric_key"]].to_dict(
            "records"
        ),
    )
assert len(cmp) == 50 and cmp.alpha_prim.notna().all()
cmp["delta_alpha"] = cmp["alpha_gt"] - cmp["alpha_prim"]
cmp["same_sign"] = np.sign(cmp["alpha_gt"]) == np.sign(cmp["alpha_prim"])

cmp.to_csv(OUTPUT / "lobe_gt_vs_primary.csv", index=False)

print("\n=== SUMMARY (n cells =", len(cmp), ") ===")
print("sign agreement:", int(cmp["same_sign"].sum()), "/", len(cmp))
print("median |delta alpha|:", float(cmp["delta_alpha"].abs().median()))
print("max  |delta alpha|:", float(cmp["delta_alpha"].abs().max()))
print(
    "q<0.05: plain-extraction",
    int((cmp["q_gt"] < 0.05).sum()),
    "| primary",
    int((cmp["q_prim"] < 0.05).sum()),
)
print("GT negative-exponent cells:", int((cmp["alpha_gt"] < 0).sum()))

# regional gradient preservation: per band x metric, frontal vs posterior lobes
for (band, metric), g in cmp.groupby(["band", "metric_key"]):
    idx = g.set_index("lobe")["alpha_gt"]
    idx_p = g.set_index("lobe")["alpha_prim"]
    print(
        f"{band:6s} {metric:17s} "
        f"GT frontal/parietal {idx.get('frontal', np.nan):+.3f}/{idx.get('parietal', np.nan):+.3f} "
        f"| prim {idx_p.get('frontal', np.nan):+.3f}/{idx_p.get('parietal', np.nan):+.3f}"
    )

print(
    cmp.sort_values("delta_alpha", key=lambda s: s.abs(), ascending=False)[
        [
            "band",
            "lobe",
            "metric_key",
            "n",
            "alpha_gt",
            "q_gt",
            "alpha_prim",
            "q_prim",
            "delta_alpha",
            "same_sign",
        ]
    ]
    .head(12)
    .to_string(index=False)
)
