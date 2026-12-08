# -*- coding: utf-8 -*-
"""E5a 补充：complete-case vs remainder 的组间检验（age t 检验、sex 卡方、release 卡方）。
输出追加到 results/tables/robust_cc_tests.csv
"""

import pickle
import numpy as np
import pandas as pd
from scipy import stats

from paths import INPUT as TAB, OUTPUT

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

prim = pd.read_csv(
    TAB / "subjects_features_primary.csv", usecols=["participant_id", "age", "sex"]
)
prim["participant_id"] = prim["participant_id"].astype(str)
prim["sex"] = prim["sex"].astype(str).str.upper()
rel = pd.read_csv(
    TAB / "subjects_features_with_release.csv", usecols=["participant_id", "release"]
)
rel["participant_id"] = rel["participant_id"].astype(str)
prim = prim.merge(rel, on="participant_id", how="left")

with open(TAB / "lobe_features_checkpoint.pkl", "rb") as f:
    ckpt = pickle.load(f)
if isinstance(ckpt, dict) and isinstance(ckpt.get("results"), dict):
    ckpt = ckpt["results"]

ids_p = set(prim["participant_id"])
rec = []
for pid, d in ckpt.items():
    if pid not in ids_p:
        continue
    for (band, lobe, metric), v in d.items():
        rec.append((pid, band, metric, lobe, v))
long_df = pd.DataFrame(
    rec, columns=["participant_id", "band", "metric", "lobe", "value"]
)

rows = []
for band in BANDS:
    g = long_df[
        (long_df["band"] == band)
        & (long_df["metric"] == "small_worldness")
        & (long_df["value"] > 0)
        & np.isfinite(long_df["value"])
    ]
    cnt = g.groupby("participant_id")["lobe"].nunique()
    keep = set(cnt[cnt == 5].index)
    cc = prim[prim["participant_id"].isin(keep)]
    rest = prim[~prim["participant_id"].isin(keep)]

    t, p_age = stats.ttest_ind(cc["age"], rest["age"], equal_var=False)
    # sex 2x2
    a = pd.crosstab(cc["sex"], columns="x").reindex(["F", "M"]).fillna(0)
    b = pd.crosstab(rest["sex"], columns="x").reindex(["F", "M"]).fillna(0)
    tbl_sex = np.array([a["x"].tolist(), b["x"].tolist()])
    chi2_s, p_sex, _, _ = stats.chi2_contingency(tbl_sex)
    # release 分布
    vc1 = cc["release"].value_counts().sort_index()
    vc2 = rest["release"].value_counts().sort_index()
    all_rel = sorted(set(vc1.index) | set(vc2.index))
    tbl_rel = np.array(
        [[vc1.get(r, 0) for r in all_rel], [vc2.get(r, 0) for r in all_rel]]
    )
    chi2_r, p_rel, _, _ = stats.chi2_contingency(tbl_rel)
    rows.append(
        {
            "band": band,
            "n_cc": len(cc),
            "n_rest": len(rest),
            "age_cc": round(float(cc["age"].mean()), 2),
            "age_rest": round(float(rest["age"].mean()), 2),
            "age_t": round(float(t), 2),
            "age_p": float(f"{p_age:.3g}"),
            "female_pct_cc": round(100 * (cc["sex"] == "F").mean(), 1),
            "female_pct_rest": round(100 * (rest["sex"] == "F").mean(), 1),
            "sex_chi2": round(float(chi2_s), 1),
            "sex_p": float(f"{p_sex:.3g}"),
            "release_chi2": round(float(chi2_r), 1),
            "release_p": float(f"{p_rel:.3g}"),
        }
    )
    print(f"[{band}] age p={p_age:.3g} | sex p={p_sex:.3g} | release p={p_rel:.3g}")

out = pd.DataFrame(rows)
out.to_csv(OUTPUT / "robust_cc_tests.csv", index=False)
print("\n[saved] robust_cc_tests.csv")
