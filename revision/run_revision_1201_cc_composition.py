# -*- coding: utf-8 -*-
"""1201 修订 E5a：σ 交互 complete-case 子样本构成（r1-MC5a）。
复现 run_revision_0922.py 的交互样本定义（primary + value>0 + 5 lobe 齐全），
比较 complete-case 与其余 primary 被试的 age / sex / release。

输出 results/tables/robust_cc_composition.csv
"""

import pickle
import numpy as np
import pandas as pd

from paths import INPUT as TAB, OUTPUT

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

prim = pd.read_csv(
    TAB / "subjects_features_primary.csv", usecols=["participant_id", "age", "sex"]
)
prim["participant_id"] = prim["participant_id"].astype(str)
prim["sex"] = prim["sex"].astype(str).str.upper()

with open(TAB / "lobe_features_checkpoint.pkl", "rb") as f:
    ckpt = pickle.load(f)
if isinstance(ckpt, dict) and isinstance(ckpt.get("results"), dict):
    ckpt = ckpt["results"]

ids_p = set(prim["participant_id"])
age_map = prim.set_index("participant_id")["age"]
rec = []
for pid, d in ckpt.items():
    if pid not in ids_p:
        continue
    for (band, lobe, metric), v in d.items():
        rec.append((pid, band, metric, lobe, v))
long_df = pd.DataFrame(
    rec, columns=["participant_id", "band", "metric", "lobe", "value"]
)
long_df["age"] = long_df["participant_id"].map(age_map)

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
    assert len(cc) + len(rest) == len(prim)
    for grp, d in (("complete_case", cc), ("remainder", rest)):
        rel = pd.read_csv(
            TAB / "subjects_features_with_release.csv",
            usecols=["participant_id", "release"],
        )
        rel["participant_id"] = rel["participant_id"].astype(str)
        m = d.merge(rel, on="participant_id", how="left")
        vc = m["release"].value_counts().sort_index()
        rows.append(
            {
                "band": band,
                "group": grp,
                "n": len(d),
                "age_mean": round(float(d["age"].mean()), 2),
                "age_sd": round(float(d["age"].std()), 2),
                "age_min": round(float(d["age"].min()), 2),
                "age_max": round(float(d["age"].max()), 2),
                "pct_female": round(100.0 * (d["sex"] == "F").mean(), 1),
                "release_counts": ";".join(f"{k}:{v}" for k, v in vc.items()),
            }
        )
    print(
        f"[{band}] complete-case n={len(cc)} (S7 期望见表) "
        f"vs remainder n={len(rest)}; "
        f"age {cc['age'].mean():.2f} vs {rest['age'].mean():.2f}; "
        f"F% {100 * (cc['sex'] == 'F').mean():.1f} vs "
        f"{100 * (rest['sex'] == 'F').mean():.1f}"
    )

out = pd.DataFrame(rows)
out.to_csv(OUTPUT / "robust_cc_composition.csv", index=False)
print("\n[saved] robust_cc_composition.csv")
