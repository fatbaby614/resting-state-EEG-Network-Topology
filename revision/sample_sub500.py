# -*- coding: utf-8 -*-
"""从主样本 1957 例分层抽样 n=500（age_group × sex × release）。
核对工作站 E4/E5 的原始抽样，不导出被试信息。"""

import numpy as np
import pandas as pd

from paths import INPUT as TAB

RNG = np.random.default_rng(20251201)
N = 500

sf = pd.read_csv(
    TAB / "subjects_features_primary.csv", usecols=["participant_id", "age", "sex"]
)
sr = pd.read_csv(
    TAB / "subjects_features_with_release.csv", usecols=["participant_id", "release"]
)
df = sf.merge(sr, on="participant_id", how="left")
assert df["release"].notna().all()

edges = [5, 9, 13, 17, 22]
labels = ["5-8", "9-12", "13-16", "17-21"]
df["age_group"] = pd.cut(df["age"], bins=edges, labels=labels, right=False)
df["sex"] = df["sex"].astype(str).str.upper()

# 按层大小比例分配 N
strata = df.groupby(["age_group", "sex", "release"], observed=True).size()
alloc = (strata / strata.sum() * N).astype(int)
while alloc.sum() < N:
    frac = strata / strata.sum() * N - alloc
    alloc[frac.idxmax()] += 1
while alloc.sum() > N:
    over = alloc - strata / strata.sum() * N
    alloc[over.idxmax()] -= 1

parts = []
for key, n in alloc.items():
    if n <= 0:
        continue
    g = df[
        (df["age_group"] == key[0]) & (df["sex"] == key[1]) & (df["release"] == key[2])
    ]
    parts.append(g.sample(n=min(n, len(g)), random_state=20251201))
sub = pd.concat(parts)
# 若不足 500，从剩余中按年龄均匀补齐
if len(sub) < N:
    rest = df[~df["participant_id"].isin(sub["participant_id"])]
    need = N - len(sub)
    sub = pd.concat([sub, rest.sample(n=need, random_state=20251201)])
sub = sub.sort_values(["age_group", "sex", "release"]).reset_index(drop=True)
# Never write subject identifiers. Verify the precomputed sample.
saved = pd.read_csv(TAB / "subsample500.csv")
assert len(saved) == len(sub) == 500
assert set(saved.participant_id) == set(sub.participant_id)
print("Stratified sample verified")
