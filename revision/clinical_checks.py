"""Aggregate S6 and S6b. No individual scores, case lists, or prediction thresholds are exported."""

import numpy as np
import pandas as pd
from scipy import stats
from paths import INPUT, OUTPUT

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
METRICS = ["global_efficiency", "local_efficiency", "modularity", "small_worldness"]
OUTCOMES = ["p_factor", "attention", "internalizing", "externalizing"]
df = pd.read_csv(INPUT / "subjects_features_primary.csv")
assert len(df) == df.participant_id.nunique() == 1957
assert set(df.sex) == {"M", "F"}
df["sex"] = df.sex.eq("M").astype(float)
x = np.log(df.age.to_numpy())
rng = np.random.default_rng(20261208)


def partial(frame, ranks=False):
    values = frame.to_numpy()
    if ranks:
        values = stats.rankdata(values, axis=0)
    design = np.column_stack([np.ones(len(frame)), values[:, 2:]])
    assert np.linalg.matrix_rank(design) == 3
    e = values[:, :2] - design @ np.linalg.lstsq(design, values[:, :2], rcond=None)[0]
    r = np.corrcoef(e.T)[0, 1]
    # Intercept, two covariates, and one tested predictor.
    dof = len(frame) - 4
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r * r)), dof)


def roc(g):
    # Empirical AUC with half credit for ties. Resample cases and controls independently.
    pos = g.loc[g.externalizing > 1.0, "iad"].to_numpy()
    neg = g.loc[g.externalizing <= 1.0, "iad"].to_numpy()
    assert (len(pos), len(neg)) == (211, 1728)

    def auc(a, b):
        b = np.sort(b)
        return (
            np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")
        ).mean() / (2 * len(b))

    observed = auc(pos, neg)
    u = stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))
    assert abs(observed - u) < 1e-12
    boot = [
        auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(2000)
    ]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(cases=len(pos), controls=len(neg), auc=observed, ci_lo=lo, ci_hi=hi)


rows = []
aucs = []
for band in BANDS:
    for metric in METRICS:
        y = np.log(df[band + "__" + metric].to_numpy())
        slope, intercept = np.polyfit(x, y, 1)
        df["iad"] = y - (slope * x + intercept)
        for outcome in OUTCOMES:
            g = df[["iad", outcome, "age", "sex"]].dropna()
            r, p = partial(g)
            rho, pr = partial(g, True)
            rows.append(
                dict(
                    band=band,
                    metric=metric,
                    outcome=outcome,
                    n=len(g),
                    r=r,
                    p=p,
                    rho=rho,
                    p_rank=pr,
                )
            )
        if metric == "global_efficiency":
            aucs.append(dict(band=band, **roc(df[["iad", "externalizing"]].dropna())))
all_fits = pd.DataFrame(rows)
for name, group in [
    ("planned", all_fits[all_fits.metric == "global_efficiency"].copy()),
    ("exploratory", all_fits),
]:
    group["q"] = stats.false_discovery_control(group.p)
    group["q_rank"] = stats.false_discovery_control(group.p_rank)
    group.to_csv(OUTPUT / ("clinical_" + name + ".csv"), index=False)
    print(
        name,
        "min p, q, rank q:",
        group.p.min(),
        group.q.min(),
        group.q_rank.min(),
        "nominal:",
        sum(group.p < 0.05),
    )
pd.DataFrame(aucs).to_csv(OUTPUT / "clinical_roc.csv", index=False)
