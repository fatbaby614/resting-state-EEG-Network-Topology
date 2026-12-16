"""Compute paired sensitivity to the fixed covariance diagonal term.
Each sample definition has a separate BH family of 40 contrasts. All slope contrasts are paired within participant.
Only the two aggregate CSVs are intended for distribution.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

repo = Path(__file__).resolve().parents[2]
root = Path(os.environ["HBN36_ROOT"]).resolve(strict=True)
out = Path(os.environ.get("HBN36_OUT", root / "results/v36_rerun")).resolve()
t = root / "results/tables"
if (
    not out.is_relative_to(root / "results")
    or out.is_relative_to(repo)
    or out.is_relative_to(t)
):
    raise ValueError(
        "Use a private output folder outside the checkout and away from the input tables."
    )
if not __debug__:
    raise RuntimeError("Run without -O.")
local = out / "local_only"
bands = ["delta", "theta", "alpha", "beta", "gamma"]
metrics = ["global_efficiency", "local_efficiency", "modularity", "small_worldness"]
settings = ["base", "lower", "omit"]
sub = pd.read_csv(t / "subsample500.csv")
primary = (
    pd.read_csv(t / "subjects_features_primary.csv")
    .set_index("participant_id")
    .loc[sub.participant_id]
    .reset_index()
)
assert len(sub) == sub.participant_id.nunique() == 500
np.testing.assert_allclose(sub.age, primary.age)
rows = []
for i in range(500):
    raw = json.loads((local / f"met{i:04d}.json").read_text(encoding="utf8"))
    assert len(raw) == 15 and set((x["setting"], x["band"]) for x in raw) == set(
        (s, b) for s in settings for b in bands
    )
    rows.extend(dict(idx=i, **x) for x in raw)
data = pd.DataFrame(rows)
assert len(data) == 7500
assert data.n_null.between(0, 20).all() and data.overlap.between(0, 1).all()
x = np.log(primary.age.to_numpy())
X = sm.add_constant(x)


def fit(z, mask):
    obj = sm.OLS(z, X[mask]).fit(cov_type="HC3", use_t=True)
    ci = obj.conf_int()[1]
    return np.array([obj.params[1], obj.bse[1], *ci, obj.pvalues[1]])


changes = []
summaries = []
for band in bands:
    frames = {
        s: data.query("band==@band and setting==@s").set_index("idx").loc[range(500)]
        for s in settings
    }
    basic = frames["base"]
    for metric in metrics:
        y = np.column_stack([frames[s][metric].to_numpy() for s in settings])
        mask = np.isfinite(y).all(axis=1) & (y > 0).all(axis=1)
        z = np.log(y[mask])
        n = int(mask.sum())
        assert n > 3
        archive = primary[band + "__" + metric].to_numpy()[mask]
        ref = fit(np.log(archive), mask)[0]
        rec = dict(
            band=band,
            metric=metric,
            n=n,
            archived=ref,
            max_abs_error=float(np.abs(archive - y[mask, 0]).max()),
            n_agree_rtol_1em5=int(
                np.isclose(archive, y[mask, 0], rtol=1.0e-5, atol=0).sum()
            ),
        )
        rec.update({s: fit(z[:, i], mask)[0] for i, s in enumerate(settings)})
        for j, s in enumerate(settings[1:], 1):
            d = fit(z[:, j] - z[:, 0], mask)
            assert abs(d[0] - (rec[s] - rec["base"])) < 1e-10
            rec.update(
                {s + "_" + k: v for k, v in zip(["change", "se", "lo", "hi", "p"], d)}
            )
            rec[s + "_ratio"] = float(np.median(y[mask, j] / y[mask, 0]))
        changes.append(rec)
    for setting, df in frames.items():
        summaries.append(
            dict(
                band=band,
                setting=setting,
                n=len(df),
                n_null_complete=int((df.n_null == 20).sum()),
                n_null_min=int(df.n_null.min()),
                median_edge_overlap=df.overlap.median(),
                median_retained_abs=df.abs_r.median(),
                n_at_least_one_floor=int((df.floored > 0).sum()),
                fraction_floored=df.floored.sum() / (128 * len(df)),
            )
        )
tab = pd.DataFrame(changes)
q = multipletests(np.r_[tab.lower_p, tab.omit_p], method="fdr_bh")[1]
tab["lower_q"] = q[:20]
tab["omit_q"] = q[20:]
# Secondary check: enforce one common set for all indices and bands.
valid = np.isfinite(data[metrics]) & data[metrics].gt(0)
complete = valid.groupby(data["idx"]).all().all(axis=1).to_numpy()
stable = (valid & data[metrics].ge(1.0e-12)).groupby(data["idx"]).all().all(axis=1)
assert np.array_equal(complete, stable.to_numpy())
# Check the source of instability before interpreting the signs near zero.
eff = data[["global_efficiency", "local_efficiency"]].lt(1.0e-12).all(axis=1)
assert eff.sum() == 5 and data.loc[eff, "idx"].nunique() == 1
assert data.loc[eff, "setting"].eq("omit").all() and (data.loc[eff, "n_null"] == 0).all()
assert len(complete) == 500 and int(complete.sum()) == 499
tab["common_n"] = int(complete.sum())
for s in ["lower", "omit"]:
    paired = []
    baseline, alternative = [], []
    for row in tab.itertuples():
        z = (
            data.loc[data.band == row.band]
            .pivot(index="idx", columns="setting", values=row.metric)
            .sort_index()
        )
        yy = np.log(z[s].to_numpy()[complete] / z["base"].to_numpy()[complete])
        paired.append(fit(yy, complete))
        baseline.append(fit(np.log(z["base"].to_numpy()[complete]), complete)[0])
        alternative.append(fit(np.log(z[s].to_numpy()[complete]), complete)[0])
    tab["base_common"] = baseline
    tab[s + "_common"] = alternative
    for k, name in enumerate(["se", "lo", "hi"], start=1):
        tab[s + "_common_" + name] = np.array(paired)[:, k]
    tab[s + "_common_change"] = np.array(paired)[:, 0]
    tab[s + "_common_p"] = np.array(paired)[:, -1]
all_q = multipletests(np.r_[tab.lower_common_p, tab.omit_common_p], method="fdr_bh")[1]
tab["lower_common_q"] = all_q[:20]
tab["omit_common_q"] = all_q[20:]
for s in ("lower", "omit"):
    np.testing.assert_allclose(tab[s + "_common"] - tab.base_common, tab[s + "_common_change"], atol=1e-11)
    switched = tab[s + "_common"] * tab.base_common < 0
    passed = tab[s + "_common_q"] < 0.05
    print(s, "common sample: sign changes, paired BH, both", switched.sum(), passed.sum(), (switched & passed).sum())
tab.to_csv(out / "diagonal_sensitivity.csv", index=False)
summary = pd.DataFrame(summaries)
summary.to_csv(out / "diagonal_edges.csv", index=False)
print(
    "Matched n",
    int(tab.n.min()),
    int(tab.n.max()),
    "min null graphs",
    int(data.n_null.min()),
)
for s in ["lower", "omit"]:
    print(
        s,
        "negative",
        int((tab[s] < 0).sum()),
        "switches",
        int((tab[s] * tab.base < 0).sum()),
        "q<.05",
        int((tab[s + "_q"] < 0.05).sum()),
    )
print(
    "max |difference| vs historical slopes by metric",
    (tab.base - tab.archived).abs().groupby(tab.metric).max().to_dict(),
)
