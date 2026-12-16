"""Rebuild the QC comparison from released participant tables. Local results only."""

from pathlib import Path
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.weightstats import ttest_ind
import statsmodels.formula.api as smf
import json
import os
import pandas as pd
import numpy as np
from scipy import stats

repo = Path(__file__).resolve().parents[2]
root = Path(os.environ["HBN36_ROOT"]).resolve(strict=True)
out = Path(os.environ.get("HBN36_OUT", root / "results/v36_rerun")).resolve()
if not out.is_relative_to(root / "results") or out.is_relative_to(
    root / "results/tables"
):
    raise RuntimeError("Use a separate results folder.")
if root == repo or root.is_relative_to(repo) or out.resolve().is_relative_to(repo):
    raise RuntimeError(
        "Set HBN36_ROOT to a private project directory outside this checkout."
    )
if not __debug__:
    raise RuntimeError("Do not disable consistency checks.")
out.mkdir(parents=True, exist_ok=True)
f = root / "results/tables"
h = out / "local_only"
h.mkdir(exist_ok=True)
source = Path(os.environ["HBN36_EEG"]).resolve(strict=True)
scores = ["p_factor", "attention", "internalizing", "externalizing"]
a = pd.read_csv(f / "eyes_closed_audit.csv")
x = pd.read_csv(f / "subjects_features_full.csv")
assert (
    a.participant_id.nunique() == len(a) == 2471
    and len(x) == 1967
    and set(x.participant_id) == set(a.query("in_paper_sample").participant_id)
)
frames = []
for rel in sorted(a.release.unique()):
    pp = source / rel / "participants.tsv"
    ss = pd.read_csv(
        pp,
        sep="\t",
        na_values=["n/a", "N/A", "NA"],
        usecols=["participant_id", "age", "sex", "RestingState"] + scores,
    )
    ss["release"] = rel
    frames.append(ss)
sp = pd.concat(frames, ignore_index=True)
sp = sp[sp.RestingState == "available"].copy()
q = a.merge(
    sp,
    how="left",
    on=["participant_id", "release"],
    validate="one_to_one",
    suffixes=("_audit", ""),
    indicator=True,
)
print(
    "linked",
    q._merge.value_counts().to_dict(),
    "age maxim abs:",
    (q.age - q.age_audit).abs().max(),
)
assert len(q) == 2471 and q["_merge"].eq("both").all()
print(
    "source age window",
    len(sp),
    len(sp.drop_duplicates("participant_id")),
    sp.age.between(5, 21).sum(),
    sp.age.gt(21).sum(),
)
for col in ["age", *scores]:
    q[col] = pd.to_numeric(q[col], errors="raise")
print(q.groupby("in_paper_sample")[["age", "sex"] + scores].count().to_string())
print(pd.crosstab(q.in_paper_sample, q.sex))
paired = (
    q.query("in_paper_sample").set_index("participant_id").reindex(x.participant_id)
)
for col in ["age", "sex", *scores]:
    obs = paired[col].reset_index(drop=True)
    sta = x[col]
    same = (
        (obs.eq(sta) | (obs.isna() & sta.isna()))
        if col == "sex"
        else np.isclose(obs, sta, atol=1e-7, rtol=1e-6, equal_nan=True)
    )
    print("identical to QC", col, int(same.sum()), "of", len(x))
    assert same.all()


assert np.array_equal(q.age, q.age_audit)
assert set(q.sex.unique()) == {"F", "M"}
assert np.all((q[scores].notna().sum(axis=1).isin([0, 4])))
kept = q.in_paper_sample.astype(bool)
p = q[kept]
e = q[~kept]
dct = dict(rows_linked=len(q), primary_metadata_confirmed=True)
dct["female"] = {
    "qc_n": len(p),
    "excluded_n": len(e),
    "qc": int((p.sex == "F").sum()),
    "excluded": int((e.sex == "F").sum()),
}
for tag, tab in [
    ("sex", pd.crosstab(kept, q.sex)),
    ("cbcl_present", pd.crosstab(kept, q.p_factor.notna())),
]:
    z = stats.chi2_contingency(tab, correction=False)
    dct[tag] = dict(
        chi2=float(z.statistic), df=int(z.dof), p_unadjusted=float(z.pvalue)
    )
dct["cbcl_n"] = dict(
    qc=int(p[scores].notna().all(axis=1).sum()),
    excluded=int(e[scores].notna().all(axis=1).sum()),
)
out = []
for nm in scores:
    stay = p[nm].dropna()
    cut = e[nm].dropna()
    welch = stats.ttest_ind(stay, cut, equal_var=False)
    diff = stay.mean() - cut.mean()
    d = diff / np.sqrt(
        ((len(stay) - 1) * stay.var() + (len(cut) - 1) * cut.var())
        / (len(stay) + len(cut) - 2)
    )
    ci = welch.confidence_interval()
    out.append(
        dict(
            outcome=nm,
            n_pass=len(stay),
            n_fail=len(cut),
            pass_mean=stay.mean(),
            pass_sd=stay.std(),
            fail_mean=cut.mean(),
            fail_sd=cut.std(),
            difference=diff,
            d=d,
            welch_t=welch.statistic,
            df=welch.df,
            p=welch.pvalue,
            lo=ci.low,
            hi=ci.high,
        )
    )
comp = pd.DataFrame(out)
comp["q_within_four"] = multipletests(comp.p, method="fdr_bh")[1]
comp.to_csv(h / "qc_comparisons_local_only.csv", index=False)

sub = pd.read_csv(f / "subjects_features_primary.csv").set_index("participant_id")
g = pd.read_csv(repo / "results/revision/robust_ipcw_primary.csv")
steps = []
for spec in ["age_release", "age_release_sex"]:
    X = pd.concat(
        [
            np.log(q.age).rename("log_age"),
            pd.get_dummies(q.release, drop_first=True, dtype=float),
        ],
        axis=1,
    )
    if spec.endswith("sex"):
        X["female"] = (q.sex == "F").astype(float)
    X = sm.add_constant(X)
    y = kept.astype(float)
    model = sm.Logit(y, X).fit(disp=0)
    pred = model.predict(X)
    if spec.endswith("sex"):
        ci = model.conf_int().loc["female"]
        dct["conditional_female_qc"] = dict(
            OR=np.exp(model.params["female"]),
            lo=np.exp(ci[0]),
            hi=np.exp(ci[1]),
            p=model.pvalues["female"],
        )
    prob = pd.Series(pred.to_numpy(), index=q.participant_id).loc[sub.index]
    w = 1 / prob
    rows = []
    for row in g.itertuples():
        ly = np.log(sub[row.band + "__" + row.metric])
        lx = np.log(sub.age)
        reg = sm.WLS(ly, sm.add_constant(lx), weights=w).fit(use_t=True)
        rows.append(
            {
                "band": row.band,
                "metric": row.metric,
                "alpha": reg.params.iloc[1],
                "p": reg.pvalues.iloc[1],
                "alpha_original": row.alpha_unweighted,
                "specification": spec,
            }
        )
    df = pd.DataFrame(rows)
    df["q"] = multipletests(df.p, method="fdr_bh")[1]
    steps.append(df)
original, extension = steps
np.testing.assert_allclose(original.alpha, g.alpha_ipcw, rtol=6e-6, atol=1e-10)
np.testing.assert_allclose(original.q, g.q_ipcw, rtol=6e-6, atol=1e-10)
dct["ipw"] = {
    "max_change_vs_old_ipw": (extension.alpha - original.alpha).abs().max(),
    "max_change_vs_unweighted": (extension.alpha - extension.alpha_original)
    .abs()
    .max(),
    "same_signs": int((np.sign(extension.alpha) == np.sign(original.alpha)).sum()),
    "n_significant": int((extension.q < 0.05).sum()),
    "n_changed_vs_published_ipw": int(
        ((original.q < 0.05) != (extension.q < 0.05)).sum()
    ),
}
pd.concat(steps, ignore_index=True).to_csv(h / "qc_models_local_only.csv", index=False)
(h / "linked_audit.json").write_text(json.dumps(dct, indent=2), encoding="utf8")
print("Local QC and phenotype comparisons completed.")


g2 = []
for t in scores:
    y1 = p[t].dropna()
    y0 = e[t].dropna()
    tval, pval, df2 = ttest_ind(y1, y0, usevar="unequal")
    assert np.allclose(
        comp.loc[comp.outcome.eq(t), ["welch_t", "p", "df"]].iloc[0].to_numpy(),
        [tval, pval, df2],
        rtol=1e-11,
    )
    g2.append(pval)
assert np.allclose(stats.false_discovery_control(g2), comp.q_within_four)

q["ok"] = q.in_paper_sample * 1.0
glm = smf.glm(
    "ok ~ np.log(age) + C(release) + C(sex)", data=q, family=sm.families.Binomial()
).fit()
pin = (
    pd.Series(glm.fittedvalues.values, index=q.participant_id)
    .reindex(sub.index)
    .to_numpy()
)
assert np.allclose(pin, prob.to_numpy(), rtol=1e-9)
x1 = np.log(sub.age.to_numpy())
W = 1.0 / pin
scores2 = []
for row in extension.itertuples():
    y1 = np.log(sub[row.band + "__" + row.metric].to_numpy())
    Dx = x1 - np.average(x1, weights=W)
    Dy = y1 - np.average(y1, weights=W)
    coef = (W * Dx * Dy).sum() / (W * Dx**2).sum()
    assert abs(coef - row.alpha) < 1e-11
    se = np.sqrt((W * (Dy - Dx * coef) ** 2).sum() / (len(y1) - 2) / (W * Dx**2).sum())
    scores2.append(2 * stats.t.sf(abs(coef / se), len(y1) - 2))
np.testing.assert_allclose(
    stats.false_discovery_control(scores2), extension.q.to_numpy(), atol=0.0, rtol=1e-9
)
print("Separate checks of group differences, GLM weights, WLS slopes, p and q passed.")


extension.to_csv(h.parent / "selection_sex.csv", index=False)
