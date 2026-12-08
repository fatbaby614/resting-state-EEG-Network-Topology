"""Refit global and available-case lobe slopes. Audit the pre-exclusion QC counts."""

from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from scipy import stats
from paths import INPUT, OUTPUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_a1_model_comparison import BANDS, METRICS, run_one_fit


def fit(age, value):
    ok = (value > 0) & np.isfinite(value) & np.isfinite(age) & (age > 0)
    z = stats.linregress(np.log(age[ok]), np.log(value[ok]))
    return dict(
        n=int(ok.sum()),
        alpha=z.slope,
        k=np.exp(z.intercept),
        p=z.pvalue,
        r2=z.rvalue**2,
        slope_se=z.stderr,
        alpha_lo=z.slope - 1.96 * z.stderr,
        alpha_hi=z.slope + 1.96 * z.stderr,
    )


def with_q(rows):
    df = pd.DataFrame(rows)
    df["q_fdr"] = stats.false_discovery_control(df.p)
    return df


primary, full = [
    pd.read_csv(INPUT / f"subjects_features_{name}.csv").set_index(
        "participant_id", verify_integrity=True
    )
    for name in ["primary", "full"]
]
assert len(primary) == 1957 and len(full) == 1967
global_fits = []
for group, sample in [("primary", primary), ("full", full)]:
    z = with_q(
        [
            dict(band=b, metric=m, **fit(sample.age, sample[b + "__" + m]))
            for b in BANDS
            for m in METRICS
        ]
    )
    if group == "primary":
        original = pd.read_csv(INPUT / "tae_summary_primary.csv")
        joined = z.merge(original, on=["band", "metric"], validate="1:1")
        assert len(joined) == 20
        for col in ["alpha", "q_fdr", "n", "k", "r2"]:
            np.testing.assert_allclose(
                joined[col + "_x"], joined[col + "_y"], rtol=6e-6, atol=0
            )
    z.insert(0, "group", group)
    global_fits.append(z)
pd.concat(global_fits).to_csv(OUTPUT / "global_summary.csv", index=False)
# Raw and log errors are scored on the same validation folds (seed 42).
mc = pd.DataFrame(
    [row for b in BANDS for m in METRICS for row in run_one_fit(primary, b, m)]
)
mc[
    [
        "band",
        "metric",
        "model",
        "dv_space",
        "n",
        "n_params",
        "aic",
        "bic",
        "cv_rmse_raw",
        "cv_rmse_log",
    ]
].to_csv(OUTPUT / "model_comparison.csv", index=False)
with (INPUT / "lobe_features_checkpoint.pkl").open("rb") as f:
    data = pickle.load(f)
data = data.get("results", data)
rows = []
for b in BANDS:
    for m in ("global_efficiency", "small_worldness"):
        for lobe in ("frontal", "central", "temporal", "parietal", "occipital"):
            values = np.asarray(
                [data.get(i, {}).get((b, lobe, m), np.nan) for i in primary.index],
                float,
            )
            rows.append(
                dict(band=b, metric=m, lobe=lobe, **fit(primary.age.to_numpy(), values))
            )
z = with_q(rows)
orig = pd.read_csv(INPUT / "tae_lobe_allometry_primary.csv")
joined = z.merge(orig, on=["band", "metric", "lobe"], validate="1:1")
assert len(joined) == 50
for col in ["alpha", "q_fdr", "n"]:
    np.testing.assert_allclose(
        joined[col + "_x"], joined[col + "_y"], rtol=6e-6, atol=0
    )
z.to_csv(OUTPUT / "lobe_summary.csv", index=False)
audit = pd.read_csv(INPUT / "eyes_closed_audit.csv")
assert audit.in_paper_sample.dtype == bool and audit.participant_id.is_unique
keep = audit.in_paper_sample
assert set(audit[keep].participant_id) == set(full.index)
x, y = audit[keep].age, audit[~keep].age
assert (len(x), len(y)) == (1967, 504)
welch = stats.ttest_ind(x, y, equal_var=False)
mw = stats.mannwhitneyu(x, y, alternative="two-sided")
chi = stats.chi2_contingency(pd.crosstab(audit.release, keep))
sd = np.sqrt(((len(x) - 1) * x.var() + (len(y) - 1) * y.var()) / (len(x) + len(y) - 2))
pd.DataFrame(
    [
        dict(
            n_pass=len(x),
            n_fail=len(y),
            mean_pass=x.mean(),
            mean_fail=y.mean(),
            sd_pass=x.std(),
            sd_fail=y.std(),
            median_pass=x.median(),
            median_fail=y.median(),
            welch_t=welch.statistic,
            p_age=welch.pvalue,
            mann_whitney_u=mw.statistic,
            p_u=mw.pvalue,
            cohen_d=(x.mean() - y.mean()) / sd,
            release_chi2=chi.statistic,
            p_release=chi.pvalue,
        )
    ]
).to_csv(OUTPUT / "qc_comparison.csv", index=False)
