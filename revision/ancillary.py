"""Recompute the ancillary graph and cohort sensitivity tables in Online Resource 1."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from paths import INPUT, OUTPUT

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
METRICS = ("global_efficiency", "local_efficiency", "modularity", "small_worldness")


def release_sensitivity(full):
    summaries, omissions = [], []
    for band in BANDS:
        for metric in METRICS:
            frame = full[["age", "release", "sex", f"{band}__{metric}"]].copy()
            frame["x"] = np.log(frame.age)
            frame["y"] = np.log(frame.pop(f"{band}__{metric}"))
            assert (
                np.isfinite(frame[["x", "y"]]).all().all()
                and not frame.isna().any().any()
            )
            base = stats.linregress(frame.x, frame.y).slope
            adjusted = smf.ols("y ~ x + C(sex) + C(release)", frame).fit(cov_type="HC3")
            drops = []
            for release in sorted(frame.release.unique()):
                keep = frame.loc[frame.release != release]
                slope = stats.linregress(keep.x, keep.y).slope
                drops.append(slope)
                number = int(release.split("-")[1].removeprefix("Release"))
                omissions.append(
                    dict(
                        band=band,
                        metric=metric,
                        omitted_release=number,
                        n=len(keep),
                        alpha=slope,
                    )
                )
            limits = adjusted.conf_int().loc["x"]
            summaries.append(
                dict(
                    band=band,
                    metric=metric,
                    n=len(frame),
                    baseline=base,
                    adjusted=adjusted.params.x,
                    se=adjusted.bse.x,
                    ci_lo=limits.iloc[0],
                    ci_hi=limits.iloc[1],
                    p=adjusted.pvalues.x,
                    change=adjusted.params.x - base,
                    loo_mean=np.mean(drops),
                    loo_min=min(drops),
                    loo_max=max(drops),
                )
            )
    pd.DataFrame(summaries).to_csv(OUTPUT / "release_sensitivity.csv", index=False)
    pd.DataFrame(omissions).to_csv(OUTPUT / "leave_one_release_out.csv", index=False)


def age_sensitivity(full):
    age = full.age.to_numpy()
    x = np.log(age)
    design = sm.add_constant(x)
    # One KDE on the pooled ages. No release-specific model enters this weighting.
    weights = 1 / stats.gaussian_kde(age)(age)
    weights /= weights.mean()
    ess = weights.sum() ** 2 / np.dot(weights, weights)
    age_bin = np.digitize(age, [9.0, 13.0, 17.0])
    bins = [np.flatnonzero(age_bin == j) for j in range(4)]
    rng = np.random.default_rng(42)
    rows = []
    for band in ("delta", "theta"):
        for metric in ("global_efficiency", "small_worldness"):
            y = np.log(full[f"{band}__{metric}"].to_numpy())
            base = sm.OLS(y, design).fit()
            weighted = sm.WLS(y, design, weights=weights).fit(cov_type="HC3")
            boot = np.empty(1000)
            for draw in range(len(boot)):
                sel = np.concatenate(
                    [rng.choice(group, len(group), replace=True) for group in bins]
                )
                boot[draw] = np.linalg.lstsq(design[sel], y[sel], rcond=None)[0][1]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(
                dict(
                    band=band,
                    metric=metric,
                    n=len(y),
                    effective_n=ess,
                    baseline=base.params[1],
                    weighted=weighted.params[1],
                    change=weighted.params[1] - base.params[1],
                    weighted_lo=weighted.conf_int()[1, 0],
                    weighted_hi=weighted.conf_int()[1, 1],
                    bootstrap_mean=boot.mean(),
                    bootstrap_lo=lo,
                    bootstrap_hi=hi,
                )
            )
    pd.DataFrame(rows).to_csv(OUTPUT / "age_density_sensitivity.csv", index=False)


def node_count():
    path = Path(__file__).resolve().parents[1] / "code/src/lobe_map.json"
    groups = pd.Series(json.loads(path.read_text(encoding="utf-8"))).value_counts()
    assert len(groups) == 5 and groups.sum() == 128
    fits = pd.read_csv(INPUT / "tae_lobe_allometry.csv")
    assert len(fits) == 50 and not fits.duplicated(["band", "metric", "lobe"]).any()
    count = fits.lobe.map(groups).to_numpy()
    y = fits.alpha.to_numpy()
    # Reconstruct the historical precision weights from the archived two-sided t tests.
    se = abs(y) / stats.t.isf(np.maximum(fits.p, 1e-300) / 2, fits.n - 2)
    design = sm.add_constant(count)
    rows = []
    for label, fit in [
        ("WLS", sm.WLS(y, design, weights=1 / se**2).fit()),
        ("OLS-HC3", sm.OLS(y, design).fit(cov_type="HC3")),
    ]:
        rows.append(
            dict(
                analysis=label,
                n=len(fits),
                estimate=fit.params[1],
                se=fit.bse[1],
                ci_lo=fit.conf_int()[1, 0],
                ci_hi=fit.conf_int()[1, 1],
                p=fit.pvalues[1],
            )
        )
    rho, p = stats.spearmanr(count, y)
    rows.append(
        dict(
            analysis="Spearman",
            n=len(fits),
            estimate=rho,
            se=None,
            ci_lo=None,
            ci_hi=None,
            p=p,
        )
    )
    pd.DataFrame(rows).to_csv(
        OUTPUT / "node_count_sensitivity_summary.csv", index=False
    )


def weight_diagnostics(primary):
    edge = pd.read_csv(INPUT / "sub500_edge_sigma.csv")
    merged = edge.merge(
        primary[["participant_id", "age"]], on="participant_id", validate="many_to_one"
    )
    assert (
        len(merged) == 2495 and not merged.duplicated(["participant_id", "band"]).any()
    )
    rows = []
    for band in BANDS:
        fit = merged.loc[merged.band == band]
        assert len(fit) == 499
        r = np.corrcoef(np.log(fit.age), np.log(fit.mean_abs_r_retained))[0, 1]
        rows.append(dict(band=band, n=len(fit), r=r, vif=1 / (1 - r**2)))
    pd.DataFrame(rows).to_csv(OUTPUT / "edge_collinearity.csv", index=False)


def observed_clustering(primary):
    rows = []
    for band in BANDS:
        values = primary[f"{band}__clustering"]
        eligible = np.isfinite(values) & (values > 0) & primary.age.gt(0)
        x = np.log(primary.loc[eligible, "age"])
        y = np.log(values[eligible])
        fit = stats.linregress(x, y)
        half_width = stats.t.ppf(0.975, len(x) - 2) * fit.stderr
        rows.append(
            dict(
                band=band,
                n=len(x),
                alpha=fit.slope,
                ci_lo=fit.slope - half_width,
                ci_hi=fit.slope + half_width,
                r2=fit.rvalue**2,
                p=fit.pvalue,
            )
        )
    output = pd.DataFrame(rows)
    output["q"] = stats.false_discovery_control(output.p)
    output.to_csv(OUTPUT / "observed_clustering.csv", index=False)


if __name__ == "__main__":
    full = pd.read_csv(INPUT / "subjects_features_with_release.csv")
    primary = pd.read_csv(INPUT / "subjects_features_primary.csv")
    assert len(full) == full.participant_id.nunique() == 1967
    assert len(primary) == primary.participant_id.nunique() == 1957
    assert full.release.nunique() == 10 and set(primary.participant_id) <= set(
        full.participant_id
    )
    release_sensitivity(full)
    age_sensitivity(full)
    node_count()
    weight_diagnostics(primary)
    observed_clustering(primary)
    print("Recomputed release, age, node-count, edge-weight and clustering checks.")
