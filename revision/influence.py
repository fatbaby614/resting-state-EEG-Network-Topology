"""Table S9: full-cohort reference, ten single deletions, and joint deletion."""

import numpy as np
import pandas as pd
from scipy.stats import linregress


def influence(tables, output):
    full, primary = [
        pd.read_csv(tables / f"subjects_features_{name}.csv").set_index(
            "participant_id", verify_integrity=True
        )
        for name in ("full", "primary")
    ]
    reference = pd.read_csv(tables / "tae_summary_primary.csv")
    assert len(full) == 1967 and len(primary) == 1957 and len(reference) == 20
    keys = [
        (r.band, r.metric, r.band + "__" + r.metric) for r in reference.itertuples()
    ]
    features = [col for _, _, col in keys]
    excluded = full.index.difference(primary.index)
    flagged = full[features].lt(1e-12).any(axis=1)
    assert len(excluded) == 10 and flagged.equals(
        pd.Series(full.index.isin(excluded), index=full.index)
    )
    assert np.allclose(
        full.loc[primary.index, features], primary[features], atol=0, rtol=1e-10
    )
    x = np.log(full.age.to_numpy())
    deleted = full.index.get_indexer(excluded)
    summary = []
    for band, metric, col in keys:
        y = np.log(full[col].to_numpy())
        assert np.isfinite(x + y).all()
        baseline = linregress(x, y).slope
        drop = np.array(
            [linregress(np.delete(x, i), np.delete(y, i)).slope for i in deleted]
        )
        # Independent check via the analytic leave-one-out slope.
        xc, yc = x - x.mean(), y - y.mean()
        ratio = len(x) / (len(x) - 1)
        analytic = (xc @ yc - ratio * xc * yc) / (xc @ xc - ratio * xc**2)
        np.testing.assert_allclose(drop, analytic[deleted], atol=1e-12, rtol=1e-10)
        joint = linregress(x[~flagged], y[~flagged]).slope
        primary_fit = linregress(np.log(primary.age), np.log(primary[col])).slope
        assert abs(primary_fit - joint) < 1e-11
        summary.append(
            dict(
                band=band,
                metric=metric,
                n_full=len(x),
                alpha_full=baseline,
                n_each=len(x) - 1,
                minimum=drop.min(),
                maximum=drop.max(),
                max_abs_change=np.abs(drop - baseline).max(),
                sign_flips=int((np.sign(drop) != np.sign(baseline)).sum()),
                n_joint=len(primary),
                alpha_joint=joint,
            )
        )
    df = pd.DataFrame(summary)
    df.to_csv(output / "influence_summary.csv", index=False)
    print(
        "Max absolute change:",
        df.max_abs_change.max(),
        "sign reversals:",
        df.sign_flips.sum(),
    )
