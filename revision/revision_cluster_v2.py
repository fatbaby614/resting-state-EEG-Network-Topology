"""Participant-clustered CR1 Wald and pairwise tests (S7/S7b) and matched slopes (S18)."""

from scipy.stats import f as fd, t as td
import itertools
import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy.stats import linregress
from paths import INPUT as T, OUTPUT as out


def load(s):
    with open(T / f"lobe_features{s}_checkpoint.pkl", "rb") as f:
        d = pickle.load(f)
    return pd.DataFrame.from_dict(d.get("results", d), orient="index")


a, b = load(""), load("_globalthresh")
lobes = ["frontal", "central", "temporal", "parietal", "occipital"]
omnibus_rows = []
P = []
M = []
for group in ["primary", "full"]:
    age = (
        pd.read_csv(T / f"subjects_features_{group}.csv")
        .set_index("participant_id")
        .age
    )
    assert age.index.is_unique and (age > 0).all()
    for band, metric in itertools.product(
        "delta theta alpha beta gamma".split(), ["global_efficiency", "small_worldness"]
    ):
        cols = [(band, region, metric) for region in lobes]

        def extract(d):
            z = d.reindex(index=age.index, columns=cols).astype(float)
            return z.where((z > 0) & np.isfinite(z))

        z = extract(a)
        if group == "primary":
            u = extract(b)
            for j, region in enumerate(lobes):
                t = pd.concat([age, z.iloc[:, j], u.iloc[:, j]], axis=1).dropna()
                x, y, w = np.log(t.to_numpy()).T
                M.append(
                    [
                        band,
                        metric,
                        region,
                        len(t),
                        linregress(x, y).slope,
                        linregress(x, w).slope,
                    ]
                )
        z = z.dropna()
        n = len(z)
        x = np.log(age.loc[z.index].values)
        y = np.log(z.values)
        X = np.tile(np.eye(5), (n, 1))
        res = sm.OLS(y.ravel(), np.c_[X, X * np.repeat(x, 5)[:, None]]).fit(
            cov_type="cluster",
            cov_kwds=dict(
                groups=np.repeat(np.arange(n), 5),
                use_correction=True,
                df_correction=True,
            ),
            use_t=True,
        )
        R = np.eye(10)[5:]
        f = res.f_test(R[1:] - R[0])
        key = [group, band, metric, n]
        omnibus_rows.append(key + [float(f.fvalue), float(f.pvalue)])
        assert f.df_denom == n - 1
        for j, k in itertools.combinations(range(5), 2):
            t = res.t_test(R[j] - R[k])
            assert np.isclose(t.effect.item(), linregress(x, y[:, j] - y[:, k]).slope)
            P.append(
                key
                + [lobes[j], lobes[k], t.effect.item(), t.sd.item(), float(t.pvalue)]
            )
for rows, file, fields in [
    (omnibus_rows, "omnibus", "F p"),
    (P, "pairs", "first second diff se p"),
]:
    d = pd.DataFrame(rows, columns=("group band metric n " + fields).split())
    d["q"] = d.groupby("group").p.transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    d.to_csv(out / (file + ".csv"), index=False)
    print(d[d.q < 0.05].groupby("group").size())
    if file == "omnibus":
        print("Omnibus tests:", len(d))
m = pd.DataFrame(M, columns="band metric lobe n capped plain".split())
m.to_csv(out / "matched.csv", index=False)
print(
    m.n.min(),
    m.n.max(),
    m.capped.corr(m.plain),
    sum(m.capped * m.plain > 0),
    abs(m.capped - m.plain).median(),
)
# Independent check using individual log differences and a 4-response regression.

d = pd.read_csv(out / "pairs.csv")
for row in pd.read_csv(out / "omnibus.csv").itertuples():
    age = (
        pd.read_csv(T / f"subjects_features_{row.group}.csv")
        .set_index("participant_id")
        .age
    )
    z = a.reindex(
        index=age.index, columns=[(row.band, region, row.metric) for region in lobes]
    )
    z = z.where((z > 0) & np.isfinite(z)).dropna()
    n = len(z)
    assert n == row.n
    x = np.log(age.loc[z.index].values)
    x -= x.mean()
    Y = np.log(z.values)
    Y -= Y.mean(axis=0)
    s = x @ Y / (x @ x)
    U = (Y - np.outer(x, s)) * x[:, None] / (x @ x)
    V = U.T @ U * (n / (n - 1)) * ((5 * n - 1) / (5 * n - 10))
    D = np.eye(5)[1:] - np.eye(5)[0]
    W = (D @ s) @ np.linalg.solve(D @ V @ D.T, D @ s) / 4
    assert np.isclose(W, row.F) and np.isclose(fd.sf(W, 4, n - 1), row.p)
    pairs = d[(d.group == row.group) & (d.band == row.band) & (d.metric == row.metric)]
    for c in pairs.itertuples():
        h = np.eye(5)[lobes.index(c.first)] - np.eye(5)[lobes.index(c.second)]
        se = np.sqrt(h @ V @ h)
        assert np.isclose(se, c.se) and np.isclose(
            2 * td.sf(abs(h @ s / se), n - 1), c.p
        )
print("Independent verification passed for 20 F tests and 200 contrasts")
