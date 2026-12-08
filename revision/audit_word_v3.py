"""Cross-check CR1 using deleted-case fits, then compare with jackknife inference."""

import numpy as np
import pandas as pd
import pickle
from scipy.stats import f, t, false_discovery_control as bh
from paths import INPUT as T, OUTPUT as R


def get(s):
    d = pickle.load(open(T / f"lobe_features{s}_checkpoint.pkl", "rb"))
    return d.get("results", d)


D = get("")
U = get("_globalthresh")
lobes = "frontal central temporal parietal occipital".split()
o = pd.read_csv(R / "omnibus.csv")
p = pd.read_csv(R / "pairs.csv")
m = pd.read_csv(R / "matched.csv")


def mask(t, r):
    return (t.band == r.band) & (t.metric == r.metric)


for group in ["primary", "full"]:
    A = (
        pd.read_csv(T / f"subjects_features_{group}.csv")
        .set_index("participant_id")
        .age
    )
    print(group, len(A), len(set(A.index) - D.keys()))
    for r in o[o.group == group].itertuples():

        def values(d):
            y = np.array(
                [
                    [
                        d.get(i, {}).get((r.band, region, r.metric), np.nan)
                        for region in lobes
                    ]
                    for i in A.index
                ],
                float,
            )
            return np.where((y > 0) & np.isfinite(y), y, np.nan)

        y = values(D)
        if group == "primary":
            u = values(U)
            for j, region in enumerate(lobes):
                ok = np.isfinite(y[:, j] + u[:, j])
                z = m[mask(m, r) & (m.lobe == region)].iloc[0]
                assert z.n == ok.sum()
                for v, s in [(y, z.capped), (u, z.plain)]:
                    assert (
                        abs(
                            np.polyfit(np.log(A.values[ok]), np.log(v[ok, j]), 1)[0] - s
                        )
                        < 1e-9
                    )
        ok = np.isfinite(y).all(1)
        n = sum(ok)
        assert n == r.n
        x = np.log(A.values[ok])
        x -= x.mean()
        y = np.log(y[ok])
        y -= y.mean(0)
        # Exact deleted-case simple-regression slopes. Drop all five lobes together.
        B = x @ y / (x @ x)
        loo = (x @ y - n / (n - 1) * x[:, None] * y) / (
            x @ x - n / (n - 1) * x[:, None] ** 2
        )
        h = 1 / n + x * x / (x @ x)
        S = (loo - B) * (1 - h[:, None])
        C = S.T @ S * n / (n - 1) * (5 * n - 1) / (5 * n - 10)
        # (n-1)/n times the centered cross-product matrix of deleted estimates.
        J = np.cov(loo.T) * (n - 1) ** 2 / n
        H = np.diff(np.eye(5), axis=0)
        for V, k in [(C, "check"), (J, "jack")]:
            F = (H @ B) @ np.linalg.solve(H @ V @ H.T, H @ B) / 4
            if k == "check":
                assert abs(F - r.F) < 1e-8
            o.loc[r.Index, k] = f.sf(F, 4, n - 1)
            for a in p[mask(p, r) & (p.group == group)].itertuples():
                v = np.eye(5)[lobes.index(a.first)] - np.eye(5)[lobes.index(a.second)]
                if k == "check":
                    assert abs(v @ B - a.diff) < 1e-9
                p.loc[a.Index, k] = 2 * t.sf(abs(v @ B) / np.sqrt(v @ V @ v), n - 1)
    for z in [o, p]:
        i = z.group == group
        q = bh(z.loc[i, "check"])
        qj = bh(z.loc[i, "jack"])
        assert max(abs(q - z.loc[i, "q"])) < 1e-9
        z.loc[i, "jack_q"] = qj
        print(sum(q < 0.05), sum(qj < 0.05), sum((q < 0.05) != (qj < 0.05)))
for z, k in [(o, "omnibus"), (p, "pairs")]:
    z.to_csv(R / ("audit_" + k + ".csv"), index=False)
print(m.groupby("metric").apply(lambda g: g.capped.corr(g.plain), include_groups=False))
