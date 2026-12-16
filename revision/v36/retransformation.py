"""Compare direct exponentiation and fold-specific retransformation in the same primary folds."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import patsy
import json
from sklearn.model_selection import KFold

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
t = root / "results/tables"
h = out
actual = pd.read_csv(repo / "results/revision/model_comparison.csv")
raw = pd.read_csv(t / "subjects_features_primary.csv").set_index("participant_id")
ycols = list(
    actual.drop_duplicates(["band", "metric"]).apply(
        lambda z: z.band + "__" + z.metric, axis=1
    )
)
ages = raw.age.to_numpy()
y = raw[ycols].to_numpy()
lx = np.log(ages)
ly = np.log(y)
forms = {
    "linear": "1+x",
    "quadratic": "1+x+I(x**2)",
    "power_law": "1+lx",
    "quadratic_log": "1+lx+I(lx**2)",
    "gam": "1+cr(lx,df=4)",
}
tbl = []
for spec, formula in forms.items():
    logged = spec not in ("linear", "quadratic")
    target = ly if logged else y
    oof = np.zeros_like(target)
    sens = np.zeros_like(target)
    rawfit = np.zeros_like(target)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(lx):
        X = patsy.dmatrix(formula, {"x": ages[tr], "lx": lx[tr]})
        Xte = patsy.build_design_matrices(
            [X.design_info], {"x": ages[te], "lx": lx[te]}
        )[0]
        coef = np.linalg.lstsq(X, target[tr], rcond=None)[0]
        oof[te] = Xte @ coef
        if logged:
            rawfit[te] = np.exp(oof[te])
            sens[te] = rawfit[te] * np.exp(ly[tr] - X @ coef).mean(axis=0)
        else:
            rawfit[te] = oof[te]
            sens[te] = oof[te]
    for j, col in enumerate(ycols):
        bd, mt = col.split("__")

        def err(a):
            return float(np.mean((a[:, j] - y[:, j]) ** 2) ** 0.5)

        tbl.append(
            [
                bd,
                mt,
                spec,
                err(rawfit),
                err(sens),
                float(np.mean((oof[:, j] - ly[:, j]) ** 2) ** 0.5)
                if logged
                else np.nan,
            ]
        )
data = pd.DataFrame(
    tbl, columns="band metric model ordinary sensitivity logscale".split()
)
df = data.merge(actual, on=["band", "metric", "model"], validate="one_to_one")
assert np.allclose(df.ordinary, df.cv_rmse_raw, rtol=1e-12, atol=0)
assert np.allclose(
    df.logscale.dropna(), df[df.dv_space == "log"].cv_rmse_log, rtol=1e-12, atol=0
)
piv = data.pivot(
    index=["band", "metric"],
    columns="model",
    values=["ordinary", "sensitivity", "logscale"],
)
winners = pd.DataFrame(
    {col: piv[col].idxmin(axis=1) for col in ["ordinary", "sensitivity", "logscale"]}
)
results = {col: winners[col].value_counts().to_dict() for col in winners}
results["changed"] = int((winners.ordinary != winners.sensitivity).sum())
results["changes"] = [
    {
        "band": bd,
        "metric": met,
        "ordinary": row.ordinary,
        "sensitivity": row.sensitivity,
    }
    for (bd, met), row in winners.iterrows()
    if row.ordinary != row.sensitivity
]
data.to_csv(h / "retransformation.csv", index=False)
(h / "cv_check.json").write_text(json.dumps(results, indent=2), encoding="utf8")
print(results)
