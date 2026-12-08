# -*- coding: utf-8 -*-
"""1201 修订 E4/E5σ（基于工作站 500 例子样本输出 sub500_edge_sigma.csv）：
E4a  各频段保留边/全连接 mean|r| 的年龄斜率（r2-M3）
E4b  控制该频段 log(mean|r|) 后 20 个 α 的重估（r2-M3 resolution）
E5σ  σ n_random=100 与 n_random=20 在同 499 例上的 α 对照 + 被试级一致性
      （r1-MC5 / r2）

输出:
  robust_edge_r_slope.csv        E4a: 10 行 (5 band x 2 measures)
  robust_edge_adjusted.csv       E4b: 20 行
  robust_sigma100.csv            E5σ: 5 行
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from paths import INPUT as TAB, OUTPUT

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
METS = ["small_worldness", "global_efficiency", "local_efficiency", "modularity"]


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def fit_alpha(lx, ly, w=None):
    """OLS alpha (slope), se, p, ci。"""
    X = sm.add_constant(lx)
    if w is None:
        m = sm.OLS(ly, X).fit()
    else:
        m = sm.WLS(ly, X, weights=w).fit()
    b = float(m.params[1])
    se = float(m.bse[1])
    p = float(m.pvalues[1])
    ci = np.asarray(m.conf_int())[1].tolist()
    return b, se, p, ci


def main():
    sub = pd.read_csv(TAB / "sub500_edge_sigma.csv", dtype={"participant_id": str})
    print(
        "sub500 rows:",
        len(sub),
        "| subjects:",
        sub["participant_id"].nunique(),
        "| bands:",
        sorted(sub["band"].unique()),
    )
    print("columns:", list(sub.columns)[:12], "...")

    prim = pd.read_csv(
        TAB / "subjects_features_primary.csv", dtype={"participant_id": str}
    )
    meta = pd.read_csv(TAB / "subsample500.csv", dtype={"participant_id": str})
    sids = set(sub["participant_id"])
    print(
        "subsample500 n:",
        len(meta),
        "| computed ok:",
        len(sids),
        "| fail:",
        len(sids and set(meta["participant_id"]) - sids),
    )

    # ================= E4a: mean|r| age slopes =================
    rows = []
    for band in BANDS:
        g = sub[sub["band"] == band].merge(
            meta[["participant_id", "age"]], on="participant_id", how="left"
        )
        assert g["age"].notna().all()
        lx = np.log(g["age"].to_numpy(float))
        for meas, col in (
            ("retained", "mean_abs_r_retained"),
            ("all", "mean_abs_r_all"),
        ):
            ly = np.log(g[col].to_numpy(float))
            m = np.isfinite(lx) & np.isfinite(ly)
            b, se, p, ci = fit_alpha(lx[m], ly[m])
            rows.append(
                {
                    "band": band,
                    "measure": meas,
                    "n": int(m.sum()),
                    "alpha_r": b,
                    "se": se,
                    "p": p,
                    "ci_lo": ci[0],
                    "ci_hi": ci[1],
                    "mean_r": float(np.exp(ly[m].mean())),
                }
            )
            print(
                f"[E4a] {band:5s} {meas:9s} n={m.sum()} "
                f"slope={b:+.4f} ({ci[0]:+.4f},{ci[1]:+.4f}) p={p:.3g}"
            )
    e4a = pd.DataFrame(rows)
    e4a.to_csv(OUTPUT / "robust_edge_r_slope.csv", index=False, float_format="%.6g")

    # ================= E4b: adjust 20 alphas for log(mean|r|) ==========
    rows = []
    for band in BANDS:
        g = sub[sub["band"] == band]
        g = g.merge(meta[["participant_id", "age"]], on="participant_id", how="left")
        lx = np.log(g["age"].to_numpy(float))
        lr = np.log(g["mean_abs_r_retained"].to_numpy(float))
        for met in METS:
            col = f"{band}__{met}_100"
            if col not in g.columns:
                raise KeyError(col)
            ly = np.log(g[col].to_numpy(float))
            m = np.isfinite(lx) & np.isfinite(ly) & np.isfinite(lr) & (ly > -np.inf)
            m = m & (g[col].to_numpy(float) > 0)
            x1, x2, y = lx[m], lr[m], ly[m]
            # unadjusted
            b0, se0, p0, ci0 = fit_alpha(x1, y)
            # adjusted: + log(mean|r|)
            X = sm.add_constant(np.column_stack([x1, x2]))
            fit = sm.OLS(y, X).fit()
            b1 = float(fit.params[1])
            se1 = float(fit.bse[1])
            p1 = float(fit.pvalues[1])
            ci1 = fit.conf_int()[1].tolist()
            rows.append(
                {
                    "band": band,
                    "metric": met,
                    "n": int(m.sum()),
                    "alpha_unadj": b0,
                    "p_unadj": p0,
                    "alpha_adj": b1,
                    "se_adj": se1,
                    "p_adj": p1,
                    "ci_adj_lo": ci1[0],
                    "ci_adj_hi": ci1[1],
                    "d_alpha": b1 - b0,
                    "beta_meanr": float(fit.params[2]),
                    "p_meanr": float(fit.pvalues[2]),
                    "sign_flip": bool(np.sign(b1) != np.sign(b0)),
                }
            )
            print(
                f"[E4b] {band:5s} {met:18s} n={m.sum():3d} "
                f"α {b0:+.4f} -> {b1:+.4f} (d={b1 - b0:+.4f}) "
                f"p_adj={p1:.3g} meanr β={fit.params[2]:+.3f} "
                f"p={fit.pvalues[2]:.3g}"
            )
    e4b = pd.DataFrame(rows)
    e4b["q_unadj"] = bh(e4b["p_unadj"].to_numpy())
    e4b["q_adj"] = bh(e4b["p_adj"].to_numpy())
    e4b.to_csv(OUTPUT / "robust_edge_adjusted.csv", index=False, float_format="%.6g")
    print(
        "[E4b] sign flips:",
        int(e4b["sign_flip"].sum()),
        "| q_adj<0.05:",
        int((e4b["q_adj"] < 0.05).sum()),
        "/20",
        "| max |d_alpha|:",
        round(float(e4b["d_alpha"].abs().max()), 4),
    )

    # ================= E5σ: n_random 100 vs 20 =================
    rows = []
    for band in BANDS:
        g = sub[sub["band"] == band].merge(
            prim[["participant_id", "age", f"{band}__small_worldness"]],
            on="participant_id",
            how="inner",
        )
        lx = np.log(g["age"].to_numpy(float))
        col100 = f"{band}__small_worldness_100"
        col20 = f"{band}__small_worldness"
        ok = (
            (g[col100].to_numpy(float) > 0)
            & (g[col20].to_numpy(float) > 0)
            & np.isfinite(lx)
        )
        y100 = np.log(g[col100].to_numpy(float)[ok])
        y20 = np.log(g[col20].to_numpy(float)[ok])
        x = lx[ok]
        a100, se1, p1, ci1 = fit_alpha(x, y100)
        a20, se2, p2, ci2 = fit_alpha(x, y20)
        r_pearson = float(stats.pearsonr(y100, y20)[0])
        r_spearman = float(stats.spearmanr(y100, y20)[0])
        # 相对差异
        rel = np.abs(y100 - y20)
        rows.append(
            {
                "band": band,
                "n": int(ok.sum()),
                "alpha_100": a100,
                "se_100": se1,
                "p_100": p1,
                "ci100_lo": ci1[0],
                "ci100_hi": ci1[1],
                "alpha_20": a20,
                "se_20": se2,
                "p_20": p2,
                "ci20_lo": ci2[0],
                "ci20_hi": ci2[1],
                "d_alpha": a100 - a20,
                "r_pearson": r_pearson,
                "r_spearman": r_spearman,
                "median_abs_diff_log": float(np.median(rel)),
                "sign_flip": bool(np.sign(a100) != np.sign(a20)),
            }
        )
        print(
            f"[E5s] {band:5s} n={ok.sum():3d} α20={a20:+.4f} "
            f"α100={a100:+.4f} d={a100 - a20:+.4f} p100={p1:.3g} "
            f"r={r_pearson:.3f} med|Δlogσ|={np.median(rel):.4f}"
        )
    e5 = pd.DataFrame(rows)
    e5["q100"] = bh(e5["p_100"].to_numpy())
    e5["q20"] = bh(e5["p_20"].to_numpy())
    e5.to_csv(OUTPUT / "robust_sigma100.csv", index=False, float_format="%.6g")
    print(
        "[E5s] sign flips:",
        int(e5["sign_flip"].sum()),
        "| max |d_alpha|:",
        round(float(e5["d_alpha"].abs().max()), 4),
        "| q100<0.05:",
        int((e5["q100"] < 0.05).sum()),
        "| q20<0.05:",
        int((e5["q20"] < 0.05).sum()),
    )


if __name__ == "__main__":
    main()
