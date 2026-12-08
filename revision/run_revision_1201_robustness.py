# -*- coding: utf-8 -*-
"""1201 修订补充实验（本地可跑部分）：
E1  20 个主拟合的 HC3 异方差稳健 + bootstrap 对照
E2  10 例退化网络逐例删除影响轨迹（leave-one-out）
E3  QC 排除的年龄相关选择敏感性（logistic 纳入模型 + IPCW 加权重估）
E6  性别调整对照拟合

输出（--out）:
  robust_hc3_bootstrap_primary.csv
  influence_summary.csv
  robust_ipcw_primary.csv
  robust_sex_adjusted_primary.csv
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from paths import INPUT as TAB, OUTPUT

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
METS = ["small_worldness", "global_efficiency", "local_efficiency", "modularity"]
RNG = np.random.default_rng(20251201)


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def ols_alpha(lx, ly):
    """闭式斜率/截距。"""
    n = len(lx)
    mx, my = lx.mean(), ly.mean()
    sxx = ((lx - mx) ** 2).sum()
    sxy = ((lx - mx) * (ly - my)).sum()
    b = sxy / sxx
    a = my - b * mx
    resid = ly - (a + b * lx)
    return b, a, resid, mx, sxx, n


def hc3(lx, ly):
    """HC3 稳健 SE 的 OLS。返回 alpha, se, p, ci。"""
    b, a, resid, mx, sxx, n = ols_alpha(lx, ly)
    hat = 1.0 / n + (lx - mx) ** 2 / sxx  # 简单线性回归杠杆值
    u = resid / (1.0 - hat)
    meat = (((lx - mx) ** 2) * (u**2)).sum()
    var_b = meat / (sxx**2)
    se = np.sqrt(var_b)
    t = b / se
    p = 2 * stats.t.sf(abs(t), n - 2)
    ci = (b - stats.t.ppf(0.975, n - 2) * se, b + stats.t.ppf(0.975, n - 2) * se)
    return b, se, p, ci


def boot_alpha(lx, ly, B=2000):
    n = len(lx)
    idx = RNG.integers(0, n, size=(B, n))
    lx_s, ly_s = lx[idx], ly[idx]
    mx = lx_s.mean(axis=1)
    my = ly_s.mean(axis=1)
    sxx = ((lx_s - mx[:, None]) ** 2).sum(axis=1)
    sxy = ((lx_s - mx[:, None]) * (ly_s - my[:, None])).sum(axis=1)
    al = sxy / sxx
    return np.percentile(al, 2.5), np.percentile(al, 97.5)


# ---------------------------------------------------------------- E1
def e1():
    S = pd.read_csv(TAB / "tae_summary_primary.csv")
    F = pd.read_csv(TAB / "tae_fit_diagnostics_primary.csv")
    df = pd.read_csv(TAB / "subjects_features_primary.csv")
    rows = []
    for _, r in S.iterrows():
        col = f"{r['band']}__{r['metric']}"
        x = df["age"].to_numpy(float)
        y = df[col].to_numpy(float)
        m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        lx, ly = np.log(x[m]), np.log(y[m])
        b_h, se_h, p_h, ci_h = hc3(lx, ly)
        lo_b, hi_b = boot_alpha(lx, ly, B=2000)
        rows.append(
            {
                "band": r["band"],
                "metric": r["metric"],
                "n": int(m.sum()),
                "alpha_ols": r["alpha"],
                "ci_ols_lo": r["alpha_lo"],
                "ci_ols_hi": r["alpha_hi"],
                "alpha_hc3": b_h,
                "se_hc3": se_h,
                "ci_hc3_lo": ci_h[0],
                "ci_hc3_hi": ci_h[1],
                "p_hc3": p_h,
                "boot_lo": lo_b,
                "boot_hi": hi_b,
                "resid_kurtosis": float(
                    F[(F["band"] == r["band"]) & (F["metric"] == r["metric"])][
                        "resid_kurtosis"
                    ].iloc[0]
                ),
                "d_alpha_hc3": b_h - r["alpha"],
                "ci_contains_ols": bool(ci_h[0] <= r["alpha"] <= ci_h[1]),
            }
        )
    out = pd.DataFrame(rows)
    out["q_hc3"] = bh(out["p_hc3"])
    out.to_csv(
        OUTPUT / "robust_hc3_bootstrap_primary.csv", index=False, float_format="%.6g"
    )
    print(
        "[E1] n=",
        len(out),
        "| max |d_alpha| hc3 =",
        round(float(out["d_alpha_hc3"].abs().max()), 4),
        "| HC3 CI 含 OLS α:",
        out["ci_contains_ols"].sum(),
        "/20",
        "| q<0.05:",
        (out["q_hc3"] < 0.05).sum(),
    )


# ---------------------------------------------------------------- E2
def e2():
    # Start with the full cohort, never the primary fits. Only aggregate values leave this step.
    from influence import influence

    influence(TAB, OUTPUT)


# ---------------------------------------------------------------- E3
def e3():
    a = pd.read_csv(TAB / "eyes_closed_audit.csv")
    a["included"] = a["in_paper_sample"].astype(bool)
    a["log_age"] = np.log(a["age"].astype(float))
    dummies = pd.get_dummies(a["release"], prefix="rel", drop_first=True).astype(float)
    X = pd.concat([a[["log_age"]], dummies], axis=1)
    X = sm.add_constant(X)
    model = sm.Logit(a["included"].astype(float), X).fit(disp=0)
    p_hat = model.predict(X)
    print(
        "[E3] 纳入模型 pseudo-R2 =",
        round(model.prsquared, 4),
        "| log_age coef =",
        round(model.params["log_age"], 4),
        "p =",
        f"{model.pvalues['log_age']:.3g}",
    )
    # c-statistic
    yv = a["included"].astype(float).to_numpy()
    cstat = (
        stats.rankdata(p_hat)[yv == 1].sum()
        - (yv == 1).sum() * ((yv == 1).sum() + 1) / 2
    ) / ((yv == 1).sum() * (yv == 0).sum())
    print("[E3] c-stat =", round(float(cstat), 4))

    # IPCW：仅在纳入者上，权重 = 1/p̂
    df = pd.read_csv(TAB / "subjects_features_primary.csv")
    df["participant_id"] = df["participant_id"].astype(str)
    wdf = df.merge(
        a[["participant_id"]].assign(p_hat=p_hat), on="participant_id", how="left"
    )
    wdf["w"] = 1.0 / wdf["p_hat"]
    print(
        "[E3] 权重: min/median/max =",
        round(wdf["w"].min(), 3),
        round(wdf["w"].median(), 3),
        round(wdf["w"].max(), 3),
    )

    S = pd.read_csv(TAB / "tae_summary_primary.csv")
    rows = []
    for _, r in S.iterrows():
        col = f"{r['band']}__{r['metric']}"
        x = wdf["age"].to_numpy(float)
        y = wdf[col].to_numpy(float)
        w = wdf["w"].to_numpy(float)
        m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
        lx, ly, ww = np.log(x[m]), np.log(y[m]), w[m]
        # 加权 OLS 闭式解
        sw = ww.sum()
        mx = (ww * lx).sum() / sw
        my = (ww * ly).sum() / sw
        sxx = (ww * (lx - mx) ** 2).sum()
        sxy = (ww * (lx - mx) * (ly - my)).sum()
        b_w = sxy / sxx
        # 加权残差方差 -> 加权模型 SE（仅描述用）
        resid = ly - (my + b_w * (lx - mx))
        var = (ww * resid**2).sum() / (m.sum() - 2)  # WLS residual degrees of freedom
        se_w = np.sqrt(var / sxx)
        rows.append(
            {
                "band": r["band"],
                "metric": r["metric"],
                "n": int(m.sum()),
                "alpha_unweighted": r["alpha"],
                "alpha_ipcw": b_w,
                "d_alpha": b_w - r["alpha"],
                "se_ipcw": se_w,
                "p_ipcw": 2 * stats.t.sf(abs(b_w / se_w), m.sum() - 2),
            }
        )
    out = pd.DataFrame(rows)
    out["q_ipcw"] = bh(out["p_ipcw"])
    out.to_csv(OUTPUT / "robust_ipcw_primary.csv", index=False, float_format="%.6g")
    print(
        "[E3] max |d_alpha| =",
        round(float(out["d_alpha"].abs().max()), 4),
        "| q<0.05:",
        (out["q_ipcw"] < 0.05).sum(),
        "/20",
        "| sign flips:",
        (np.sign(out["alpha_ipcw"]) != np.sign(out["alpha_unweighted"])).sum(),
    )
    model.summary2().tables[1].to_csv(OUTPUT / "robust_ipcw_model.csv")


# ---------------------------------------------------------------- E6
def e6():
    df = pd.read_csv(TAB / "subjects_features_primary.csv")
    S = pd.read_csv(TAB / "tae_summary_primary.csv")
    sex = (df["sex"].astype(str).str.upper() == "F").astype(float).to_numpy()
    rows = []
    for _, r in S.iterrows():
        col = f"{r['band']}__{r['metric']}"
        x = df["age"].to_numpy(float)
        y = df[col].to_numpy(float)
        m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        lx, ly = np.log(x[m]), np.log(y[m])
        s = sex[m]
        # base
        b0, _, _ = stats.linregress(lx, ly)[:3]
        # 调整性别：log(y) ~ log(age) + female
        X = sm.add_constant(np.column_stack([lx, s]))
        fit = sm.OLS(ly, X).fit()
        rows.append(
            {
                "band": r["band"],
                "metric": r["metric"],
                "n": int(m.sum()),
                "alpha_base": b0,
                "alpha_sexadj": fit.params[1],
                "d_alpha": fit.params[1] - b0,
                "se_sexadj": fit.bse[1],
                "p_alpha_sexadj": fit.pvalues[1],
                "beta_sex": fit.params[2],
                "p_sex": fit.pvalues[2],
            }
        )
    out = pd.DataFrame(rows)
    out["q_alpha"] = bh(out["p_alpha_sexadj"])
    out.to_csv(
        OUTPUT / "robust_sex_adjusted_primary.csv", index=False, float_format="%.6g"
    )
    print(
        "[E6] max |d_alpha| =",
        round(float(out["d_alpha"].abs().max()), 4),
        "| α q<0.05:",
        (out["q_alpha"] < 0.05).sum(),
        "/20",
        "| sex 显著(p<0.05):",
        (out["p_sex"] < 0.05).sum(),
        "/20",
    )


if __name__ == "__main__":
    e1()
    e2()
    e3()
    e6()
    print("DONE")
