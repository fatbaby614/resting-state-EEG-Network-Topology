"""Offline checks on aggregate results. Requires Python 3.10+, standard library only."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, correlation

SNAPSHOT = Path(__file__).resolve().parents[1] / "results" / "revision"
COUNTS = {
    "release_sensitivity": 20,
    "leave_one_release_out": 200,
    "age_density_sensitivity": 4,
    "node_count_sensitivity_summary": 3,
    "edge_collinearity": 5,
    "observed_clustering": 5,
    "global_summary": 40,
    "lobe_summary": 50,
    "model_comparison": 100,
    "qc_comparison": 1,
    "omnibus": 20,
    "pairs": 200,
    "audit_omnibus": 20,
    "audit_pairs": 200,
    "matched": 50,
    "robust_hc3_bootstrap_primary": 20,
    "influence_summary": 20,
    "robust_ipcw_primary": 20,
    "robust_sex_adjusted_primary": 20,
    "robust_edge_r_slope": 10,
    "robust_edge_adjusted": 20,
    "robust_sigma100": 5,
    "robust_cc_composition": 10,
    "robust_cc_tests": 5,
    "csd_sub500_alphas": 20,
    "csd_sub500_sensor_matched": 20,
    "lobe_gt_vs_primary": 50,
}


def read(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != COUNTS[name]:
        raise ValueError(f"Unexpected record count in {name}")
    return rows


def bh(rows, p="p", q="q", tol=1e-8):
    best = 1.0
    for rank, row in reversed(
        list(enumerate(sorted(rows, key=lambda r: float(r[p])), 1))
    ):
        best = min(best, len(rows) * float(row[p]) / rank)
        if not math.isclose(best, float(row[q]), rel_tol=tol, abs_tol=1e-300):
            raise ValueError(f"BH mismatch: {row}")


def compare(root):
    for name in COUNTS:
        ref = read(SNAPSHOT, name)
        new = read(root, name)
        for i, (a, b) in enumerate(zip(ref, new), 1):
            if a.keys() != b.keys():
                raise ValueError(name + " columns")
            for k, v in a.items():
                if v == b[k]:
                    continue
                try:
                    ok = math.isclose(
                        float(v),
                        float(b[k]),
                        rel_tol=1e-6,
                        abs_tol=1e-12
                        if not k.startswith(("p", "q", "jack", "check"))
                        else 1e-300,
                    )
                except ValueError:
                    ok = False
                if not ok:
                    raise ValueError(f"Difference at {name}, row {i}, {k}")
    print("Recomputed aggregates agree with all reference files.")


def check():
    data = {k: read(SNAPSHOT, k) for k in COUNTS}
    for group, n, glob, omni, pairs in [
        ("primary", 1957, 15, 9, 46),
        ("full", 1967, 13, 5, 11),
    ]:
        x = [r for r in data["global_summary"] if r["group"] == group]
        assert len(x) == 20 and all(int(r["n"]) == n for r in x)
        bh(x, q="q_fdr")
        assert sum(float(r["q_fdr"]) < 0.05 for r in x) == glob
        if group == "primary":
            assert sum(float(r["alpha"]) < 0 for r in x) == 19
        for name, count, size in [("omnibus", omni, 10), ("pairs", pairs, 100)]:
            rows = [r for r in data[name] if r["group"] == group]
            audited = [r for r in data["audit_" + name] if r["group"] == group]
            assert len(rows) == len(audited) == size
            bh(rows)
            bh(audited, "jack", "jack_q")
            assert sum(float(r["q"]) < 0.05 for r in rows) == count
            for r, a in zip(rows, audited):
                assert all(
                    r[k] == a[k]
                    or (
                        k in {"p", "q", "F", "diff", "se"}
                        and math.isclose(
                            float(r[k]), float(a[k]), rel_tol=1e-8, abs_tol=1e-15
                        )
                    )
                    for k in r
                )
                assert math.isclose(float(a["p"]), float(a["check"]), rel_tol=1e-7)
                assert (float(r["q"]) < 0.05) == (float(a["jack_q"]) < 0.05)
            if name == "omnibus":
                assert (
                    sum(
                        float(r["q"]) < 0.05 and r["metric"] == "global_efficiency"
                        for r in rows
                    )
                    == 5
                )
        print(group, "global, omnibus, pairwise discoveries:", glob, omni, pairs)
    x = data["influence_summary"]
    assert all(int(r["sign_flips"]) == 0 for r in x)
    assert round(max(float(r["max_abs_change"]) for r in x), 3) == 0.084
    ref = {
        (r["group"], r["band"], r["metric"]): float(r["alpha"])
        for r in data["global_summary"]
    }
    for r in x:
        for group, col in [("primary", "alpha_joint"), ("full", "alpha_full")]:
            assert math.isclose(
                float(r[col]), ref[group, r["band"], r["metric"]], abs_tol=1e-10
            )
    c = data["csd_sub500_alphas"]
    assert all(int(r["n"]) == 488 for r in c + data["csd_sub500_sensor_matched"])
    assert sum(float(r["alpha"]) * float(r["alpha_sensor488"]) < 0 for r in c) == 14
    assert [sum(float(r[k]) < 0.05 for r in c) for k in ["q_fdr", "q_sensor488"]] == [
        11,
        10,
    ]
    for key, x, y, num, r0 in [
        ("matched", "capped", "plain", 46, 0.96),
        ("lobe_gt_vs_primary", "alpha_prim", "alpha_gt", 45, 0.90),
    ]:
        a = [float(r[x]) for r in data[key]]
        b = [float(r[y]) for r in data[key]]
        assert (
            sum(i * j > 0 for i, j in zip(a, b)) == num
            and round(correlation(a, b), 2) == r0
        )
        print(
            key,
            "r, same signs, median absolute difference:",
            round(correlation(a, b), 4),
            num,
            round(median(abs(i - j) for i, j in zip(a, b)), 4),
        )
    for key, p, q, count in [
        ("robust_hc3_bootstrap_primary", "p_hc3", "q_hc3", 15),
        ("robust_ipcw_primary", "p_ipcw", "q_ipcw", 15),
        ("robust_sex_adjusted_primary", "p_alpha_sexadj", "q_alpha", 16),
        ("robust_edge_adjusted", "p_adj", "q_adj", 8),
        ("lobe_summary", "p", "q_fdr", 44),
    ]:
        bh(data[key], p, q, 2e-5)
        assert sum(float(r[q]) < 0.05 for r in data[key]) == count
    releases = data["release_sensitivity"]
    omissions = data["leave_one_release_out"]
    for row in releases:
        omitted = [
            float(r["alpha"])
            for r in omissions
            if (r["band"], r["metric"]) == (row["band"], row["metric"])
        ]
        assert len(omitted) == 10 and int(row["n"]) == 1967
        for key, expected in [
            ("loo_mean", sum(omitted) / 10),
            ("loo_min", min(omitted)),
            ("loo_max", max(omitted)),
        ]:
            assert math.isclose(float(row[key]), expected, rel_tol=1e-10)
    for r in data["age_density_sensitivity"]:
        assert int(r["n"]) == 1967 and round(float(r["effective_n"]), 2) == 491.61
        assert math.isclose(
            float(r["weighted"]) - float(r["baseline"]),
            float(r["change"]),
            abs_tol=1e-12,
        )
    for r in data["edge_collinearity"]:
        assert int(r["n"]) == 499 and math.isclose(
            float(r["vif"]), 1 / (1 - float(r["r"]) ** 2)
        )
    assert {r["analysis"] for r in data["node_count_sensitivity_summary"]} == {
        "WLS",
        "OLS-HC3",
        "Spearman",
    }
    bh(data["observed_clustering"])
    assert all(int(r["n"]) == 1957 for r in data["observed_clustering"])
    print("All 27 aggregate files passed verification.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--compare",
        type=Path,
        help="Compare a new complete run against the aggregate snapshot.",
    )
    args = cli.parse_args()
    check()
    if args.compare:
        compare(args.compare)
