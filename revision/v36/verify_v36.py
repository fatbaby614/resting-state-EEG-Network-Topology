"""Offline verification of the four additional aggregate tables. No EEG or phenotype inputs."""

import argparse
import csv
import math
from pathlib import Path
from collections import Counter, defaultdict

repo = Path(__file__).resolve().parents[2]
reference = repo / "results/v36"


def read(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def bh(p):
    out = [0] * len(p)
    last = 1.0
    for j, idx in reversed(
        list(enumerate(sorted(range(len(p)), key=p.__getitem__), 1))
    ):
        last = min(last, p[idx] * len(p) / j)
        out[idx] = last
    return out


def close(x, y, rel=1e-7, ab=1e-12):
    return math.isclose(float(x), float(y), rel_tol=rel, abs_tol=ab)


def key(z):
    return (z["band"], z["metric"])


def verify(directory):
    files = {
        "selection_sex": 20,
        "retransformation": 100,
        "diagonal_sensitivity": 20,
        "diagonal_edges": 15,
    }
    items = {}
    for stem, n in files.items():
        values = read(directory / (stem + ".csv"))
        assert len(values) == n and all(
            not set(row).intersection(
                {"participant_id", "age", "sex", "subject", "record"}
            )
            for row in values
        )
        items[stem] = values
    sel = items["selection_sex"]
    adjusted = bh([float(r["p"]) for r in sel])
    assert all(close(r["q"], q) for r, q in zip(sel, adjusted))
    prev = {key(r): r for r in read(repo / "results/revision/robust_ipcw_primary.csv")}
    assert set(map(key, sel)) == set(prev)
    for row in sel:
        old = prev[key(row)]
        assert float(row["alpha"]) * float(old["alpha_ipcw"]) > 0
        assert (float(row["q"]) < 0.05) == (float(old["q_ipcw"]) < 0.05)
    print(
        "Selection model: same signs in all 20 fits,",
        sum(q < 0.05 for q in adjusted),
        "passing BH",
    )
    cv = defaultdict(dict)
    for r in items["retransformation"]:
        cv[key(r)][r["model"]] = r
    assert len(cv) == 20 and all(len(v) == 5 for v in cv.values())
    wins = []
    for col in ["ordinary", "sensitivity"]:
        winners = [min(v, key=lambda j: float(v[j][col])) for v in cv.values()]
        wins.append(winners)
        print(col, dict(Counter(winners)))
    assert [w.count("power_law") for w in wins] == [0, 3]
    assert sum(a != b for a, b in zip(*wins)) == 7
    assert all(
        close(x[c]["ordinary"], x[c]["sensitivity"])
        for x in cv.values()
        for c in ("linear", "quadratic")
    )
    tab = items["diagonal_sensitivity"]
    assert set(map(key, tab)) == set(cv)
    ps = []
    qs = []
    for s in ["lower", "omit"]:
        for r in tab:
            assert int(r["n"]) == (499 if r["metric"] == "small_worldness" else 500)
            delta = float(r[s]) - float(r["base"])
            assert close(delta, r[s + "_change"])
            assert float(r[s + "_lo"]) < delta < float(r[s + "_hi"])
            assert close(delta, (float(r[s + "_lo"]) + float(r[s + "_hi"])) / 2)
            assert float(r[s + "_se"]) > 0 and float(r[s + "_ratio"]) > 0
            ps.append(float(r[s + "_p"]))
            qs.append(float(r[s + "_q"]))
        print(
            s,
            "paired changes passing BH",
            sum(float(z[s + "_q"]) < 0.05 for z in tab),
            "sign changes",
            sum(float(z[s]) * float(z["base"]) < 0 for z in tab),
        )
    assert all(
        0 <= p <= q <= 1 and close(q, e, ab=1.0e-250) for p, q, e in zip(ps, qs, bh(ps))
    )
    all_p = [
        float(r[setting + "_common_p"]) for setting in ("lower", "omit") for r in tab
    ]
    all_q = [
        float(r[setting + "_common_q"]) for setting in ("lower", "omit") for r in tab
    ]
    assert all(close(a, z, ab=1.0e-250) for a, z in zip(bh(all_p), all_q))
    assert all((a < 0.05) == (b < 0.05) for a, b in zip(qs, all_q))
    assert all(int(row["common_n"]) == 499 for row in tab)
    for s, expected in (("lower", (2, 10, 1)), ("omit", (17, 12, 11))):
        switches, discoveries, both = 0, 0, 0
        for r in tab:
            base, alt = float(r["base_common"]), float(r[s + "_common"])
            delta = alt - base
            assert close(delta, r[s + "_common_change"])
            assert float(r[s + "_common_lo"]) < delta < float(r[s + "_common_hi"])
            assert float(r[s + "_common_se"]) > 0
            switch, significant = base * alt < 0, float(r[s + "_common_q"]) < 0.05
            switches += switch
            discoveries += significant
            both += switch and significant
        assert (switches, discoveries, both) == expected
        print(s, "common sample: sign changes, paired BH, both", switches, discoveries, both)
    ed = items["diagonal_edges"]
    assert {(z["band"], z["setting"]) for z in ed} == {
        (z["band"], s) for z in tab for s in ("base", "lower", "omit")
    }
    for z in ed:
        assert int(z["n"]) == 500 and 0 <= int(z["n_null_complete"]) <= 500
        assert 0 <= float(z["fraction_floored"]) <= 1
        assert 0 < float(z["median_edge_overlap"]) <= 1
        if z["setting"] == "base":
            assert close(z["median_edge_overlap"], 1)
    return items


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--compare", type=Path)
    args = arg.parse_args()
    assert len(list(reference.glob("*.csv"))) == 4
    items = verify(reference)
    if args.compare:
        rerun = verify(args.compare)
        for f, rows in items.items():
            for a, b in zip(rows, rerun[f], strict=True):
                assert a.keys() == b.keys()
                for col, cell in a.items():
                    if cell == b[col]:
                        continue
                    assert close(cell, b[col], rel=1e-6, ab=1e-10), (f, col)
    print("Verified four additional nonclinical summaries.")
