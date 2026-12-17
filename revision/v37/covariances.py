"""Reconstruct paired window covariance summaries from local HBN EEG.
Participant-specific intermediates must remain outside the public repository.
All inputs are processed from source, including the earlier stratified sample.
"""

import os
import sys
import hashlib
import time
import logging
import warnings
import argparse
from pathlib import Path

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"
os.environ["MNE_USE_NUMBA"] = "false"
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
repo = Path(__file__).resolve().parents[2]
root = Path(os.environ["HBN37_ROOT"]).resolve(strict=True)
out = Path(os.environ.get("HBN37_OUT", root / "results/v37_rerun")).resolve()
if not out.is_relative_to(root / "results") or out.is_relative_to(
    root / "results/tables"
):
    raise RuntimeError("Use a separate results folder.")
if root == repo or root.is_relative_to(repo) or out.resolve().is_relative_to(repo):
    raise RuntimeError(
        "Set HBN37_ROOT to a private project directory outside this checkout."
    )
if not __debug__:
    raise RuntimeError("Do not disable consistency checks.")
out.mkdir(parents=True, exist_ok=True)
k = repo / "code"
data = Path(os.environ["HBN37_EEG"]).resolve(strict=True)
t = root / "results/tables"
local = out / "local_only"
os.environ["NUMBA_CACHE_DIR"] = str(out / "numba_cache")
os.environ["MPLCONFIGDIR"] = str(out / "mpl")
sys.path.insert(0, str(k))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

bands = ["delta", "theta", "alpha", "beta", "gamma"]
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402


def sample():
    # The first 500 rows reproduce the order used to seed S26. The other
    # primary rows and then the 10 QC-only rows have deterministic order.
    full = pd.read_csv(t / "subjects_features_full.csv", usecols=["participant_id", "age", "sex"]).set_index("participant_id")
    primary = pd.read_csv(t / "subjects_features_primary.csv", usecols=["participant_id", "age", "sex"]).set_index("participant_id")
    pilot = pd.read_csv(t / "subsample500.csv").set_index("participant_id")
    audit = pd.read_csv(t / "eyes_closed_audit.csv").set_index("participant_id")
    assert len(full) == 1967 and len(primary) == 1957 and len(pilot) == 500
    assert full.index.is_unique and primary.index.is_unique and pilot.index.is_unique
    assert set(pilot.index) <= set(primary.index) <= set(full.index)
    assert np.allclose(full.loc[primary.index].age, primary.age)
    assert np.allclose(full.loc[pilot.index].age, pilot.age)
    assert (full.loc[primary.index].sex == primary.sex).all()
    full["release"] = audit.release
    assert full.release.notna().all() and full.release.nunique() == 10
    assert (full.loc[pilot.index].release == pilot.release).all()
    order = list(pilot.index) + sorted(primary.index.difference(pilot.index)) + sorted(full.index.difference(primary.index))
    return full.loc[order].reset_index()


def source_path(row):
    return data / row.release / row.participant_id / "eeg" / (row.participant_id + "_task-RestingState_eeg.set")


def fingerprint():
    h = hashlib.sha256()
    for f in (Path(__file__), k/"config/config.yaml", k/"src/preprocess.py", k/"src/covariance.py"):
        h.update(f.read_bytes())
    return h.hexdigest()


def identity(i, row, source, config):
    # Private resume guard. Every baseline is also validated against the
    # corresponding archived feature row before group estimates are made.
    s = source.stat()
    rawkey = (config, i, row.participant_id, row.release, s.st_size, s.st_mtime_ns)
    return hashlib.sha256(repr(rawkey).encode()).hexdigest()


def verified(i, row, config):
    target = local / ("cov%04d.npz" % i)
    if not target.exists():
        return False
    with np.load(target, allow_pickle=False) as z:
        assert z["key"].item() == identity(i, row, source_path(row), config), "Incompatible checkpoint. Use a separate output folder."
    return True


def initialize():
    global mne, pp, cv, net, cfg, pc, sub, limits, cfg_hash
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    import mne
    import yaml

    mne.set_log_level("ERROR")
    from src import covariance as cv, preprocess as pp, network as net
    from threadpoolctl import threadpool_limits

    limits = threadpool_limits(limits=1)
    sub = sample()
    cfg_hash = fingerprint()
    cfg = yaml.safe_load((k / "config/config.yaml").read_text(encoding="utf-8-sig"))
    pc = cfg["preprocess"]


def estimate(block):
    # Use the unshifted estimator directly. The three shifts share eigenvectors.
    from sklearn.covariance import LedoitWolf
    x = np.stack([
        LedoitWolf(store_precision=False, assume_centered=False).fit(
            seg[:, start:start + 1000].T
        ).covariance_
        for seg in block for start in range(0, seg.shape[1] - 999, 500)
    ])
    eig, vec = np.linalg.eigh(x)
    if not (np.all(eig > 0) and np.isfinite(eig).all()):
        raise FloatingPointError("Non-positive or invalid eigenvalue")
    from scipy.linalg import expm

    mats = []
    for shift in [1.0e-10, 0.0, 1.0e-11]:
        logmean = (
            (vec * np.log(eig + shift)[:, None, :]) @ vec.transpose(0, 2, 1)
        ).mean(axis=0)
        c = expm(logmean)
        assert np.isfinite(c).all()
        mats.append(c)
    return mats


def runone(idx):
    try:
        target = local / ("cov%04d.npz" % idx)
        row = sub.iloc[idx]
        fname = source_path(row)
        key = identity(idx, row, fname, cfg_hash)
        raw, segs = pp.read_subject_eeg(
            fname,
            **{
                a: pc[a]
                for a in [
                    "l_freq",
                    "h_freq",
                    "notch_filter",
                    "eyes_closed_event",
                    "eyes_closed_duration",
                    "eyes_closed_trim",
                    "reject_bad_channels",
                ]
            },
            drop_channels=("Cz",),
        )
        assert raw is not None and len(segs) > 0 and raw.info["sfreq"] == 500
        picks = mne.pick_types(raw.info, eeg=True)
        assert len(picks) == 128
        assert all(
            raw.info["chs"][j]["unit"] == mne.io.constants.FIFF.FIFF_UNIT_V
            for j in picks
        )
        assert all(b - a == 19000 for a, b in segs)
        assert [raw.ch_names[j] for j in picks] == [f"E{i}" for i in range(1,129)]
        mat = []
        for band in bands:
            block = pp.split_bands(raw, segs, cfg["bands"], [band])[band]
            mat.append(estimate(block))
            del block
        del raw
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, cov=np.array(mat), intervals=len(segs), key=key)
        os.replace(temp, target)
        return idx, "ok"
    except Exception as e:
        import traceback

        return idx, type(e).__name__ + ":" + ",".join(
            str(a.lineno) for a in traceback.extract_tb(e.__traceback__)
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=1967)
    a = ap.parse_args()
    out.mkdir(exist_ok=True, parents=True)
    local.mkdir(exist_ok=True, parents=True)
    for p in ("mpl", "numba_cache"):
        (out / p).mkdir(exist_ok=True)
    df = sample()
    # Work in release order to reduce disk seeks. Never print identifying information.
    ids = df.sort_values(["release", "participant_id"]).index.tolist()[: a.limit]
    config = fingerprint()
    ids = [i for i in ids if not verified(i, df.iloc[i], config)]
    start = time.monotonic()
    print("paired reconstruction", len(ids), "remaining, workers", a.jobs, flush=True)
    bad = []
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=initialize) as ex:
        pending = [ex.submit(runone, i) for i in ids]
        for j, res in enumerate(as_completed(pending), 1):
            idx, status = res.result()
            if status not in ("ok", "cached"):
                bad.append([idx, status])
                print("failure", idx, status, flush=True)
            if j < 4 or j % 10 == 0 or j == len(ids):
                print(
                    "processed",
                    j,
                    "of",
                    len(ids),
                    "failures",
                    len(bad),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if len(bad) >= 4 and j <= 10:
                for x in pending:
                    x.cancel()
                break
    assert not bad
