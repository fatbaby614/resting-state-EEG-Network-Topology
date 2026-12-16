"""Paired EEG reprocessing. Local row-order checkpoints are never distributed.
Requires the verified subsample500 and the original EEG pipeline at 32c7e04.
Use the same preprocessing as the main analysis. Only the diagonal loading changes.
"""

import os
import sys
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
k = repo / "code"
data = Path(os.environ["HBN36_EEG"]).resolve(strict=True)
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
    sub = pd.read_csv(t / "subsample500.csv")
    a = pd.read_csv(t / "eyes_closed_audit.csv")
    assert len(sub) == sub.participant_id.nunique() == 500
    assert sub.participant_id.isin(
        pd.read_csv(t / "subjects_features_primary.csv").participant_id
    ).all()
    assert (
        a.set_index("participant_id").loc[sub.participant_id, "release"].values
        == sub.release.values
    ).all()
    return sub


def initialize():
    global mne, pp, cv, net, cfg, pc, sub, limits
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    import mne
    import yaml

    mne.set_log_level("ERROR")
    from src import covariance as cv, preprocess as pp, network as net
    from threadpoolctl import threadpool_limits

    limits = threadpool_limits(limits=1)
    sub = sample()
    cfg = yaml.safe_load((k / "config/config.yaml").read_text(encoding="utf-8-sig"))
    pc = cfg["preprocess"]


def estimate(block, direct=False):
    # Capture the original LW estimates. Isotropic shifts preserve eigenvectors.
    # Eigh gives the symmetric matrix logs directly and avoids repeated decompositions.
    if direct:
        # Very low power windows can lose precision when subtracting a fixed shift.
        # In that case, repeat the full record directly from the unshifted estimator.
        from sklearn.covariance import LedoitWolf

        x = np.stack(
            [
                LedoitWolf(store_precision=False, assume_centered=False)
                .fit(seg[:, start : start + 1000].T)
                .covariance_
                for seg in block
                for start in range(0, seg.shape[1] - 999, 500)
            ]
        )
    else:
        retained = []
        fun = cv._log_euclidean_mean

        def get(mats):
            retained.append(mats)
            return None

        try:
            cv._log_euclidean_mean = get
            cv.estimate_covariance(
                block, 1000, 0.5, method="ledoit_wolf", riemann_mean=True
            )
        finally:
            cv._log_euclidean_mean = fun
        assert len(retained) == 1
        x = retained[0] - 1.0e-10 * np.eye(128)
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
        if target.is_file():
            with np.load(target) as z:
                assert z["cov"].shape == (5, 3, 128, 128)
            return idx, "cached"
        row = sub.iloc[idx]
        pid = row.participant_id
        fname = data / row.release / pid / "eeg" / (pid + "_task-RestingState_eeg.set")
        assert fname.exists()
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
        for direct in (False, True):
            try:
                mat = []
                for band in bands:
                    block = pp.split_bands(raw, segs, cfg["bands"], [band])[band]
                    mat.append(estimate(block, direct))
                    del block
                break
            except FloatingPointError:
                if direct:
                    raise
        del raw
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, cov=np.array(mat), intervals=len(segs))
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
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()
    out.mkdir(exist_ok=True, parents=True)
    local.mkdir(exist_ok=True, parents=True)
    for p in ("mpl", "numba_cache"):
        (out / p).mkdir(exist_ok=True)
    df = sample()
    # Work in release order to reduce disk seeks. Never print identifying information.
    ids = df.sort_values(["release", "participant_id"]).index.tolist()[: a.limit]
    ids = [i for i in ids if not (local / ("cov%04d.npz" % i)).exists()]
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
            if len(bad) >= 8 and j <= 10:
                for x in pending:
                    x.cancel()
                break
    assert not bad
