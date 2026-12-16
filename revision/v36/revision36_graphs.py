"""Regenerate graph indices at three levels of diagonal loading from local checkpoints.
Run after or alongside revision36_covariances.py. No individual files are for distribution."""

from revision36_covariances import local, bands
from concurrent.futures import ProcessPoolExecutor
import os
import logging
import warnings
import time
import json
import numpy as np
import networkx as nx

from src import network as net, covariance as cv
from threadpoolctl import threadpool_limits
import random
import argparse

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
limit = threadpool_limits(limits=1)


def ccoef(adj):
    # Onnela weighted clustering averaged over ALL vertices including isolates.
    w = np.abs(adj)
    d = np.count_nonzero(w, axis=0)
    u = np.cbrt(w / w.max())
    numer = np.einsum("ij,ji->i", u @ u, u)
    return float(np.mean(numer / np.maximum(1, d * (d - 1))))


def sigma(adj, seed):
    # Same degree-preserving routine, restart/stop rule and unit-weight default as 32c7e04.
    # Pass a deterministic Python random stream, restarted for each paired condition.
    rng = random.Random(seed)
    c = ccoef(adj)
    path_length = net._weighted_avg_path_length(adj)
    g = net._to_graph(adj, abs_weight=True)
    assert g.number_of_edges() == 1626
    nswap = g.number_of_edges()
    cr = []
    lr = []
    for _ in range(20):
        temp = g.copy()
        try:
            nx.double_edge_swap(temp, nswap=nswap, max_tries=nswap * 20, seed=rng)
        except nx.NetworkXException:
            try:
                nx.double_edge_swap(
                    temp, nswap=max(5, nswap // 4), max_tries=nswap * 20, seed=rng
                )
            except nx.NetworkXException:
                break
        w = nx.to_numpy_array(temp, nodelist=list(range(128)), weight="weight")
        cr.append(ccoef(w))
        lr.append(net._weighted_avg_path_length(w))
    if not cr or c <= 0 or not np.mean(cr) > 0:
        return 0.0, len(cr), c
    return float(c / np.mean(cr) * np.mean(lr) / path_length), len(cr), c


def runidx(i):
    target = local / ("met%04d.json" % i)
    if target.exists():
        return i, "ok", 0.0
    start = time.monotonic()
    try:
        with np.load(local / ("cov%04d.npz" % i)) as f:
            mats = f["cov"]
        output = []
        for j, band in enumerate(bands):
            seed = 20261216 + 5 * i + j
            obs = None
            for op, cov in zip(("base", "omit", "lower"), mats[j]):
                adj = cv.build_network(cov)
                if op == "base":
                    obs = adj
                assert np.isfinite(adj).all() and np.count_nonzero(adj) == 2 * 1626
                e = net.global_efficiency_w(adj)
                el = net.local_efficiency_w(adj)
                q = net.modularity_q(adj)
                sig, nr, cc = sigma(adj, seed)
                if i in (0, 1, 2):
                    assert abs(cc - net._weighted_clustering_coeff(adj)) < 1e-10
                output.append(
                    dict(
                        band=band,
                        setting=op,
                        global_efficiency=e,
                        local_efficiency=el,
                        modularity=q,
                        small_worldness=sig,
                        n_null=nr,
                        clustering=cc,
                        abs_r=float(np.abs(adj).sum() / 3252),
                        overlap=float(np.count_nonzero((obs != 0) & (adj != 0)) / 3252),
                        floored=int(np.sum(np.diag(cov) < 1.0e-12)),
                    )
                )
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(output, allow_nan=False), encoding="utf8")
        os.replace(tmp, target)
        return i, "ok", time.monotonic() - start
    except Exception as exc:
        import traceback

        return (
            i,
            type(exc).__name__
            + " "
            + ",".join(str(a.lineno) for a in traceback.extract_tb(exc.__traceback__)),
            0.0,
        )


if __name__ == "__main__":
    import concurrent.futures as cf

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    done = set(int(p.stem[3:]) for p in local.glob("met????.json"))
    start = time.monotonic()
    bad = []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        pending = set()
        while len(done) < a.total:
            ready = sorted(
                set(int(p.stem[3:]) for p in local.glob("cov????.npz")) - done
            )
            for key in ready:
                if len(pending) + len(done) >= a.total or len(pending) >= a.jobs * 3:
                    break
                if key not in {z.key for z in pending}:
                    x = pool.submit(runidx, key)
                    x.key = key
                    pending.add(x)
            if not pending:
                if a.once or time.monotonic() - start > 5000:
                    break
                time.sleep(4)
                continue
            finished, pending = cf.wait(
                pending, timeout=12, return_when=cf.FIRST_COMPLETED
            )
            for z in finished:
                idx, status, s = z.result()
                done.add(idx)
                if status != "ok":
                    print(idx, status, flush=True)
                    bad.append(idx)
                if len(done) < 4 or len(done) % 10 == 0:
                    print(
                        "graphs",
                        len(done),
                        "elapsed",
                        round(time.monotonic() - start, 2),
                        "last seconds",
                        round(s, 2),
                        "fail",
                        len(bad),
                        flush=True,
                    )
            if len(bad) > 5:
                break
    print("finished", len(done), "failures", len(bad), flush=True)
    assert not bad
