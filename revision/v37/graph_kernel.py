"""Fast, reproducible unweighted degree swaps on weighted, undirected graphs.

Implements the node-pair and neighbor draw rules of NetworkX 3.5, including
the insertion order of neighbors, default weight on a newly added link and
retry on the *partially swapped* graph. See validate_null.py for direct tests.
The path and triangle routines use all 128 nodes (or all nodes of the region).
"""
import os
os.environ["NUMBA_DISABLE_JIT"] = "0"

import random
import math
import numpy as np
from numba import njit


def words(seed, size):
    # CPython and NumPy RandomState can consume the same MT19937 stream.
    state = random.Random(int(seed)).getstate()[1]
    r = np.random.RandomState(0)
    r.set_state(("MT19937", np.array(state[:-1], dtype=np.uint32), state[-1], 0, 0.0))
    return r.randint(0, 2**32, size=size, dtype=np.uint32)


@njit(cache=True)
def draw_node(cdf, buf, ptr):
    a = (buf[ptr] >> 5) * 67108864.0 + (buf[ptr + 1] >> 6)
    r = a / 9007199254740992.0
    lo = 0
    hi = len(cdf)
    while lo < hi:
        k = (lo + hi) // 2
        if cdf[k] < r:
            lo = k + 1
        else:
            hi = k
    return lo - 1


@njit(cache=True)
def draw_position(d, buf, ptr):
    bits = 0
    size = d
    while size:
        bits += 1
        size >>= 1
    while ptr < len(buf):
        k = np.int64(buf[ptr] >> (32 - bits))
        ptr += 1
        if k < d:
            return k, ptr
    return -1, -1


@njit(cache=True)
def move(neigh, d, src, old, new):
    k = 0
    while k < d[src] and neigh[src, k] != old:
        k += 1
    assert k < d[src]
    for j in range(k, d[src] - 1):
        neigh[src, j] = neigh[src, j + 1]
    neigh[src, d[src] - 1] = new


@njit(cache=True)
def rewire(w, neigh, d, cdf, target, buf, ptr):
    """Return next buffer position, or -1 for a short buffer, -2 on swap failure."""
    for round_id in range(2):
        swaps = 0
        tries = 0
        want = target if round_id == 0 else max(5, target // 4)
        failed = False
        while swaps < want:
            if ptr < 0 or ptr + 4 >= len(buf):
                return -1
            u = draw_node(cdf, buf, ptr)
            x = draw_node(cdf, buf, ptr + 2)
            ptr += 4
            if u == x:
                continue
            assert d[u] > 0 and d[x] > 0
            a, ptr = draw_position(d[u], buf, ptr)
            if ptr < 0:
                return -1
            b, ptr = draw_position(d[x], buf, ptr)
            if ptr < 0:
                return -1
            v = neigh[u, a]
            y = neigh[x, b]
            if v == y:
                continue
            if w[u, x] == 0.0 and w[v, y] == 0.0:
                move(neigh, d, u, v, x)
                move(neigh, d, x, y, u)
                move(neigh, d, v, u, y)
                move(neigh, d, y, x, v)
                w[u, x] = w[x, u] = w[v, y] = w[y, v] = 1.0
                w[u, v] = w[v, u] = w[x, y] = w[y, x] = 0.0
                swaps += 1
            if tries >= 20 * target:
                failed = True
                break
            tries += 1
        if not failed:
            return ptr
    return -2


@njit(cache=True)
def initial(w):
    n = len(w)
    neigh = np.empty((n, n), dtype=np.int32)
    d = np.zeros(n, dtype=np.int32)
    for i in range(n):
        for j in range(n):
            if w[i, j] > 0:
                neigh[i, d[i]] = j
                d[i] += 1
    cdf = np.zeros(n + 1)
    s = d.sum()
    if s:
        for i in range(n):
            cdf[i + 1] = cdf[i] + d[i] / s
    return neigh, d, cdf


@njit(cache=True)
def paths(w):
    """Return the reachable mean length, mean inverse length and reachable fraction."""
    n = len(w)
    d = np.empty((n,n))
    for i in range(n):
        for j in range(n):
            d[i,j] = 1. / w[i,j] if w[i,j] > 0 else np.inf
        d[i,i] = 0.
    for k in range(n):
        for i in range(n):
            t = d[i,k]
            if not np.isfinite(t) or i == k:
                continue
            for j in range(n):
                d[i,j] = min(d[i,j], t + d[k,j])
    l, e, count = 0., 0., 0
    for i in range(n):
        for j in range(n):
            if i != j and np.isfinite(d[i,j]):
                count += 1
                l += d[i,j]
                e += 1. / d[i,j]
    if count == 0:
        return 0., 0., 0.
    return l/count, e/count, count/(n*(n-1))


@njit(cache=True)
def local_efficiency(w):
    neigh, d, _ = initial(w)
    total = 0.
    used = 0
    for i in range(len(w)):
        if d[i] < 2:
            continue
        sub = np.empty((d[i], d[i]))
        for a in range(d[i]):
            for b in range(d[i]):
                sub[a,b] = w[neigh[i,a],neigh[i,b]]
        _, e, reach = paths(sub)
        if reach:
            total += e
            used += 1
    return total / used if used else 0.


@njit(cache=True)
def cluster(w, d):
    n = len(w)
    vmax = np.max(w)
    if vmax == 0.:
        return 0.
    u = np.zeros_like(w)
    for i in range(n):
        for j in range(i):
            if w[i,j] > 0:
                u[i,j] = u[j,i] = np.cbrt(w[i,j] / vmax)
    triangle = np.zeros(n)
    for i in range(n):
        for j in range(i):
            if u[i,j] > 0:
                for k in range(j):
                    if u[i,k] > 0 and u[j,k] > 0:
                        val = 2. * u[i,j] * u[i,k] * u[j,k]
                        triangle[i] += val
                        triangle[j] += val
                        triangle[k] += val
    total = 0.
    for i in range(n):
        total += triangle[i] / max(1, d[i]*(d[i]-1))
    return total / n


@njit(cache=True)
def ensemble(w, buf, count, return_graphs):
    n = len(w)
    neigh, degree, cdf = initial(w)
    target = max(20,int(degree.sum()//2))
    stats = np.zeros((count,3))
    matrices = np.empty((count if return_graphs else 0, n,n))
    ptr, done = 0, 0
    for it in range(count):
        v = w.copy()
        ptr = rewire(v, neigh.copy(), degree, cdf, target, buf, ptr)
        if ptr < 0:
            break
        stats[it,0] = cluster(v, degree)
        stats[it,1] = paths(v)[0]
        stats[it,2] = np.sum(v==1.)/degree.sum()
        if return_graphs:
            matrices[it] = v
        done += 1
    return stats[:done], matrices[:done], ptr


def references(w, seed, keep=False, count=20):
    edges = np.count_nonzero(w) // 2
    if edges < 3:
        return np.empty((0,3)),np.empty((0,len(w),len(w)))
    size = max(20,edges) * count * (36 if len(w)>50 else 45)
    for _ in range(7):
        estimates, graphs, status = ensemble(w, words(seed,size), count, keep)
        if status != -1:
            return estimates, graphs
        size *= 2
    raise RuntimeError("Unexpected random-stream exhaustion")


@njit(cache=True)
def alternative_stats(mats,d):
    out = np.empty((len(mats),2))
    for j in range(len(mats)):
        out[j,0] = cluster(mats[j], d)
        out[j,1] = paths(mats[j])[0]
    return out

