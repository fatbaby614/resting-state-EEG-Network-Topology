"""Direct equivalence check against NetworkX and scipy via the pinned repository code."""
from graphs import kernel, local, cv, nodes, nx, mask, np, run, json, metrics, bands, settings
from src import network as net
import random, argparse, time


def check(w,seed):
    target=max(20,np.count_nonzero(w)//2)
    n=len(w)
    d=np.count_nonzero(w,axis=1)
    assert np.allclose(kernel.cluster(w,d),net._weighted_clustering_coeff(w),atol=1.e-12,rtol=1.e-10)
    assert np.isclose(kernel.paths(w)[1],net.global_efficiency_w(w),rtol=1.e-11,atol=0)
    assert np.isclose(kernel.local_efficiency(w),net.local_efficiency_w(w),rtol=1.e-11,atol=0)
    if target<=20 and d.sum()<6:
        return 0
    r=random.Random(seed)
    g=nx.from_numpy_array(w)
    results,graphs=kernel.references(w,seed,keep=True)
    for j in range(20):
        z=g.copy()
        try:
            nx.double_edge_swap(z,nswap=target,max_tries=target*20,seed=r)
        except nx.NetworkXException:
            try:
                nx.double_edge_swap(z,nswap=max(5,target//4),max_tries=target*20,seed=r)
            except nx.NetworkXException:
                assert j==len(graphs)
                break
        a=nx.to_numpy_array(z,nodelist=list(range(n)),weight='weight')
        assert np.array_equal(graphs[j],a),("Mismatch",n,j)
        assert np.isclose(results[j,1],net._weighted_avg_path_length(a),rtol=1.e-11,atol=0)
        u=np.cbrt(a/a.max())
        assert abs(results[j,0]-np.mean(np.diag(u@u@u)/np.maximum(1,d*(d-1))))<1.e-12
    return len(graphs)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--number',type=int,default=3)
    args=ap.parse_args()
    files=sorted(local.glob('cov????.npz'))[:args.number]
    assert files
    total=0
    for h,file in enumerate(files):
        i=int(file.stem[3:])
        with np.load(file)as f: m=f["cov"]
        for j in range(5):
            c=m[j,(j+h)%3]
            a=np.abs(cv.build_network(c))
            total+=check(a,20261216+5*i+j)
            b=nodes[(j+h)%5]
            total+=check(mask(a[np.ix_(b,b)],.2),20261218+25*i+5*j+(j+h)%5)
        print("validated",h+1,"record(s),",total,"rewired graphs",flush=True)
    w=np.zeros((12,12))
    w[0,1:8]=w[1:8,0]=.6
    assert check(w,3621)==0
    print("early-stop equivalence passed")
