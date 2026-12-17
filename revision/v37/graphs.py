"""Compute paired global and regional indices. See analysis_plan.md for estimands."""
import argparse
import json
import os
import time
import warnings
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from covariances import out, local, sample, k, bands, fingerprint, verified

# These are graph-only processes. No MNE functions are invoked.
os.environ["NUMBA_DISABLE_JIT"] = "0"
import graph_kernel as kernel
import numpy as np
import networkx as nx
from src import covariance as cv
from threadpoolctl import threadpool_limits

limits = threadpool_limits(limits=1)
warnings.filterwarnings("ignore", category=RuntimeWarning)
LOBE = ["frontal", "central", "temporal", "parietal", "occipital"]
mapping = json.loads((k/"src/lobe_map.json").read_text(encoding="utf-8-sig"))
nodes = [np.array([j for j in range(128) if mapping["E"+str(j+1)]==r]) for r in LOBE]
assert list(map(len,nodes)) == [42,23,12,19,32]
settings = ["base","omit","lower"]
densities = [10,15,20,25,30]
metrics = ["global_efficiency","local_efficiency","modularity","small_worldness"]
cov_config = fingerprint()
digest = hashlib.sha256()
for f in [Path(__file__), Path(kernel.__file__), k/"src/lobe_map.json"]:
    digest.update(f.read_bytes())
graph_config = digest.hexdigest()
iu = np.triu_indices(128,1)


def ratio(c,l,cr,lr):
    return float((c / cr) * (lr / l)) if c>0 and l>0 and cr>0 and lr>0 else 0.


def nulls(w,i,j,l):
    seed = 20261216 + i*5 + j
    degree = np.count_nonzero(w,axis=1)
    c = kernel.cluster(w, degree)
    stats, matrices = kernel.references(w,seed,keep=(j < 2))
    count = len(stats)
    cr,lr,ones = map(float,stats.mean(axis=0)) if count else (0.,0.,0.)
    d = dict(clustering=c, length=l, null_c=cr, null_l=lr, unit_share=ones,
             small_worldness=ratio(c,l,cr,lr), n_null=count)
    if j < 2:
        # Same set of topologies for each weight allocation.
        perm = np.random.default_rng([20261217,i,j,0])
        partial = np.random.default_rng([20261217,i,j,1])
        wvec = w[iu]
        real = wvec>0
        alt = np.zeros((count*2,len(w),len(w)))
        for a,v in enumerate(matrices):
            assert np.array_equal(np.count_nonzero(v,axis=1),degree)
            nz = v[iu]>0
            keep = nz & real
            add = nz & ~real
            gone = real & ~nz
            base = np.zeros_like(wvec)
            base[nz]=perm.permutation(wvec[real])
            some = np.zeros_like(wvec)
            some[keep]=wvec[keep]
            some[add]=partial.permutation(wvec[gone])
            for z,weights in enumerate((base,some)):
                g=alt[2*a+z]
                g[iu]=weights
                g[(iu[1],iu[0])]=weights
                assert abs(weights.sum()-wvec.sum()) < 1e-8
        result = kernel.alternative_stats(alt,degree)
        for z,style in enumerate(["permute","shared"]):
            cr,lr=map(float,result[z::2].mean(axis=0)) if count else (0.,0.)
            d[style+"_c"]=cr
            d[style+"_l"]=lr
            d[style+"_sw"]=ratio(c,l,cr,lr)
    return d


def mask(w,fraction):
    ij=np.triu_indices(len(w),1)
    weights=w[ij]
    take=np.argsort(weights)[::-1][:round(len(weights)*fraction)]
    a=np.zeros_like(w)
    a[ij[0][take],ij[1][take]]=weights[take]
    return a+a.T


def density_check(corr,primary):
    outd=[]
    for density in densities:
        w=primary if density==20 else mask(corr,density/100.)
        _,eff,reach=kernel.paths(w)
        _,binary,br=kernel.paths((w>0).astype(float))
        assert abs(br-reach)<1e-12
        outd.append([eff,reach,binary])
    return outd


def region(w,seed):
    l,eff,reach=kernel.paths(w)
    degree=np.count_nonzero(w,axis=1)
    c=kernel.cluster(w,degree)
    sw,count=0.,0
    # A zero clustering numerator cannot yield a positive small-worldness.
    if c>0 and l>0:
        stats,_=kernel.references(w,seed)
        count=len(stats)
        if count:
            cr,lr,_=stats.mean(axis=0)
            sw=ratio(c,l,cr,lr)
    return [eff,sw,float(degree.sum()/(len(w)*(len(w)-1))),reach,count]


def regional(corr,glob,i,j):
    output=[]
    for region_no,idx in enumerate(nodes):
        seed=20261218+25*i+5*j+region_no
        ix=np.ix_(idx,idx)
        limited=mask(glob[ix],.2)
        separate=mask(corr[ix],.2)
        cap=region(limited,seed)
        standalone=cap if np.array_equal(limited,separate) else region(separate,seed)
        output.append([cap,standalone])
    return output


def calculate(i,mats):
    rows=[]
    for j,band in enumerate(bands):
        base=None
        for op,cov in zip(settings,mats[j],strict=True):
            corr=np.abs(cv.cov_to_correlation(cov))
            w=mask(corr,.20)
            if op=="base":
                base=w
            assert np.isfinite(w).all() and np.count_nonzero(w)==3252
            l,eff,reach=kernel.paths(w)
            G=nx.from_numpy_array(w)
            comm=nx.community.greedy_modularity_communities(G,weight="weight")
            modularity=nx.community.modularity(G,comm,weight="weight")
            row=dict(band=band,setting=op,global_efficiency=eff,local_efficiency=kernel.local_efficiency(w),
                     modularity=float(modularity),abs_r=float(w.sum()/3252),
                     overlap=float(np.count_nonzero((base!=0)&(w!=0))/3252),floored=int(np.sum(np.diag(cov)<1e-12)),
                     median_uv2=float(np.median(np.diag(cov))*1e12),reach=reach,
                     isolated=int(np.sum(np.count_nonzero(w,axis=1)==0)))
            row.update(nulls(w,i,j,l))
            if j<2:
                row["density"]=density_check(corr,w)
            if op=="omit":
                sd=np.sqrt(cov.diagonal())
                assert np.isfinite(sd).all() and sd.min()>0
                raw=np.minimum(1.,np.abs(cov)/np.outer(sd,sd))
                row["unfloored_eff"]=kernel.paths(mask(raw,.20))[1]
            row["region"]=regional(corr,w,i,j)
            rows.append(row)
    return rows


def run(i):
    then=time.monotonic()
    path=local/f"met{i:04d}.json"
    with np.load(local/f"cov{i:04d}.npz",allow_pickle=False)as f:
        key=f['key'].item()
        mats=f["cov"]
    assert mats.shape==(5,3,128,128)
    if path.exists():
        old=json.loads(path.read_text(encoding="utf8"))
        assert old["key"]==key and old["graph"]==graph_config
        return i,0.
    result=dict(key=key,graph=graph_config,metrics=calculate(i,mats))
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False,separators=(',',':')),encoding="utf8")
    os.replace(tmp,path)
    return i,time.monotonic()-then


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=5)
    parser.add_argument("--follow",action="store_true",help="Wait for missing EEG checkpoints in a concurrent reconstruction.")
    parser.add_argument("--limit",type=int,default=1967)
    args=parser.parse_args()
    frame=sample()
    done=set()
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        idle=time.monotonic()
        while len(done)<args.limit:
            available=sorted(int(f.stem[3:]) for f in local.glob("cov????.npz"))
            todo=[i for i in available if i not in done][:args.limit-len(done)]
            if not todo:
                if not args.follow or time.monotonic()-idle>600:
                    raise RuntimeError("Waiting for covariance inputs. Restart after reconstruction.")
                time.sleep(3)
                continue
            for i in todo:
                assert verified(i,frame.iloc[i],cov_config)
            for res in as_completed([pool.submit(run,i) for i in todo]):
                i,elapsed=res.result()
                done.add(i)
                if len(done)%20==0 or len(done)<=3 or len(done)==args.limit:
                    print("graphs",len(done),"elapsed",round(time.monotonic()-start,1),"last",round(elapsed,2),flush=True)
            idle=time.monotonic()

