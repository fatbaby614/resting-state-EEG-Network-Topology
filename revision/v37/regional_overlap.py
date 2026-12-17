"""Post hoc audit of regional eligibility. Use only the trusted, locally produced checkpoint."""
from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from covariances import sample, local, t, bands, out, repo
from graphs import graph_config, LOBE, metrics


def cr1(age,y):
    # Slope covariance for the four within-person differences against the first group.
    n=len(age)
    x=np.log(age)
    x-=x.mean()
    w=np.log(y)
    slope=x@w/(x@x)
    residual=w-w.mean(axis=0)-np.outer(x,slope)
    u=(residual[:,1:]-residual[:,[0]])*x[:,None]/(x@x)
    cov=(u.T@u)*(n/(n-1))*((n*5-1)/(n*5-10))
    change=slope[1:]-slope[0]
    assert np.linalg.matrix_rank(cov)==4
    statistic=float(change@np.linalg.solve(cov,change))/4.
    return statistic,stats.f.sf(statistic,4,n-1)


def audit():
    meta=sample().iloc[:1957]
    path=t/"lobe_features_checkpoint.pkl"
    with path.open("rb") as f:
        prior=pickle.load(f)
    old=pd.DataFrame.from_dict(prior.get("results",prior),orient="index").reindex(meta.participant_id)
    assert old.index.is_unique
    results=[]
    matched=[]
    for i in range(len(meta)):
        raw=json.loads((local/f"met{i:04d}.json").read_text(encoding="utf8"))
        assert raw["graph"]==graph_config
        with np.load(local/f"cov{i:04d}.npz",allow_pickle=False) as z:
            assert z["key"].item()==raw['key']
        vals=raw['metrics']
        results.append([[a['region'] for a in vals if a['setting']==k]for k in ['base','lower','omit']])
        matched.append(all(a[name]>=1.e-12 for a in vals for name in metrics))
    data=np.asarray(results)
    assert data.shape==(1957,3,5,5,2,5)
    age=meta.age.to_numpy()
    archive=pd.read_csv(repo/"results/revision/omnibus.csv")
    new=pd.read_csv(out/"nonclinical/regional_omnibus.csv")
    rows=[]
    for j,b in enumerate(bands):
        e=old[[(b,l,metrics[0])for l in LOBE]].to_numpy(float)
        error=np.abs(e-data[:,0,j,:,0,0])
        assert np.isclose(e,data[:,0,j,:,0,0],rtol=1.e-5,atol=1.e-12).all()
        a=old[[(b,l,metrics[3])for l in LOBE]].to_numpy(float)
        assert np.isfinite(a[~np.isnan(a)]).all()
        v=data[:,:,j,:,:,1]
        base=v[:,0,:,0]
        prev=(a>0).all(axis=1)
        common=np.array(matched)&(v>0).all(axis=(1,2,3))
        joint=prev&common
        arch=archive[(archive.band==b)&(archive.group=='primary')&(archive.metric==metrics[3])].iloc[0]
        assert prev.sum()==arch.n
        np.testing.assert_allclose(cr1(age[prev],a[prev])[0],arch.F,rtol=1.e-7)
        assert (new[(new.band==b)&(new.metric==metrics[3])].n==common.sum()).all()
        key=dict(band=b,archive_n=int(prev.sum()),base_n=int((base>0).all(axis=1).sum()),
                 six_n=int(common.sum()),overlap_n=int(joint.sum()),archive_absent=int(np.isnan(a).sum()),
                 absent_now_positive=int((np.isnan(a)&(base>0)).sum()),
                 zero_now_positive=int(((a<=0)&(base>0)).sum()),
                 positive_now_zero=int(((a>0)&(base<=0)).sum()),max_efficiency_error=float(error.max()))
        candidates=[("archive","original",a)]
        for r,rule in enumerate(("cap","independent")):
            for k,s in enumerate(("base","lower","omit")):
                candidates.append((rule,s,v[:,k,:,r]))
        for rule,s,y in candidates:
            F,p=cr1(age[joint],y[joint])
            rows.append(dict(**key,rule=rule,setting=s,F=F,p=p))
    frame=pd.DataFrame(rows)
    frame["q"]=stats.false_discovery_control(frame.p)
    frame.to_csv(out/"nonclinical/regional_overlap.csv",index=False,lineterminator="\n")
    print("Regional overlap audit",len(frame),"tests across seven specifications.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--trusted-local-checkpoint",action="store_true",required=True,
                    help="Read the original, trusted local lobe_features_checkpoint.pkl. Never use a third-party pickle.")
    ap.parse_args()
    audit()
