"""V3.7 paired reanalysis. Run after covariances.py and graphs.py.
Feature files and all clinical outputs must remain private. Only explicit nonclinical files go to nonclinical/.
"""
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from covariances import local, out, sample, t, bands, verified, fingerprint
from graphs import metrics, settings, graph_config, densities, LOBE
from pathlib import Path
import argparse

labels=["base","lower","omit"]
ord3=[settings.index(k) for k in labels]
pairs=[(b,m) for b in bands for m in metrics]
public=out/"nonclinical"
private=out/"private_summary"


def get_data():
    meta=sample()
    items=[]
    config=fingerprint()
    for i in range(len(meta)):
        assert verified(i,meta.iloc[i],config)
        a=json.loads((local/f"met{i:04d}.json").read_text(encoding="utf-8"))
        with np.load(local/f"cov{i:04d}.npz",allow_pickle=False) as f:
            assert a["key"]==f["key"].item()
        assert a["graph"]==graph_config
        rows=a["metrics"]
        assert [(s['band'],s['setting']) for s in rows]==[(b,k) for b in bands for k in settings]
        items.append([[rows[3*j+k]for j in range(5)]for k in ord3])
    def block(keys,nb=5):
        return np.array([[[[a[key]for key in keys]for a in setting[:nb]]for setting in row]for row in items],dtype=float)
    obs=block(metrics)
    assert obs.shape==(1967,3,5,4) and np.isfinite(obs).all()
    p=np.arange(1967)<1957
    f=pd.read_csv(t/"subjects_features_primary.csv",usecols=["participant_id","age"]).set_index("participant_id")
    assert set(f.index)==set(meta[p].participant_id)
    assert np.max(abs(f.loc[meta[p].participant_id].age.to_numpy()-meta.age.to_numpy()[p]))<1e-8
    return meta,items,block,obs


def save(rows,name,clinical=False):
    path=private if clinical else public
    path.mkdir(exist_ok=True,parents=True)
    z=pd.DataFrame(rows)
    assert not z.empty and not {"participant_id","subject","id","pid","row","key"}&set(z.columns)
    z.to_csv(path/(name+".csv"),index=False,encoding="utf-8",lineterminator="\n")
    return z


def design(x,meta=None):
    ans=np.column_stack([np.ones(len(x)),x])
    if meta is not None:
        ans=np.column_stack([ans,meta.sex.eq("F").to_numpy(float),pd.get_dummies(meta.release,drop_first=True,dtype=float).to_numpy()])
    return ans


def fit(X,Y):
    """HC3 with t inference; applies the same design to each column."""
    Y=np.asarray(Y).reshape(len(X),-1)
    n,h=X.shape
    assert n>h and np.isfinite(Y).all() and np.linalg.matrix_rank(X)==h
    P=np.linalg.pinv(X)
    beta=P@Y
    e=Y-X@beta
    hat=np.sum(X*P.T,axis=1)
    se=np.linalg.norm((P[1]/(1.-hat))[:,None]*e,axis=0)
    assert np.all(se>0)
    r2=1.-np.sum(e**2,axis=0)/np.sum((Y-Y.mean(axis=0))**2,axis=0)
    crit=stats.t.isf(.025,n-h)*se
    prob=2*stats.t.sf(abs(beta[1]/se),n-h)
    return [dict(n=n,alpha=a,se=s,lo=a-w,hi=a+w,p=p,r2=rr)
            for a,s,w,p,rr in zip(beta[1],se,crit,prob,r2,strict=True)]


def correct(rows):
    q=stats.false_discovery_control([z["p"]for z in rows])
    for r,val in zip(rows,q,strict=True):
        r["q"]=val
    return rows


def global_fit(meta,obs,mask,tag,per_index=False,adjust=False):
    slopes=[[]for _ in labels]
    changes=[]
    for j,(band,metric) in enumerate(pairs):
        y=obs[:,:,j//4,j%4]
        take=mask.copy()
        if per_index:
            take &= ((y>0)&np.isfinite(y)).all(axis=1)
        X=design(np.log(meta.age.to_numpy()[take]),meta[take] if adjust else None)
        logs=np.log(y[take])
        fits=fit(X,logs)
        diff=fit(X,logs[:,1:]-logs[:,[0]])
        head=dict(analysis=tag,band=band,metric=metric)
        for k,s in enumerate(labels):
            slopes[k].append(dict(**head,setting=s,**fits[k]))
            if k:
                assert abs(fits[k]["alpha"]-fits[0]["alpha"]-diff[k-1]["alpha"])<1e-10
                changes.append(dict(**head,setting=s,base=fits[0]["alpha"],other=fits[k]["alpha"],**diff[k-1]))
    return sum([correct(rows) for rows in slopes],[]), correct(changes)


def support(obs,mp,meta,good):
    changes=[]; estimates=[]
    for tag,take,idx,adj in [
        ("common",mp&good,False,False),
        ("positive_per_index",mp,True,False),
        ("pilot",good&(np.arange(len(meta))<500),False,False),
        ("nonpilot",mp&good&(np.arange(len(meta))>=500),False,False),
        ("qc_common",good,False,False),
        ("qc_positive_per_index",np.ones(len(meta),bool),True,False),
        ("adjusted",mp&good,False,True),
        ("ages5_16",mp&good&meta.age.lt(17).to_numpy(),False,False)
    ]:
        ss,dd=global_fit(meta,obs,take,tag,idx,adj)
        estimates+=ss;changes+=dd
        print(tag, int(take.sum()), "differences", [sum(r["q"]<.05 for r in dd if r["setting"]==k) for k in labels[1:]],
              "negative", [sum(r["alpha"]<0 for r in ss if r["setting"]==k) for k in labels],flush=True)
    save(estimates,"slopes")
    save(changes,"contrasts")
    release=[]
    for rel in sorted(meta.release.unique()):
        use=mp&good&meta.release.ne(rel).to_numpy()
        _,dd=global_fit(meta,obs,use,rel.split("-ds")[0])
        release+=dd
    save(release,"omit_release")
    qc=[]
    for group,mask in [("primary",mp),("qc",np.ones(len(mp),bool))]:
        for k,s in enumerate(labels):
            y=obs[mask,k]
            qc.append(dict(group=group,setting=s,n=len(y),nonpositive=int((y<=0).any(axis=(1,2)).sum()),
                           below_threshold=int((y<1e-12).any(axis=(1,2)).sum()),
                           pass_this=int((y>=1e-12).all(axis=(1,2)).sum()),common=int((mask&good).sum())))
    save(qc,"eligibility")


def diagnostics(items,block,obs,age,mp,good):
    cm=mp&good
    keys=["abs_r","overlap","floored","reach","isolated","n_null","unit_share","median_uv2"]
    v=block(keys)
    X=design(np.log(age[cm]))
    rows=[]
    for k,s in enumerate(labels):
        for j,b in enumerate(bands):
            real=v[mp,k,j]
            w,ol,fl,r,iso,count,one,power=real.T
            cw,_,_,reach,_,_,_,_=v[cm,k,j].T
            eff=obs[cm,k,j,0]
            vals=fit(X,np.log(np.c_[cw,eff/cw,eff*reach]))
            rows.append(dict(setting=s,band=b,total=len(real),median_weight=np.median(w),median_overlap=np.median(ol),
                         any_floor=(fl>0).sum(),floor_fraction=fl.mean()/128.,complete_20=(count==20).sum(),
                         zero_null=(count==0).sum(),mean_unit_fraction=one[count>0].mean(),
                         median_unreachable=np.median(1-r),median_isolates=np.median(iso),median_variance_uv2=np.median(power),
                         diagnostic_n=len(cw),weight_slope=vals[0]["alpha"],ratio_slope=vals[1]["alpha"],allpairs_slope=vals[2]["alpha"]))
    save(rows,"diagnostics")
    unfloored=np.array([[r["unfloored_eff"]for r in row[2]]for row in items])[cm]
    before=obs[cm,2,:,0]
    slope=fit(X,np.log(unfloored))
    delta=correct(fit(X,np.log(unfloored/before)))
    save([dict(band=b,unfloored=slope[i]["alpha"],with_floor=slope[i]["alpha"]-delta[i]["alpha"],**delta[i])for i,b in enumerate(bands)],"variance_floor")
    values=block(["density"],2)[cm,...,0,:,:]
    assert values.shape==(sum(cm),3,2,5,3)
    assert np.allclose(values[:,:,:,2,0],obs[cm,:,:2,0],rtol=1e-10,atol=0.)
    assert np.min(values)>0
    rows=[]
    for key,Y in [
        ("weighted_reachable",values[...,0]),("weighted_all",values[...,0]*values[...,1]),
        ("binary_reachable",values[...,2]),("binary_all",values[...,2]*values[...,1])]:
        log=np.log(Y)
        ss=[fit(X,log[:,k])for k in range(3)]
        d=correct(fit(X,log[:,1:]-log[:,[0]]))
        for k,s in enumerate(labels[1:]):
            for ib,b in enumerate(bands[:2]):
                for j,den in enumerate(densities):
                    orig=ss[0][5*ib+j]
                    fit2=ss[k+1][5*ib+j]
                    rows.append(dict(definition=key,band=b,density=den,setting=s,base=orig["alpha"],base_lo=orig["lo"],
                       base_hi=orig["hi"],other=fit2["alpha"],other_lo=fit2["lo"],other_hi=fit2["hi"],**d[k*10+ib*5+j]))
    save(rows,"density_crossed")


def null_analysis(block,age,mask):
    comp=["clustering","length","null_c","null_l","small_worldness","permute_c","permute_l","permute_sw","shared_c","shared_l","shared_sw"]
    arrays=block(comp,2)
    use=mask&(arrays>0).all(axis=(1,2,3))
    X=design(np.log(age[use]))
    arr=np.log(arrays[use])
    cells=[]; rules=["default","permute","shared"]
    for j,b in enumerate(bands[:2]):
        for k,s in enumerate(labels):
            fits=fit(X,arr[:,k,j])
            for name,z in zip(comp,fits,strict=True):
                cells.append(dict(setting=s,band=b,component=name,**z))
            for ix in (4,7,10):
                assert abs(fits[ix]["alpha"]-(fits[0]["alpha"]-fits[1]["alpha"]-fits[ix-2]["alpha"]+fits[ix-1]["alpha"]))<1e-10
    save(cells,"null_components")
    weight=[]; shift=[]
    for j,b in enumerate(bands[:2]):
        for style,ix in zip(rules[1:],[7,10],strict=True):
            y=arr[:,:,j,ix]
            contrasts=fit(X,y-arr[:,:,j,4])
            for s,d in zip(labels,contrasts,strict=True):
                weight.append(dict(band=b,rule=style,setting=s,**d))
            for s,d in zip(labels[1:],fit(X,y[:,1:]-y[:,[0]]),strict=True):
                shift.append(dict(band=b,rule=style,setting=s,**d))
    save(correct(weight),"null_weights")
    save(correct(shift),"null_loading")


def regions(block,age,mask):
    import statsmodels.api as sm
    a=block(["region"])[...,0,:,:,:]
    # n, loading, band, 5 lobes, capped/independent, efficiency/sigma/density/reach/null count
    assert a.shape==(len(age),3,5,5,2,5)
    sig=[];contrast=[];drows=[]
    for field,metric in enumerate(["global_efficiency","small_worldness"]):
        single=[];paired=[]
        for ib,band in enumerate(bands):
            valid=(a[:,:,ib,:,:,field]>0).all(axis=(1,2,3))&mask
            n=int(valid.sum())
            x=np.log(age[valid])
            Y=np.log(a[valid,:,ib,:,:,field])
            if n>10:
                X=np.tile(np.eye(5),(n,1))
                X=np.c_[X,X*np.repeat(x,5)[:,None]]
                R=np.eye(10)[5:]
                groups=np.repeat(np.arange(n),5)
            def wald(y,method,s,kind):
                base=dict(metric=metric,band=band,rule=method,setting=s,comparison=kind,n=n)
                if n<=10:
                    return dict(**base,F=np.nan,p=np.nan)
                z=sm.OLS(y.ravel(),X).fit(cov_type="cluster",cov_kwds=dict(groups=groups,use_correction=True,df_correction=True),use_t=True)
                D=R[1:]-R[0]
                v=z.params[5:]
                rank=np.linalg.matrix_rank(D@z.cov_params()@D.T)
                if rank < 4:
                    return dict(**base,F=np.nan,p=np.nan,**dict(zip(LOBE,v,strict=True)))
                test=z.f_test(D)
                assert test.df_num==4 and test.df_denom==n-1
                np.testing.assert_allclose((x-x.mean())@y/np.sum((x-x.mean())**2),v,atol=1.e-11)
                return dict(**base,F=float(test.fvalue),p=float(test.pvalue),**dict(zip(LOBE,v,strict=True)))
            for k,s in enumerate(labels):
                for r,rule in enumerate(["cap","independent"]):
                    y=Y[:,k,:,r]
                    single.append(wald(y,rule,s,"within"))
                    if k>0:
                        paired.append(wald(y-Y[:,0,:,r],rule,s,"loading_minus_base"))
                    for j,name in enumerate(LOBE):
                        z=a[valid,k,ib,j,r,:]
                        drows.append(dict(metric=metric,band=band,setting=s,rule=rule,lobe=name,n=n,
                            positive_in_primary=int((a[mask,k,ib,j,r,field]>0).sum()),
                            median_density=np.median(z[:,2])if n else np.nan,
                            mean_density=z[:,2].mean()if n else np.nan,
                            median_reach=np.median(z[:,3])if n else np.nan))
                paired.append(wald(Y[:,k,:,1]-Y[:,k,:,0],"independent_minus_cap",s,"density_rule"))
        for part in (single,paired):
            # Reserve each planned test in the correction family even if inestimable.
            adj=stats.false_discovery_control([z["p"] if np.isfinite(z["p"])else 1. for z in part])
            for row,q in zip(part,adj,strict=True):
                row["q"]=q if np.isfinite(row["p"])else np.nan
        sig+=single
        contrast+=paired
    save(sig,"regional_omnibus")
    save(contrast,"regional_paired")
    save(drows,"regional_density")


def agreement(obs,meta,mask):
    # Refit within a common analysis cohort, without looking at any CBCL scores.
    X=design(np.log(meta.age.to_numpy()[mask]))
    Y=np.log(obs[mask].reshape(len(X),-1))
    iad=(Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]).reshape(len(X),3,20)
    rows=[]
    for j,(b,m) in enumerate(pairs):
        for k in (1,2):
            base=iad[:,0,j]
            other=iad[:,k,j]
            rows.append(dict(band=b,metric=m,setting=labels[k],n=len(X),
                spearman=stats.spearmanr(base,other).statistic,pearson=np.corrcoef(base,other)[0,1],
                sd_base=base.std(ddof=1),sd_other=other.std(ddof=1)))
    # Kept private alongside all clinical benchmarking checks.
    save(rows,"iad_agreement",True)
    return iad


def clinical(meta,mask,iad):
    names=["p_factor","attention","internalizing","externalizing"]
    scores=pd.read_csv(t/"subjects_features_primary.csv",usecols=["participant_id"]+names).set_index("participant_id")
    cohort=meta[mask]
    outcomes=scores.loc[cohort.participant_id].to_numpy(float)
    use=np.isfinite(outcomes).all(axis=1)
    assert (use==np.isfinite(outcomes).any(axis=1)).all()
    n=int(use.sum())
    clinical_rows=[];rocs=[]
    for k,s in enumerate(labels):
        covs=np.column_stack([cohort.age,cohort.sex.eq("M").astype(float)])
        values=np.c_[iad[:,k,:],outcomes,covs][use]
        assert values.shape==(n,26)
        for method in ("Pearson","Spearman"):
            v=values if method=="Pearson" else stats.rankdata(values,axis=0)
            X=np.c_[np.ones(n),v[:,-2:]]
            e=v[:,:-2]-X@np.linalg.lstsq(X,v[:,:-2],rcond=None)[0]
            r=np.corrcoef(e.T)[:20,20:].reshape(-1)
            p=2*stats.t.sf(abs(r)*np.sqrt((n-4)/(1-r**2)),df=n-4)
            d=pd.DataFrame([(s,method,b,m,c,n)for b,m in pairs for c in names],columns="setting method band metric outcome n".split())
            d["estimate"]=r;d["p"]=p
            d["q80"]=stats.false_discovery_control(p)
            glob=d.metric.eq("global_efficiency")
            d.loc[glob,"q20"]=stats.false_discovery_control(p[glob])
            clinical_rows.append(d)
        high=outcomes[use,3]>1.0
        for j,b in enumerate(bands):
            score=iad[use,k,4*j]
            pos=score[high];neg=score[~high]
            auc=stats.mannwhitneyu(pos,neg).statistic/(len(pos)*len(neg))
            # Same case/control resampling indices for each setting and band.
            gen=np.random.default_rng(20261217)
            boot=[]
            for _ in range(2000):
                p=gen.choice(pos,len(pos))
                c=np.sort(gen.choice(neg,len(neg)))
                boot.append((np.searchsorted(c,p,"left")+np.searchsorted(c,p,"right")).mean()/(2*len(c)))
            lo,hi=np.percentile(boot,[2.5,97.5])
            rocs.append(dict(setting=s,band=b,cases=len(pos),comparison=len(neg),auc=auc,lo=lo,hi=hi))
    save(pd.concat(clinical_rows,ignore_index=True),"clinical",True)
    save(rocs,"roc",True)


def models(meta,mask,obs):
    import patsy
    from sklearn.model_selection import KFold
    # Preserve the published primary row order within the common sample.
    original=pd.read_csv(t/"subjects_features_primary.csv",usecols=["participant_id"]).participant_id
    ids=meta.loc[mask,"participant_id"]
    loc=ids.index
    rank=pd.Series(np.arange(len(original)),index=original)
    order=loc.to_numpy()[np.argsort(rank.loc[ids].to_numpy())]
    ages=meta.age.to_numpy()[order]
    y=obs[order].reshape(len(order),60)
    lx,ly=np.log(ages),np.log(y)
    forms={"linear":"1+x","quadratic":"1+x+I(x**2)","power_law":"1+lx",
           "quadratic_log":"1+lx+I(lx**2)","gam":"1+cr(lx,df=4)"}
    rows=[]
    for spec,formula in forms.items():
        logged=spec not in ("linear","quadratic")
        target=ly if logged else y
        raw=np.zeros_like(y);corrected=np.zeros_like(y);oof=np.zeros_like(y)
        for train,test in KFold(n_splits=5,shuffle=True,random_state=42).split(lx):
            X=patsy.dmatrix(formula,{"x":ages[train],"lx":lx[train]})
            T=patsy.build_design_matrices([X.design_info],{"x":ages[test],"lx":lx[test]})[0]
            coeff=np.linalg.lstsq(X,target[train],rcond=None)[0]
            oof[test]=T@coeff
            raw[test]=np.exp(oof[test]) if logged else oof[test]
            corrected[test]=raw[test]*np.exp(ly[train]-X@coeff).mean(axis=0) if logged else raw[test]
        for k,setting in enumerate(labels):
            for j,(band,metric) in enumerate(pairs):
                z=20*k+j
                def rmse(a,b):return float(np.mean((a[:,z]-b[:,z])**2)**.5)
                rows.append(dict(setting=setting,band=band,metric=metric,n=len(order),model=spec,ordinary=rmse(y,raw),
                                 sensitivity=rmse(y,corrected),logscale=rmse(ly,oof)if logged else np.nan))
    save(rows,"cv_comparison")



def replay(meta,obs,age,mp,common):
    """Compare archived inputs, then bootstrap matched contrasts by resampling people."""
    src=pd.read_csv(t/"subjects_features_primary.csv",usecols=["participant_id"]+[b+"__"+m for b,m in pairs])
    old=src.set_index("participant_id").loc[meta.loc[mp,"participant_id"]]
    lx=np.log(age[mp])
    rows=[]
    for j,(band,metric) in enumerate(pairs):
        before=old[band+"__"+metric].to_numpy()
        now=obs[mp,0,j//4,j%4]
        ok=(before>0)&(now>0)&np.isfinite(before)&np.isfinite(now)
        a,b=fit(design(lx[ok]),np.log(np.c_[before[ok],now[ok]]))
        rows.append(dict(band=band,metric=metric,n=len(now),n_valid=int(ok.sum()),
            matched=int(np.isclose(before,now,rtol=1.e-5,atol=1.e-12).sum()),
            max_abs=float(np.max(abs(before-now))),median_abs=float(np.median(abs(before-now))),
            original=a["alpha"],replay=b["alpha"],change=b["alpha"]-a["alpha"]))
    save(rows,"baseline_replay")
    x=np.log(age[common])
    n=len(x)
    xx=x-x.mean()
    ss=xx@xx
    key=[(b,m,s) for b in bands[:2] for m in (metrics[0],metrics[3])for s in labels[1:]]
    logs=np.log(obs[common])
    y=np.column_stack([logs[:,labels.index(s),bands.index(b),metrics.index(m)]-
                       logs[:,0,bands.index(b),metrics.index(m)]for b,m,s in key])
    y=y-y.mean(axis=0)
    slope=xx@y/ss
    influence=(xx[:,None]*(y-xx[:,None]*slope))/(ss*(1.-1./n-xx[:,None]**2/ss))
    rng=np.random.default_rng(20261217)
    boot=[]
    for _ in range(50):
        perm=rng.integers(n,size=(100,n))
        a=x[perm]
        a-=a.mean(axis=1,keepdims=True)
        sampled=y[perm]
        boot.append(np.einsum("ij,ijk->ik",a,sampled)/np.sum(a*a,axis=1)[:,None])
    lo,hi=np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
    save([dict(band=b,metric=m,setting=s,n=n,delta=slope[j],boot_lo=lo[j],boot_hi=hi[j],
               max_loo_shift=abs(influence[:,j]).max(),min_loo=slope[j]-influence[:,j].max(),
               max_loo=slope[j]-influence[:,j].min())for j,(b,m,s) in enumerate(key)],"paired_resampling")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--include-clinical",action="store_true",help="Read locally authorized scores and generate private summaries only.")
    args=ap.parse_args()
    meta,items,block,obs=get_data()
    mp=np.arange(len(meta))<1957
    good=(obs>=1.e-12).all(axis=(1,2,3))
    common=mp&good
    age=meta.age.to_numpy()
    replay(meta,obs,age,mp,common)
    support(obs,mp,meta,good)
    diagnostics(items,block,obs,age,mp,good)
    null_analysis(block,age,common)
    regions(block,age,common)
    models(meta,common,obs)
    if args.include_clinical:
        clinical(meta,common,agreement(obs,meta,common))
    print("complete",int(mp.sum()),"target",int(common.sum()),"strict common",flush=True)


if __name__=="__main__":
    main()
