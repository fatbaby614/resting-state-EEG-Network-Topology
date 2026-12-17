"""Check nonclinical aggregate files with the standard library. No EEG access required."""
import argparse
import csv
import math
import collections
from pathlib import Path

COUNTS={
    "baseline_replay":20,"paired_resampling":8,"slopes":480,"contrasts":320,"omit_release":400,
    "eligibility":6,"diagnostics":15,"variance_floor":5,"density_crossed":80,
    "null_components":66,"null_weights":12,"null_loading":8,
    "regional_overlap":35,"regional_omnibus":60,"regional_paired":70,"regional_density":300,"cv_comparison":300
}
def grouped(rows,*cols):
    result=collections.defaultdict(list)
    for row in rows:
        result[tuple(row[z] for z in cols)].append(row)
    return result

def near(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1.e-8,abs_tol=1.e-12),(a,b)

def check_bh(rows,n,*family):
    for key,part in grouped(rows,*family).items():
        assert len(part)==n,(key,n,len(part))
        pairs=sorted((float(z["p"]),float(z["q"]))for z in part if z["p"]!="")
        assert all((r['p']=="")== (r["q"]=="")for r in part)
        prev=1.
        for index in range(len(pairs)-1,-1,-1):
            p,q=pairs[index]
            assert 0<=p<=q<=1.
            prev=min(prev,p*n/(index+1))
            assert math.isclose(prev,q,rel_tol=1.e-8,abs_tol=1.e-280),(key,index,q,prev)

def verify(root):
    assert {f.stem for f in root.glob("*.csv")}==set(COUNTS)
    tables={}
    for name,count in COUNTS.items():
        with (root/(name+".csv")).open(encoding="utf-8-sig",newline="")as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==count and not ({"subject","participant_id","patient","score","sex","age","outcome","pid"} & rows[0].keys()),name
        for r in rows:
            if {"lo","hi","alpha"}<=r.keys():
                near(float(r["lo"])+float(r["hi"]),2*float(r["alpha"]))
            if {"base","other","alpha"}<=r.keys():near(float(r["other"])-float(r["base"]),r["alpha"])
        tables[name]=rows
    check_bh(tables["slopes"],20,"analysis","setting")
    check_bh(tables["contrasts"],40,"analysis")
    check_bh(tables["omit_release"],40,"analysis")
    check_bh(tables["density_crossed"],20,"definition")
    check_bh(tables["variance_floor"],5)
    check_bh(tables["null_weights"],12)
    check_bh(tables["null_loading"],8)
    check_bh(tables["regional_omnibus"],30,"metric")
    check_bh(tables["regional_paired"],35,"metric")
    check_bh(tables["regional_overlap"],35)
    for (band,),part in grouped(tables['regional_overlap'],'band').items():
        assert len(part)==7
        row=part[0]
        assert int(row['overlap_n']) <= min(int(row['six_n']),int(row['archive_n']))
        assert int(row['six_n']) <= int(row['base_n']) <= 1957
        assert int(row['absent_now_positive']) <= int(row['archive_absent'])
        assert all(z["n"]==row["six_n"] for z in tables["regional_omnibus"]
                   if z["band"]==band and z["metric"]=="small_worldness")
    single={(r["analysis"],r["band"],r["metric"],r["setting"]):r for r in tables["slopes"]}
    assert len(single)==480
    for z in tables["contrasts"]:
        key=z["analysis"],z["band"],z["metric"]
        near(single[(*key,"base")]["alpha"],z["base"])
        near(single[(*key,z["setting"])]["alpha"],z["other"])
    for z in tables["density_crossed"]:
        if z["definition"]=="weighted_reachable" and int(z["density"])==20:
            near(z["other"],single["common",z["band"],"global_efficiency",z["setting"]]["alpha"])
    for key,part in grouped(tables["null_components"],"setting","band").items():
        lookup={r["component"]:float(r["alpha"])for r in part}
        for rule,which in [("null","small_worldness"),("permute","permute_sw"),("shared","shared_sw")]:
            near(lookup[which],lookup['clustering']-lookup['length']-lookup[rule+"_c"]+lookup[rule+"_l"])
    for key,part in grouped(tables['cv_comparison'],"setting","band","metric").items():
        assert len(part)==5 and sum(bool(v['logscale'])for v in part)==3
    common=[r for r in tables["slopes"]if r['analysis']=="common"]
    n={r["n"]for r in common}
    assert len(n)==1
    assert all(r['common'] in n for r in tables["eligibility"] if r["group"]=="primary")
    print("Verified",len(COUNTS),"nonclinical CSV files. Strict common n =",next(iter(n)))
    for setting in ["base","lower","omit"]:
        s=[r for r in common if r["setting"]==setting]
        d=[r for r in tables["contrasts"]if r["analysis"]=="common" and r["setting"]==setting]
        print(setting,"negative",sum(float(r["alpha"])<0 for r in s),
              "negative BH",sum(float(r["q"])<.05 and float(r["alpha"])<0 for r in s),
              "positive BH",sum(float(r["q"])<.05 and float(r["alpha"])>0 for r in s),
              "paired BH differences",sum(float(r["q"])<.05 for r in d) if d else "reference")

def compare(first, other):
    """Compare numerical cells and text, preserving group order and missing entries."""
    total=0
    for stem in COUNTS:
        def read(base):
            with (base/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
                return list(csv.reader(f))
        left=read(first)
        right=read(other)
        assert len(left)==len(right)==COUNTS[stem]+1,stem
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            for key,x,y in zip(left[0],a,b,strict=True):
                if x!=y:
                    try:
                        assert math.isclose(float(x),float(y),rel_tol=1.e-7,abs_tol=1.e-10),(stem,i,key,x,y)
                    except ValueError as e:
                        raise AssertionError((stem,i,key,x,y)) from e
                total+=int(i>0)
    print("Matched",total,"cells across",len(COUNTS),"files.")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O.")
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[2]/"results/v37")
    ap.add_argument("--compare",type=Path,help="Also compare the nonclinical folder from a private rerun.")
    args=ap.parse_args()
    verify(args.source)
    if args.compare is not None:
        verify(args.compare)
        compare(args.source,args.compare)
