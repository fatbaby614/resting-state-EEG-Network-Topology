"""Draw Supplementary Fig. S3 only from the public common-sample estimates."""
import argparse, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import pandas as pd
import numpy as np

repo=Path(__file__).resolve().parents[2]

def plot(source,out):
    frame=pd.read_csv(source/"slopes.csv")
    data=frame[frame.analysis=="common"].set_index(["band","metric","setting"])
    assert len(data)==60 and data.n.nunique()==1
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.unicode_minus":True})
    fig,axes=plt.subplots(2,2,figsize=(6.83,5.45),dpi=150)
    fig.subplots_adjust(left=.099,right=.983,bottom=.105,top=.856,hspace=.46,wspace=.24)
    names=["delta","theta","alpha","beta","gamma"]
    labels=["Delta","Theta","Alpha","Beta","Gamma"]
    rule=[("base","#183F5A","o","100 µV² (baseline)"),("lower","#AB4D16","s","10 µV²"),("omit","#147466","^","0 µV² (no added term)")]
    marks=[]
    for i,(ax,(metric,title)) in enumerate(zip(axes.flat,[
        ("global_efficiency","Global efficiency"),("local_efficiency","Local efficiency"),
        ("modularity","Modularity"),("small_worldness","Small-worldness")
    ],strict=True)):
        ax.set_title(chr(ord("a")+i)+"   "+title,loc="left",weight="bold",fontsize=9,color="#193D53",pad=5)
        y=np.arange(5)
        for pos in [1,3]:
            ax.axhspan(pos-.48,pos+.48,color="#F1F5F7",zorder=0,linewidth=0)
        ax.axvline(0,ls=(0,(3,2)),c="#545F66",lw=.7,zorder=1)
        for j,(s,color,m,text) in enumerate(rule):
            z=data.loc[[(b,metric,s) for b in names]]
            x=z.alpha.values
            ax.errorbar(x,y+(j-1)*.225,xerr=[x-z.lo.values,z.hi.values-x],color=color,
                        fmt=m,elinewidth=.9,markersize=3.4,capsize=1.6,capthick=.75,zorder=2,mew=.5)
            if not i:
                marks.append(Line2D([0],[0],color=color,marker=m,markersize=4.3,lw=.95,label=text))
        ax.set_yticks(y,labels)
        ax.set_ylim(4.55,-.55)
        part=data.reset_index().query("metric==@metric")
        lo=min(part.lo.min(),0.)
        hi=max(part.hi.max(),0.)
        margin=(hi-lo)*.07
        ax.set_xlim(lo-margin,hi+margin)
        step=min([k for k in [.05,.1,.2,.25,.3,.4,.5,1.,2.,5.] if (hi-lo)/k<6.3])
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.tick_params(axis='y',length=0,pad=4,labelsize=7.6)
        ax.tick_params(axis='x',length=2.7,pad=3,labelsize=7.4)
        for side in ["left","right","top"]:ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#A1B4C0")
        ax.set_axisbelow(True);ax.grid(axis="x",color="#DFE7EC",lw=.45)
    fig.legend(handles=marks,loc="upper center",bbox_to_anchor=(.516,.995),ncol=3,frameon=False,
               handlelength=1.8,columnspacing=2.0,handletextpad=.7,fontsize=8.3)
    fig.text(.516,.012,"Slope of log index on log age (95% CI)",ha="center",fontsize=8.3)
    fig.savefig(out/"FigS3.png",dpi=900,facecolor="white")
    fig.savefig(out/"FigS3.pdf",facecolor="white",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=repo/"results/v37")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    plot(args.source,args.out)
