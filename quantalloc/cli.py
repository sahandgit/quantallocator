"""Reproducible research CLI."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/quantallocator-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .data import fetch,load,synthetic
from .core import research

def main(argv=None):
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    f=sub.add_parser("fetch");f.add_argument("--archive",default="data/industry.zip")
    r=sub.add_parser("run");r.add_argument("--data",choices=["synthetic","real"],default="synthetic")
    r.add_argument("--archive",default="data/industry.zip");r.add_argument("--out",default="outputs")
    args=p.parse_args(argv)
    if args.cmd=="fetch":
        print(fetch(args.archive));return
    df,prov=load(args.archive) if args.data=="real" else synthetic()
    report,results=research(df); report.update(data=args.data,provenance=prov)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for name,(perf,_,_) in results.items():
        test=perf.loc["2016":"2025"]; v=(1+test.net).cumprod()
        axes[0].plot(v,label=name);axes[1].plot(v/v.cummax().clip(lower=1)-1,label=name)
    axes[0].set(title="Final holdout: net cumulative wealth",ylabel="Growth of 1");axes[0].legend()
    axes[1].set(ylabel="Drawdown",xlabel="Date")
    fig.tight_layout();fig.savefig(out/"holdout.png",dpi=150);plt.close(fig)
    name=report["selected"]; perf,w,_=results[name]
    fig,ax=plt.subplots(figsize=(11,5))
    w.loc["2016":"2025"].resample("ME").last().plot.area(ax=ax,linewidth=0)
    ax.set(title=f"Monthly-end drifted exposure: {name}",ylabel="Weight",xlabel="")
    ax.legend(ncol=4,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.17))
    fig.tight_layout();fig.savefig(out/"weights.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    cost=report["cost_sensitivity"]
    ax.plot([int(k) for k in cost],[m["annual_return"]*100 for m in cost.values()],"o-")
    ax.set(title="Final holdout: transaction cost sensitivity",xlabel="Cost per full L1 turnover (bps)",ylabel="Annualized net return (%)")
    fig.tight_layout();fig.savefig(out/"cost.png",dpi=150);plt.close(fig)
    pd.DataFrame(report["splits"]["final_holdout"]).T.to_csv(out/"metrics.csv")
    for k,(perf,w,_) in results.items():
        perf.to_csv(out/f"{k}_returns.csv");w.to_csv(out/f"{k}_weights.csv")
    print(json.dumps(dict(data=args.data,selected=name,report=str(out/"summary.json")),indent=2))
if __name__=="__main__":main()
