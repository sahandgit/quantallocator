"""Causal allocation with drift-aware trading and stressed covariance."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .data import validate

def covariance(hist, shrink=.25, stress=.0):
    """Shrink sample correlation implicitly toward a diagonal target; blend recent shock covariance."""
    h=np.asarray(hist,float)
    c=np.cov(h,rowvar=False)
    recent=np.cov(h[-63:],rowvar=False)
    c=(1-stress)*c+stress*recent
    c=(1-shrink)*c+shrink*np.diag(np.diag(c))
    return c + np.eye(len(c))*1e-10

def target(hist, prior, strategy, *, stress=.0, momentum=.0, penalty=.0, cap=.25):
    n=hist.shape[1]; equal=np.full(n,1/n)
    if cap*n<1-1e-9:raise ValueError("Infeasible cap")
    if strategy=="equal":return equal,True
    cov=covariance(hist,stress=stress)*252
    trend=np.mean(np.asarray(hist)[-126:],axis=0)*252
    # Smooth absolute drift-aware trading penalty with zero at no trade.
    def fun(w):
        return .5*w@cov@w-momentum*trend@w+penalty*np.sum(np.sqrt((w-prior)**2+1e-8)-1e-4)
    def jac(w):
        delta=w-prior
        return cov@w-momentum*trend+penalty*delta/np.sqrt(delta**2+1e-8)
    result=minimize(fun,equal,jac=jac,bounds=[(0,cap)]*n,method="SLSQP",
                    constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(n)}],options={"ftol":1e-11,"maxiter":120})
    accepted=bool(result.success and np.isfinite(result.x).all() and abs(result.x.sum()-1)<1e-6 and
                  result.x.min()>=-1e-8 and result.x.max()<=cap+1e-8)
    return result.x if accepted else equal,accepted

def backtest(df, strategy="equal", *, cap=.25, window=252, cost_bps=10, stress=0., momentum=0., penalty=0.):
    """
    For return t, target formed using information through t-2.
    At t-1 close rebalance using drifted holdings from realized t-1.
    The drifted prior is used as a trading-state input, not to estimate signals.
    Cost is charged as bps * full L1 traded weight (including both buys and sells).
    """
    validate(df)
    if window<126 or len(df)<window+3 or not 0<=cost_bps<10000 or cap<1/df.shape[1]:
        raise ValueError("Invalid backtest settings")
    n=len(df.columns); w=np.zeros(n); rows=[]; weights=[]; failures=0
    returns=df.to_numpy(); dates=df.index; months=dates.month.to_numpy()
    for i in range(window+2,len(df)):
        rebalance=(i==window+2 or months[i]!=months[i-1])
        traded=0.; cost=0.
        if rebalance:
            # No use of i-1 return in estimation; only observed weights for trading.
            hist=returns[i-window-1:i-1]
            next_w,accepted=target(hist,w,strategy,stress=stress,momentum=momentum,penalty=penalty,cap=cap)
            failures+=int(not accepted)
            traded=float(np.abs(next_w-w).sum())
            cost=traded*cost_bps/10000
            w=next_w
        r=returns[i]
        weights.append(w.copy())
        gross=float(w@r)
        net=(1-cost)*(1+gross)-1
        rows.append(dict(date=dates[i],gross=gross,net=net,turnover=traded,cost=cost,rebalance=rebalance))
        w=w*(1+r)/(1+gross)
    out=pd.DataFrame(rows).set_index("date")
    return out,pd.DataFrame(weights,index=out.index,columns=df.columns),failures

def metrics(df):
    r=df.net.to_numpy(); equity=np.r_[1,np.cumprod(1+r)]
    years=len(r)/252; dd=equity/np.maximum.accumulate(equity)-1
    vol=np.std(r,ddof=1)*np.sqrt(252)
    return dict(days=len(r),annual_return=equity[-1]**(1/years)-1,annual_vol=vol,
                sharpe_zero_rf=np.mean(r)*252/vol if vol>0 else 0,max_drawdown=float(dd.min()),
                annual_l1_turnover=df.turnover.sum()/years,total_cost_fraction=df.cost.sum(),
                terminal_wealth=float(equity[-1]))

def paired_block_bootstrap(a,b,*,seed=42,draws=500,block=20):
    """Circular paired block bootstrap of annualized zero-rate Sharpe spread."""
    a=np.asarray(a,float);b=np.asarray(b,float);n=len(a)
    if len(b)!=n or block<1 or n<block or draws<20:raise ValueError("Invalid paired bootstrap")
    rng=np.random.default_rng(seed);m=(n+block-1)//block
    def sharpe(x):return np.mean(x)*np.sqrt(252)/np.std(x,ddof=1)
    samples=[]
    for _ in range(draws):
        starts=rng.integers(0,n,m)
        ix=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        samples.append(sharpe(a[ix])-sharpe(b[ix]))
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(point=float(sharpe(a)-sharpe(b)),low=float(lo),high=float(hi),
                block=block,draws=draws)

SPECS={"equal":dict(strategy="equal"),"minvar":dict(strategy="minvar"),
       "robust_no_momentum":dict(strategy="minvar",stress=.5,penalty=.001),
       "robust_a":dict(strategy="minvar",stress=.5,penalty=.001,momentum=.01),
       "robust_b":dict(strategy="minvar",stress=.5,penalty=.001,momentum=.03),
       "robust_c":dict(strategy="minvar",stress=.75,penalty=.003,momentum=.03)}
CANDIDATES=["robust_a","robust_b","robust_c"]
def research(df):
    # Predetermined strategy grid, validated by chronological cutoffs only.
    results={k:backtest(df,**v) for k,v in SPECS.items()}
    splits={"estimation_development":("2000","2010"),"validation":("2011","2015"),"final_holdout":("2016","2025")}
    report={}
    for stage,(a,b) in splits.items():
        report[stage]={k:metrics(v[0].loc[a:b]) for k,v in results.items()}
    winner=max(CANDIDATES,key=lambda k:report["validation"][k]["sharpe_zero_rf"])
    # Final metrics for only locked candidate and predetermined baselines.
    keep=["equal","minvar","robust_no_momentum",winner]
    report["final_holdout"]={k:report["final_holdout"][k] for k in keep}
    stresses={}
    for start,end in [("2020-02-19","2020-04-30"),("2022-01-01","2022-12-31")]:
        stresses[f"{start}:{end}"]={k:metrics(results[k][0].loc[start:end]) for k in keep}
    cost_stress={}
    for bps in [0,10,30,50]:
        cost_stress[str(bps)]=metrics(backtest(df,cost_bps=bps,**SPECS[winner])[0].loc["2016":"2025"])
    a=results[winner][0].loc["2016":"2025","net"]
    bootstrap={k:paired_block_bootstrap(a,results[k][0].loc["2016":"2025","net"])
               for k in keep if k!=winner}
    return dict(selected=winner,splits=report,stress_periods=stresses,cost_sensitivity=cost_stress,
                sharpe_difference_bootstrap=bootstrap,
                optimizer_fallbacks={k:results[k][2] for k in keep}),{k:results[k] for k in keep}
