import numpy as np
import pandas as pd
import pytest
from quantalloc.core import backtest,covariance,target,metrics
from quantalloc.data import synthetic

def fixture():
    return synthetic()[0].iloc[:400].copy()

def test_covariance_psd():
    c=covariance(fixture(),stress=.5)
    assert np.linalg.eigvalsh(c).min()>0

def test_constraints():
    h=fixture()
    w,ok=target(h,np.full(h.shape[1],1/h.shape[1]),"minvar",stress=.5,momentum=.03,penalty=.001)
    assert ok and np.isclose(w.sum(),1)
    assert (w>=-1e-8).all() and (w<=.25+1e-8).all()

def test_no_lookahead():
    h=fixture()
    a,w,_=backtest(h,"minvar",momentum=.03)
    changed=h.copy();changed.iloc[-1]*=2
    b,z,_=backtest(changed,"minvar",momentum=.03)
    np.testing.assert_allclose(w,z)
    np.testing.assert_allclose(a.net.iloc[:-1],b.net.iloc[:-1])

def test_execution_signal_lag():
    h=fixture()
    a,w,_=backtest(h,"minvar",momentum=.03,penalty=0)
    mid=np.flatnonzero(a.rebalance.to_numpy())[1]
    date=a.index[mid]
    i=h.index.get_loc(date)
    changed=h.copy();changed.iloc[i-1]*=3
    b,z,_=backtest(changed,"minvar",momentum=.03,penalty=0)
    np.testing.assert_allclose(w.loc[date],z.loc[date],atol=1e-7)

def test_drift_and_transaction_cost():
    idx=pd.bdate_range("2020-01-01",periods=150); v=np.zeros((150,4));v[128,0]=.1
    h=pd.DataFrame(v,index=idx)
    a,w,_=backtest(h,window=126,cost_bps=10)
    assert a.iloc[0].turnover==pytest.approx(1)
    assert a.iloc[0].net==pytest.approx((1-.001)*(1+.025)-1)
    assert w.iloc[1,0]==pytest.approx(.25*1.1/1.025)
    assert a.iloc[1].turnover==0
    assert a[a.rebalance].turnover.iloc[1]>0

def test_metrics():
    r=pd.DataFrame(dict(net=[.1,-.1],turnover=[1,0],cost=[.001,0]))
    m=metrics(r)
    assert m["terminal_wealth"]==pytest.approx(.99)
    assert m["max_drawdown"]==pytest.approx(-.1)

def test_paired_bootstrap_identical():
    from quantalloc.core import paired_block_bootstrap
    x=np.random.default_rng(42).normal(.001,.01,250)
    b=paired_block_bootstrap(x,x,draws=30)
    assert b["point"]==b["low"]==b["high"]==0
