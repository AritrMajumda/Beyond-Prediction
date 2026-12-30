import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
CAPITAL=50000.
SEED=159
# Fixed-capital daily returns. Rates include every calendar day, including no-fill days.
# Paired circular moving-block percentile intervals, resampling common UTC dates.
# Weekly sign flips test zero mean P&L or a zero paired mean difference, assuming
# independent, sign-symmetric weekly blocks under the null. They do not test Sharpe.
from functools import lru_cache
B=5000
BLOCK=7
def ratio_or_nan(x,y):
    return x/y if np.isfinite(y) and y>0 else np.nan

def sharpe(x,scale):
    sd=np.std(x,axis=-1,ddof=1)
    return np.divide(x.mean(axis=-1)*np.sqrt(scale),sd,out=np.full_like(sd,np.nan,dtype=float),where=(sd>0)&(np.ptp(x,axis=-1)>0))

@lru_cache(None)
def draws(n,block):
    rng=np.random.default_rng(SEED+block)
    starts=rng.integers(n,size=(B,(n+block-1)//block,1))
    return ((starts+np.arange(block))%n).reshape(B,-1)[:,:n]

def interval(x):
    v=x[np.isfinite(x)]
    return tuple(np.quantile(v,[.025,.975])) if len(v)>=.95*len(x) else (np.nan,np.nan)

def sign_p(x):
    w=np.add.reduceat(x,np.arange(0,len(x),BLOCK))
    if not np.any(w):return 1.
    if len(w)<=16:
        flips=1-2*((np.arange(2**len(w))[:,None]>>np.arange(len(w)))&1)
        add=0
    else:
        flips=np.random.default_rng(SEED).choice([-1,1],size=(19999,len(w)))
        add=1
    exceed=np.count_nonzero(np.abs(flips@w)>=abs(w.sum())-1e-12*np.abs(w).sum())
    return (exceed+add)/(len(flips)+add)

def holm(p):
    p=np.asarray(p,float)
    order=np.argsort(p)
    out=np.full_like(p,np.nan)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out

def inference(x,y=None):
    n=len(x)
    diff=x if y is None else x-y
    sample=draws(n,BLOCK)
    lo,hi=interval(diff[sample].mean(axis=1))
    s=float(sharpe(x,n))
    boot=sharpe(x[sample],n)
    if y is not None:
        s-=float(sharpe(y,n))
        boot-=sharpe(y[sample],n)
    slo,shi=interval(boot)
    return dict(mean_daily_usdt=diff.mean(),ci_low=lo,ci_high=hi,
        total_usdt=diff.sum(),period_sharpe=s,sharpe_low=slo,sharpe_high=shi,
        valid_sharpe_draws=int(np.isfinite(boot).sum()),p_weekly=sign_p(diff),
        positive_days=int((diff>0).sum()),negative_days=int((diff<0).sum()),flat_days=int((diff==0).sum()))

def finance(d):
    x=d.net.to_numpy(float)
    n=len(x)
    r=x/CAPITAL
    equity=CAPITAL+np.r_[0,x.cumsum()]
    peaks=np.maximum.accumulate(equity)
    loss=np.maximum(-r,0)
    tail=np.sort(r)[:int(np.ceil(.05*n))]
    rounds=d.rounds.sum()
    gamma=ratio_or_nan((d.gamma_mean*d.rounds).sum(),rounds)
    variance=ratio_or_nan(((d.gamma_sd**2+d.gamma_mean**2)*d.rounds).sum(),rounds)-gamma**2
    return dict(**inference(x),days=n,annualized_sharpe=float(sharpe(r,365)),
        period_sortino=ratio_or_nan(r.mean()*np.sqrt(n),np.sqrt(np.mean(loss**2))),
        mean_return_bp=r.mean()*1e4,daily_vol_bp=r.std(ddof=1)*1e4,
        eod_max_drawdown_pct=100*np.max((peaks-equity)/peaks),
        worst_intraday_dd_usdt=d.drawdown.max(),worst_day_usdt=x.min(),best_day_usdt=x.max(),
        var95_loss_bp=-1e4*np.quantile(r,.05),es95_loss_bp=-1e4*tail.mean(),
        profit_factor_days=ratio_or_nan(x[x>0].sum(),-x[x<0].sum()),
        profitable_days_pct=100*(x>0).mean(),no_fill_days=int((d.fills==0).sum()),
        submit_per_day=d.submitted.mean(),fills_per_day=d.fills.mean(),
        passive_execution_pct=100*ratio_or_nan(d.executed_orders.sum(),d.submitted.sum()),
        partial_orders=d.partial.sum(),stop_days=d.stopped.sum(),
        mean_gamma=gamma,gamma_sd=np.sqrt(max(variance,0.)),
        gamma_floor_pct=100*ratio_or_nan(d.gamma_floor.sum(),rounds),
        gamma_ceiling_pct=100*ratio_or_nan(d.gamma_ceiling.sum(),rounds),
        mean_hold_ms=ratio_or_nan((d.mean_hold_ms*d.lots).sum(),d.lots.sum()),
        paid_fees_bp_turnover=1e4*ratio_or_nan(d.fees.sum(),d.turnover.sum()))

