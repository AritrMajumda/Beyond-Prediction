from plan import *
import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
CAPITAL=1e7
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

cols=['family','target',*KEY]
def load(f):
    z=pd.read_parquet(OUT/(f+'_daily.parquet'))
    assert set(z.version)=={VERSION} and set(z.capital)=={CAPITAL}
    days=z.groupby(['date','target'])
    assert set(days.groups)==set(product(DATES,ASSETS))
    for (d,a),g in days:validate(g,f,d,a)
    return z
def summarize(z):
    groups=dict(list(z.sort_values('date').groupby(cols)))
    summaries=[];tests=[]
    for key,d in groups.items():
        f,a,s,l,m,t,b,n,h=key
        meta=dict(zip(cols,key))
        x=d.net.to_numpy()
        assert d.date.tolist()==DATES
        pos=np.maximum(x,0)
        sums=d[['fees','ioc_fees','funding','gross','turnover','ioc_turn','submitted','fills','cycles','executed_orders','iocs','depth_binds','room_binds','requested_entry_usdt']].sum().to_dict()
        summaries.append(dict(**meta,**finance(d),**sums,
            maker_fees=sums['fees']-sums['ioc_fees'],ioc_pct=100*ratio_or_nan(sums['ioc_turn'],sums['turnover']),
            gate_pass_pct=100*ratio_or_nan(d.passed.sum(),d.screened.sum()),
            peak_cost=d.peak_cost.max(),peak_lots=d.peak_lots.max(),ceiling_used_pct=100*d.peak_cost.max()/b,
            period_return_pct=100*x.sum()/CAPITAL,top5_share_positive_pct=100*ratio_or_nan(np.sort(pos)[-5:].sum(),pos.sum()),
            net_ex_best5=np.sort(x)[:-5].sum(),min_leave_one_week_out=x.sum()-x.reshape(13,7).sum(axis=1).max()))
        def pair(name,k):
            tests.append(dict(**meta,comparison=name,reference_family=k[0],reference_source=k[2],reference_taker=k[5],
                              **inference(x,groups[k].net.to_numpy())))
        def std(source,fee=.25,taker=.25):return (f,a,source,'standard',fee,taker,1e7,5,.1)
        if l in [*SWAPS,'matched_full']:pair('swap_minus_native',std(a))
        elif l=='risk_v2':pair('risk_minus_same_fee',std(s,.25,5.))
        elif l!='standard':pair('control_minus_standard',std(s))
        else:
            if (m,t)!=(.25,.25):pair('fees_minus_flat',std(s))
            if s!=a:pair('transfer_minus_native',std(a,m,t))
            if f=='lstm':pair('lstm_minus_tree',('tree',*key[1:]))
    for items,name in [(summaries,'metrics'),(tests,'paired')]:
        df=pd.DataFrame(items)
        df['holm_global']=holm(df.p_weekly)
        df['holm_group']=df.groupby(['experiment_v2']+(['comparison'] if name=='paired' else []))['p_weekly'].transform(holm)
        df['tests_global']=len(df)
        df['holm_global_floor']=min(1.,len(df)*2./8192)
        df['tests_group']=df.groupby(['experiment_v2']+(['comparison'] if name=='paired' else []))['p_weekly'].transform('size')
        df['holm_group_floor']=(df.tests_group*2./8192).clip(upper=1.)
        if name=='paired':
            # Single mechanism family across both architectures, independent of observed p-values.
            mask=df.experiment_v2.isin([*SWAPS,'matched_full','fixed_gamma','ungated','relax_margin'])
            assert mask.sum()==126
            df.loc[mask,'holm_mechanism']=holm(df.loc[mask,'p_weekly'])
            df.loc[mask,'tests_mechanism']=int(mask.sum())
        df.to_parquet(OUT/(name+'.parquet'),index=False)
        print(name,len(df))
    return pd.DataFrame(summaries)
def charts(z,m):
    with PdfPages(OUT/'figures.pdf') as pdf:
        for f in ['lstm','tree']:
            sub=m[(m.family==f)&(m.experiment_v2=='standard')]
            fig,ax=plt.subplots(2,1,figsize=(12,8),layout='constrained')
            labels=[s+' to '+a for a,s in product(ASSETS,ASSETS)]
            for i,(maker,taker) in enumerate(FEES):
                g=sub[(sub.fee_bp==maker)&(sub.taker_bp==taker)].sort_values(['target','source'])
                ax[0].bar(np.arange(9)+(i-3)*.125,g.total_usdt,width=.12,label=f'{maker:g}/{taker:g}')
            ax[0].set_xticks(np.arange(9),labels,rotation=20)
            ax[0].legend(ncol=7,title='Maker / IOC (bp per side)',fontsize=8)
            ax[0].set_ylabel('Net P&L (USDT)')
            ax[0].axhline(0,color='black',lw=.6)
            g=z[(z.family==f)&(z.experiment_v2=='standard')&(z.fee_bp==.25)&(z.taker_bp==.25)]
            for (a,s),d in g.groupby(['target','source']):
                ax[1].plot(pd.to_datetime(d.date),d.net.cumsum(),label=s+' to '+a)
            ax[1].legend(ncol=3,fontsize=8)
            ax[1].set_ylabel('Cumulative P&L at 0.25/0.25 (USDT)')
            fig.suptitle(f.upper()+'   |   Separate wallets over 91 UTC days')
            pdf.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
            for (a,h),ax in zip(product(['BTC','ETH'],[.01,.05,.1]),axes.flat):
                g=m[(m.family==f)&(m.target==a)&(m.experiment_v2=='capacity')&(m.share==h)]
                for n,d in g.groupby('limit'):
                    ax.plot(d.inventory_ceiling,d.total_usdt,marker='.',label=str(n))
                    stopped=d[d.stop_days>0]
                    if len(stopped):
                        ax.scatter(stopped.inventory_ceiling,stopped.total_usdt,s=62,marker='x',color='crimson',zorder=6)
                    for pt in stopped.itertuples():
                        ax.annotate(str(int(pt.stop_days)),(pt.inventory_ceiling,pt.total_usdt),xytext=(3,4),textcoords='offset points',fontsize=7,color='crimson')
                ax.set_xscale('log');ax.set_title(f'SOL to {a}   |   {h:.0%} participation')
                ax.set_xlabel('Inventory ceiling (USDT)');ax.set_ylabel('Net P&L (USDT)')
            axes[0,0].legend(title='Lot limit',fontsize=7,ncol=2)
            fig.suptitle(f.upper()+'   |   Capacity without impact • red × and count mark stop days')
            pdf.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(2,3,figsize=(13,6),layout='constrained')
            for (a,h),ax in zip(product(['BTC','ETH'],[.01,.05,.1]),axes.flat):
                g=m[(m.family==f)&(m.target==a)&(m.experiment_v2=='capacity')&(m.share==h)]
                counts=g.pivot(index='limit',columns='inventory_ceiling',values='stop_days')
                ax.imshow(counts.to_numpy(),vmin=0,vmax=91,cmap='Oranges',aspect='auto')
                for (i,j),v in np.ndenumerate(counts.to_numpy()):
                    ax.text(j,i,str(int(v)),ha='center',va='center',color='white' if v>50 else 'black')
                ax.set_xticks(range(7),['10k','50k','100k','500k','1M','3M','6M'])
                ax.set_yticks(range(5),counts.index)
                ax.set_ylabel('Lot limit');ax.set_xlabel('Ceiling (USDT)')
                ax.set_title(f'SOL to {a}   |   {h:.0%} participation')
            fig.suptitle(f.upper()+'   |   Days triggering the 10,000 USDT stop out of 91')
            pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
    z=pd.concat([load(f) for f in ['lstm','tree']],ignore_index=True).sort_values('date')
    charts(z,summarize(z))
    from reprice import stress
    stress().to_parquet(OUT/"fixed_fill_stress.parquet",index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(version=VERSION,rows=len(z),dates=DATES,
        files={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.parquet','.pdf']}),indent=2))
