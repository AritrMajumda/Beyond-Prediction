from plan import *
import sys,time
os.environ['RAMM_CACHE']=str(ROOT/'cache')
import engine as E
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
def reference(f):
    return pd.read_parquet(REF/(f+'_paired_daily_025bp_fund3.parquet')).set_index(['date','source','target','fee_bp']).sort_index()
def check(z,ref):
    for r in z.query("experiment_v2=='standard' and fee_bp==taker_bp").itertuples():
        old=ref.loc[r.date,r.source,r.target,r.fee_bp]
        for k in ['net','gross','turnover','fees','funding','fills','cycles','submitted','executed_orders','peak_cost','ioc_turn','gamma_mean','drawdown']:
            if not np.isclose(getattr(r,k),old[k],rtol=1e-9,atol=1e-7):
                raise ValueError(f'Baseline mismatch {r.date} {r.family} {r.source} {r.target} {r.fee_bp} {k}: {getattr(r,k)} vs {old[k]}')
    for r in z.query("experiment_v2=='conditional'").itertuples():
        x=z.query("source==@r.target and experiment_v2=='standard' and fee_bp==0.25 and taker_bp==0.25").iloc[0]
        for k in ['net','turnover','fills','submitted']:
            if not np.isclose(getattr(r,k),x[k],rtol=1e-10,atol=1e-7):raise ValueError('Unexpected conditional effect in wider policy')
def prepared(grid,f,parts,controllers,target,context,designs,scores):
    primary,aux,conditional,ctrl,_=parts
    X,ok=designs[primary]
    if (primary,conditional) not in scores:
        # The conditional regressor and the input forecast can have different sources.
        mapped=dict(grid)
        mapped[f+'_'+conditional]=grid[f+'_'+primary]
        scores[primary,conditional]=E.predict_scores(mapped,context,conditional,f,E.LEGACY)
    mapped=dict(grid)
    mapped[f+'_'+aux]=grid[f+'_'+primary]
    ft,tab,k=E.extended(mapped,aux,f,E.AUX,context,np.zeros((len(ok),2)),scores[primary,conditional])
    ft[:,0]=ok
    ft=np.column_stack((ft,E.tail_width(grid)))
    w=controllers[ctrl]
    latent=E.encode(X,w)
    return E.score_case(grid['obs'],ft,tab,k,E.TICKS[target],E.CASE,latent,w,.25),tab,k
def one_day(f,a,d,profile,ref,pool):
    grid=E.load_day(a,d)
    ts=grid['ts']
    rates=E.funding_for(a,d,ts)
    clock=E.schedule(len(ts),profile,d,a)
    context=E.context(grid)
    scores={}; designs={};controllers={};curves={}
    for s in ASSETS:
        designs_s=[E.design(grid,context,f,s,h) for h in (1,-1)]
        ok=designs_s[0][1]&designs_s[1][1]
        designs[s]=(np.stack([np.where(ok[:,None],x,0.) for x,_ in designs_s],axis=1),ok)
        controllers[s],curves[s]=E.load_source(s,d)
    del designs_s
    jobs={}
    for e in experiments(a):
        c,parts=route(a,e)
        jobs.setdefault(c,{}).setdefault(parts[:4],[]).append((e,parts))
    rows=[]
    strict=np.zeros((len(ts),2))
    for c,private in E.tapes(a,d,grid,{s:clock[f+'_'+s][1] for s in ASSETS},False):
        expected,actual=clock[f+'_'+c]
        market=E.inputs({**grid,**private},actual)
        mean=float(actual.mean())
        for key,items in jobs[c].items():
            # The direct net head is diagnostic only in case 3. Actual gate prices
            # use lookup() in replay with each row's own maker and taker rates.
            feat,tab,k=prepared(grid,f,items[0][1],controllers,a,context,designs,scores)
            def simulate(item):
                e,parts=item
                source,label,m,t,b,n,h=e
                variant=1+CONTROLS.index(label) if label in CONTROLS else 0
                try:
                    r,_=E.run_case(market,feat,tab,k,rates,strict,a,E.CASE,curves[parts[-1]],expected,actual,
                        fee=m,limit=n,taker=t,variant=variant,budget=b,share=h,dynamic_size=label in ('capacity','risk_v2'))
                except Exception as exc:raise RuntimeError(f'{f} {a} {d} {e}: {exc}') from exc
                fee=((r['buys']+r['sells']-r['ioc_turn'])*m+r['ioc_turn']*t)/10000
                if not np.isclose(r['sells']-r['buys']+r['funding']-fee,r['net'],atol=.001,rtol=1e-12):
                    raise ArithmeticError('Cash mismatch')
                r.update(family=f,date=d,target=a,source=source,experiment_v2=label,clock_source=c,
                         arrival_ms=mean,version=VERSION,capital=E.CAPITAL,**dict(zip(['from_'+part for part in SWAPS],parts)))
                return r
            if not rows:rows.append(simulate(items[0]));items=items[1:]
            rows.extend(pool.map(simulate,items))
            del feat
    z=pd.DataFrame(rows)
    validate(z,f,d,a)
    check(z,ref)
    return z
def main(f,q):
    E.FAMILY=f
    assert E.DEVICE=='cuda:0' and E.torch.cuda.device_count()==1
    models=E.prepare_models()
    profile=json.loads((HOME/'deployment_clock.json').read_text())
    ref=reference(f)
    with ThreadPoolExecutor(max_workers=int(os.getenv('RAMM_SIM_THREADS','6'))) as pool:
        for d,a in json.loads((q/'tasks.json').read_text()):
            try:(q/(a+d)).mkdir()
            except FileExistsError:continue
            p=daypath(f,d,a)
            if p.exists():
                z=pd.read_parquet(p);validate(z,f,d,a);check(z,ref)
                print('Validated existing',a,d,flush=True)
                continue
            start=time.monotonic()
            print('Starting',a,d,flush=True)
            E.torch.cuda.reset_peak_memory_stats()
            E.disk_guard()
            E.stage(a,d,models)
            z=one_day(f,a,d,profile,ref,pool)
            p.parent.mkdir(exist_ok=True,parents=True)
            tmp=p.with_suffix('.tmp')
            z.to_parquet(tmp,index=False)
            tmp.replace(p)
            print(f'PASS {a} {d} {len(z)} rows {time.monotonic()-start:.1f}s, GPU peak {E.torch.cuda.max_memory_allocated()/2**30:.1f} GiB',flush=True)
            E.clean_memory()
if __name__=='__main__':
    if sys.argv[1]=='check':E.preflight(SAMPLE_DATES if sys.argv[2]=='sample' else DATES)
    else:main(sys.argv[1],Path(sys.argv[2]))
