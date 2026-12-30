import os,sys,time,json,hashlib,tempfile,subprocess as sp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError('Assertions required')
H=Path(os.environ.get('RAMM_HOME','/workspace/RAMM'))
V='a0266904c7bc'
OLD=H/'reruns'/('v2_1_'+V)
os.environ['RAMM_CACHE']=str(OLD/'cache')
CODE=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
RUN='v22_50k_'+hashlib.sha256(''.join(digest(p) for p in sorted(CODE.glob('*.py'))).encode()).hexdigest()[:12]
ROOT=H/'reruns'/RUN
OUT=ROOT/'results'
A=['BTC','ETH','SOL']
F=['lstm','tree']
D=pd.date_range('2023-12-31',periods=91).strftime('%Y-%m-%d').tolist()
TASK=list(product(D,A))
SAMPLE=list(product(['2024-01-21','2024-02-15','2024-03-05','2024-01-24'],A))
CASES=[('depth',float(b),n,.25,.25) for b,n in product([10000,25000,40000,50000],[5,10,15,20,25])]
CASES += [(rule,50000.,5,m,t) for rule in ['depth','standard'] for m,t in [(0.,0.),(.25,.25),(.25,1.5),(.25,3.),(.25,5.),(2.,5.)] if rule!='depth' or t!=.25]
STOPS=[250.,125.,50.]
KEY=['family','source','rule','inventory_ceiling','limit','fee_bp','taker_bp','stop_loss_usdt']
EXPECTED={(f,s,*case,l) for f,s,case,l in product(F,A,CASES,STOPS)}
def path(d,a):return ROOT/'days'/f'{a}-{d}.parquet'
def validate(z,d,a):
    assert set(z.date)=={d} and set(z.target)=={a} and set(z.version)=={RUN}
    assert len(z)==len(EXPECTED) and set(z[KEY].itertuples(index=False,name=None))==EXPECTED
    assert (z.peak_cost<=z.inventory_ceiling+.01).all() and (z.peak_lots<=z.limit).all() and (z.capital==50000).all()
    assert np.isfinite(z[['net','fees','gross','funding','low','turnover','ioc_turn']]).all().all()
    assert ((z.ioc_turn>=0)&(z.ioc_turn<=z.turnover+1e-7)).all()
    np.testing.assert_allclose(z.fees,((z.turnover-z.ioc_turn)*z.fee_bp+z.ioc_turn*z.taker_bp)/1e4,atol=1e-6,rtol=1e-10)
    np.testing.assert_allclose(z.net,z.sells-z.buys+z.funding-z.fees,atol=.001,rtol=1e-10)
def publish(z,p):
    tmp=p.with_suffix('.tmp')
    z.to_parquet(tmp,index=False)
    tmp.replace(p)
def scenarios(case,run):
    rule,b,n,m,t=case
    last=None
    for loss in STOPS:
        # Until a stop binds, the replay path is identical across thresholds.
        reused=last is not None and last['low'] > -loss and last['stopped']==0
        if not reused:last=run(fee=m,taker=t,limit=n,budget=b,loss=loss,dynamic_size=rule=='depth')
        assert bool(last['stopped'])==(last['low']<=-loss)
        yield dict(last,stop_loss_usdt=loss,rule=rule,reused_nonbinding=reused)
def one(E,d,a,profile,pool,reference):
    grid=E.load_day(a,d); ts=grid['ts']
    assert len(ts)==287998 and ts[0]==pd.Timestamp(d,tz='UTC').value//1000000+150
    rates=E.funding_for(a,d,ts)
    clock=E.schedule(len(ts),profile,d,a)
    strict=np.zeros((len(ts),2));rows=[]
    delays={(f,s):clock[f+'_'+s][1] for f,s in product(F,A)}
    for (f,s),priv in E.tapes(a,d,grid,delays,False):
        E.FAMILY=f
        exp,act=clock[f+'_'+s]
        market=E.inputs({**grid,**priv},act)
        ctrl,curve=E.load_source(s,d)
        ft,tab,k=E.quote_inputs(grid,a,ctrl,E.prepare_quote_inputs(grid,s,a,ctrl),.25)
        def run(**kw):
            return E.run_case(market,ft,tab,k,rates,strict,a,E.CASE,curve,exp,act,**kw)[0]
        def sim(case):return list(scenarios(case,run))
        # Existing 50k depth-limited V2.1 control must match where the new stop cannot bind.
        if s=='SOL' and a!='SOL':
            old=reference.loc[f,a,d]
            trial=sim(('depth',50000.,5,.25,.25))[0]
            assert old.low > -250
            for col in ['net','cycles','submitted','fills','peak_cost','fees','turnover','drawdown']:
                if not np.isclose(trial[col],old[col],atol=1e-7,rtol=1e-9):raise ValueError(f'Control drift {f} {a} {d} {col}')
        items=CASES
        if not rows:rows.extend(dict(r,family=f,source=s) for r in sim(items[0]));items=items[1:]
        for result in pool.map(sim,items):rows.extend(dict(r,family=f,source=s) for r in result)
        del market,ft
    z=pd.DataFrame(rows).assign(capital=50000.,date=d,target=a,version=RUN)
    validate(z,d,a)
    return z
def worker(q):
    import engine as E
    assert E.CAPITAL==50000 and E.torch.cuda.device_count()==1
    profile=json.loads((H/'deployment_clock.json').read_text())
    ref=pd.concat([pd.read_parquet(OLD/'results'/f'{f}_daily.parquet') for f in F])
    ref=ref.query('experiment_v2=="capacity" and inventory_ceiling==50000 and limit==5 and share==0.1').set_index(['family','target','date'])
    assert len(ref)==364
    with ThreadPoolExecutor(6) as pool:
        for d,a in json.loads((q/'tasks.json').read_text()):
            try:(q/(d+a)).mkdir()
            except FileExistsError:continue
            t=time.monotonic()
            z=one(E,d,a,profile,pool,ref)
            publish(z,path(d,a))
            print('PASS',a,d,len(z),'rows',round(time.monotonic()-t,2),'s',flush=True)
            E.clean_memory()
def remaining():return int(os.environ['DEADLINE'])-time.time()
def batch(tasks):
    if not tasks:return
    ids=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
    assert len(ids)==2 and ids[0]!=ids[1]
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        (Path(tmp)/'tasks.json').write_text(json.dumps(tasks))
        procs=[]
        try:
            for idx in ids:
                procs.append(sp.Popen([sys.executable,'-u',__file__,'worker',tmp],env=dict(os.environ,CUDA_VISIBLE_DEVICES=idx)))
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (None,0) for p in procs):raise RuntimeError('Worker failed')
                if remaining()<240:raise TimeoutError('Time reserve reached')
                time.sleep(1)
            assert all(p.returncode==0 for p in procs)
        finally:
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:p.wait()
def combine(tasks):
    frames=[]
    for d,a in tasks:
        z=pd.read_parquet(path(d,a))
        validate(z,d,a);frames.append(z)
    return pd.concat(frames,ignore_index=True)
def report(z):
    from stats50 import holm,sign_p,draws
    keys=['target',*KEY]
    g=z.sort_values('date').groupby(keys)
    m=g.agg(net=('net','sum'),gross=('gross','sum'),fees=('fees','sum'),funding=('funding','sum'),cycles=('cycles','sum'),fills=('fills','sum'),orders=('submitted','sum'),peak_cost=('peak_cost','max'),peak_mark=('max_mark','max'),worst_intraday_dd=('drawdown','max'),stop_days=('stopped','sum'),depth_binds=('depth_binds','sum'),room_binds=('room_binds','sum'))
    x=z.pivot(index=keys,columns='date',values='net').reindex(index=m.index,columns=D).to_numpy()
    assert x.shape==(len(EXPECTED)*3,91) and np.isfinite(x).all()
    m['return_pct']=100*m.net/50000
    m['positive_days']=(x>0).sum(1);m['negative_days']=(x<0).sum(1)
    m['net_ex_top5']=np.sort(x,axis=1)[:,:-5].sum(1)
    m['period_sharpe']=np.divide(x.mean(1)*np.sqrt(91),x.std(1,ddof=1),out=np.full(len(m),np.nan),where=np.ptp(x,axis=1)>0)
    weights=np.stack([np.bincount(ix,minlength=91) for ix in draws(91,7)]).astype(float)
    m['total_ci_low'],m['total_ci_high']=np.quantile(weights@x.T,[.025,.975],axis=0)
    m['weekly_p']=[sign_p(y) for y in x];m['holm_all']=holm(m.weekly_p)
    m=m.reset_index()
    publish(m,OUT/'metrics50.parquet')
    print('Primary depth sizing at 50k, 5 lots, 125 stop and flat 0.25bp')
    print(m.query('rule=="depth" and inventory_ceiling==50000 and limit==5 and stop_loss_usdt==125 and fee_bp==0.25 and taker_bp==0.25')[['family','source','target','net','cycles','stop_days','peak_cost','return_pct']].round(4).to_string(index=False))
def backup():
    dest='gdrive:RAMM/Backtests/'+RUN
    for cmd in ('copy','check'):
        sp.run(['rclone',cmd,str(OUT),dest,'--retries','3']+(['--one-way'] if cmd=='check' else []),check=True)
    print('Verified backup',dest)
def check():
    import engine as E
    E.preflight(D)
def main():
    OUT.mkdir(parents=True,exist_ok=True);(ROOT/'days').mkdir(exist_ok=True)
    print('Output',OUT,'time remaining',round(remaining()/60,1),'minutes')
    manifest=json.loads((OLD/'results/manifest.json').read_text())
    assert manifest['dates']==D and manifest['version']==V
    for f in F:
        name=f+'_daily.parquet'
        assert digest(OLD/'results'/name)==manifest['files'][name]
    for d,a in TASK:
        p=OLD/'cache/grid'/f'{a}-{d}.npz'
        if not p.is_file() or not p.with_suffix('.json').is_file():raise FileNotFoundError(p)
    todo=[t for t in TASK if not path(*t).exists()]
    if todo:
        sp.run([sys.executable,'-u',__file__,'check'],check=True)
        first=[t for t in SAMPLE if t in todo]
        if not first and len(todo)>12:first=todo[:12]
        start=time.monotonic()
        try:
            batch(first)
            took=time.monotonic()-start
            rest=[t for t in todo if t not in first]
            if first:
                publish(combine(first),OUT/'benchmark50.parquet')
                estimate=took*len(rest)/len(first)
                print('Benchmark',len(first),'tasks',round(took,1),'seconds. Rough remaining replay minutes',round(estimate/60,1),'incl repeated startup allowance')
                if estimate+300>remaining() and len(first)>=10:
                    print('PAUSED estimated time exceeds remaining allowance. Stopping before full run.')
                    backup();return
            batch(sorted(rest,key=lambda t:-(H/'raw'/f'{t[1]}USDT-bookTicker-{t[0]}.zip').stat().st_size))
        except TimeoutError:
            completed=[t for t in TASK if path(*t).exists()]
            print('TIME LIMIT. Completed',len(completed),'of 273')
            if completed:
                publish(combine(completed),OUT/'partial50.parquet');backup()
            return
    z=combine(TASK)
    publish(z,OUT/'daily50.parquet')
    report(z)
    (OUT/'manifest50.json').write_text(json.dumps(dict(version=RUN,base=V,days=D,capital=50000,rows=len(z),files={n:digest(OUT/n) for n in ['daily50.parquet','metrics50.parquet']}),indent=2))
    backup()
    print('FINISHED 50K',len(z),'wallet-days')
if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='check':check()
    else:worker(Path(sys.argv[2]))
