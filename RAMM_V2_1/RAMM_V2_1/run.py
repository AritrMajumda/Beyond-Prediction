from plan import *
import sys,subprocess as sp,tempfile,time
import pandas as pd
def backup():
    dest='gdrive:RAMM/Backtests/'+ROOT.name
    for cmd in [['copy'],['check','--one-way']]:
        sp.run(['rclone',cmd[0],str(OUT),dest,*cmd[1:],'--retries','6','--stats','30s','--stats-one-line'],check=True)
    print('Verified backup',dest,flush=True)
def batch(f,tasks):
    if not tasks:return
    ids=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
    if len(ids)!=2:raise ValueError('Expected two CUDA device IDs')
    with tempfile.TemporaryDirectory(dir=ROOT) as q:
        (Path(q)/'tasks.json').write_text(json.dumps(tasks))
        procs=[]
        try:
            for i in ids:
                procs.append(sp.Popen([sys.executable,'-u','worker.py',f,q],env=dict(os.environ,CUDA_VISIBLE_DEVICES=i)))
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in [0,None] for p in procs):break
                time.sleep(2)
            if any(p.poll()!=0 for p in procs):raise RuntimeError('Worker failed. See log above. Successful checkpoints retained.')
        finally:
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:p.wait()
def save(f,tasks,tag):
    parts=[]
    for d,a in tasks:
        z=pd.read_parquet(daypath(f,d,a))
        validate(z,f,d,a)
        assert set(z.version)=={VERSION}
        parts.append(z)
    p=OUT/(f+'_'+tag+'.parquet')
    pd.concat(parts,ignore_index=True).to_parquet(p.with_suffix('.tmp'),index=False)
    p.with_suffix('.tmp').replace(p)
    print('Verified',p,sum(map(len,parts)),'wallet-days')
def main(mode):
    OUT.mkdir(exist_ok=True,parents=True)
    print('Run',ROOT,mode)
    if mode!='report':
        print("Preflight",flush=True)
        sp.run([sys.executable,'-u','worker.py','check',mode],check=True)
        if mode=='check':return
        for f in (['lstm','tree'] if mode in ['all','sample'] else [mode]):
            print('Sample',f)
            start=time.monotonic()
            batch(f,SAMPLE)
            save(f,SAMPLE,'sample')
            print('Sample minutes incl. startup',round((time.monotonic()-start)/60,2))
            if mode!='sample':
                tasks=list(product(DATES,ASSETS))
                rest=sorted(set(tasks)-set(SAMPLE),key=lambda x:(-(HOME/'raw'/f'{x[1]}USDT-bookTicker-{x[0]}.zip').stat().st_size,x))
                print('Full',f,len(rest),'remaining tasks including checkpoints')
                batch(f,rest)
                save(f,tasks,'daily')
            backup()
    if mode in ('all','report'):
        sp.run([sys.executable,'-u','report.py'],check=True)
        backup()
    print('FINISHED',mode,'Check Drive before terminating the rental.')
if __name__=='__main__':main(sys.argv[1])
