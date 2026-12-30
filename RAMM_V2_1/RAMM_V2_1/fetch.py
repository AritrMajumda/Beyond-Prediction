from plan import *
import subprocess,sys
def inputs(dates=DATES):
    for a,d in product(ASSETS,dates):
        for k in ('features.parquet','book.npz','info.json'): yield f'clock_cache/{a}-{d}/{k}'
        for sub,kind in [('raw','bookTicker'),('prints','trades')]:
            name=f'{sub}/{a}USDT-{kind}-{d}.zip'
            yield name
            yield name+'.CHECKSUM'
def copy(*args):
    subprocess.run(['rclone','copy','gdrive:RAMM',str(HOME),'--checksum','--stats','30s','--stats-one-line','--stats-log-level','NOTICE','--retries','6','--transfers','10','--checkers','16','--tpslimit','12',*args],check=True)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    sample=sys.argv[1:]==["sample"]
    names=list(inputs(SAMPLE_DATES if sample else DATES))
    lst=ROOT/("inputs_sample.txt" if sample else "inputs.txt")
    lst.write_text('\n'.join(names)+'\n')
    print('Downloading frozen models and protocol')
    copy(*[x for part in ['primary/*/**','aux/**','conditional/**','controllers/**','execution_fit/models/**','protocol.json','trained.json','deployment_clock.json','funding/*.zip*'] for x in ('--include','/'+part)])
    for p in ['deployment_clock.json','protocol.json']:
        if json.loads((HOME/p).read_text())!=json.loads((REF/p).read_text()):raise ValueError('Different run '+p)
    print('Checking/downloading',len(names),'test files')
    copy('--files-from',str(lst))
    missing=[p for p in names if not (HOME/p).is_file() or not (HOME/p).stat().st_size]
    if missing:raise FileNotFoundError(f'{len(missing)} missing or empty files, first ten {missing[:10]}')
